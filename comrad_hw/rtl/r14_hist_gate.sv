// 64-bin value gate over the QK logits, one KV group at a time.
//
// The reference encloses exp(-gap/1024) on a Q20 lattice from both sides,
// accumulates the upper bounds into 64 bins, then keeps every bin whose cold
// cumulative mass still exceeds 1/50 of the lower-bound total. Pinned pages are
// kept unconditionally; the 2% drop guarantee is checked against the upper
// bounds of the rejected optional weight.
//
//   gap   = max_live(logit) - logit, clamped at zero
//   down  = floor(gap * log2(e) * 2**24 / 2**30)
//   up    = ceil (gap * log2(e) * 2**24 / 2**30)
//   lower = LO[up&15] >> (up>>4)                       (0 when up > 320)
//   upper = ceil(HI[down&15] / 2**(down>>4))
//   hist  = sum of upper over optional entries per bin (gap >> 8, clamped 63)
//   cold  = reverse cumulative sum of hist
//   keep  = forced | (optional & (cold*50 > denominator))
//
// Two entries per cycle after load. The logit buffer is split into even and odd
// single-port banks, so a scan or emit beat reads one entry from each bank; a
// load beat writes exactly one bank. When both entries of a beat land in the
// same bin the two upper bounds are merged into a single histogram write.
`default_nettype none
`timescale 1ns/1ps

module r14_hist_gate #(
    parameter integer HEADS = 4,
    parameter integer ENTRIES = 1600,
    parameter integer ADDR_W = 11,
    parameter integer LOGIT_W = 21,
    parameter integer HIST_W = 36,
    parameter integer DEN_W = 36,
    parameter integer LOG2E_MIN = 24204406,
    parameter integer LOG2E_MAX = 24204407,
    parameter bit SHARED_SRAM = 0
)(
    input wire clk, rst_n,
    input wire in_valid,
    output wire in_ready,
    input wire [HEADS*LOGIT_W-1:0] in_logits,
    input wire in_live,
    input wire in_forced,
    input wire in_last,
    output wire out_valid,
    input wire out_ready,
    output wire [2*HEADS-1:0] out_keep,
    output wire [31:0] out_index,
    output wire out_second,
    output wire gate_exceeded,
    input wire in_reuse,
    output wire [2*HEADS*LOGIT_W-1:0] out_logits,
    output wire [1:0] mem_en, mem_we,
    output wire [ADDR_W-2:0] mem_addr,
    output wire [HEADS*LOGIT_W+1:0] mem_d,
    input wire [2*(HEADS*LOGIT_W+2)-1:0] mem_q
);
    localparam integer PAIRS = (ENTRIES+1)/2;
    localparam integer WORD_W = HEADS*LOGIT_W+2;

    localparam [20:0] LO [0:15] = '{
        21'd1048576, 21'd1004119, 21'd961548, 21'd920781,
        21'd881743,  21'd844360,  21'd808562, 21'd774282,
        21'd741455,  21'd710019,  21'd679917, 21'd651091,
        21'd623487,  21'd597053,  21'd571740, 21'd547500
    };
    localparam [20:0] HI [0:15] = '{
        21'd1048576, 21'd1004120, 21'd961549, 21'd920782,
        21'd881744,  21'd844361,  21'd808563, 21'd774283,
        21'd741456,  21'd710020,  21'd679918, 21'd651092,
        21'd623488,  21'd597054,  21'd571741, 21'd547501
    };

    localparam [2:0] S_IDLE = 3'd0, S_LOAD = 3'd1, S_SCAN = 3'd2,
                     S_CUM = 3'd3, S_EMIT = 3'd4, S_CHECK = 3'd5;

    reg [2:0] state;
    reg [2:0] pipe_valid, pipe_second;
    reg signed [LOGIT_W-1:0] top [0:HEADS-1];
    reg [ADDR_W-1:0] count, load_ptr, scan_pair, emit_pair;

    reg [ADDR_W-1:0] rd_pair, rd_pair_d;
    reg rd_re, rd_valid;
    wire [HEADS*LOGIT_W-1:0] rd_even, rd_odd;
    wire rd_live_e, rd_live_o, rd_forced_e, rd_forced_o;

    reg [HIST_W-1:0] histogram [0:HEADS-1][0:63];
    reg [DEN_W-1:0] denominator [0:HEADS-1];
    reg [HIST_W-1:0] cold_running [0:HEADS-1];
    reg [63:0] keep_bin [0:HEADS-1];
    reg [HEADS*DEN_W-1:0] dropped;
    reg [5:0] cum_bin;
    reg emit_last;
    reg [ADDR_W-1:0] captured;
    reg exceeded_reg;

    reg [2*HEADS-1:0] keep_reg;
    reg [31:0] index_reg;
    reg out_valid_reg;

    function automatic [LOGIT_W:0] entry_gap(input signed [LOGIT_W-1:0] logit,
                                             input signed [LOGIT_W-1:0] peak,
                                             input live);
        reg signed [LOGIT_W:0] delta;
        begin
            delta = {peak[LOGIT_W-1], peak} - {logit[LOGIT_W-1], logit};
            entry_gap = (live && (delta > 0)) ? delta : {(LOGIT_W+1){1'b0}};
        end
    endfunction

    function automatic [20:0] lower_bound(input [15:0] up);
        begin
            lower_bound = (up > 16'd320) ? 21'd0 : (LO[up[3:0]] >> up[8:4]);
        end
    endfunction

    function automatic [20:0] upper_bound(input [15:0] down);
        reg [15:0] capped;
        begin
            capped = (down > 16'd320) ? 16'd320 : down;
            upper_bound = (HI[capped[3:0]] + ({{20{1'b0}}, 1'b1} << capped[8:4]) - 1'b1)
                          >> capped[8:4];
        end
    endfunction

    function automatic [5:0] bin_of(input [LOGIT_W:0] gap);
        reg [LOGIT_W:0] shifted;
        begin
            shifted = gap >> 8;
            bin_of = (shifted > 63) ? 6'd63 : shifted[5:0];
        end
    endfunction

    reg second_reg;
    wire stall_output = (state == S_EMIT) && out_valid_reg && !out_ready;

    assign in_ready = rst_n && (state == S_LOAD);
    assign out_valid = out_valid_reg;
    assign out_keep = keep_reg;
    assign out_index = index_reg;
    assign out_second = second_reg;
    assign gate_exceeded = exceeded_reg;
    wire load_write = in_valid && in_ready && !(SHARED_SRAM && in_reuse);
    wire load_read = rst_n && rd_re && !stall_output;
    assign mem_we = load_write ? (load_ptr[0] ? 2'b10 : 2'b01) : 2'b00;
    assign mem_en = mem_we | {2{load_read}};
    assign mem_addr = load_write ? load_ptr[ADDR_W-1:1] : rd_pair[ADDR_W-2:0];
    assign mem_d = {in_forced, in_live, in_logits};

    wire [2*WORD_W-1:0] read_words;
    if (SHARED_SRAM) begin : shared_store
        assign read_words = mem_q;
        reg [2*HEADS*LOGIT_W-1:0] data_pipe [0:2];
        reg [2*HEADS*LOGIT_W-1:0] data_out;
        always @(posedge clk) if (!stall_output) begin
            data_pipe[0] <= {rd_odd,rd_even};
            data_pipe[1] <= data_pipe[0];
            data_pipe[2] <= data_pipe[1];
            if (state == S_EMIT && pipe_valid[2])
                data_out <= data_pipe[2];
        end
        assign out_logits = data_out;
    end else begin : local_store
        for (genvar bank = 0; bank < 2; bank = bank + 1) begin : parity
            r14_sram_1p #(.WIDTH(WORD_W), .DEPTH(PAIRS), .ADDR_W(ADDR_W-1)) logits (
                .clk(clk), .en(mem_en[bank]), .we(mem_we[bank]), .addr(mem_addr),
                .d(mem_d), .q(read_words[WORD_W*bank +: WORD_W])
            );
        end
        assign out_logits = '0;
    end
    assign {rd_forced_o,rd_live_o,rd_odd,rd_forced_e,rd_live_e,rd_even} = read_words;

    integer h;
    always @(posedge clk) begin
        if (!rst_n) begin
            rd_valid <= 1'b0;
        end else if (!stall_output) begin
            rd_valid <= rd_re;
            rd_pair_d <= rd_pair;
        end
    end

    // two entry lanes: index 0 is the even bank, index 1 the odd bank
    reg [ADDR_W-1:0] pipe_pair [0:2];
    reg [1:0] pipe_live [0:2], pipe_forced [0:2];
    wire pair_has_odd = rd_pair_d < (count >> 1);
    wire second_valid = pipe_second[2];
    wire [1:0] live_l = pipe_live[2];
    wire [1:0] forced_l = pipe_forced[2];
    reg [20:0] lower_l [0:1][0:HEADS-1];
    reg [20:0] upper_l [0:1][0:HEADS-1];
    reg [5:0] bin_l [0:1][0:HEADS-1];

    // Every stage freezes with the SRAM read and issue cursor on backpressure.
    always @(posedge clk) begin
        if (!rst_n)
            pipe_valid <= 0;
        else if (!stall_output) begin
            pipe_valid <= {pipe_valid[1:0], rd_valid};
            pipe_second <= {pipe_second[1:0], pair_has_odd};
            pipe_pair[0] <= rd_pair_d;
            pipe_pair[1] <= pipe_pair[0];
            pipe_pair[2] <= pipe_pair[1];
            pipe_live[0] <= {rd_live_o && pair_has_odd, rd_live_e};
            pipe_live[1] <= pipe_live[0];
            pipe_live[2] <= pipe_live[1];
            pipe_forced[0] <= {rd_forced_o, rd_forced_e};
            pipe_forced[1] <= pipe_forced[0];
            pipe_forced[2] <= pipe_forced[1];
        end
    end

    genvar gl, gh;
    generate
        for (gl = 0; gl < 2; gl = gl + 1) begin : lane
            for (gh = 0; gh < HEADS; gh = gh + 1) begin : head
                wire [HEADS*LOGIT_W-1:0] raw = (gl == 0) ? rd_even : rd_odd;
                wire lane_live = gl == 0 ? rd_live_e : rd_live_o && pair_has_odd;
                reg [LOGIT_W:0] gap;
                reg [47:0] lower_product;
                reg [15:0] down;
                reg [5:0] bin_id;
                wire [47:0] down_product = gap * LOG2E_MIN;
                wire [47:0] up_product = gap * LOG2E_MAX;
                // Ceil without a carry through the discarded low 30 bits.
                wire [15:0] up = lower_product[45:30] + (|lower_product[29:0]);
                always @(posedge clk) begin
                    if (!stall_output) begin
                        gap <= entry_gap(raw[LOGIT_W*gh +: LOGIT_W], top[gh], lane_live);
                        lower_product <= up_product;
                        down <= down_product[45:30];
                        bin_id <= bin_of(gap);
                        lower_l[gl][gh] <= lower_bound(up);
                        upper_l[gl][gh] <= upper_bound(down);
                        bin_l[gl][gh] <= bin_id;
                    end
                end
            end
        end
    endgenerate

    wire [HEADS-1:0] over_w;
    generate
        for (gh = 0; gh < HEADS; gh = gh + 1) begin : guard
            assign over_w[gh] = (dropped[DEN_W*gh +: DEN_W] * 50) > denominator[gh];
        end
    endgenerate

    wire [21:0] den_delta [0:HEADS-1];
    wire [21:0] drop_delta [0:HEADS-1];
    wire [HEADS-1:0] hist_merge;
    wire opt_l [0:1];
    wire [2*HEADS-1:0] keep_next;
    wire [HEADS-1:0] keep_e, keep_o;
    assign opt_l[0] = live_l[0] && !forced_l[0];
    assign opt_l[1] = live_l[1] && !forced_l[1] && second_valid;
    generate
        for (gh = 0; gh < HEADS; gh = gh + 1) begin : decide
            assign den_delta[gh] = (live_l[0] ? lower_l[0][gh] : 21'd0) +
                                   (live_l[1] ? lower_l[1][gh] : 21'd0);
            assign hist_merge[gh] = opt_l[0] && opt_l[1] && (bin_l[0][gh] == bin_l[1][gh]);
            assign drop_delta[gh] =
                ((opt_l[0] && !keep_e[gh]) ? upper_l[0][gh] : 21'd0) +
                ((opt_l[1] && !keep_o[gh]) ? upper_l[1][gh] : 21'd0);
            assign keep_e[gh] = live_l[0] && (forced_l[0] || keep_bin[gh][bin_l[0][gh]]);
            assign keep_o[gh] = live_l[1] && (forced_l[1] || keep_bin[gh][bin_l[1][gh]]);
            assign keep_next[gh] = keep_e[gh];
            assign keep_next[HEADS+gh] = keep_o[gh];
        end
    endgenerate

    // Decode the two updates once per head. Each bin has a static write
    // address and a single owner, with a shared sum when both lanes hit it.
    genvar gb;
    generate
        for (gh = 0; gh < HEADS; gh = gh + 1) begin : hist_head
            wire [21:0] even_delta = {1'b0, upper_l[0][gh]} +
                (hist_merge[gh] ? {1'b0, upper_l[1][gh]} : 22'd0);
            wire [HIST_W-1:0] even_next = histogram[gh][bin_l[0][gh]] + even_delta;
            wire [HIST_W-1:0] odd_next = histogram[gh][bin_l[1][gh]] + upper_l[1][gh];
            wire [HIST_W-1:0] cold_next = histogram[gh][cum_bin] +
                ((cum_bin == 6'd63) ? {HIST_W{1'b0}} : cold_running[gh]);
            reg [5:0] decision_bin;
            reg decision_valid;
            always @(posedge clk) begin
                if (!rst_n)
                    decision_valid <= 0;
                else begin
                    decision_valid <= state == S_CUM;
                    if (state == S_CUM) begin
                        cold_running[gh] <= cold_next;
                        decision_bin <= cum_bin;
                    end
                    // The last predicate is ready before the first emit beat.
                    if (decision_valid)
                        keep_bin[gh][decision_bin] <= cold_running[gh] * 50 > denominator[gh];
                end
            end
            wire clear_hist = !rst_n || (state == S_LOAD && in_valid && load_ptr == 0);
            for (gb = 0; gb < 64; gb = gb + 1) begin : bin_reg
                localparam [5:0] BIN = gb;
                always @(posedge clk) begin
                    if (clear_hist)
                        histogram[gh][gb] <= 0;
                    else if (state == S_SCAN && pipe_valid[2]) begin
                        if (opt_l[0] && bin_l[0][gh] == BIN)
                            histogram[gh][gb] <= even_next;
                        else if (opt_l[1] && bin_l[1][gh] == BIN)
                            histogram[gh][gb] <= odd_next;
                    end
                end
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            load_ptr <= 0;
            count <= 0;
            scan_pair <= 0;
            emit_pair <= 0;
            rd_re <= 1'b0;
            rd_pair <= 0;
            out_valid_reg <= 1'b0;
            exceeded_reg <= 1'b0;
            dropped <= 0;
            cum_bin <= 6'd63;
            emit_last <= 1'b0;
            captured <= 0;
            keep_reg <= 0;
            index_reg <= 0;
            second_reg <= 1'b0;
            for (h = 0; h < HEADS; h = h + 1) begin
                denominator[h] <= 0;
                top[h] <= -(2**(LOGIT_W-1));
            end
        end else if (!stall_output) begin
            case (state)
                S_IDLE: begin
                    load_ptr <= 0;
                    count <= 0;
                    out_valid_reg <= 1'b0;
                    emit_last <= 1'b0;
                    state <= S_LOAD;
                    for (h = 0; h < HEADS; h = h + 1)
                        top[h] <= -(2**(LOGIT_W-1));
                end
                S_LOAD: begin
                    if (in_valid) begin
                        if (load_ptr == 0) begin
                            for (h = 0; h < HEADS; h = h + 1)
                                denominator[h] <= 0;
                            dropped <= 0;
                        end
                        for (h = 0; h < HEADS; h = h + 1)
                            if (in_live && ($signed(in_logits[LOGIT_W*h +: LOGIT_W]) > top[h]))
                                top[h] <= $signed(in_logits[LOGIT_W*h +: LOGIT_W]);
                        load_ptr <= load_ptr + 1'b1;
                        if (in_last) begin
                            count <= load_ptr + 1'b1;
                            state <= S_SCAN;
                            scan_pair <= 0;
                        end
                    end
                end
                S_SCAN: begin
                    if (2*scan_pair < count) begin
                        rd_re <= 1'b1;
                        rd_pair <= scan_pair;
                        scan_pair <= scan_pair + 1'b1;
                    end else begin
                        rd_re <= 1'b0;
                    end
                    if (pipe_valid[2]) begin
                        for (h = 0; h < HEADS; h = h + 1)
                            // denominator: one add per beat, zero for a dead lane
                            denominator[h] <= denominator[h] + den_delta[h];
                        if (pipe_pair[2] == (count - 1'b1) >> 1) begin
                            state <= S_CUM;
                            cum_bin <= 6'd63;
                        end
                    end
                end
                S_CUM: begin
                    if (cum_bin == 6'd0) begin
                        state <= S_EMIT;
                        captured <= 0;
                        emit_pair <= 0;
                    end else
                        cum_bin <= cum_bin - 6'd1;
                end
                S_EMIT: begin
                    if ((2*emit_pair < count) && (!out_valid_reg || out_ready)) begin
                        rd_re <= 1'b1;
                        rd_pair <= emit_pair;
                        emit_pair <= emit_pair + 1'b1;
                    end else begin
                        rd_re <= 1'b0;
                    end
                    if (out_valid_reg && out_ready)
                        out_valid_reg <= 1'b0;
                    if (pipe_valid[2] && (captured < (count + 1'b1) >> 1)) begin
                        captured <= captured + 1'b1;
                        keep_reg <= keep_next;
                        index_reg <= {{(31-ADDR_W){1'b0}}, pipe_pair[2], 1'b0};
                        second_reg <= second_valid;
                        out_valid_reg <= 1'b1;
                        for (h = 0; h < HEADS; h = h + 1)
                            dropped[DEN_W*h +: DEN_W] <=
                                dropped[DEN_W*h +: DEN_W] + drop_delta[h];
                        if (captured + 1'b1 == (count + 1'b1) >> 1)
                            emit_last <= 1'b1;
                    end
                    if (emit_last && out_valid_reg && out_ready)
                        state <= S_CHECK;
                end
                S_CHECK: begin
                    exceeded_reg <= |over_w;
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
