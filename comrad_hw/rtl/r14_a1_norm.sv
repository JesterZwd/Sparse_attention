// Light-A1 page-score normalization.
//
// Per head the reference converts a Q24 page score to a log2 gap, exponentiates
// on a Q20 lattice, sums the codes into a denominator, then rescales every page
// by the head's reciprocal. The denominator is a global statistic, so the page
// scores are buffered: one B2_W-bit base2 word per head per page, plus one live
// bit per page.
//
//   base2 = round_half_even(score_q24 * round(log2(e)*2**24) / 2**44)
//   gap   = max_live(base2) - base2, clamped at zero
//   code  = (gap > 320) ? 0 : LUT_RND[gap&15] >> (gap>>4)
//   den   = sum(code) over live pages
//   exp   = floor(log2(den)) by the reference shift ladder
//   index = (den >> max(exp-8,0)) & 255
//   w     = round_half_even(code * RECIP[index] / 2**max(exp-4,0))
//
// Passes over the buffer: load (peak), scan (denominator), emit (weight), one
// page per cycle in scan and emit.
`default_nettype none
`timescale 1ns/1ps

module r14_a1_norm #(
    parameter integer HEADS = 4,
    parameter integer PAGES = 2048,
    parameter integer ADDR_W = 11,
    parameter integer SCORE_W = 32,
    parameter integer B2_W = 12,       // 实测 base2 落在 [-347, 533]，12 位有符号留 3.8x 余量
    parameter integer CODE_W = 21,
    parameter integer DEN_W = 36,
    parameter integer W_W = 38,
    parameter integer LOG2E_RNE = 24204406,
    parameter bit SHARED_SRAM = 0
)(
    input wire clk, rst_n,
    input wire in_valid,
    output wire in_ready,
    input wire [HEADS*SCORE_W-1:0] in_score,
    input wire in_live,
    input wire in_last,
    output wire out_valid,
    input wire out_ready,
    output wire [HEADS*W_W-1:0] out_weight,
    output wire [ADDR_W-1:0] out_page,
    output wire b2_overflow,
    output wire mem_en, mem_we,
    output wire [ADDR_W-1:0] mem_addr,
    output wire [HEADS*B2_W:0] mem_d,
    input wire [HEADS*B2_W:0] mem_q
);
    localparam [20:0] LUT_RND [0:15] = '{
        21'd1048576, 21'd1004120, 21'd961548, 21'd920782,
        21'd881744,  21'd844361,  21'd808563, 21'd774282,
        21'd741455,  21'd710020,  21'd679917, 21'd651091,
        21'd623487,  21'd597053,  21'd571740, 21'd547500
    };
    localparam [16:0] RECIP [0:255] = '{
        17'd65408, 17'd65154, 17'd64902, 17'd64652, 17'd64404, 17'd64158, 17'd63913, 17'd63671,
        17'd63430, 17'd63191, 17'd62954, 17'd62719, 17'd62485, 17'd62253, 17'd62023, 17'd61795,
        17'd61568, 17'd61343, 17'd61119, 17'd60897, 17'd60677, 17'd60458, 17'd60241, 17'd60026,
        17'd59812, 17'd59599, 17'd59388, 17'd59179, 17'd58971, 17'd58764, 17'd58559, 17'd58356,
        17'd58153, 17'd57952, 17'd57753, 17'd57555, 17'd57358, 17'd57163, 17'd56968, 17'd56776,
        17'd56584, 17'd56394, 17'd56205, 17'd56017, 17'd55831, 17'd55646, 17'd55462, 17'd55279,
        17'd55098, 17'd54917, 17'd54738, 17'd54560, 17'd54383, 17'd54207, 17'd54033, 17'd53859,
        17'd53687, 17'd53516, 17'd53346, 17'd53177, 17'd53009, 17'd52842, 17'd52676, 17'd52511,
        17'd52347, 17'd52184, 17'd52022, 17'd51862, 17'd51702, 17'd51543, 17'd51385, 17'd51228,
        17'd51072, 17'd50917, 17'd50763, 17'd50610, 17'd50458, 17'd50306, 17'd50156, 17'd50007,
        17'd49858, 17'd49710, 17'd49563, 17'd49417, 17'd49272, 17'd49128, 17'd48985, 17'd48842,
        17'd48700, 17'd48559, 17'd48419, 17'd48280, 17'd48141, 17'd48003, 17'd47867, 17'd47730,
        17'd47595, 17'd47460, 17'd47326, 17'd47193, 17'd47061, 17'd46929, 17'd46798, 17'd46668,
        17'd46539, 17'd46410, 17'd46282, 17'd46155, 17'd46028, 17'd45902, 17'd45777, 17'd45652,
        17'd45528, 17'd45405, 17'd45283, 17'd45161, 17'd45040, 17'd44919, 17'd44799, 17'd44680,
        17'd44561, 17'd44443, 17'd44326, 17'd44209, 17'd44093, 17'd43977, 17'd43862, 17'd43748,
        17'd43634, 17'd43521, 17'd43408, 17'd43296, 17'd43185, 17'd43074, 17'd42963, 17'd42854,
        17'd42744, 17'd42636, 17'd42528, 17'd42420, 17'd42313, 17'd42207, 17'd42101, 17'd41996,
        17'd41891, 17'd41786, 17'd41683, 17'd41579, 17'd41476, 17'd41374, 17'd41272, 17'd41171,
        17'd41070, 17'd40970, 17'd40870, 17'd40771, 17'd40672, 17'd40574, 17'd40476, 17'd40378,
        17'd40281, 17'd40185, 17'd40089, 17'd39993, 17'd39898, 17'd39804, 17'd39709, 17'd39616,
        17'd39522, 17'd39429, 17'd39337, 17'd39245, 17'd39153, 17'd39062, 17'd38971, 17'd38881,
        17'd38791, 17'd38702, 17'd38613, 17'd38524, 17'd38436, 17'd38348, 17'd38260, 17'd38173,
        17'd38087, 17'd38000, 17'd37915, 17'd37829, 17'd37744, 17'd37659, 17'd37575, 17'd37491,
        17'd37407, 17'd37324, 17'd37241, 17'd37159, 17'd37077, 17'd36995, 17'd36914, 17'd36833,
        17'd36752, 17'd36672, 17'd36592, 17'd36512, 17'd36433, 17'd36354, 17'd36275, 17'd36197,
        17'd36119, 17'd36041, 17'd35964, 17'd35887, 17'd35810, 17'd35734, 17'd35658, 17'd35583,
        17'd35507, 17'd35432, 17'd35358, 17'd35283, 17'd35209, 17'd35136, 17'd35062, 17'd34989,
        17'd34916, 17'd34844, 17'd34771, 17'd34700, 17'd34628, 17'd34557, 17'd34486, 17'd34415,
        17'd34344, 17'd34274, 17'd34204, 17'd34135, 17'd34065, 17'd33996, 17'd33928, 17'd33859,
        17'd33791, 17'd33723, 17'd33655, 17'd33588, 17'd33521, 17'd33454, 17'd33387, 17'd33321,
        17'd33255, 17'd33189, 17'd33124, 17'd33059, 17'd32994, 17'd32929, 17'd32864, 17'd32800
    };

    localparam [2:0] S_IDLE=0, S_LOAD=1, S_SCAN=2, S_EXP=3, S_INDEX=4, S_PREP=5, S_EMIT=6;

    reg [2:0] state;
    reg signed [B2_W-1:0] peak [0:HEADS-1];
    reg [ADDR_W:0] page_count;
    reg [ADDR_W-1:0] load_ptr;
    reg load_valid, load_live, load_last;
    reg overflow_flag;

    reg [ADDR_W-1:0] rd_addr, rd_addr_d;
    reg rd_re, rd_valid;
    wire [HEADS*B2_W-1:0] rd_data;
    wire rd_live;
    reg code_valid, product_valid;
    reg [ADDR_W-1:0] code_addr, product_addr;
    reg [HEADS*CODE_W-1:0] codes;
    reg [HEADS*W_W-1:0] products;
    reg [ADDR_W:0] scan_idx, emit_idx;
    reg emit_last;
    reg [ADDR_W:0] captured;

    reg [HEADS*DEN_W-1:0] denominator;
    reg [5:0] exponent [0:HEADS-1];
    reg [7:0] recip_slot [0:HEADS-1];
    reg [HEADS*17-1:0] reciprocal;
    reg [HEADS*W_W-1:0] weight_reg;
    reg [ADDR_W-1:0] page_reg;
    reg out_valid_reg;

    // round_half_even(value / 2**44) for a signed product
    function automatic signed [SCORE_W-1:0] round_scaled(input signed [SCORE_W+25:0] value);
        reg signed [SCORE_W-1:0] floor_q;
        reg [43:0] remainder;
        begin
            floor_q = value >>> 44;
            remainder = value[43:0];
            round_scaled = floor_q + ((remainder > 44'h80000000000) ||
                                      ((remainder == 44'h80000000000) && floor_q[0]));
        end
    endfunction

    // round_half_even(value / 2**shift) for a non-negative product
    function automatic [W_W-1:0] round_positive(input [W_W-1:0] value, input [5:0] shift);
        reg [W_W:0] wide;
        reg [W_W:0] quotient;
        reg [W_W:0] remainder;
        reg [W_W:0] half;
        begin
            wide = {1'b0, value};
            quotient = (shift == 6'd0) ? wide : (wide >> shift);
            remainder = (shift == 6'd0) ? {(W_W+1){1'b0}}
                                        : (wide & (({{W_W{1'b0}}, 1'b1} << shift) - 1'b1));
            half = (shift == 6'd0) ? {(W_W+1){1'b0}}
                                   : ({{W_W{1'b0}}, 1'b1} << (shift - 6'd1));
            round_positive = quotient[W_W-1:0] +
                             ((remainder > half) || ((remainder == half) && quotient[0]));
        end
    endfunction

    // Isolate the leading one in parallel, then encode its index. Zero
    // has no leading one and retains exponent zero.
    function automatic [5:0] log2_floor(input [DEN_W-1:0] value);
        reg [DEN_W-1:0] highest;
        reg [DEN_W-1:0] index_bits;
        integer position, bit_id;
        begin
            for (position = 0; position < DEN_W; position = position + 1)
                highest[position] = value[position] && !(|(value >> (position + 1)));
            for (bit_id = 0; bit_id < 6; bit_id = bit_id + 1) begin
                for (position = 0; position < DEN_W; position = position + 1)
                    index_bits[position] = highest[position] && ((position & (1 << bit_id)) != 0);
                log2_floor[bit_id] = |index_bits;
            end
        end
    endfunction

    function automatic [7:0] recip_index(input [DEN_W-1:0] den, input [5:0] exp);
        reg [DEN_W-1:0] shifted;
        begin
            shifted = (exp > 6'd8) ? (den >> (exp - 6'd8)) : den;
            recip_index = shifted[7:0];
        end
    endfunction

    // one page's code: exponentiation, live masking, underflow tail
    // Explicitly sign-extended so a negative base2 cannot wrap the gap.
    function automatic [CODE_W-1:0] page_code(input signed [B2_W-1:0] base2,
                                              input signed [B2_W-1:0] top,
                                              input live);
        reg signed [18:0] delta;
        reg [8:0] index;
        begin
            // widen to exactly 19 bits whatever B2_W is; a fixed 3-bit fill
            // silently becomes a zero extension when B2_W changes
            delta = {{(19-B2_W){top[B2_W-1]}}, top} -
                    {{(19-B2_W){base2[B2_W-1]}}, base2};
            index = delta[8:0];
            if (!live)
                page_code = {CODE_W{1'b0}};
            else if (delta <= 19'sd0)
                page_code = LUT_RND[0];
            else if (delta > 19'sd320)
                page_code = {CODE_W{1'b0}};
            else
                page_code = LUT_RND[index[3:0]] >> index[8:4];
        end
    endfunction

    wire signed [SCORE_W-1:0] score_w [0:HEADS-1];
    reg signed [SCORE_W+25:0] scaled_w [0:HEADS-1];
    wire signed [SCORE_W-1:0] base2_w [0:HEADS-1];
    wire [HEADS*B2_W-1:0] base2_pack;
    wire [5:0] exponent_c [0:HEADS-1];

    genvar sh;
    generate
        for (sh = 0; sh < HEADS; sh = sh + 1) begin : lane
            assign score_w[sh] = in_score[SCORE_W*sh +: SCORE_W];
            always @(posedge clk) if (in_valid && in_ready)
                scaled_w[sh] <= score_w[sh] * LOG2E_RNE;
            assign base2_w[sh] = round_scaled(scaled_w[sh]);
            assign base2_pack[B2_W*sh +: B2_W] =
                (base2_w[sh] > (2**(B2_W-1)-1)) ? (2**(B2_W-1)-1) :
                (base2_w[sh] < -(2**(B2_W-1)))  ? -(2**(B2_W-1)) : base2_w[sh];
            assign exponent_c[sh] = log2_floor(denominator[DEN_W*sh +: DEN_W]);
        end
    endgenerate

    assign in_ready = rst_n && state == S_LOAD && !(load_valid && load_last);
    assign out_valid = out_valid_reg;
    assign out_weight = weight_reg;
    assign out_page = page_reg;
    assign b2_overflow = overflow_flag;
    wire stall_output = (state == S_EMIT) && out_valid_reg && !out_ready;
    assign mem_we = rst_n && state == S_LOAD && load_valid;
    assign mem_en = rst_n && (mem_we || (rd_re && !stall_output));
    assign mem_addr = mem_we ? load_ptr : rd_addr;
    assign mem_d = {load_live, base2_pack};

    always @(posedge clk) begin
        load_valid <= in_valid && in_ready;
        if (in_valid && in_ready) begin
            load_live <= in_live;
            load_last <= in_last;
        end
    end

    if (SHARED_SRAM) begin : shared_store
        assign {rd_live,rd_data} = mem_q;
    end else begin : local_store
        r14_sram_1p #(.WIDTH(HEADS*B2_W+1), .DEPTH(PAGES), .ADDR_W(ADDR_W)) pages (
            .clk(clk), .en(mem_en), .we(mem_we), .addr(mem_addr), .d(mem_d), .q({rd_live,rd_data})
        );
    end

    integer h;
    always @(posedge clk) begin
        if (!rst_n) begin
            rd_valid <= 1'b0;
            code_valid <= 1'b0;
            product_valid <= 1'b0;
        end else if (!stall_output) begin
            rd_valid <= rd_re;
            rd_addr_d <= rd_addr;
            code_valid <= rd_valid;
            code_addr <= rd_addr_d;
            product_valid <= code_valid && state == S_EMIT;
            product_addr <= code_addr;
        end
    end

    for (genvar lane_id = 0; lane_id < HEADS; lane_id = lane_id + 1) begin : page_weight
        always @(posedge clk) if (!stall_output) begin
            if (rd_valid)
                codes[CODE_W*lane_id +: CODE_W] <=
                    page_code(rd_data[B2_W*lane_id +: B2_W], peak[lane_id], rd_live);
            if (code_valid && state == S_EMIT)
                products[W_W*lane_id +: W_W] <=
                    codes[CODE_W*lane_id +: CODE_W] * reciprocal[17*lane_id +: 17];
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            load_ptr <= 0;
            page_count <= 0;
            scan_idx <= 0;
            emit_idx <= 0;
            rd_re <= 1'b0;
            rd_addr <= 0;
            out_valid_reg <= 1'b0;
            overflow_flag <= 1'b0;
            denominator <= 0;
            weight_reg <= 0;
            page_reg <= 0;
            for (h = 0; h < HEADS; h = h + 1) begin
                peak[h] <= -(2**(B2_W-1));
                exponent[h] <= 6'd0;
                reciprocal[17*h +: 17] <= 0;
            end
        end else if (!stall_output) begin
            case (state)
                S_IDLE: begin
                    load_ptr <= 0;
                    page_count <= 0;
                    out_valid_reg <= 1'b0;
                    overflow_flag <= 1'b0;
                    for (h = 0; h < HEADS; h = h + 1)
                        peak[h] <= -(2**(B2_W-1));
                    state <= S_LOAD;
                end
                S_LOAD: begin
                    if (load_valid) begin
                        for (h = 0; h < HEADS; h = h + 1) begin
                            if (load_live && base2_w[h] > peak[h])
                                peak[h] <= base2_w[h];
                            if (load_live && ((base2_w[h] > (2**(B2_W-1)-1)) ||
                                            (base2_w[h] < -(2**(B2_W-1)))))
                                overflow_flag <= 1'b1;
                        end
                        load_ptr <= load_ptr + 1'b1;
                        if (load_last) begin
                            page_count <= load_ptr + 1'b1;
                            state <= S_SCAN;
                            scan_idx <= 0;
                            denominator <= 0;
                        end
                    end
                end
                S_SCAN: begin
                    if (scan_idx < page_count) begin
                        rd_re <= 1'b1;
                        rd_addr <= scan_idx[ADDR_W-1:0];
                        scan_idx <= scan_idx + 1'b1;
                    end else begin
                        rd_re <= 1'b0;
                    end
                    if (code_valid) begin
                        for (h = 0; h < HEADS; h = h + 1)
                            denominator[DEN_W*h +: DEN_W] <=
                                denominator[DEN_W*h +: DEN_W] +
                                codes[CODE_W*h +: CODE_W];
                        if (code_addr == page_count - 1'b1)
                            state <= S_EXP;
                    end
                end
                S_EXP: begin
                    for (h = 0; h < HEADS; h = h + 1)
                        exponent[h] <= exponent_c[h];
                    state <= S_INDEX;
                end
                S_INDEX: begin
                    for (h = 0; h < HEADS; h = h + 1)
                        recip_slot[h] <= recip_index(denominator[DEN_W*h +: DEN_W], exponent[h]);
                    state <= S_PREP;
                end
                S_PREP: begin
                    for (h = 0; h < HEADS; h = h + 1)
                        reciprocal[17*h +: 17] <= RECIP[recip_slot[h]];
                    state <= S_EMIT;
                    emit_idx <= 0;
                    emit_last <= 1'b0;
                    captured <= 0;
                end
                S_EMIT: begin
                    if ((emit_idx < page_count) && (!out_valid_reg || out_ready)) begin
                        rd_re <= 1'b1;
                        rd_addr <= emit_idx[ADDR_W-1:0];
                        emit_idx <= emit_idx + 1'b1;
                    end else begin
                        rd_re <= 1'b0;
                    end
                    if (out_valid_reg && out_ready)
                        out_valid_reg <= 1'b0;
                    if (product_valid && (captured < page_count)) begin
                        captured <= captured + 1'b1;
                        for (h = 0; h < HEADS; h = h + 1)
                            weight_reg[W_W*h +: W_W] <= round_positive(
                                products[W_W*h +: W_W],
                                (exponent[h] > 6'd4) ? exponent[h] - 6'd4 : 6'd0);
                        page_reg <= product_addr;
                        out_valid_reg <= 1'b1;
                        if (captured + 1'b1 == page_count)
                            emit_last <= 1'b1;
                    end
                    if (emit_last && out_valid_reg && out_ready)
                        state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
