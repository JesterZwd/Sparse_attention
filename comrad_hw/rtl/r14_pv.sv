// The lane multiplier is 32x5: weight * v_scale mantissa is lifted into a
// scalar group weight and the 2^(E-1) power is applied as one shared shift.
//
// Fixed-point PV over the kept tokens of one KV group.
//
//   gap   = max_kept(logit) - logit
//   index = round_half_even(gap * round(log2e*2^24) / 2^30)
//   mass  = (index > 320) ? 0 : LUT_RND[index&15] >> (index>>4)
//   block = (UINT8) max_kept(mass) per (head, page) | (UINT16) 2^20
//   p_code   = round_half_even(mass * limit / block)
//   weight   = round_half_even(p_code * block / limit)
//   den      = sum(weight) over kept tokens
//   v_q24    = (nibble - zp) * (v_scale * 2^24)
//   out_q12  = round_half_even(sum(weight * v_q24) / (den << 12))
//
// UINT8 scans per-page block maxima; UINT16 skips that pass. Weight coding
// uses a bounded two-bit restoring step and fixed-width Mersenne folds. The
// output normalizer reuses one pipelined quotient datapath per head.
`default_nettype none
`timescale 1ns/1ps

module r14_pv #(
    parameter integer HEADS = 4,
    parameter integer ENTRIES = 1600,
    parameter integer PAGES = 50,
    parameter integer ADDR_W = 11,
    parameter integer PAGE_W = 6,
    parameter integer LOGIT_W = 21,
    parameter integer MASS_W = 21,
    parameter integer BLOCK_W = 21,
    parameter integer PCODE_W = 17,
    parameter integer WEIGHT_W = 21,
    parameter integer DEN_W = 32,
    parameter integer VQ_W = 40,
    parameter integer ACC_W = 56,
    parameter integer LOG2E_RNE = 24204406,
    parameter bit ENABLE_UINT8 = 1'b1,
    parameter bit SPARSE_V = 1'b0,
    parameter integer EXP_FRAC_BITS = 4,
    parameter bit SHARED_SRAM = 0
)(
    input wire clk, rst_n,
    input wire bits16,
    // pass 1: logits and keep mask
    input wire in_valid,
    output wire in_ready,
    input wire [HEADS*LOGIT_W-1:0] in_logits,
    input wire [HEADS-1:0] in_keep,
    input wire in_last,
    // keep mask can arrive after the logits (the gate runs behind QK)
    input wire keep_ext,
    input wire keep_we,
    input wire [ADDR_W-1:0] keep_index,
    input wire [2*HEADS-1:0] keep_data,
    input wire [2*HEADS*LOGIT_W-1:0] keep_logits,
    input wire keep_second,
    input wire keep_done,
    input wire keep_restart,
    input wire [ADDR_W-1:0] keep_limit,
    output wire mem_read,
    output wire [ADDR_W-1:0] mem_addr,
    input wire [HEADS*LOGIT_W-1:0] mem_q,
    // pass 3: V stream
    input wire v_valid,
    output wire v_ready,
    output wire v_request,
    output wire [ADDR_W-1:0] v_index,
    input wire [511:0] v_code,
    input wire [63:0] v_scale,
    input wire [31:0] v_zp,
    // result
    output wire out_valid,
    input wire out_ready,
    output wire [HEADS*128*20-1:0] out_data
);
    localparam integer EXP_SHIFT = 34 - EXP_FRAC_BITS;
    localparam [EXP_SHIFT-1:0] EXP_HALF = 1 << (EXP_SHIFT - 1);
    localparam [20:0] LUT_RND [0:31] = '{
        21'd1048576, 21'd1026107, 21'd1004120, 21'd982604,
        21'd961548, 21'd940944, 21'd920782, 21'd901051,
        21'd881744, 21'd862850, 21'd844361, 21'd826268,
        21'd808563, 21'd791237, 21'd774282, 21'd757691,
        21'd741455, 21'd725567, 21'd710020, 21'd694806,
        21'd679917, 21'd665348, 21'd651091, 21'd637140,
        21'd623487, 21'd610127, 21'd597053, 21'd584260,
        21'd571740, 21'd559489, 21'd547500, 21'd535768
    };
    localparam [2:0] S_IDLE = 3'd0, S_LOAD = 3'd1, S_BLOCK = 3'd2,
                     S_MAC = 3'd3, S_NORM_START = 3'd4, S_NORM_WAIT = 3'd5, S_OUT = 3'd6,
                     S_WAIT = 3'd7;
    localparam [2:0] M_FETCH = 0, M_QUANT = 1, M_DIV8 = 2, M_WEIGHT = 3, M_MAC = 4;

    reg [2:0] state;
    reg [ADDR_W-1:0] count, ptr;
    reg [HEADS-1:0] keep_even [0:(ENTRIES+1)/2-1];
    reg [HEADS-1:0] keep_odd [0:(ENTRIES+1)/2-1];
    reg [HEADS*BLOCK_W-1:0] block_mem [0:PAGES-1];
    reg signed [LOGIT_W:0] top [0:HEADS-1];

    reg [ADDR_W-1:0] rd_addr, rd_addr_d;
    reg rd_valid;
    wire [HEADS*LOGIT_W-1:0] rd_logits;
    reg [HEADS-1:0] rd_keep;
    reg gap_valid, scaled_valid, mass_valid;
    reg [ADDR_W-1:0] gap_addr, scaled_addr, mass_addr;
    reg logit_requested, token_mass_ready;

    reg [2:0] mac_phase;
    reg [1:0] group_slot, div_pair;
    reg mode16;
    reg [511:0] code_hold;
    reg [63:0] scale_hold;
    reg [31:0] zp_hold;
    reg [HEADS*WEIGHT_W-1:0] weight_hold;
    reg [HEADS*DEN_W-1:0] denominator;
    wire [HEADS*128*ACC_W-1:0] accumulator;
    reg out_valid_reg;

    function automatic [15:0] code16(input [20:0] mass);
        reg [36:0] n;
        begin
            n = {mass,16'b0} - {16'b0,mass};
            code16 = n[35:20] + ((n[19:0] > 20'h80000) ||
                                (n[19:0] == 20'h80000 && n[20]));
        end
    endfunction

    // Fold n = q*255 + remainder using 2^8 == 1 mod 255. The odd
    // denominator makes the nearest-integer test remainder >= 128.
    function automatic [20:0] recover8(input [28:0] n);
        reg [21:0] q, a;
        begin
            q = n[28:8];
            a = q + n[7:0];
            q = q + a[21:8];
            a = a[21:8] + {14'b0,a[7:0]};
            q = q + a[21:8];
            a = a[21:8] + {14'b0,a[7:0]};
            if (a >= 255) begin
                a = a - 255;
                q = q + 1'b1;
            end
            recover8 = q[20:0] + (a >= 128);
        end
    endfunction

    function automatic [20:0] recover16(input [15:0] code);
        reg [35:0] n;
        reg [21:0] q, a;
        begin
            n = {code,20'b0};
            q = n[35:16];
            a = q + n[15:0];
            q = q + a[21:16];
            a = a[21:16] + {6'b0,a[15:0]};
            if (a >= 65535) begin
                a = a - 65535;
                q = q + 1'b1;
            end
            recover16 = q[20:0] + (a >= 32768);
        end
    endfunction

    localparam integer SCALED_W = LOGIT_W + 26;
    function automatic [MASS_W-1:0] mass_from_scaled(input [SCALED_W-1:0] scaled);
        reg [SCALED_W-EXP_SHIFT:0] index;
        reg [4:0] lut_index;
        begin
            index = (scaled >> EXP_SHIFT) + ((scaled[EXP_SHIFT-1:0] > EXP_HALF) ||
                    (scaled[EXP_SHIFT-1:0] == EXP_HALF && scaled[EXP_SHIFT]));
            lut_index = EXP_FRAC_BITS == 5 ? index[4:0] : {index[3:0], 1'b0};
            mass_from_scaled = (index > (20 << EXP_FRAC_BITS)) ? {MASS_W{1'b0}}
                                : (LUT_RND[lut_index] >> index[EXP_FRAC_BITS +: 5]);
        end
    endfunction

    // fp16 v scale = M * 2^(E-25); the factor 2^24 folds into a shared shift.
    // weight * (centered * scale_q24) == (weight * M * centered) << (E-1), so a
    // lane multiplies an 11-bit mantissa instead of the full 40-bit scale.
    function automatic [10:0] scale_mant(input [15:0] fp16);
        reg [4:0] ex;
        begin
            ex = fp16[14:10];
            scale_mant = {ex != 5'd0, fp16[9:0]};
        end
    endfunction

    function automatic [4:0] scale_shift(input [15:0] fp16);
        begin
            scale_shift = (fp16[14:10] == 0) ? 5'd0 : fp16[14:10] - 5'd1;
        end
    endfunction

    integer h;
    wire [MASS_W-1:0] mass_w [0:HEADS-1];
    reg [BLOCK_W-1:0] block_w [0:HEADS-1];
    reg [LOGIT_W-1:0] logit_w [0:HEADS-1];
    reg [DEN_W-1:0] den_w [0:HEADS-1];
    reg [15:0] pcode [0:HEADS-1];
    reg [28:0] divide_remainder [0:HEADS-1], divide_step [0:HEADS-1];
    reg [20:0] divide_base [0:HEADS-1];
    reg [28:0] weight_product [0:HEADS-1];
    reg [7:0] divide_code [0:HEADS-1];
    wire [28:0] remainder_next [0:HEADS-1];
    wire [7:0] code_next [0:HEADS-1];
    wire [20:0] restored [0:HEADS-1];
    wire normalized;
    wire normalizer_start;
    wire input_mode16 = !ENABLE_UINT8 || bits16;
    wire signed [LOGIT_W:0] mask_peak [0:HEADS-1];

    genvar gh;
    generate
        for (gh = 0; gh < HEADS; gh = gh + 1) begin : decode
            assign logit_w[gh] = rd_logits[LOGIT_W*gh +: LOGIT_W];
            assign block_w[gh] = ENABLE_UINT8 ? block_mem[(mass_addr >> 5)][BLOCK_W*gh +: BLOCK_W] : 0;
            assign den_w[gh] = denominator[DEN_W*gh +: DEN_W];
            wire first_fits = divide_remainder[gh] >= divide_step[gh];
            wire [28:0] middle = first_fits ? divide_remainder[gh]-divide_step[gh] : divide_remainder[gh];
            wire [28:0] second_step = divide_step[gh] >> 1;
            wire second_fits = middle >= second_step;
            assign remainder_next[gh] = second_fits ? middle-second_step : middle;
            assign code_next[gh] = {divide_code[gh][5:0],first_fits,second_fits};
            assign restored[gh] = mode16 ? recover16(pcode[gh]) : recover8(weight_product[gh]);
            wire signed [LOGIT_W:0] first_logit = $signed(keep_logits[LOGIT_W*gh +: LOGIT_W]);
            wire signed [LOGIT_W:0] second_logit = $signed(keep_logits[LOGIT_W*(HEADS+gh) +: LOGIT_W]);
            wire signed [LOGIT_W:0] first_peak = keep_data[gh] && first_logit > top[gh] ? first_logit : top[gh];
            assign mask_peak[gh] = keep_second && keep_data[HEADS+gh] && second_logit > first_peak
                                   ? second_logit : first_peak;

            // One exponent pipeline serves both the UINT8 block scan and
            // selected-token weighting. The scan still issues once per cycle.
            wire signed [LOGIT_W+1:0] delta = top[gh] - $signed(logit_w[gh]);
            reg [LOGIT_W:0] gap;
            reg gap_kept, scaled_kept;
            reg [SCALED_W-1:0] scaled;
            reg [MASS_W-1:0] mass;
            always @(posedge clk) begin
                if (rd_valid) begin
                    gap <= delta[LOGIT_W:0];
                    gap_kept <= rd_keep[gh] && !delta[LOGIT_W+1];
                end
                if (gap_valid) begin
                    scaled <= gap * LOG2E_RNE;
                    scaled_kept <= gap_kept;
                end
                if (scaled_valid)
                    mass <= scaled_kept ? mass_from_scaled(scaled) : {MASS_W{1'b0}};
            end
            assign mass_w[gh] = mass;
        end
    endgenerate

    always @(posedge clk) begin
        gap_valid <= rst_n && rd_valid;
        scaled_valid <= rst_n && gap_valid;
        mass_valid <= rst_n && scaled_valid;
        if (rd_valid)
            gap_addr <= rd_addr_d;
        if (gap_valid)
            scaled_addr <= gap_addr;
        if (scaled_valid)
            mass_addr <= scaled_addr;
    end

    assign in_ready = rst_n && (state == S_LOAD);
    wire [HEADS-1:0] fetch_keep = ptr[0] ? keep_odd[ptr[ADDR_W-1:1]] : keep_even[ptr[ADDR_W-1:1]];
    wire need_v = !SPARSE_V || (|fetch_keep);
    assign v_request = rst_n && (state == S_MAC) && (mac_phase == M_FETCH) && need_v;
    assign v_ready = v_request && (mass_valid || token_mass_ready);
    assign v_index = ptr;
    assign out_valid = out_valid_reg;
    r14_pv_normalize #(.HEADS(HEADS)) normalize(.clk(clk), .rst_n(rst_n), .start(normalizer_start),
        .denominator(denominator), .accumulator(accumulator), .done(normalized), .output_q12(out_data));

    // Four groups still launch on consecutive clocks. The remaining stages
    // drain behind the next V request, or before final normalization.
    wire [1:0] gsel = group_slot;
    wire [10:0] sc_mant = scale_mant(scale_hold[16*gsel +: 16]);
    wire [4:0] sc_sh = scale_shift(scale_hold[16*gsel +: 16]);
    wire mac_issue = state == S_MAC && mac_phase == M_MAC;
    reg meta_valid, mac_valid, product_valid;
    reg [1:0] meta_slot, mac_slot, product_slot;
    reg [4:0] meta_shift, mac_shift, product_shift;
    reg [10:0] meta_mant;
    assign normalizer_start = (state == S_NORM_START) && !meta_valid && !mac_valid && !product_valid;
    always @(posedge clk) begin
        meta_valid <= rst_n && mac_issue;
        mac_valid <= rst_n && meta_valid;
        product_valid <= rst_n && mac_valid;
        if (mac_issue) begin
            meta_slot <= gsel;
            meta_shift <= sc_sh;
            meta_mant <= sc_mant;
        end
        if (meta_valid) begin
            mac_slot <= meta_slot;
            mac_shift <= meta_shift;
        end
        if (mac_valid) begin
            product_slot <= mac_slot;
            product_shift <= mac_shift;
        end
    end

    wire signed [4:0] mac_center [0:31];
    genvar gm, gi, slot;
    generate
        for (gi = 0; gi < 32; gi = gi + 1) begin : centered_lane
            wire [7:0] packed_byte = code_hold[128*gsel + 8*(gi>>1) +: 8];
            wire [3:0] nib = gi[0] ? packed_byte[7:4] : packed_byte[3:0];
            reg signed [4:0] centered, centered_mac;
            always @(posedge clk) if (mac_issue)
                centered <= $signed({1'b0,nib}) - $signed({1'b0,zp_hold[8*gsel +: 4]});
            always @(posedge clk) if (meta_valid)
                centered_mac <= centered;
            assign mac_center[gi] = centered_mac;
        end
        for (gm = 0; gm < HEADS; gm = gm + 1) begin : mac_head_pv
            reg [31:0] wv;
            always @(posedge clk) if (meta_valid)
                wv <= weight_hold[WEIGHT_W*gm +: WEIGHT_W] * meta_mant;
            for (gi = 0; gi < 32; gi = gi + 1) begin : mac_dim_pv
                reg signed [37:0] pre;
                always @(posedge clk) if (mac_valid)
                    pre <= $signed({1'b0,wv}) * mac_center[gi];
                wire [ACC_W-1:0] product = pre <<< product_shift;
                wire [ACC_W-1:0] acc_slot [0:3];
                wire [ACC_W-1:0] sum = acc_slot[product_slot] + product;
                for (slot = 0; slot < 4; slot = slot + 1) begin : accumulator_slot
                    reg [ACC_W-1:0] value;
                    localparam [1:0] SLOT = slot;
                    assign acc_slot[slot] = value;
                    assign accumulator[ACC_W*(gm*128 + slot*32 + gi) +: ACC_W] = value;
                    always @(posedge clk) begin
                        if (!rst_n || state == S_IDLE)
                            value <= 0;
                        else if (product_valid && product_slot == SLOT)
                            value <= sum;
                    end
                end
            end
        end
    endgenerate

    // combinational read enable/address: a registered rd_re would land the
    // data one cycle later than the quantization stage expects
    wire fetch_logit = (state == S_MAC) && (mac_phase == M_FETCH) && need_v && !logit_requested;
    wire prefetch_logit = mac_issue && group_slot == 0 && ptr + 1'b1 < count;
    assign mem_addr = prefetch_logit ? ptr + 1'b1 : (state == S_MAC ? ptr : rd_addr);
    assign mem_read = rst_n && (((state == S_BLOCK) && (rd_addr < count)) || fetch_logit || prefetch_logit);
    if (SHARED_SRAM) begin : shared_store
        assign rd_logits = mem_q;
    end else begin : local_store
        wire store = in_valid && in_ready;
        r14_sram_1p #(.WIDTH(HEADS*LOGIT_W), .DEPTH(ENTRIES), .ADDR_W(ADDR_W)) logits (
            .clk(clk), .en(store || mem_read), .we(store), .addr(store ? ptr : mem_addr),
            .d(in_logits), .q(rd_logits)
        );
    end
    always @(posedge clk) begin
        if (mem_read) begin
            rd_keep <= mem_addr[0] ? keep_odd[mem_addr[ADDR_W-1:1]]
                                   : keep_even[mem_addr[ADDR_W-1:1]];
            rd_addr_d <= mem_addr;
        end
        rd_valid <= mem_read;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE;
            ptr <= 0;
            count <= 0;
            rd_addr <= 0;
            mac_phase <= 0;
            out_valid_reg <= 1'b0;
            denominator <= 0;
            mode16 <= 1'b1;
            logit_requested <= 0;
            token_mass_ready <= 0;
            for (h = 0; h < HEADS; h = h + 1)
                top[h] <= -(2**(LOGIT_W));
        end else begin
            if (fetch_logit || prefetch_logit)
                logit_requested <= 1;
            if (state == S_MAC && mass_valid)
                token_mass_ready <= 1;
            // keep mask written after the logits load: the gate runs behind QK.
            // Two entries per beat, parity-banked so both writes land in one cycle.
            if (state == S_WAIT && keep_we) begin
                if (keep_index[0])
                    keep_odd[keep_index[ADDR_W-1:1]] <= keep_data[HEADS-1:0];
                else
                    keep_even[keep_index[ADDR_W-1:1]] <= keep_data[HEADS-1:0];
                if (keep_second) begin
                    if (keep_index[0])
                        keep_even[(keep_index[ADDR_W-1:1]) + 1'b1] <= keep_data[2*HEADS-1:HEADS];
                    else
                        keep_odd[keep_index[ADDR_W-1:1]] <= keep_data[2*HEADS-1:HEADS];
                end
                // the keep set arrives after the logits, so the per-head maximum
                // has to be rebuilt here rather than at load time
                for (h = 0; h < HEADS; h = h + 1)
                    top[h] <= mask_peak[h];
            end
            case (state)
                S_IDLE: begin
                    ptr <= 0;
                    count <= 0;
                    out_valid_reg <= 1'b0;
                    state <= S_LOAD;
                    for (h = 0; h < HEADS; h = h + 1)
                        top[h] <= -(2**(LOGIT_W));
                end
                S_LOAD: begin
                    if (in_valid) begin
                        if (ptr == 0)
                            mode16 <= input_mode16;
                        if (ptr[0])
                            keep_odd[ptr[ADDR_W-1:1]] <= in_keep;
                        else
                            keep_even[ptr[ADDR_W-1:1]] <= in_keep;
                        for (h = 0; h < HEADS; h = h + 1)
                            if (in_keep[h] && ($signed(in_logits[LOGIT_W*h +: LOGIT_W]) > top[h]))
                                top[h] <= $signed(in_logits[LOGIT_W*h +: LOGIT_W]);
                        ptr <= ptr + 1'b1;
                        if (in_last) begin
                            count <= ptr + 1'b1;
                            rd_addr <= 0;
                            mac_phase <= M_FETCH;
                            denominator <= 0;
                            if (keep_ext) begin
                                state <= S_WAIT;
                            end else if (ptr == 0 ? input_mode16 : mode16) begin
                                ptr <= 0;
                                state <= S_MAC;
                            end else begin
                                state <= S_BLOCK;
                            end
                        end
                    end
                end
                S_WAIT: begin
                    // the gate delivers the keep mask after QK, so hold here
                    if (keep_restart)
                        for (h = 0; h < HEADS; h = h + 1)
                            top[h] <= -(2**LOGIT_W);
                    if (keep_done) begin
                        ptr <= 0;
                        if (keep_limit != 0)
                            count <= keep_limit;
                        state <= mode16 ? S_MAC : S_BLOCK;
                    end
                end
                S_BLOCK: begin
                    if (rd_addr < count)
                        rd_addr <= rd_addr + 1'b1;
                    if (mass_valid) begin
                        for (h = 0; h < HEADS; h = h + 1)
                            if (mass_addr[4:0] == 0 || block_w[h] < mass_w[h])
                                block_mem[(mass_addr >> 5)][BLOCK_W*h +: BLOCK_W] <= mass_w[h];
                        if (mass_addr == count - 1'b1) begin
                            state <= S_MAC;
                            mac_phase <= M_FETCH;
                            ptr <= 0;
                            denominator <= 0;
                        end
                    end
                end
                S_MAC: begin
                    case (mac_phase)
                    M_FETCH: begin
                        if (!need_v) begin
                            ptr <= ptr + 1'b1;
                            logit_requested <= 0;
                            token_mass_ready <= 0;
                            if (ptr + 1'b1 == count)
                                state <= S_NORM_START;
                        end else if (v_valid && v_ready) begin
                            code_hold <= v_code;
                            scale_hold <= v_scale;
                            zp_hold <= v_zp;
                            mac_phase <= M_QUANT;
                        end
                    end
                    M_QUANT: if (mass_valid || token_mass_ready) begin
                        logit_requested <= 0;
                        token_mass_ready <= 0;
                        for (h = 0; h < HEADS; h = h + 1) begin
                            if (mode16)
                                pcode[h] <= code16(mass_w[h]);
                            else begin
                                divide_base[h] <= block_w[h];
                                divide_step[h] <= {1'b0,(block_w[h] == 0 ? 21'd1 : block_w[h]),7'b0};
                                divide_remainder[h] <= {mass_w[h],8'b0} - mass_w[h];
                                divide_code[h] <= 0;
                            end
                        end
                        div_pair <= 0;
                        mac_phase <= mode16 ? M_WEIGHT : M_DIV8;
                    end
                    M_DIV8: begin
                        for (h = 0; h < HEADS; h = h + 1) begin
                            divide_remainder[h] <= remainder_next[h];
                            divide_step[h] <= divide_step[h] >> 2;
                            divide_code[h] <= code_next[h];
                            if (div_pair == 3) begin
                                if (divide_base[h] == 0)
                                    pcode[h] <= 0;
                                else
                                    pcode[h] <= code_next[h] +
                                        (({remainder_next[h],1'b0} > divide_base[h]) ||
                                         ({remainder_next[h],1'b0} == divide_base[h] && code_next[h][0]));
                            end
                        end
                        if (div_pair == 3)
                            mac_phase <= M_WEIGHT;
                        else
                            div_pair <= div_pair + 1'b1;
                    end
                    M_WEIGHT: begin
                        if (!mode16)
                            for (h = 0; h < HEADS; h = h + 1)
                                weight_product[h] <= pcode[h][7:0] * divide_base[h];
                        group_slot <= 0;
                        mac_phase <= M_MAC;
                    end
                    M_MAC: begin
                        if (group_slot == 0)
                            for (h = 0; h < HEADS; h = h + 1)
                                weight_hold[WEIGHT_W*h +: WEIGHT_W] <= restored[h];
                        if (group_slot == 1)
                            for (h = 0; h < HEADS; h = h + 1)
                                denominator[DEN_W*h +: DEN_W] <= den_w[h] + weight_hold[WEIGHT_W*h +: WEIGHT_W];
                        if (group_slot == 3) begin
                            ptr <= ptr + 1'b1;
                            if (ptr + 1'b1 == count)
                                state <= S_NORM_START;
                            else
                                mac_phase <= M_FETCH;
                        end else
                            group_slot <= group_slot + 1'b1;
                    end
                    default: mac_phase <= M_FETCH;
                    endcase
                end
                S_NORM_START: if (normalizer_start) state <= S_NORM_WAIT;
                S_NORM_WAIT: if (normalized) begin
                    out_valid_reg <= 1'b1;
                    state <= S_OUT;
                end
                S_OUT: begin
                    if (out_ready) begin
                        out_valid_reg <= 1'b0;
                        state <= S_IDLE;
                    end
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
