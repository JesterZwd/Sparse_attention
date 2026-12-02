// Integer QK for one KV group: packed affine32 int4 keys against Q8 Query.
//
// One group per cycle, two tokens interleaved (initiation interval of four).
// Stage alignment:
//   T      MAC of group p for token t, coefficient request for the same group
//   T+1    zero-point correction, corrected = dot - sum(q) * zp
//   T+2    multiply by the Q24 coefficient that lands exactly now
//   T+3    accumulate; group 3 rounds to Q10 and saturates
// A token therefore owns accumulator cycles 4t+3 .. 4t+6 and the next token
// starts at 4t+7, so one accumulator bank is enough. The 128-lane MAC array and
// the four coefficient lanes run every cycle instead of every other cycle.
`default_nettype none
`timescale 1ns/1ps

module r14_qk_core #(
    parameter integer HEADS  = 4,
    parameter integer DIM    = 128,
    parameter integer GROUP  = 32,
    parameter integer GROUPS = DIM/GROUP,
    parameter integer BEATS  = HEADS*DIM/64,
    parameter integer COEF_W = 26,
    parameter integer ACC_W  = 52,
    parameter [52:0]  SCALE_MANT = 53'h16A09E667F3BCD,
    parameter integer SCALE_EXP  = 20
)(
    input wire clk, rst_n,
    // Query epoch: one scale word, then eight 64-lane code beats
    input wire q_scale_valid,
    output wire q_scale_ready,
    input wire [HEADS*32-1:0] q_scale,
    input wire q_valid,
    output wire q_ready,
    input wire [511:0] q_data,
    // token stream
    input wire in_valid,
    output wire in_ready,
    input wire [511:0] in_code,
    input wire [95:0] in_meta,
    // results
    output wire out_valid,
    input wire out_ready,
    output wire [HEADS*20-1:0] out_logits,
    output wire [31:0] out_index,
    output wire coef_overflow
);
    localparam integer RAW_W  = 18;
    localparam integer QSUM_W = 13;
    localparam integer CORR_W = 19;
    localparam integer PROD_W = CORR_W + COEF_W;
    localparam integer LOGIT_W = 20;

    // ---------------------------------------------------------------- query
    reg [511:0] qmem [0:BEATS-1];
    reg [2:0] beat;
    reg q_loaded;
    reg epoch_started;
    reg [HEADS*32-1:0] q_scale_hold;

    wire signed [7:0] qflat [0:HEADS*DIM-1];
    genvar gb, gi, qh, qg, mh, mi;
    generate
        for (gb = 0; gb < HEADS*DIM; gb = gb + 1) begin : query_lane
            assign qflat[gb] = qmem[gb/64][8*(gb%64) +: 8];
        end
    endgenerate

    function automatic signed [QSUM_W-1:0] sum32_q(input [255:0] lanes);
        reg [143:0] l1;
        reg [79:0] l2;
        reg [43:0] l3;
        reg [23:0] l4;
        integer j;
        begin
            l1 = 0;
            l2 = 0;
            l3 = 0;
            l4 = 0;
            for (j = 0; j < 16; j = j + 1)
                l1[9*j +: 9] = $signed(lanes[16*j +: 8]) + $signed(lanes[16*j+8 +: 8]);
            for (j = 0; j < 8; j = j + 1)
                l2[10*j +: 10] = $signed(l1[18*j +: 9]) + $signed(l1[18*j+9 +: 9]);
            for (j = 0; j < 4; j = j + 1)
                l3[11*j +: 11] = $signed(l2[20*j +: 10]) + $signed(l2[20*j+10 +: 10]);
            for (j = 0; j < 2; j = j + 1)
                l4[12*j +: 12] = $signed(l3[22*j +: 11]) + $signed(l3[22*j+11 +: 11]);
            sum32_q = $signed(l4[11:0]) + $signed(l4[23:12]);
        end
    endfunction

    function automatic signed [13:0] sum4_p(input [47:0] prods);
        reg signed [12:0] low, high;
        begin
            low = $signed(prods[11:0]) + $signed(prods[23:12]);
            high = $signed(prods[35:24]) + $signed(prods[47:36]);
            sum4_p = low + high;
        end
    endfunction

    function automatic signed [RAW_W-1:0] sum8_partial(input [111:0] partial);
        reg [59:0] l3;
        reg [31:0] l4;
        integer j;
        begin
            l3 = 0;
            l4 = 0;
            for (j = 0; j < 4; j = j + 1)
                l3[15*j +: 15] = $signed(partial[28*j +: 14]) + $signed(partial[28*j+14 +: 14]);
            for (j = 0; j < 2; j = j + 1)
                l4[16*j +: 16] = $signed(l3[30*j +: 15]) + $signed(l3[30*j+15 +: 15]);
            sum8_partial = $signed(l4[15:0]) + $signed(l4[31:16]);
        end
    endfunction

    function automatic signed [LOGIT_W-1:0] round_logit(input signed [ACC_W-1:0] value);
        reg signed [ACC_W-1:0] floor_q;
        reg [13:0] remainder;
        reg round_up;
        begin
            floor_q = value >>> 14;
            remainder = value[13:0];
            round_up = (remainder > 14'd8192) ||
                       ((remainder == 14'd8192) && floor_q[0]);
            floor_q = floor_q + {{(ACC_W-1){1'b0}}, round_up};
            if (floor_q > 524287)
                round_logit = 20'sd524287;
            else if (floor_q < -524288)
                round_logit = -20'sd524288;
            else
                round_logit = floor_q[LOGIT_W-1:0];
        end
    endfunction

    // Each Query beat carries two complete affine32 groups. Cache their
    // sums at load time and reuse them for every K token in this epoch.
    reg signed [QSUM_W-1:0] qsum [0:HEADS*GROUPS-1];

    // ------------------------------------------------------- token pipeline
    reg [1:0] phase;
    reg v0, partial_valid, v1, v2, v3;
    reg [1:0] partial_group, grp1, grp2, grp3;
    reg [3:0] partial_zp, zp1;
    reg [31:0] partial_index, idx1, idx2, idx3;
    reg [15:0] partial_scale;
    reg [511:0] code_hold;
    reg [95:0] meta_hold;
    reg [31:0] index_hold, index_next;

    wire [3:0] zp_g [0:GROUPS-1];
    wire [15:0] ks_g [0:GROUPS-1];
    generate
        for (qg = 0; qg < GROUPS; qg = qg + 1) begin : meta_field
            assign zp_g[qg] = meta_hold[64 + 8*qg +: 4];
            assign ks_g[qg] = meta_hold[16*qg +: 16];
        end
    endgenerate

    wire [127:0] code_slice = code_hold[128*phase +: 128];

    wire [383:0] prod_flat [0:HEADS-1];
    generate
        for (mh = 0; mh < HEADS; mh = mh + 1) begin : mac_head
            for (mi = 0; mi < 32; mi = mi + 1) begin : mac_lane
                wire signed [7:0] qv = qflat[mh*DIM + phase*GROUP + mi];
                wire [7:0] packed_byte = code_slice[8*(mi/2) +: 8];
                wire [3:0] nibble = mi[0] ? packed_byte[7:4] : packed_byte[3:0];
                assign prod_flat[mh][12*mi +: 12] = qv * $signed({1'b0, nibble});
            end
        end
    endgenerate

    wire advance;
    wire signed [RAW_W-1:0] raw_comb [0:HEADS-1];
    generate
        for (mh = 0; mh < HEADS; mh = mh + 1) begin : raw_head
            wire [111:0] partial;
            for (mi = 0; mi < 8; mi = mi + 1) begin : reduction_group
                reg [13:0] subtotal;
                always @(posedge clk) if (advance && v0)
                    subtotal <= sum4_p(prod_flat[mh][48*mi +: 48]);
                assign partial[14*mi +: 14] = subtotal;
            end
            assign raw_comb[mh] = sum8_partial(partial);
        end
    endgenerate

    reg signed [RAW_W-1:0]  raw_q  [0:HEADS-1];
    reg signed [CORR_W-1:0] corr_q [0:HEADS-1];
    reg signed [PROD_W-1:0] prod_q [0:HEADS-1];
    reg signed [ACC_W-1:0]  acc [0:HEADS-1];
    reg [HEADS*LOGIT_W-1:0] logits_reg;
    reg out_valid_reg;
    reg [31:0] out_index_reg;

    wire coef_valid, coef_over;
    wire [HEADS*COEF_W-1:0] coef_bus;

    reg scale_busy;
    reg [1:0] scale_beat;
    reg qs_we;
    reg [1:0] qs_sel;
    reg [31:0] qs_word;

    wire stall = out_valid_reg && !out_ready;
    assign advance = rst_n && !stall;
    wire accept = in_valid && in_ready;
    wire coef_req = advance && partial_valid;

    // accumulate stage: group 0 opens a token, group 3 closes it
    wire signed [ACC_W-1:0] total_w [0:HEADS-1];
    wire signed [ACC_W-1:0] prod_ext [0:HEADS-1];
    generate
        for (mh = 0; mh < HEADS; mh = mh + 1) begin : total_head
            // a concatenation is unsigned; assigning through a signed wire keeps
            // the ternary signed, otherwise the sum is zero-extended
            assign prod_ext[mh] = prod_q[mh];
            assign total_w[mh] = (grp3 == 2'd0) ? prod_ext[mh] : (acc[mh] + prod_q[mh]);
        end
    endgenerate

    assign q_scale_ready = rst_n && !scale_busy && !qs_we && (!epoch_started || q_loaded) &&
                           !(v0 || partial_valid || v1 || v2 || v3 || out_valid_reg);
    wire new_epoch = q_scale_valid && q_scale_ready;
    assign q_ready = rst_n && epoch_started && !q_loaded;
    assign in_ready = rst_n && q_loaded && !scale_busy && !qs_we && !new_epoch && !stall && (phase == 2'd3);
    assign out_valid = out_valid_reg;
    assign out_logits = logits_reg;
    assign out_index = out_index_reg;
    assign coef_overflow = coef_over;

    r14_coef_unit #(.LANES(HEADS), .COEF_W(COEF_W), .SCALE_MANT(SCALE_MANT),
                    .SCALE_EXP(SCALE_EXP)) coefficients (
        .clk(clk), .rst_n(rst_n), .en(!stall),
        .qs_we(qs_we), .qs_sel(qs_sel),
        .qs_fp32(qs_word),
        .req_valid(coef_req), .ks_fp16(partial_scale),
        .coef(coef_bus), .coef_valid(coef_valid), .coef_overflow(coef_over)
    );

    integer h;
    always @(posedge clk) begin
        if (!rst_n) begin
            beat <= 3'd0;
            q_loaded <= 1'b0;
            epoch_started <= 1'b0;
            scale_busy <= 1'b0;
            qs_we <= 1'b0;
            scale_beat <= 2'd0;
            phase <= 2'd0;
            v0 <= 1'b0;
            partial_valid <= 1'b0;
            v1 <= 1'b0;
            v2 <= 1'b0;
            v3 <= 1'b0;
            grp1 <= 2'd0;
            grp2 <= 2'd0;
            grp3 <= 2'd0;
            zp1 <= 4'd0;
            idx1 <= 32'd0;
            idx2 <= 32'd0;
            idx3 <= 32'd0;
            out_valid_reg <= 1'b0;
            index_next <= 32'd0;
            index_hold <= 32'd0;
            out_index_reg <= 32'd0;
            logits_reg <= 0;
            for (h = 0; h < HEADS; h = h + 1) begin
                acc[h] <= 0;
                raw_q[h] <= 0;
                corr_q[h] <= 0;
                prod_q[h] <= 0;
            end
        end else begin
            qs_we <= scale_busy;
            if (scale_busy) begin
                qs_sel <= scale_beat;
                qs_word <= q_scale_hold[32*scale_beat +: 32];
            end
            if (new_epoch) begin
                q_scale_hold <= q_scale;
                scale_busy <= 1'b1;
                scale_beat <= 2'd0;
                beat <= 3'd0;
                q_loaded <= 1'b0;
                epoch_started <= 1'b1;
                index_next <= 32'd0;
            end else if (scale_busy) begin
                scale_beat <= scale_beat + 2'd1;
                if (scale_beat == 2'd3)
                    scale_busy <= 1'b0;
            end

            if (q_valid && q_ready) begin
                qmem[beat] <= q_data;
                qsum[{beat,1'b0}] <= sum32_q(q_data[255:0]);
                qsum[{beat,1'b1}] <= sum32_q(q_data[511:256]);
                beat <= beat + 3'd1;
                if (beat == BEATS-1)
                    q_loaded <= 1'b1;
            end

            if (out_valid_reg && out_ready)
                out_valid_reg <= 1'b0;

            if (advance) begin
                // free-running group phase, one group per cycle
                if (new_epoch)
                    phase <= 2'd0;
                else if (q_loaded)
                    phase <= phase + 2'd1;

                // accept sits one phase ahead so the codes are already registered
                if (accept) begin
                    code_hold <= in_code;
                    meta_hold <= in_meta;
                    index_hold <= index_next;
                    index_next <= index_next + 32'd1;
                end
                if (phase == 2'd3)
                    v0 <= accept;
                partial_valid <= v0;
                v1 <= partial_valid;
                v2 <= v1;
                v3 <= v2;

                // Four-lane subtotals and their labels are registered first.
                if (v0) begin
                    partial_group <= phase;
                    partial_zp <= zp_g[phase];
                    partial_scale <= ks_g[phase];
                    partial_index <= index_hold;
                end
                if (partial_valid) begin
                    for (h = 0; h < HEADS; h = h + 1)
                        raw_q[h] <= raw_comb[h];
                    grp1 <= partial_group;
                    zp1 <= partial_zp;
                    idx1 <= partial_index;
                end
                // stage 2: zero-point correction
                if (v1) begin
                    for (h = 0; h < HEADS; h = h + 1)
                        corr_q[h] <= raw_q[h]
                            - qsum[h*GROUPS + grp1] * $signed({4'd0, zp1});
                    grp2 <= grp1;
                    idx2 <= idx1;
                end
                // stage 3: Q24 group product, coefficient lands exactly now
                if (v2) begin
                    for (h = 0; h < HEADS; h = h + 1)
                        // coef_bus is an unsigned part-select: cast it, or the
                        // whole product turns unsigned and a negative correction wraps
                        prod_q[h] <= corr_q[h] * $signed(coef_bus[COEF_W*h +: COEF_W]);
                    grp3 <= grp2;
                    idx3 <= idx2;
                end
                // stage 4: accumulate, round on the last group
                if (v3) begin
                    for (h = 0; h < HEADS; h = h + 1)
                        acc[h] <= total_w[h];
                    if (grp3 == 2'd3) begin
                        for (h = 0; h < HEADS; h = h + 1)
                            logits_reg[LOGIT_W*h +: LOGIT_W] <= round_logit(total_w[h]);
                        out_index_reg <= idx3;
                        out_valid_reg <= 1'b1;
                    end
                end
            end
        end
    end
endmodule

`default_nettype wire
