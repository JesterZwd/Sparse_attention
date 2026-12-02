// Exact Q24 coefficient for one affine32 group scale.
//
// The accepted reference rounds a single float64 product:
//     coef = round_half_even(q_scale * k_scale * attention_scale * 2**24)
// Any intermediate rounding changes the integer: a two-step fp32 chain moved
// 10,839 of 1,736,704 coefficients and 314 logits on the accepted vectors.
// The datapath therefore multiplies the three exact significands and rounds
// once:
//     q_scale = mq * 2**(eq-150)   fp32, implicit bit included, 24 bits
//     k_scale = mk * 2**(ek-25)    fp16, implicit bit included, 11 bits
//     S       = ms * 2**(se-52)    attention constant, fp64, 53 bits
//     P = mq*ms (77 bits, one per head per epoch)
//     Q = P*mk  (88 bits, one per coefficient)
//     coef = round(Q / 2**(227 - se - eq - ek))
// Data and valid move through the same two stages, so a coefficient always
// leaves two cycles after its request.
`default_nettype none
`timescale 1ns/1ps

module r14_coef_unit #(
    parameter integer LANES = 4,
    parameter integer COEF_W = 26,
    parameter [52:0] SCALE_MANT = 53'h16A09E667F3BCD,
    parameter integer SCALE_EXP = 20,      // unbiased exponent of the fp64 constant
    parameter integer P_W = 77,
    parameter integer Q_W = 88
)(
    input wire clk, rst_n,
    input wire en,                     // freeze both stages with the consuming pipeline
    // one write per Query head, before the epoch opens
    input wire qs_we,
    input wire [1:0] qs_sel,
    input wire [31:0] qs_fp32,
    // one request per (group, token); all heads share the same k scale
    input wire req_valid,
    input wire [15:0] ks_fp16,
    output wire [LANES*COEF_W-1:0] coef,
    output wire coef_valid,
    output wire coef_overflow
);
    localparam integer SHIFT_BASE = 227 - SCALE_EXP;
    localparam integer SHIFT_BITS = $clog2(Q_W + 1);

    function automatic [COEF_W:0] round_coef(input [Q_W-1:0] product, input [15:0] shift);
        // Carry the guard bit through the barrel shifter. OR discarded bits
        // into sticky at each stage to avoid constructing a dynamic mask.
        reg [Q_W:0] aligned;
        reg sticky;
        reg [COEF_W:0] rounded;
        integer level;
        begin
            aligned = {product, 1'b0};
            sticky = 1'b0;
            for (level=0; level<SHIFT_BITS; level=level+1) begin
                if (shift[level]) begin
                    sticky = sticky || (|(aligned << (Q_W + 1 - (1 << level))));
                    aligned = aligned >> (1 << level);
                end
            end
            rounded = {1'b0, aligned[COEF_W:1]} +
                      (aligned[0] && (sticky || aligned[1]));
            round_coef = (shift > Q_W) ? 0 :
                         {(|aligned[Q_W:COEF_W+1]) || (|rounded[COEF_W:COEF_W-1]),
                          rounded[COEF_W-1:0]};
        end
    endfunction

    reg [P_W-1:0] p_reg [0:LANES-1];
    reg [7:0] eq_reg [0:LANES-1];

    // fp32 -> 24-bit significand and raw exponent field.
    wire [7:0] qs_exp = qs_fp32[30:23];
    wire [23:0] qs_mant = {qs_exp != 8'd0, qs_fp32[22:0]};
    wire [P_W-1:0] p_next = qs_mant * SCALE_MANT;

    // fp16 -> 11-bit significand and raw exponent field.
    wire [4:0] ks_exp = ks_fp16[14:10];
    wire [10:0] ks_mant = {ks_exp != 5'd0, ks_fp16[9:0]};
    wire [4:0] ks_effective_exp = ks_exp == 5'd0 ? 5'd1 : ks_exp;

    integer i;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (i = 0; i < LANES; i = i + 1) begin
                p_reg[i] <= {P_W{1'b0}};
                eq_reg[i] <= 8'd0;
            end
        end else if (qs_we) begin            // scale writes ignore en
            p_reg[qs_sel] <= p_next;
            eq_reg[qs_sel] <= qs_exp == 8'd0 ? 8'd1 : qs_exp;
        end
    end

    reg [Q_W-1:0] q_reg [0:LANES-1];
    reg [15:0] shift_reg [0:LANES-1];
    reg stage1_valid, stage2_valid;
    reg [LANES*COEF_W-1:0] coef_reg;
    reg overflow_reg;
    wire [COEF_W:0] rounded_lane [0:LANES-1];
    reg overflow_next;
    integer k;
    always @* begin
        overflow_next = 1'b0;
        for (k = 0; k < LANES; k = k + 1)
            overflow_next = overflow_next | rounded_lane[k][COEF_W];
    end

    genvar lane;
    generate
        for (lane = 0; lane < LANES; lane = lane + 1) begin : rounding
            assign rounded_lane[lane] = round_coef(q_reg[lane], shift_reg[lane]);
        end
    endgenerate

    always @(posedge clk) begin
        if (!rst_n) begin
            stage1_valid <= 1'b0;
            stage2_valid <= 1'b0;
            overflow_reg <= 1'b0;
            coef_reg <= 0;
        end else begin
            if (en) begin
                stage1_valid <= req_valid;
                stage2_valid <= stage1_valid;
                if (req_valid) begin
                    for (i = 0; i < LANES; i = i + 1) begin
                        q_reg[i] <= p_reg[i] * ks_mant;
                        shift_reg[i] <= SHIFT_BASE[15:0] - {8'd0, eq_reg[i]} - {11'd0, ks_effective_exp};
                    end
                end
                if (stage1_valid) begin
                    for (i = 0; i < LANES; i = i + 1)
                        coef_reg[COEF_W*i +: COEF_W] <= rounded_lane[i][COEF_W-1:0];
                    overflow_reg <= overflow_next;
                end
            end
        end
    end

    assign coef = coef_reg;
    assign coef_valid = stage2_valid;
    assign coef_overflow = overflow_reg;
endmodule

`default_nettype wire
