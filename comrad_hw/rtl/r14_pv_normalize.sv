// Exact signed RNE of accumulator / (denominator * 4096).
// For N = |accumulator| >> 12, floor(N * floor(2^44 / d) / 2^44)
// underestimates floor(N / d) by at most one. Correct the quotient using the
// residual and include the original 12 low bits in the round-to-even test.
`default_nettype none
`timescale 1ns/1ps

module r14_pv_normalize #(
    parameter integer HEADS = 4
)(
    input wire clk, rst_n, start,
    input wire [HEADS*32-1:0] denominator,
    input wire [HEADS*128*56-1:0] accumulator,
    output reg done,
    output wire [HEADS*128*20-1:0] output_q12
);
    localparam [1:0] IDLE = 0, RECIP = 1, APPLY = 2;
    reg [1:0] state;
    reg [5:0] steps;
    reg [7:0] lane;
    reg [3:0] pipe_valid;
    reg read_valid, abs_valid;
    reg [6:0] read_lane, abs_lane;
    reg [6:0] lane_0, lane_1, lane_2, lane_3;
    reg [31:0] den [0:HEADS-1];
    reg [31:0] remainder [0:HEADS-1];
    reg [44:0] reciprocal [0:HEADS-1];
    reg [66:0] product_low [0:HEADS-1], product_high [0:HEADS-1];
    reg [55:0] magnitude_0 [0:HEADS-1], magnitude_1 [0:HEADS-1];
    reg [43:0] estimate_1 [0:HEADS-1];
    reg [32:0] product_den_2 [0:HEADS-1], numerator_high_2 [0:HEADS-1];
    reg [19:0] quotient_2 [0:HEADS-1], quotient_3 [0:HEADS-1];
    reg [11:0] low_2 [0:HEADS-1], low_3 [0:HEADS-1];
    reg [32:0] residual_3 [0:HEADS-1];
    reg [HEADS-1:0] negative_0, negative_1, negative_2, negative_3;

    genvar h, dim;
    generate
        for (h=0; h<HEADS; h=h+1) begin : head
            reg [19:0] result_by_dim [0:127];
            wire [128*56-1:0] head_acc = accumulator[(h*128*56) +: (128*56)];
            for (dim=0; dim<128; dim=dim+1) begin : result_lane
                assign output_q12[20*(h*128+dim) +: 20] = result_by_dim[dim];
            end
            wire [31:0] input_den = denominator[32*h +: 32];
            wire [32:0] twice = {remainder[h],1'b0};
            wire fits = twice >= {1'b0,den[h]};
            wire [32:0] restore = twice - {1'b0,den[h]};
            reg [55:0] input_acc, magnitude;
            reg magnitude_negative;
            wire [67:0] product_upper = {1'b0, product_high[h]} + (product_low[h] >> 22);
            // The actual residual is less than 2*d, so its low 33 bits are exact.
            wire [32:0] residual = numerator_high_2[h] - product_den_2[h];
            wire correct_up = residual_3[h] >= {1'b0,den[h]};
            wire [32:0] reduced = correct_up ? residual_3[h] - {1'b0,den[h]} : residual_3[h];
            wire [45:0] twice_residual = {reduced,low_3[h],1'b0};
            wire [45:0] divisor = {2'b0,den[h],12'b0};
            wire odd = quotient_3[h][0] ^ correct_up;
            wire round_up = (twice_residual > divisor) || ((twice_residual == divisor) && odd);
            wire [19:0] rounded = quotient_3[h] + correct_up + round_up;

            always @(posedge clk) begin
                if (start && state == IDLE) begin
                    den[h] <= input_den == 0 ? 32'd1 : input_den;
                    remainder[h] <= input_den <= 1 ? 32'd0 : 32'd1;
                    reciprocal[h] <= input_den <= 1 ? 45'd1 : 45'd0;
                end else if (state == RECIP) begin
                    remainder[h] <= fits ? restore[31:0] : twice[31:0];
                    reciprocal[h] <= {reciprocal[h][43:0],fits};
                end

                if (state == APPLY) begin
                    if (lane < 128)
                        input_acc <= head_acc[56*int'(lane[6:0]) +: 56];
                    if (read_valid) begin
                        magnitude <= input_acc[55] ? -input_acc : input_acc;
                        magnitude_negative <= input_acc[55];
                    end
                    if (abs_valid) begin
                        product_low[h] <= magnitude[33:12] * reciprocal[h];
                        product_high[h] <= magnitude[55:34] * reciprocal[h];
                        magnitude_0[h] <= magnitude;
                        negative_0[h] <= magnitude_negative;
                    end
                    if (pipe_valid[0]) begin
                        estimate_1[h] <= product_upper[65:22];
                        magnitude_1[h] <= magnitude_0[h];
                        negative_1[h] <= negative_0[h];
                    end
                    if (pipe_valid[1]) begin
                        product_den_2[h] <= estimate_1[h][32:0] * den[h];
                        numerator_high_2[h] <= magnitude_1[h][44:12];
                        quotient_2[h] <= estimate_1[h][19:0];
                        low_2[h] <= magnitude_1[h][11:0];
                        negative_2[h] <= negative_1[h];
                    end
                    if (pipe_valid[2]) begin
                        residual_3[h] <= residual;
                        quotient_3[h] <= quotient_2[h];
                        low_3[h] <= low_2[h];
                        negative_3[h] <= negative_2[h];
                    end
                    if (pipe_valid[3])
                        result_by_dim[lane_3] <= negative_3[h] ? -rounded : rounded;
                end
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            pipe_valid <= 0;
            read_valid <= 0;
            abs_valid <= 0;
            done <= 0;
        end else begin
            done <= 0;
            case (state)
                IDLE: if (start) begin
                    steps <= 0;
                    state <= RECIP;
                end
                RECIP: if (steps == 43) begin
                    lane <= 0;
                    pipe_valid <= 0;
                    read_valid <= 0;
                    abs_valid <= 0;
                    state <= APPLY;
                end else steps <= steps + 1'b1;
                APPLY: begin
                    read_valid <= lane < 128;
                    abs_valid <= read_valid;
                    pipe_valid <= {pipe_valid[2:0],abs_valid};
                    if (lane < 128)
                        lane <= lane + 1'b1;
                    read_lane <= lane[6:0];
                    abs_lane <= read_lane;
                    lane_0 <= abs_lane;
                    lane_1 <= lane_0;
                    lane_2 <= lane_1;
                    lane_3 <= lane_2;
                    if (pipe_valid[3] && lane_3 == 7'd127) begin
                        state <= IDLE;
                        done <= 1;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
