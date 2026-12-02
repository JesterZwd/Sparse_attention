// Two complete K pages. A page becomes visible to the consumer only after
// its final record returns, and stays reserved through the last handshake.
`default_nettype none
`timescale 1ns/1ps
module r14_k_double_buffer (
    input wire clk, rst_n,
    input wire reserve_valid,
    output wire reserve_ready,
    input wire [5:0] reserve_records,
    input wire in_valid,
    output wire in_ready,
    input wire [607:0] in_data,
    output wire out_valid,
    input wire out_ready,
    output wire [607:0] out_data
);
    reg [607:0] data [0:63];
    reg [5:0] count [0:1];
    reg [1:0] full;
    reg wr_bank, rd_bank, filling;
    reg [4:0] wr_pos, rd_pos;

    assign reserve_ready = rst_n && !full[wr_bank] && !filling;
    assign in_ready = rst_n && filling;
    assign out_valid = rst_n && full[rd_bank];
    assign out_data = data[{rd_bank,rd_pos}];

    always @(posedge clk) begin
        if (!rst_n) begin
            full <= 0;
            wr_bank <= 0;
            rd_bank <= 0;
            filling <= 0;
            wr_pos <= 0;
            rd_pos <= 0;
        end else begin
            if (reserve_valid && reserve_ready) begin
                count[wr_bank] <= reserve_records;
                filling <= 1;
                wr_pos <= 0;
            end
            if (in_valid && in_ready) begin
                data[{wr_bank,wr_pos}] <= in_data;
                if ({1'b0,wr_pos} + 1'b1 == count[wr_bank]) begin
                    full[wr_bank] <= 1;
                    wr_bank <= !wr_bank;
                    filling <= 0;
                end else
                    wr_pos <= wr_pos + 1'b1;
            end
            if (out_valid && out_ready) begin
                if ({1'b0,rd_pos} + 1'b1 == count[rd_bank]) begin
                    full[rd_bank] <= 0;
                    rd_bank <= !rd_bank;
                    rd_pos <= 0;
                end else
                    rd_pos <= rd_pos + 1'b1;
            end
        end
    end
endmodule
`default_nettype wire
