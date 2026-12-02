`timescale 1ns/1ps
`default_nettype none
// Synchronous single-port memory. q holds its last read value through writes
// and idle cycles. Replace the blackbox with a macro with this contract.
`ifdef R14_SRAM_BLACKBOX
(* blackbox *)
`endif
module r14_sram_1p #(
    parameter integer WIDTH = 86,
    parameter integer DEPTH = 1024,
    parameter integer ADDR_W = $clog2(DEPTH)
)(
    input wire clk, en, we,
    input wire [ADDR_W-1:0] addr,
    input wire [WIDTH-1:0] d,
    output reg [WIDTH-1:0] q
);
`ifndef R14_SRAM_BLACKBOX
    reg [WIDTH-1:0] words [0:DEPTH-1];
    always @(posedge clk) if (en) begin
        if (we)
            words[addr] <= d;
        else
            q <= words[addr];
    end
`endif
endmodule
`default_nettype wire
