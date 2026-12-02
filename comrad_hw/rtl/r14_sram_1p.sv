`timescale 1ns/1ps
`default_nettype none
// Synchronous single-port memory. q holds its last read value through writes
// and idle cycles. Replace the blackbox with a macro with this contract.
`ifndef R14_ENGINE_SRAM_BLACKBOX
`ifdef R14_SRAM_BLACKBOX
(* blackbox *)
`endif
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
`ifdef R14_ENGINE_SRAM_BLACKBOX
    // Unique cell types prevent Slang from collapsing differently sized
    // parameterized blackboxes into one port declaration.
    if (DEPTH == 1024 && WIDTH == 86 && ADDR_W == 10) begin : macro_1024x86
        r14_sram_1rw_1024x86 mem (.clk(clk), .en(en), .we(we), .addr(addr), .d(d), .q(q));
    end else if (DEPTH == 2048 && WIDTH == 49 && ADDR_W == 11) begin : macro_2048x49
        r14_sram_1rw_2048x49 mem (.clk(clk), .en(en), .we(we), .addr(addr), .d(d), .q(q));
    end else if (DEPTH == 96 && WIDTH == 235 && ADDR_W == 7) begin : macro_96x235
        r14_sram_1rw_96x235 mem (.clk(clk), .en(en), .we(we), .addr(addr), .d(d), .q(q));
    end else if (DEPTH == 96 && WIDTH == 165 && ADDR_W == 7) begin : macro_96x165
        r14_sram_1rw_96x165 mem (.clk(clk), .en(en), .we(we), .addr(addr), .d(d), .q(q));
    end else if (DEPTH == 128 && WIDTH == 235 && ADDR_W == 7) begin : macro_128x235
        r14_sram_1rw_128x235 mem (.clk(clk), .en(en), .we(we), .addr(addr), .d(d), .q(q));
    end else if (DEPTH == 128 && WIDTH == 165 && ADDR_W == 7) begin : macro_128x165
        r14_sram_1rw_128x165 mem (.clk(clk), .en(en), .we(we), .addr(addr), .d(d), .q(q));
    end else begin : unsupported_geometry
        $error("No R14 engine SRAM macro matches WIDTH, DEPTH and ADDR_W");
    end
`elsif R14_SRAM_BLACKBOX
    // Legacy single-module synthesis handoff.
`else
    reg [WIDTH-1:0] words [0:DEPTH-1];
    always @(posedge clk) if (en) begin
        if (we)
            words[addr] <= d;
        else
            q <= words[addr];
    end
`endif
endmodule

`ifdef R14_ENGINE_SRAM_BLACKBOX
`define R14_DECLARE_SRAM(NAME, A, W) \
    (* blackbox *) module NAME ( \
        input wire clk, en, we, \
        input wire [A-1:0] addr, \
        input wire [W-1:0] d, \
        output wire [W-1:0] q \
    ); endmodule
`R14_DECLARE_SRAM(r14_sram_1rw_1024x86, 10, 86)
`R14_DECLARE_SRAM(r14_sram_1rw_2048x49, 11, 49)
`R14_DECLARE_SRAM(r14_sram_1rw_96x235, 7, 235)
`R14_DECLARE_SRAM(r14_sram_1rw_96x165, 7, 165)
`R14_DECLARE_SRAM(r14_sram_1rw_128x235, 7, 235)
`R14_DECLARE_SRAM(r14_sram_1rw_128x165, 7, 165)
`undef R14_DECLARE_SRAM
`endif
`default_nettype wire
