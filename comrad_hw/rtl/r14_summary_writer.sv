`timescale 1ns/1ps
`default_nettype none

// Write one packed record to the same burst layout the summary reader scans.
// The partial first or last burst uses byte enables to preserve its neighbor.
module r14_summary_writer #(
    parameter integer ADDR_W = 27
)(
    input wire clk, rst_n,
    input wire [ADDR_W-1:0] summary_base,
    input wire record_valid,
    output wire record_ready,
    input wire [10:0] record_page,
    input wire [895:0] record_data,
    output wire wr_valid,
    input wire wr_ready,
    output reg [ADDR_W-1:0] wr_address,
    output wire [255:0] wr_data,
    output wire [31:0] wr_mask
);
    reg [1023:0] payload;
    reg [2:0] remaining;
    reg odd;

    assign record_ready = remaining == 0;
    assign wr_valid = rst_n && !record_ready;
    assign wr_data = payload[255:0];
    assign wr_mask = odd && remaining == 4 ? 32'hffff0000 :
                     !odd && remaining == 1 ? 32'h0000ffff : 32'hffffffff;

    always @(posedge clk) begin
        if (!rst_n) begin
            remaining <= 0;
        end else if (record_valid && record_ready) begin
            odd <= record_page[0];
            wr_address <= summary_base + ((ADDR_W'(record_page) * 7) >> 1);
            payload <= record_page[0] ? {record_data,128'b0} : {128'b0,record_data};
            remaining <= 4;
        end else if (wr_valid && wr_ready) begin
            wr_address <= wr_address + 1'b1;
            payload <= payload >> 256;
            remaining <= remaining - 1'b1;
        end
    end
endmodule
`default_nettype wire
