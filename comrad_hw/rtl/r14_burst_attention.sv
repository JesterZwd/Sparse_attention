// Packed-summary attention with a single ordered 32-byte memory-read port.
`timescale 1ns/1ps
`default_nettype none
module r14_burst_attention #(
    parameter integer ADDR_W = 27,
    parameter integer PV_EXP_FRAC_BITS = 5,
    parameter bit PV_ENABLE_UINT8 = 1'b1,
    parameter integer READ_WINDOW = 1,
    parameter integer V_PREFETCH_DEPTH = 0,
    parameter bit A1_DEDICATED_SRAM = 1'b0,
    parameter integer SUMMARY_CHANNELS = 96
)(
    input wire clk, rst_n,
    input wire [16:0] history_tokens,
    input wire bits16,
    input wire start_valid,
    output wire start_ready,
    input wire [127:0] channel_mask, q_scale,
    input wire [255:0] summary_gains,
    input wire [ADDR_W-1:0] summary_base, k_base, v_base,
    input wire q_valid,
    output wire q_ready,
    input wire [511:0] q_data,
    output wire rd_valid,
    input wire rd_ready,
    output wire [ADDR_W-1:0] rd_address,
    input wire rsp_valid,
    output wire rsp_ready,
    input wire [255:0] rsp_data,
    output wire pv_valid,
    input wire pv_ready,
    output wire [10239:0] pv_data,
    output wire busy, done, error, fallback,
    output wire [17:0] read_bursts
);
    wire summary_valid, summary_ready;
    wire [255:0] summary_data;
    wire k_req_valid, k_req_ready, k_valid, k_ready;
    wire [10:0] k_req_page;
    wire [5:0] k_req_records;
    wire [607:0] k_data;
    wire v_req_valid, v_req_ready, v_valid, v_ready;
    wire [10:0] v_req_page;
    wire [4:0] v_req_offset;
    wire [607:0] v_data;
    wire [17:0] planned_bursts, cap_bursts;
    wire cap_valid;
    wire core_error, result_valid, fault, reader_rd_valid;

    assign fault = (result_valid && read_bursts != planned_bursts) ||
                   (cap_valid && reader_rd_valid && read_bursts >= cap_bursts);
    assign error = core_error || fault;
    assign pv_valid = result_valid && !error;
    assign rd_valid = reader_rd_valid && cap_valid && !error;

    r14_burst_reader #(.ADDR_W(ADDR_W), .READ_WINDOW(READ_WINDOW),
                       .V_PREFETCH_DEPTH(V_PREFETCH_DEPTH), .SUMMARY_CHANNELS(SUMMARY_CHANNELS)) reader (
        .clk(clk), .rst_n(rst_n), .start(start_valid && start_ready), .history_tokens(history_tokens),
        .summary_base(summary_base), .k_base(k_base), .v_base(v_base),
        .summary_valid(summary_valid), .summary_ready(summary_ready), .summary_data(summary_data),
        .k_req_valid(k_req_valid), .k_req_ready(k_req_ready), .k_req_page(k_req_page), .k_req_records(k_req_records),
        .k_valid(k_valid), .k_ready(k_ready), .k_data(k_data),
        .v_req_valid(v_req_valid), .v_req_ready(v_req_ready), .v_req_page(v_req_page), .v_req_offset(v_req_offset),
        .v_valid(v_valid), .v_ready(v_ready), .v_data(v_data),
        .rd_valid(reader_rd_valid), .rd_ready(rd_ready && rd_valid), .rd_address(rd_address),
        .rsp_valid(rsp_valid), .rsp_ready(rsp_ready), .rsp_data(rsp_data), .issued_bursts(read_bursts)
    );

    r14_summary_attention #(.PV_EXP_FRAC_BITS(PV_EXP_FRAC_BITS), .PV_ENABLE_UINT8(PV_ENABLE_UINT8),
                           .V_PREFETCH(V_PREFETCH_DEPTH != 0), .A1_DEDICATED_SRAM(A1_DEDICATED_SRAM),
                           .SUMMARY_CHANNELS(SUMMARY_CHANNELS)) attention (
        .clk(clk), .rst_n(rst_n), .history_tokens(history_tokens), .bits16(bits16),
        .start_valid(start_valid), .start_ready(start_ready), .channel_mask(channel_mask),
        .q_scale(q_scale), .summary_gains(summary_gains), .q_valid(q_valid), .q_ready(q_ready), .q_data(q_data),
        .summary_valid(summary_valid), .summary_ready(summary_ready), .summary_data(summary_data),
        .k_req_valid(k_req_valid), .k_req_ready(k_req_ready), .k_req_page(k_req_page), .k_req_records(k_req_records),
        .k_valid(k_valid), .k_ready(k_ready), .k_data(k_data),
        .v_req_valid(v_req_valid), .v_req_ready(v_req_ready), .v_req_page(v_req_page), .v_req_offset(v_req_offset),
        .v_valid(v_valid), .v_ready(v_ready), .v_data(v_data), .pv_valid(result_valid), .pv_ready(pv_ready && !error),
        .pv_data(pv_data), .busy(busy), .done(done), .error(core_error), .fallback(fallback),
        .read_bursts(planned_bursts), .cap_bursts(cap_bursts), .cap_valid(cap_valid)
    );
endmodule
`default_nettype wire
