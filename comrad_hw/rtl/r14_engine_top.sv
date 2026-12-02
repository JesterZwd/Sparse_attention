`timescale 1ns/1ps
`default_nettype none

// S4 write path and one-group attention read path share the packed summary
// region. The write handshake acknowledges a committed masked burst.
module r14_engine_top #(
    parameter integer ADDR_W = 27,
    parameter integer PV_EXP_FRAC_BITS = 5,
    parameter bit PV_ENABLE_UINT8 = 1'b1,
    parameter bit EARLY_SUMMARY_SCAN = 1'b1,
    parameter bit TAIL_STATE_IO = 1'b0,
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
    input wire s4_begin_valid,
    output wire s4_begin_ready,
    input wire [10:0] s4_first_page,
    input wire s4_restore_tail,
    input wire [4:0] s4_restore_count,
    input wire s4_restore_valid,
    output wire s4_restore_ready,
    input wire [63:0] s4_restore_data,
    input wire s4_save_valid,
    output wire s4_save_ready,
    output wire [10:0] s4_save_page,
    output wire [5:0] s4_save_count,
    output wire s4_save_exhausted,
    output wire s4_save_row_valid,
    input wire s4_save_row_ready,
    output wire [63:0] s4_save_row_data,
    input wire s4_key_valid,
    output wire s4_key_ready,
    input wire s4_prefill, s4_prefill_last,
    input wire [607:0] s4_key,
    output wire s4_busy, s4_dirty, s4_error,
    output wire wr_valid,
    input wire wr_ready,
    output wire [ADDR_W-1:0] wr_address,
    output wire [255:0] wr_data,
    output wire [31:0] wr_mask,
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
    localparam integer RECORD_HALVES = SUMMARY_CHANNELS/16 + 1;
    localparam integer WRITE_BURSTS = (RECORD_HALVES+1)/2;
    wire [127:0] active_channels = SUMMARY_CHANNELS == 128 ? '1 : channel_mask;
    reg [ADDR_W-1:0] write_base;
    reg [127:0] write_channels;
    reg overlap_live;
    reg [16:0] update_history;
    reg [ADDR_W-1:0] first_update_burst;
    wire record_valid, record_ready, builder_idle, builder_begin_ready, builder_key_ready;
    wire [10:0] record_page;
    wire [8*(SUMMARY_CHANNELS+16)-1:0] record_data;
    wire read_start_ready;
    wire builder_save_ready, attention_rd_valid, attention_error;
    wire key_accepted = s4_key_valid && s4_key_ready;
    wire can_accept_write_input = !busy && record_ready;
    wire write_input_pending = (s4_begin_valid && s4_begin_ready) || key_accepted ||
                               (TAIL_STATE_IO && s4_save_valid && s4_save_ready);
    wire matching_update = EARLY_SUMMARY_SCAN && overlap_live &&
                           summary_base == write_base && active_channels == write_channels &&
                           history_tokens == update_history;
    wire can_start_read = !s4_error && !write_input_pending &&
                          ((!s4_busy && !s4_dirty) || matching_update);
    // Test issue, not response. An odd record shares its first burst with
    // the preceding record. Its bytes must be coherent before it is read.
    wire tail_read_blocked = EARLY_SUMMARY_SCAN && s4_busy && overlap_live &&
                             rd_address >= first_update_burst &&
                             (rd_address - first_update_burst) < ADDR_W'(WRITE_BURSTS);

    assign s4_busy = !builder_idle || !record_ready;
    assign s4_begin_ready = can_accept_write_input && builder_begin_ready;
    assign s4_key_ready = can_accept_write_input && builder_key_ready;
    assign s4_save_ready = can_accept_write_input && builder_save_ready;
    assign s4_save_page = record_page;
    assign start_ready = read_start_ready && can_start_read;
    assign rd_valid = attention_rd_valid && !tail_read_blocked && !s4_error;
    assign error = attention_error || s4_error;

    always @(posedge clk) begin
        if (!rst_n)
            overlap_live <= 0;
        else begin
            if (s4_begin_valid && s4_begin_ready) begin
                write_base <= summary_base;
                write_channels <= active_channels;
            end
            if (!s4_busy)
                overlap_live <= 0;
            if (key_accepted) begin
                overlap_live <= !s4_prefill;
                update_history <= ({6'd0,record_page} << 5) + 17'(s4_save_count) + 1'b1;
                first_update_burst <= write_base + ADDR_W'((15'(record_page) * 15'(RECORD_HALVES)) >> 1);
            end
        end
    end

    r14_summary_builder #(.TAIL_STATE_IO(TAIL_STATE_IO), .SUMMARY_CHANNELS(SUMMARY_CHANNELS)) builder(
        .clk(clk), .rst_n(rst_n), .begin_valid(s4_begin_valid && can_accept_write_input),
        .begin_ready(builder_begin_ready), .first_page(s4_first_page), .channel_mask(active_channels),
        .restore_tail(s4_restore_tail), .restore_count(s4_restore_count),
        .restore_valid(s4_restore_valid), .restore_ready(s4_restore_ready), .restore_data(s4_restore_data),
        .save_valid(s4_save_valid && can_accept_write_input),
        .save_ready(builder_save_ready), .save_row_valid(s4_save_row_valid),
        .save_row_ready(s4_save_row_ready), .save_row_data(s4_save_row_data),
        .tail_count(s4_save_count), .tail_exhausted(s4_save_exhausted),
        .key_valid(s4_key_valid && can_accept_write_input), .key_ready(builder_key_ready),
        .key_prefill(s4_prefill), .key_prefill_last(s4_prefill_last), .key_data(s4_key),
        .record_valid(record_valid), .record_ready(record_ready), .record_page(record_page),
        .record_data(record_data), .idle(builder_idle), .dirty(s4_dirty), .error(s4_error)
    );
    r14_summary_writer #(.ADDR_W(ADDR_W), .SUMMARY_CHANNELS(SUMMARY_CHANNELS)) writer(
        .clk(clk), .rst_n(rst_n), .summary_base(write_base),
        .record_valid(record_valid), .record_ready(record_ready), .record_page(record_page),
        .record_data(record_data), .wr_valid(wr_valid), .wr_ready(wr_ready),
        .wr_address(wr_address), .wr_data(wr_data), .wr_mask(wr_mask)
    );
    r14_burst_attention #(.ADDR_W(ADDR_W), .PV_EXP_FRAC_BITS(PV_EXP_FRAC_BITS),
                          .PV_ENABLE_UINT8(PV_ENABLE_UINT8), .READ_WINDOW(READ_WINDOW),
                          .V_PREFETCH_DEPTH(V_PREFETCH_DEPTH), .A1_DEDICATED_SRAM(A1_DEDICATED_SRAM),
                          .SUMMARY_CHANNELS(SUMMARY_CHANNELS)) attention(
        .clk(clk), .rst_n(rst_n), .history_tokens(history_tokens), .bits16(bits16),
        .start_valid(start_valid && can_start_read), .start_ready(read_start_ready),
        .channel_mask(active_channels), .q_scale(q_scale), .summary_gains(summary_gains),
        .summary_base(summary_base), .k_base(k_base), .v_base(v_base),
        .q_valid(q_valid), .q_ready(q_ready), .q_data(q_data),
        .rd_valid(attention_rd_valid), .rd_ready(rd_ready && rd_valid), .rd_address(rd_address),
        .rsp_valid(rsp_valid), .rsp_ready(rsp_ready), .rsp_data(rsp_data),
        .pv_valid(pv_valid), .pv_ready(pv_ready), .pv_data(pv_data),
        .busy(busy), .done(done), .error(attention_error), .fallback(fallback), .read_bursts(read_bursts)
    );
endmodule
`default_nettype wire
