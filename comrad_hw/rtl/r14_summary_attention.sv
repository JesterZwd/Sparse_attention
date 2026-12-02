// One four-head group. Accepts packed 112- or 144-byte summaries and
// a common full-width Q8 Query. K/V use the record interface of the engine.
`timescale 1ns/1ps
`default_nettype none
module r14_summary_attention #(
    parameter integer PV_EXP_FRAC_BITS = 4,
    parameter bit PV_ENABLE_UINT8 = 1'b1,
    parameter bit V_PREFETCH = 1'b0,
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
    input wire q_valid,
    output wire q_ready,
    input wire [511:0] q_data,
    input wire summary_valid,
    output wire summary_ready,
    input wire [255:0] summary_data,
    output wire k_req_valid,
    input wire k_req_ready,
    output wire [10:0] k_req_page,
    output wire [5:0] k_req_records,
    input wire k_valid,
    output wire k_ready,
    input wire [607:0] k_data,
    output wire v_req_valid,
    input wire v_req_ready,
    output wire [10:0] v_req_page,
    output wire [4:0] v_req_offset,
    input wire v_valid,
    output wire v_ready,
    input wire [607:0] v_data,
    output wire pv_valid,
    input wire pv_ready,
    output wire [10239:0] pv_data,
    output wire busy, done, error, fallback,
    output wire [17:0] read_bursts, cap_bursts,
    output wire cap_valid
);
    localparam [2:0] IDLE=0, QUERY=1, GATHER=2, SCAN=3, WAIT_RESULT=4, FAULT=5;
    reg [2:0] state, q_beat;
    reg [127:0] mask;
    reg [1023:0] q_head [0:3];
    localparam integer KEPT_W = $clog2(SUMMARY_CHANNELS+1);
    reg [6:0] channel;
    reg [KEPT_W-1:0] kept;
    reg [511:0] compact_beat;
    reg compact_valid;
    localparam integer RECORD_HALVES = SUMMARY_CHANNELS/16 + 1;
    localparam integer BURSTS_W = SUMMARY_CHANNELS == 128 ? 14 : 13;
    reg [BURSTS_W-1:0] burst_count, last_burst;
    reg [10:0] last_page;
    reg [7:0] tail_count;
    reg done_reg;

    wire fe_start_ready, engine_start_ready, engine_q_ready, engine_error;
    wire compact_ready, burst_ready, score_valid, score_ready;
    wire [31:0] score_tag;
    wire [7:0] score_count;
    wire [191:0] scores;
    wire [11:0] pages = 12'((history_tokens + 17'd31) >> 5);
    wire last_score = score_tag == {21'd0,last_page};
    wire score_ok = score_tag <= {21'd0,last_page} && score_count == (last_score ? tail_count : 8'd32);
    wire final_burst = burst_count == last_burst;
    wire step_channel = state == GATHER && !compact_valid;
    wire keep_channel = SUMMARY_CHANNELS == 128 || mask[0];
    wire take_channel = step_channel && keep_channel && kept < KEPT_W'(SUMMARY_CHANNELS);

    assign start_ready = state == IDLE && fe_start_ready && engine_start_ready;
    assign q_ready = state == QUERY && engine_q_ready;
    assign summary_ready = state == SCAN && burst_ready;
    assign busy = state != IDLE;
    assign done = done_reg;
    assign error = state == FAULT || engine_error;

    integer head;
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            compact_valid <= 0;
            done_reg <= 0;
        end else begin
            done_reg <= 0;
            if (compact_valid && compact_ready)
                compact_valid <= 0;
            case (state)
                IDLE: if (start_valid && start_ready) begin
                    q_beat <= 0;
                    channel <= 0;
                    kept <= 0;
                    mask <= channel_mask;
                    burst_count <= 0;
                    last_burst <= BURSTS_W'(((16'(pages)*RECORD_HALVES+1) >> 1)-1);
                    last_page <= 11'(pages - 1'b1);
                    tail_count <= history_tokens[4:0] == 0 ? 8'd32 : {3'd0,history_tokens[4:0]};
                    state <= QUERY;
                end
                QUERY: if (q_valid && q_ready) begin
                    for (head=0; head<4; head=head+1) begin
                        if (q_beat == 3'(head*2))
                            q_head[head][511:0] <= q_data;
                        if (q_beat == 3'(head*2+1))
                            q_head[head][1023:512] <= q_data;
                    end
                    q_beat <= q_beat + 1'b1;
                    if (q_beat == 7)
                        state <= GATHER;
                end
                GATHER: if (step_channel) begin
                    channel <= channel + 1'b1;
                    mask <= mask >> 1;
                    for (head=0; head<4; head=head+1) begin
                        q_head[head] <= q_head[head] >> 8;
                        if (take_channel)
                            compact_beat[128*head + 8*kept[3:0] +: 8] <= q_head[head][7:0];
                    end
                    if (take_channel) begin
                        kept <= kept + 1'b1;
                        if (kept[3:0] == 4'd15)
                            compact_valid <= 1;
                    end
                    if (SUMMARY_CHANNELS != 128 &&
                        ((keep_channel && kept == KEPT_W'(SUMMARY_CHANNELS)) ||
                         (channel == 127 && kept + KEPT_W'(take_channel) != KEPT_W'(SUMMARY_CHANNELS))))
                        state <= FAULT;
                    else if (channel == 127)
                        state <= SCAN;
                end
                SCAN: if (summary_valid && summary_ready) begin
                    burst_count <= burst_count + 1'b1;
                    if (final_burst)
                        state <= WAIT_RESULT;
                end
                WAIT_RESULT: if (pv_valid && pv_ready) begin
                    done_reg <= 1;
                    state <= IDLE;
                end
                FAULT: state <= FAULT;
                default: state <= FAULT;
            endcase
            if (state != IDLE && (engine_error || (score_valid && !score_ok)))
                state <= FAULT;
        end
    end

    r13_frontend #(.CHUNKS(SUMMARY_CHANNELS/16), .RECORD_SLOTS(4), .RESULT_CREDITS(3), .RX_DEPTH(16)) frontend (
        .clk(clk), .rst_n(rst_n),
        .query_begin_valid(start_valid && engine_start_ready && state == IDLE),
        .query_begin_ready(fe_start_ready), .query_scales(summary_gains),
        .query_valid(compact_valid), .query_ready(compact_ready), .query_data(compact_beat),
        .input_valid(summary_valid && state == SCAN), .input_last(final_burst),
        .input_ready(burst_ready), .input_data(summary_data),
        .output_valid(score_valid), .output_ready(score_ready && score_ok),
        .output_tag(score_tag), .output_count(score_count), .output_scores(scores)
    );

    r14_attention_engine #(.PV_EXP_FRAC_BITS(PV_EXP_FRAC_BITS), .PV_ENABLE_UINT8(PV_ENABLE_UINT8),
                          .V_PREFETCH(V_PREFETCH), .A1_DEDICATED_SRAM(A1_DEDICATED_SRAM),
                          .SUMMARY_CHANNELS(SUMMARY_CHANNELS)) engine (
        .clk(clk), .rst_n(rst_n), .history_tokens(history_tokens), .bits16(bits16),
        .q_scale_valid(start_valid && fe_start_ready && state == IDLE),
        .q_scale_ready(engine_start_ready), .q_scale(q_scale),
        .q_valid(q_valid && state == QUERY), .q_ready(engine_q_ready), .q_data(q_data),
        .in_valid(score_valid && score_ok && state != FAULT), .in_ready(score_ready), .in_score(scores),
        .in_live(1'b1), .in_last(last_score),
        .k_req_valid(k_req_valid), .k_req_ready(k_req_ready), .k_req_page(k_req_page), .k_req_records(k_req_records),
        .k_valid(k_valid), .k_ready(k_ready), .k_data(k_data),
        .v_req_valid(v_req_valid), .v_req_ready(v_req_ready), .v_req_page(v_req_page), .v_req_offset(v_req_offset),
        .v_valid(v_valid), .v_ready(v_ready), .v_data(v_data),
        .pv_valid(pv_valid), .pv_ready(pv_ready), .pv_data(pv_data),
        .busy(), .done(), .error(engine_error), .fallback(fallback), .read_bursts(read_bursts),
        .cap_bursts(cap_bursts), .cap_valid(cap_valid)
    );
endmodule
`default_nettype wire
