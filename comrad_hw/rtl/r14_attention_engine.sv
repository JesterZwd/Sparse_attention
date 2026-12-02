// Scored-page to attention output for one P32/5% group. External memory
// provides ordered K records after each page request and one V response
// per indexed token request.
`default_nettype none
`timescale 1ns/1ps
module r14_attention_engine #(
    parameter integer PV_EXP_FRAC_BITS = 4,
    parameter bit PV_ENABLE_UINT8 = 1'b1,
    parameter bit V_PREFETCH = 1'b0,
    parameter bit A1_DEDICATED_SRAM = 1'b0,
    parameter integer SUMMARY_CHANNELS = 96
)(
    input wire clk, rst_n,
    input wire [16:0] history_tokens,
    input wire bits16,
    input wire q_scale_valid,
    output wire q_scale_ready,
    input wire [127:0] q_scale,
    input wire q_valid,
    output wire q_ready,
    input wire [511:0] q_data,
    input wire in_valid,
    output wire in_ready,
    input wire [191:0] in_score,
    input wire in_live, in_last,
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
    wire start_ready, backend_scale_ready, plan_error, budget_error;
    wire rank_valid, rank_ready, rank_last;
    wire [10:0] rank_page;
    wire plan_valid, plan_ready, plan_forced, plan_last;
    wire [10:0] plan_page;
    wire [5:0] plan_records, safe_pages;
    wire [17:0] pre_v_bursts, v_bursts;
    wire page_valid, page_ready, reserve_ready;
    wire k_out_valid, k_out_ready;
    wire [607:0] k_out_data;
    wire [10:0] v_slot;
    wire v_needed, v_accept;
    reg outstanding_v;

    assign q_scale_ready = start_ready && backend_scale_ready;
    assign k_req_valid = page_valid && reserve_ready;
    assign page_ready = reserve_ready && k_req_ready;
    wire prefetch_valid;
    wire [10:0] demand_page, prefetch_page;
    wire [4:0] prefetch_offset;
    wire v_available = v_valid && (V_PREFETCH || outstanding_v);
    assign v_req_valid = V_PREFETCH ? prefetch_valid : v_needed && !outstanding_v;
    assign v_req_page = V_PREFETCH ? prefetch_page : demand_page;
    assign v_req_offset = V_PREFETCH ? prefetch_offset : v_slot[4:0];
    assign v_ready = v_accept && (V_PREFETCH || outstanding_v);
    assign error = plan_error || budget_error;
    assign read_bursts = pre_v_bursts + v_bursts;

    always @(posedge clk) begin
        if (!rst_n)
            outstanding_v <= 0;
        else if (!V_PREFETCH && v_req_valid && v_req_ready)
            outstanding_v <= 1;
        else if (v_valid && v_ready)
            outstanding_v <= 0;
    end

    r14_page_plan #(.SUMMARY_CHANNELS(SUMMARY_CHANNELS)) allocator (
        .clk(clk), .rst_n(rst_n),
        .start_valid(q_scale_valid && backend_scale_ready), .start_ready(start_ready), .history_tokens(history_tokens),
        .quota_valid(), .quota_ready(1'b1), .selected_pages(), .safe_pages(safe_pages),
        .cap_bursts(cap_bursts), .pre_v_bursts(pre_v_bursts), .cap_valid(cap_valid), .error(plan_error),
        .rank_valid(rank_valid), .rank_ready(rank_ready), .rank_page(rank_page), .rank_last(rank_last),
        .plan_valid(plan_valid), .plan_ready(plan_ready), .plan_page(plan_page),
        .plan_records(plan_records), .plan_forced(plan_forced), .plan_last(plan_last)
    );

    r14_k_double_buffer k_buffer (
        .clk(clk), .rst_n(rst_n), .reserve_valid(k_req_valid && k_req_ready),
        .reserve_ready(reserve_ready), .reserve_records(k_req_records),
        .in_valid(k_valid), .in_ready(k_ready), .in_data(k_data),
        .out_valid(k_out_valid), .out_ready(k_out_ready), .out_data(k_out_data)
    );

    r14_backend_top #(.PV_EXP_FRAC_BITS(PV_EXP_FRAC_BITS), .VERIFY_V_BUDGET(1'b1),
                      .PV_ENABLE_UINT8(PV_ENABLE_UINT8), .V_PREFETCH(V_PREFETCH),
                      .A1_DEDICATED_SRAM(A1_DEDICATED_SRAM)) backend (
        .clk(clk), .rst_n(rst_n), .bits16(bits16),
        .q_scale_valid(q_scale_valid && start_ready), .q_scale_ready(backend_scale_ready), .q_scale(q_scale),
        .q_valid(q_valid), .q_ready(q_ready), .q_data(q_data),
        .in_valid(in_valid), .in_ready(in_ready), .in_score(in_score), .in_live(in_live), .in_last(in_last),
        .plan_valid(plan_valid), .plan_ready(plan_ready), .plan_page(plan_page),
        .plan_records(plan_records), .plan_forced(plan_forced), .plan_last(plan_last),
        .k_sel(11'd64), .rank_valid(rank_valid), .rank_ready(rank_ready), .rank_page(rank_page), .rank_last(rank_last),
        .v_budget_bursts(cap_bursts - pre_v_bursts), .safe_pages(safe_pages), .v_bursts(v_bursts),
        .fallback(fallback), .budget_error(budget_error),
        .k_page_valid(page_valid), .k_page_ready(page_ready), .k_page(k_req_page), .k_page_records(k_req_records),
        .k_valid(k_out_valid), .k_ready(k_out_ready), .k_code(k_out_data[511:0]), .k_meta(k_out_data[607:512]),
        .v_valid(v_available), .v_ready(v_accept), .v_request(v_needed), .v_index(v_slot), .v_page(demand_page),
        .v_prefetch_valid(prefetch_valid), .v_prefetch_ready(v_req_ready),
        .v_prefetch_page(prefetch_page), .v_prefetch_offset(prefetch_offset),
        .v_code(v_data[511:0]), .v_scale(v_data[575:512]), .v_zp(v_data[607:576]),
        .pv_valid(pv_valid), .pv_ready(pv_ready), .pv_data(pv_data), .busy(busy), .done(done)
    );
endmodule
`default_nettype wire
