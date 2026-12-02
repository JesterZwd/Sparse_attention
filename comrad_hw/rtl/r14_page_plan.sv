// P32 affine32 allocator for the 5% A and M workpoints. All traffic is in 32-byte bursts.
`default_nettype none
`timescale 1ns/1ps
module r14_page_plan #(
    parameter integer SUMMARY_CHANNELS = 96
)(
    input wire clk, rst_n,
    input wire start_valid,
    output wire start_ready,
    input wire [16:0] history_tokens,
    output wire quota_valid,
    input wire quota_ready,
    output reg [5:0] selected_pages, safe_pages,
    output reg [17:0] cap_bursts, pre_v_bursts,
    output reg cap_valid,
    output reg error,
    input wire rank_valid,
    output wire rank_ready,
    input wire [10:0] rank_page,
    input wire rank_last,
    output wire plan_valid,
    input wire plan_ready,
    output wire [10:0] plan_page,
    output wire [5:0] plan_records,
    output wire plan_forced, plan_last
);
    localparam integer PAGE_BURSTS = 76, OPTIONAL_COST = 18 * PAGE_BURSTS;
    localparam [3:0] IDLE=0, GEOMETRY=1, CALC_CAP=2, SPARE=3, RESERVE=4,
                     COUNT=5, LIMIT=6, SAFE_INIT=7, SAFE=8, QUOTA=9, PLAN=10, DRAIN=11;
    reg [3:0] state;
    reg [16:0] history;
    reg [5:0] a_pages, c_pages, emitted, pin_count;
    reg [17:0] a_room, c_room;
    reg [17:0] safe_room;
    reg [17:0] dense_cost, pin_cost, summary_cost, fixed_a, fixed_m;
    reg [17:0] spare_a, spare_m;
    reg [3:0] reserve_remainder;

    wire [11:0] pages = history[16:5] + (history[4:0] != 0);
    wire [11:0] local_first = history > 128 ? history[16:5] - 12'd4 : 12'd0;
    wire [5:0] tail = history[4:0] == 0 ? 6'd32 : {1'b0,history[4:0]};
    wire [5:0] pins = 6'(pages - local_first) + (local_first != 0);
    wire [17:0] tail_bursts = (18'(tail) << 1) + ((18'(tail)+3) >> 2) + ((18'(tail)+7) >> 3);
    wire [17:0] dense_bursts = (18'(pages)-1'b1)*PAGE_BURSTS + tail_bursts;
    // floor(n/10) for 0 <= n < 2^18. Keeping only whole bursts is exact for the cap.
    wire [36:0] cap_product = dense_cost * 19'd52429;
    wire [17:0] cap = cap_product[36:19];
    wire [3:0] cap_tenths = 4'(dense_cost - cap_bursts*10);
    wire [17:0] pinned_v = (18'(pins)-1'b1)*PAGE_BURSTS + tail_bursts;
    wire [17:0] summary_a = (18'(pages)*9+1'b1) >> 1;
    wire [17:0] summary_m = (18'(pages)*7+1'b1) >> 1;
    wire a_more = a_room >= OPTIONAL_COST && a_pages < pages;
    wire c_more = SUMMARY_CHANNELS != 128 && c_room >= OPTIONAL_COST && c_pages < pages;
    wire [5:0] selected = SUMMARY_CHANNELS == 128 ? a_pages :
                          c_pages < a_pages + 7'd4 ? c_pages : a_pages + 6'd4;
    wire [17:0] initial_cost = summary_cost + pin_cost + (18'(selected)-18'(pin_count))*PAGE_BURSTS;
    wire rank_is_pin = rank_page == 0 || {1'b0,rank_page} >= local_first;
    wire emitting_pin = emitted < pin_count;

    assign start_ready = rst_n && state == IDLE;
    assign quota_valid = rst_n && state == QUOTA;
    assign plan_valid = state == PLAN && (emitting_pin || (rank_valid && !rank_is_pin));
    assign plan_page = emitting_pin ? (local_first == 0 ? 11'(emitted) :
                                     emitted == 0 ? 11'd0 : 11'(local_first + emitted - 1'b1))
                                   : rank_page;
    assign plan_forced = emitting_pin;
    assign plan_last = plan_valid && emitted + 1'b1 == selected_pages;
    assign plan_records = {1'b0,plan_page} == pages - 1'b1 ? tail : 6'd32;
    assign rank_ready = state == DRAIN || (state == PLAN && !emitting_pin &&
                                          (rank_is_pin || plan_ready));

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            error <= 0;
            cap_valid <= 0;
        end else case (state)
            IDLE: if (start_valid) begin
                history <= history_tokens;
                error <= 0;
                cap_valid <= 0;
                state <= GEOMETRY;
            end
            GEOMETRY: begin
                dense_cost <= dense_bursts;
                pin_cost <= pinned_v;
                summary_cost <= SUMMARY_CHANNELS == 128 ? summary_a : summary_m;
                fixed_a <= summary_a + (pinned_v << 1);
                fixed_m <= summary_m + (pinned_v << 1);
                pin_count <= pins;
                state <= CALC_CAP;
            end
            CALC_CAP: begin
                cap_bursts <= cap;
                state <= SPARE;
            end
            SPARE: begin
                emitted <= 0;
                cap_valid <= 1;
                if (history == 0 || history > 17'd65536 || cap_bursts < fixed_a) begin
                    selected_pages <= 0;
                    safe_pages <= 0;
                    pre_v_bursts <= 0;
                    error <= 1;
                    state <= QUOTA;
                end else begin
                    spare_a <= cap_bursts - fixed_a;
                    spare_m <= cap_bursts - fixed_m;
                    // Quotas use the byte-rounded cap, including its partial
                    // burst. In units of 16 scaled bytes the residual is
                    // floor(5*floor(32*r/10)/16), r = dense_cost % 10.
                    reserve_remainder <= cap_tenths - (cap_tenths != 0 && cap_tenths != 5);
                    state <= RESERVE;
                end
            end
            RESERVE: begin
                a_pages <= pin_count;
                c_pages <= pin_count;
                a_room <= 18'(spare_a*10) + 18'(reserve_remainder);
                c_room <= 18'(spare_m*10) + 18'(reserve_remainder);
                state <= COUNT;
            end
            COUNT: begin
                if (a_more) begin
                    a_room <= a_room - OPTIONAL_COST;
                    a_pages <= a_pages + 1'b1;
                end
                if (c_more) begin
                    c_room <= c_room - OPTIONAL_COST;
                    c_pages <= c_pages + 1'b1;
                end
                if (!a_more && !c_more)
                    state <= LIMIT;
            end
            LIMIT: begin
                selected_pages <= selected;
                pre_v_bursts <= initial_cost;
                state <= SAFE_INIT;
            end
            SAFE_INIT: begin
                safe_pages <= pin_count;
                safe_room <= cap_bursts - pre_v_bursts - pin_cost;
                state <= SAFE;
            end
            SAFE: if (safe_pages < selected_pages && safe_room >= PAGE_BURSTS) begin
                safe_room <= safe_room - PAGE_BURSTS;
                safe_pages <= safe_pages + 1'b1;
            end else
                state <= QUOTA;
            QUOTA: if (quota_ready)
                state <= error ? IDLE : PLAN;
            PLAN: begin
                if (plan_valid && plan_ready) begin
                    emitted <= emitted + 1'b1;
                    if (plan_last)
                        state <= rank_valid && rank_ready && rank_last ? IDLE : DRAIN;
                end
                if (rank_valid && rank_ready && rank_last && !(plan_valid && plan_ready && plan_last)) begin
                    error <= 1;
                    state <= IDLE;
                end
            end
            DRAIN: if (rank_valid && rank_last)
                state <= IDLE;
            default: state <= IDLE;
        endcase
    end
endmodule
`default_nettype wire
