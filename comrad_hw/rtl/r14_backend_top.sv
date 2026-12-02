// Backend top: page scores in, fixed-point PV out.
//
// Chains Light-A1, integer QK, the 64-bin gate and fixed-point PV for one KV
// group. The page plan (which pages of the group are read and in what order)
// comes from the allocation port, including protected pages and tail lengths.
// r14_topk runs in parallel on the A1 stream and exposes the pure weight
// ranking for that allocator.
//
// Flow per group step:
//   T_QUERY  the query epoch loads (one scale word, then eight 64-lane beats)
//   T_SCORE  A1 ingests page scores; the ranking observes the weights
//   T_PLAN   page ids arrive from the allocator, only the forced bits are kept
//   T_K      32 K tokens per planned page run through QK into the gate and PV
//   T_GATE   the gate finishes its histogram and streams keep masks to PV
//   T_PV     PV completes and returns 4 x 128 fixed-point outputs
`default_nettype none
`timescale 1ns/1ps

module r14_backend_top #(
    parameter integer HEADS = 4,
    parameter integer MAX_PAGES = 2048,
    parameter integer PLAN_ENTRIES = 50,
    parameter integer PW = 11,
    parameter integer SCORE_W = 48,
    parameter integer PV_EXP_FRAC_BITS = 4,
    parameter bit VERIFY_V_BUDGET = 1'b0,
    parameter bit PV_ENABLE_UINT8 = 1'b1,
    parameter bit V_PREFETCH = 1'b0,
    parameter bit A1_DEDICATED_SRAM = 1'b0
)(
    input wire clk, rst_n,
    // query epoch
    input wire q_scale_valid,
    output wire q_scale_ready,
    input wire [HEADS*32-1:0] q_scale,
    input wire q_valid,
    output wire q_ready,
    input wire [511:0] q_data,
    // page scores
    input wire in_valid,
    output wire in_ready,
    input wire [HEADS*SCORE_W-1:0] in_score,
    input wire in_live,
    input wire in_last,
    // page plan from the allocator
    input wire plan_valid,
    output wire plan_ready,
    input wire [PW-1:0] plan_page,
    input wire [5:0] plan_records,
    input wire plan_forced,
    input wire plan_last,
    input wire [PW-1:0] k_sel,
    input wire bits16,
    input wire [17:0] v_budget_bursts,
    input wire [5:0] safe_pages,
    output reg [17:0] v_bursts,
    output reg fallback,
    output reg budget_error,
    // K stream, page-major, 32 tokens per planned page
    input wire k_valid,
    output wire k_ready,
    input wire [511:0] k_code,
    input wire [95:0] k_meta,
    output wire k_page_valid,
    input wire k_page_ready,
    output wire [PW-1:0] k_page,
    output wire [5:0] k_page_records,
    // V stream, same order
    input wire v_valid,
    output wire v_ready,
    output wire v_request,
    output wire [10:0] v_index,
    output wire [PW-1:0] v_page,
    output wire v_prefetch_valid,
    input wire v_prefetch_ready,
    output wire [PW-1:0] v_prefetch_page,
    output wire [4:0] v_prefetch_offset,
    input wire [511:0] v_code,
    input wire [63:0] v_scale,
    input wire [31:0] v_zp,
    // result
    output wire pv_valid,
    input wire pv_ready,
    output wire [HEADS*128*20-1:0] pv_data,
    // pure weight ranking for the allocator
    output wire rank_valid,
    input wire rank_ready,
    output wire [PW-1:0] rank_page,
    output wire rank_last,
    output wire busy,
    output wire done
);
    localparam [3:0] T_IDLE=0, T_QUERY=1, T_SCORE=2, T_PLAN=3,
                     T_K=4, T_GATE=5, T_PV=6, T_REPLAY=7, T_FAULT=8;
    localparam integer TOKENS_PER_PAGE = 32;
    localparam integer MAX_TOKENS = PLAN_ENTRIES * TOKENS_PER_PAGE;
    localparam integer STORE_ROWS = ((MAX_PAGES > MAX_TOKENS ? MAX_PAGES : MAX_TOKENS)+1)/2;
    localparam integer STORE_W = HEADS*21+2;

    reg [3:0] state;
    reg [3:0] query_beats;
    reg [PW-1:0] score_pages;
    reg forced_tab [0:PLAN_ENTRIES-1];
    reg [5:0] records_tab [0:PLAN_ENTRIES-1];
    reg [PW-1:0] page_tab [0:PLAN_ENTRIES-1];
    reg [PW-1:0] page_count, page_idx;
    reg [5:0] request_pos;
    reg [5:0] token_idx;
    reg keep_done_reg;
    reg [PW+5:0] qk_count;
    reg [PW+5:0] total_tokens;
    reg [PW-1:0] last_page;
    reg scale_seen, zp_seen;
    reg [10:0] selected_slots, replay_index, replay_issued;
    reg replay_pending;

    // A1
    wire a1_in_ready, a1_out_valid, a1_out_ready;
    wire [HEADS*38-1:0] a1_out_weight;
    wire [PW-1:0] a1_out_page;
    // top-k
    wire topk_in_ready, topk_out_valid, topk_out_ready;
    wire [PW-1:0] topk_out_page, topk_out_count;
    // QK
    wire qk_scale_ready, qk_query_ready, qk_in_ready, qk_out_valid, qk_out_ready;
    wire [HEADS*20-1:0] qk_logits;
    wire [31:0] qk_index;
    wire coef_overflow;
    // gate
    wire gate_in_ready, gate_out_valid, gate_out_ready;
    wire [2*HEADS-1:0] gate_keep;
    wire [31:0] gate_index;
    wire gate_second, gate_exceeded;
    // PV
    wire pv_in_ready;
    reg mode16;
    wire [HEADS*21-1:0] replay_logits;
    wire replay_read = state == T_REPLAY && gate_in_ready && replay_issued < selected_slots;
    wire replay_feed = state == T_REPLAY && replay_pending;
    wire [10:0] gate_slot = state == T_REPLAY ? replay_index : qk_count[10:0];

    wire last_token = (page_idx == page_count - 1'b1) && (token_idx == TOKENS_PER_PAGE - 1);
    wire live_k = (state == T_K) && (token_idx < records_tab[page_idx]);
    wire send_k = (state == T_K) && (!live_k || k_valid);
    // QK lags its input by the pipeline depth, so the gate and PV must close on
    // the output stream, not on the token counter at the input side
    wire qk_last = qk_out_valid && (qk_count == total_tokens - 1'b1);
    // the gate consumes the QK output stream, which trails the token counter by
    // the pipeline depth: index the forced table with the output beat, not the
    // input page, or four tokens per page boundary get the wrong pin bit
    wire [5:0] gate_page = gate_slot[10:5];
    wire qk_live = {1'b0,qk_count[4:0]} < records_tab[qk_count[10:5]];
    wire gate_live = {1'b0,gate_slot[4:0]} < records_tab[gate_page];
    wire [HEADS*21-1:0] gate_logits;
    wire [2*HEADS*21-1:0] gate_pair_logits;

    // Gate load/scan/replay and PV always share the logits banks. The
    // serial configuration also uses those banks to hold A1 scores.
    wire a1_mem_en, a1_mem_we, pv_mem_read;
    wire [PW-1:0] a1_mem_addr;
    wire [10:0] pv_mem_addr;
    wire [HEADS*12:0] a1_mem_d;
    wire [1:0] gate_mem_en, gate_mem_we;
    wire [9:0] gate_mem_addr;
    wire [STORE_W-1:0] gate_mem_d;
    wire [STORE_W-1:0] store_q [0:1];
    wire [10:0] token_addr = replay_read ? replay_issued : pv_mem_addr;
    reg a1_bank, pv_bank;
    always @(posedge clk) begin
        if (a1_mem_en && !a1_mem_we)
            a1_bank <= a1_mem_addr[0];
        if (pv_mem_read)
            pv_bank <= pv_mem_addr[0];
    end
    assign replay_logits = store_q[replay_index[0]][HEADS*21-1:0];
    for (genvar bank = 0; bank < 2; bank = bank + 1) begin : scratch
        localparam bit ODD = bank != 0;
        wire score_access = !A1_DEDICATED_SRAM && a1_mem_en && a1_mem_addr[0] == ODD;
        wire token_access = (replay_read || pv_mem_read) && token_addr[0] == ODD;
        r14_sram_1p #(.WIDTH(STORE_W), .DEPTH(STORE_ROWS), .ADDR_W(10)) bank_mem (
            .clk(clk), .en(score_access || token_access || gate_mem_en[bank]),
            .we(score_access ? a1_mem_we : gate_mem_we[bank]),
            .addr(score_access ? 10'(a1_mem_addr[PW-1:1]) :
                  token_access ? token_addr[10:1] : gate_mem_addr),
            .d(score_access ? STORE_W'(a1_mem_d) : gate_mem_d), .q(store_q[bank])
        );
    end

    wire v_first = |gate_keep[HEADS-1:0];
    wire v_second = gate_second && (|gate_keep[2*HEADS-1:HEADS]);
    wire v_any = v_first || v_second;
    wire new_scale = gate_index[1:0] == 0;
    wire new_zp = gate_index[2:0] == 0;
    wire [17:0] v_next = v_bursts + (v_first ? 18'd2 : 18'd0) + (v_second ? 18'd2 : 18'd0)
                        + (v_any && (new_scale || !scale_seen))
                        + (v_any && (new_zp || !zp_seen));
    wire end_mask = state == T_GATE && gate_out_valid &&
                    (gate_index + (gate_second ? 32'd2 : 32'd1) == 32'(selected_slots));
    wire v_over = VERIFY_V_BUDGET && v_next > v_budget_bursts;
    wire replay_start = end_mask && v_over && !fallback && (safe_pages != 0) && safe_pages < page_count;

    genvar gh;
    generate
        for (gh = 0; gh < HEADS; gh = gh + 1) begin : widen
            assign gate_logits[21*gh +: 21] = {qk_logits[20*gh + 19], qk_logits[20*gh +: 20]};
        end
    endgenerate

    assign in_ready = rst_n && (state == T_SCORE) && a1_in_ready;
    assign q_scale_ready = (state == T_QUERY) && qk_scale_ready;
    assign q_ready = (state == T_QUERY) && qk_query_ready;
    assign plan_ready = rst_n && (state == T_PLAN) && page_count < PLAN_ENTRIES;
    assign k_ready = rst_n && live_k && qk_in_ready;
    assign v_page = page_tab[v_index[10:5]];

    if (V_PREFETCH) begin : prefetch
        reg [31:0] union_mask [0:PLAN_ENTRIES-1];
        reg [5:0] next_page, active_page;
        reg [31:0] remaining;
        reg [4:0] first;

        always @* begin
            first = 0;
            for (integer bit_index = 31; bit_index >= 0; bit_index = bit_index - 1)
                if (remaining[bit_index])
                    first = 5'(bit_index);
        end
        assign v_prefetch_valid = state == T_PV && |remaining;
        assign v_prefetch_page = page_tab[active_page];
        assign v_prefetch_offset = first;

        always @(posedge clk) begin
            if (!rst_n || state != T_PV) begin
                next_page <= 0;
                active_page <= 0;
                remaining <= 0;
            end else if (remaining == 0 && next_page < selected_slots[10:5]) begin
                remaining <= union_mask[next_page];
                active_page <= next_page;
                next_page <= next_page + 1'b1;
            end else if (v_prefetch_valid && v_prefetch_ready) begin
                remaining[first] <= 1'b0;
            end
            // The gate rewrites every pair of the accepted prefix on retry.
            // Nothing can issue until the final budget check enters T_PV.
            if (rst_n && state == T_GATE && gate_out_valid) begin
                union_mask[gate_index[10:5]][gate_index[4:0]] <= v_first;
                if (gate_second)
                    union_mask[gate_index[10:5]][gate_index[4:0] + 5'd1] <= v_second;
            end
        end
    end else begin : demand
        assign v_prefetch_valid = 1'b0;
        assign v_prefetch_page = 0;
        assign v_prefetch_offset = 0;
    end
    assign rank_valid = topk_out_valid;
    assign rank_page = topk_out_page;
    assign k_page_valid = (state == T_PLAN || state == T_K) && request_pos < page_count;
    assign k_page = page_tab[request_pos];
    assign k_page_records = records_tab[request_pos];
    assign busy = rst_n && (state != T_IDLE);
    assign done = (state == T_IDLE) && keep_done_reg;
    // QK feeds the gate and PV from the same beat
    assign qk_out_ready = state != T_REPLAY && gate_in_ready && pv_in_ready;

    r14_a1_norm #(.HEADS(HEADS), .PAGES(MAX_PAGES), .SCORE_W(SCORE_W), .ADDR_W(PW),
                  .SHARED_SRAM(!A1_DEDICATED_SRAM)) a1 (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid && state == T_SCORE), .in_ready(a1_in_ready), .in_score(in_score),
        .in_live(in_live), .in_last(in_last),
        .out_valid(a1_out_valid), .out_ready(a1_out_ready),
        .out_weight(a1_out_weight), .out_page(a1_out_page), .b2_overflow(),
        .mem_en(a1_mem_en), .mem_we(a1_mem_we), .mem_addr(a1_mem_addr), .mem_d(a1_mem_d),
        .mem_q(store_q[a1_bank][HEADS*12:0])
    );

    r14_topk #(.HEADS(HEADS), .PW(PW)) ranking (
        .clk(clk), .rst_n(rst_n),
        .in_valid(a1_out_valid), .in_ready(topk_in_ready),
        .in_weight(a1_out_weight), .in_page(a1_out_page),
        .in_last(a1_out_valid && topk_in_ready && (a1_out_page == last_page)),
        .k_sel(k_sel),
        .out_valid(topk_out_valid), .out_ready(topk_out_ready),
        .out_page(topk_out_page), .out_count(topk_out_count), .out_last(rank_last)
    );
    assign topk_out_ready = rank_ready;
    assign a1_out_ready = topk_in_ready;

    r14_qk_core #(.HEADS(HEADS)) qk (
        .clk(clk), .rst_n(rst_n),
        .q_scale_valid(q_scale_valid && state == T_QUERY), .q_scale_ready(qk_scale_ready), .q_scale(q_scale),
        .q_valid(q_valid && state == T_QUERY), .q_ready(qk_query_ready), .q_data(q_data),
        .in_valid(send_k), .in_ready(qk_in_ready),
        .in_code(live_k ? k_code : 512'd0), .in_meta(live_k ? k_meta : 96'd0),
        .out_valid(qk_out_valid), .out_ready(qk_out_ready), .out_logits(qk_logits),
        .out_index(qk_index), .coef_overflow(coef_overflow)
    );

    r14_hist_gate #(.HEADS(HEADS), .ENTRIES(MAX_TOKENS), .SHARED_SRAM(1)) gate (
        .clk(clk), .rst_n(rst_n),
        .in_valid(state == T_REPLAY ? replay_feed : qk_out_valid && pv_in_ready),
        .in_ready(gate_in_ready), .in_logits(state == T_REPLAY ? replay_logits : gate_logits),
        .in_live(gate_live), .in_forced(forced_tab[gate_page]),
        .in_last(state == T_REPLAY ? replay_feed && replay_index + 1'b1 == selected_slots : qk_last),
        .out_valid(gate_out_valid), .out_ready(gate_out_ready),
        .out_keep(gate_keep), .out_index(gate_index), .out_second(gate_second),
        .gate_exceeded(gate_exceeded), .in_reuse(state == T_REPLAY), .out_logits(gate_pair_logits),
        .mem_en(gate_mem_en), .mem_we(gate_mem_we), .mem_addr(gate_mem_addr),
        .mem_d(gate_mem_d), .mem_q({store_q[1],store_q[0]})
    );
    assign gate_out_ready = 1'b1;

    r14_pv #(.HEADS(HEADS), .ENTRIES(MAX_TOKENS), .PAGES(PLAN_ENTRIES),
             .SPARSE_V(1), .EXP_FRAC_BITS(PV_EXP_FRAC_BITS), .SHARED_SRAM(1),
             .ENABLE_UINT8(PV_ENABLE_UINT8)) pv (
        .clk(clk), .rst_n(rst_n), .bits16(mode16),
        .in_valid(qk_out_valid && gate_in_ready), .in_ready(pv_in_ready), .in_logits(gate_logits),
        .in_keep({HEADS{1'b0}}),
        .in_last(qk_out_valid && pv_in_ready && qk_last),
        .keep_ext(1'b1), .keep_we(gate_out_valid && gate_out_ready),
        .keep_index(gate_index[10:0]), .keep_data(gate_keep), .keep_logits(gate_pair_logits),
        .keep_second(gate_second), .keep_done(keep_done_reg),
        .keep_restart(replay_start), .keep_limit(selected_slots),
        .mem_read(pv_mem_read), .mem_addr(pv_mem_addr), .mem_q(store_q[pv_bank][HEADS*21-1:0]),
        .v_valid(v_valid), .v_ready(v_ready), .v_request(v_request), .v_index(v_index), .v_code(v_code),
        .v_scale(v_scale), .v_zp(v_zp),
        .out_valid(pv_valid), .out_ready(pv_ready), .out_data(pv_data)
    );

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= T_IDLE;
            query_beats <= 0;
            score_pages <= 0;
            page_count <= 0;
            page_idx <= 0;
            request_pos <= 0;
            token_idx <= 0;
            keep_done_reg <= 1'b0;
            last_page <= 0;
            mode16 <= 1'b1;
            fallback <= 0;
            budget_error <= 0;
            v_bursts <= 0;
            scale_seen <= 0;
            zp_seen <= 0;
            replay_pending <= 0;
            replay_index <= 0;
            replay_issued <= 0;
            selected_slots <= 0;
        end else begin
            if (k_page_valid && k_page_ready)
                request_pos <= request_pos + 1'b1;
            if (qk_out_valid && qk_out_ready)
                qk_count <= qk_count + 1'b1;
            case (state)
                T_IDLE: begin
                    keep_done_reg <= 1'b0;
                    qk_count <= 0;
                    total_tokens <= 0;
                    query_beats <= 0;
                    score_pages <= 0;
                    page_count <= 0;
                    page_idx <= 0;
                    request_pos <= 0;
                    token_idx <= 0;
                    fallback <= 0;
                    budget_error <= 0;
                    v_bursts <= 0;
                    scale_seen <= 0;
                    zp_seen <= 0;
                    replay_pending <= 0;
                    state <= T_QUERY;
                end
                T_QUERY: begin
                    // one scale word then eight query beats
                    if (q_scale_valid && q_scale_ready) begin
                        query_beats <= 4'd0;
                        mode16 <= bits16;
                    end else if (q_valid && q_ready) begin
                        query_beats <= query_beats + 1'b1;
                        if (query_beats == 4'd7)
                            state <= T_SCORE;
                    end
                end
                T_SCORE: begin
                    if (in_valid && in_ready) begin
                        score_pages <= score_pages + 1'b1;
                        last_page <= in_last ? score_pages : last_page;
                        if (in_last)
                            state <= T_PLAN;
                    end
                end
                T_PLAN: begin
                    if (plan_valid && plan_ready) begin
                        forced_tab[page_count] <= plan_forced;
                        records_tab[page_count] <= plan_records;
                        page_tab[page_count] <= plan_page;
                        page_count <= page_count + 1'b1;
                        if (plan_last) begin
                            total_tokens <= {(page_count + 1'b1), 5'b0};
                            selected_slots <= {6'(page_count + 1'b1),5'b0};
                            state <= T_K;
                        end
                    end
                end
                T_K: begin
                    if (send_k && qk_in_ready) begin
                        if (token_idx == TOKENS_PER_PAGE - 1) begin
                            token_idx <= 0;
                            page_idx <= page_idx + 1'b1;
                            if (last_token)
                                state <= T_GATE;
                        end else
                            token_idx <= token_idx + 1'b1;
                    end
                end
                T_GATE: begin
                    if (gate_out_valid) begin
                        v_bursts <= v_next;
                        scale_seen <= v_any || (!new_scale && scale_seen);
                        zp_seen <= v_any || (!new_zp && zp_seen);
                        if (replay_start) begin
                            fallback <= 1'b1;
                            selected_slots <= {safe_pages,5'b0};
                            replay_issued <= 0;
                            replay_pending <= 0;
                            v_bursts <= 0;
                            scale_seen <= 0;
                            zp_seen <= 0;
                            state <= T_REPLAY;
                        end else if (end_mask) begin
                            if (v_over) begin
                                budget_error <= 1'b1;
                                state <= T_FAULT;
                            end else begin
                                keep_done_reg <= 1'b1;
                                state <= T_PV;
                            end
                        end
                    end
                end
                T_REPLAY: if (gate_in_ready) begin
                    replay_pending <= replay_read;
                    if (replay_read) begin
                        replay_index <= replay_issued;
                        replay_issued <= replay_issued + 1'b1;
                    end
                    if (replay_pending && replay_index + 1'b1 == selected_slots)
                        state <= T_GATE;
                end
                T_PV: begin
                    if (pv_valid && pv_ready)
                        state <= T_IDLE;
                end
                T_FAULT: state <= T_FAULT;
                default: state <= T_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
