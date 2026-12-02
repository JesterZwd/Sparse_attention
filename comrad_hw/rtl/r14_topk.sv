// Streaming Top-K over the per-page normalized weights.
//
// A1 emits one page per cycle with four head weights. The block keeps a sorted
// 64-entry window: the key is the cross-head sum (descending), ties broken by
// the smaller page id, which is what the reference's stable argsort produces.
// After the last page the window is streamed out in rank order.
//
// Insertion is one page per cycle: a 64-way comparator set finds the first slot
// the candidate outranks, then the tail shifts by one. Slots beyond `count` are
// masked out of the comparison so a short epoch still fills from the top.
`default_nettype none
`timescale 1ns/1ps

module r14_topk #(
    parameter integer HEADS = 4,
    parameter integer ENTRIES = 64,
    parameter integer PW = 11,
    parameter integer W_W = 38,
    parameter integer SUM_W = 42
)(
    input wire clk, rst_n,
    input wire in_valid,
    output wire in_ready,
    input wire [HEADS*W_W-1:0] in_weight,
    input wire [PW-1:0] in_page,
    input wire in_last,
    input wire [PW-1:0] k_sel,
    output wire out_valid,
    input wire out_ready,
    output wire [PW-1:0] out_page,
    output wire [PW-1:0] out_count,
    output wire out_last
);
    localparam integer IDX_W = $clog2(ENTRIES);

    reg [SUM_W-1:0] sum_arr [0:ENTRIES-1];
    reg [PW-1:0] page_arr [0:ENTRIES-1];
    reg [PW-1:0] count;
    reg [PW-1:0] emit_left;
    reg [IDX_W-1:0] emit_idx;
    reg staged_valid, staged_last;
    reg [PW-1:0] staged_page;
    reg [SUM_W-1:0] staged_total;

    integer h, i, slot;
    reg [SUM_W-1:0] incoming_total;
    reg [ENTRIES-1:0] better;
    reg [ENTRIES-1:0] better_masked;
    reg [ENTRIES-1:0] first_hot;
    reg found;
    reg [PW-1:0] new_count;

    assign in_ready = rst_n && emit_left == 0 && !(staged_valid && staged_last);
    assign out_valid = rst_n && emit_left != 0;
    assign out_page = page_arr[emit_idx];
    assign out_count = count;
    assign out_last = out_valid && emit_left == 1;

    // Stage the sum so the page weight bus does not drive all rank comparators.
    always @* begin
        incoming_total = 0;
        for (h = 0; h < HEADS; h = h + 1)
            incoming_total = incoming_total + in_weight[W_W*h +: W_W];
    end

    // The winning comparisons form one contiguous run. A rising edge
    // marks the insertion slot and every following active slot shifts.
    always @(*) begin
        better = 0;
        for (i = 0; i < ENTRIES; i = i + 1)
            better[i] = (staged_total > sum_arr[i]) ||
                        ((staged_total == sum_arr[i]) && (staged_page < page_arr[i]));
        // slots past the fill level never win a compare
        for (i = 0; i < ENTRIES; i = i + 1)
            better_masked[i] = (i < count) ? better[i] : 1'b0;
        first_hot = better_masked & ~(better_masked << 1);
        found = |better_masked;
        new_count = count + (count < ENTRIES);
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            count <= 0;
            emit_left <= 0;
            emit_idx <= 0;
            staged_valid <= 0;
        end else begin
            staged_valid <= in_valid && in_ready;
            if (in_valid && in_ready) begin
                staged_total <= incoming_total;
                staged_page <= in_page;
                staged_last <= in_last;
            end
            if (out_valid && out_ready) begin
                emit_idx <= emit_idx + 1'b1;
                emit_left <= emit_left - 1'b1;
                if (out_last)
                    count <= 0;
            end

            if (staged_valid) begin
                for (slot = 0; slot < ENTRIES; slot = slot + 1)
                    if (first_hot[slot] || (!found && slot == count)) begin
                        sum_arr[slot] <= staged_total;
                        page_arr[slot] <= staged_page;
                    end else if (slot > 0 && better_masked[slot-1]) begin
                        sum_arr[slot] <= sum_arr[slot-1];
                        page_arr[slot] <= page_arr[slot-1];
                    end
                count <= new_count;
                if (staged_last) begin
                    emit_left <= (new_count < k_sel) ? new_count : k_sel;
                    emit_idx <= 0;
                    if (k_sel == 0)
                        count <= 0;
                end
            end
        end
    end
endmodule

`default_nettype wire
