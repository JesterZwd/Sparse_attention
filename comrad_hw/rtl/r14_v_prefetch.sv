// Reserve a record slot before issuing any of its bursts. The read adapter
// guarantees in-order returns, so scale/ZP can be assembled with one cache
// per plane even while requests for later records are in flight.
`timescale 1ns/1ps
`default_nettype none
module r14_v_prefetch #(
    parameter integer ADDR_W = 27,
    parameter integer READ_WINDOW = 32,
    parameter integer DEPTH = 8
)(
    input wire clk, rst_n, start,
    input wire [ADDR_W-1:0] v_base,
    input wire [10:0] tail_page,
    input wire [5:0] tail_count,
    input wire token_valid,
    output wire token_ready,
    input wire [10:0] token_page,
    input wire [4:0] token_offset,
    output wire rd_valid,
    input wire rd_ready,
    output reg [ADDR_W-1:0] rd_address,
    input wire rsp_valid,
    output wire rsp_ready,
    input wire [255:0] rsp_data,
    output wire out_valid,
    input wire out_ready,
    output wire [607:0] out_data
);
    localparam integer TOKEN_W = (DEPTH < 2) ? 1 : $clog2(DEPTH);
    localparam integer TAG_W = (READ_WINDOW < 2) ? 1 : $clog2(READ_WINDOW);
    localparam [1:0] SCALE=0, ZP=1, CODE_LO=2, CODE_HI=3;

    reg [TOKEN_W:0] reserved, filled, consumed;
    reg [4:0] offsets [0:(1 << TOKEN_W)-1];
    reg [607:0] tokens [0:(1 << TOKEN_W)-1];
    reg [TAG_W:0] issued, retired;
    reg [1:0] tags [0:(1 << TAG_W)-1];

    reg cache_valid, issue_busy, issue_zp;
    reg [10:0] last_page;
    reg [4:0] last_offset;
    reg [1:0] issue_kind;
    reg [ADDR_W-1:0] issue_code, issue_scale, issue_zero;
    reg [255:0] scale_data, zp_data, low_data;

    wire same_page = cache_valid && token_page == last_page;
    wire need_scale = !same_page || token_offset[4:2] != last_offset[4:2];
    wire need_zp = !same_page || token_offset[4:3] != last_offset[4:3];
    wire [5:0] records = token_page == tail_page ? tail_count : 6'd32;
    wire [ADDR_W-1:0] page_base = v_base + ADDR_W'(token_page) * 76;
    wire [ADDR_W-1:0] scale_base = page_base + (ADDR_W'(records) << 1);
    wire [ADDR_W-1:0] zp_base = scale_base + ((ADDR_W'(records) + 3) >> 2);
    wire issue = rd_valid && rd_ready;
    wire retire = rsp_valid && rsp_ready;
    wire load = token_valid && token_ready;
    wire [TAG_W:0] outstanding = issued - retired;
    wire [TOKEN_W:0] occupied = reserved - consumed;
    wire [4:0] fill_offset = offsets[filled[TOKEN_W-1:0]];

    assign token_ready = rst_n && !start && occupied < (TOKEN_W+1)'(DEPTH) &&
                         (!issue_busy || (issue && issue_kind == CODE_HI));
    assign rd_valid = rst_n && issue_busy && outstanding < (TAG_W+1)'(READ_WINDOW);
    assign rsp_ready = rst_n && outstanding != 0;
    assign out_valid = rst_n && consumed != filled;
    assign out_data = tokens[consumed[TOKEN_W-1:0]];

    always @* begin
        case (issue_kind)
            SCALE: rd_address = issue_scale;
            ZP: rd_address = issue_zero;
            CODE_LO: rd_address = issue_code;
            default: rd_address = issue_code + 1'b1;
        endcase
    end

    always @(posedge clk) begin
        if (!rst_n || start) begin
            reserved <= 0;
            filled <= 0;
            consumed <= 0;
            issued <= 0;
            retired <= 0;
            cache_valid <= 1'b0;
            issue_busy <= 1'b0;
            issue_kind <= CODE_LO;
        end else begin
            if (issue) begin
                tags[issued[TAG_W-1:0]] <= issue_kind;
                issued <= issued + 1'b1;
                if (issue_kind == CODE_HI)
                    issue_busy <= 1'b0;
                else if (issue_kind == SCALE && !issue_zp)
                    issue_kind <= CODE_LO;
                else
                    issue_kind <= issue_kind + 1'b1;
            end
            if (load) begin
                offsets[reserved[TOKEN_W-1:0]] <= token_offset;
                reserved <= reserved + 1'b1;
                cache_valid <= 1'b1;
                last_page <= token_page;
                last_offset <= token_offset;
                issue_code <= page_base + (ADDR_W'(token_offset) << 1);
                issue_scale <= scale_base + ADDR_W'(token_offset[4:2]);
                issue_zero <= zp_base + ADDR_W'(token_offset[4:3]);
                issue_zp <= need_zp;
                issue_kind <= need_scale ? SCALE : need_zp ? ZP : CODE_LO;
                issue_busy <= 1'b1;
            end
            if (retire) begin
                retired <= retired + 1'b1;
                case (tags[retired[TAG_W-1:0]])
                    SCALE: scale_data <= rsp_data;
                    ZP: zp_data <= rsp_data;
                    CODE_LO: low_data <= rsp_data;
                    CODE_HI: begin
                        tokens[filled[TOKEN_W-1:0]] <=
                            {zp_data[32*fill_offset[2:0] +: 32],
                             scale_data[64*fill_offset[1:0] +: 64], rsp_data, low_data};
                        filled <= filled + 1'b1;
                    end
                endcase
            end
            if (out_valid && out_ready)
                consumed <= consumed + 1'b1;
        end
    end
endmodule
`default_nettype wire
