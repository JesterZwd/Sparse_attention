// Affine32 physical read layout, in 32-byte burst addresses. Each P32 page
// has a fixed 76-burst stride and a short final page packs only valid codes
// before its scale and zero-point planes. The controller returns bursts in issue order.
`timescale 1ns/1ps
`default_nettype none
module r14_burst_reader #(
    parameter integer ADDR_W = 27,
    parameter integer READ_WINDOW = 1,
    parameter integer V_PREFETCH_DEPTH = 0,
    parameter integer SUMMARY_CHANNELS = 96
)(
    input wire clk, rst_n,
    input wire start,
    input wire [16:0] history_tokens,
    input wire [ADDR_W-1:0] summary_base, k_base, v_base,
    output wire summary_valid,
    input wire summary_ready,
    output wire [255:0] summary_data,
    input wire k_req_valid,
    output wire k_req_ready,
    input wire [10:0] k_req_page,
    input wire [5:0] k_req_records,
    output wire k_valid,
    input wire k_ready,
    output wire [607:0] k_data,
    input wire v_req_valid,
    output wire v_req_ready,
    input wire [10:0] v_req_page,
    input wire [4:0] v_req_offset,
    output wire v_valid,
    input wire v_ready,
    output wire rd_valid,
    input wire rd_ready,
    output reg [ADDR_W-1:0] rd_address,
    input wire rsp_valid,
    output wire rsp_ready,
    input wire [255:0] rsp_data,
    output reg [17:0] issued_bursts,
    output wire [607:0] v_data
);
    localparam [2:0] IDLE=0, SUMMARY=1, K_PAGE=2, V_TOKEN=3, V_OUT=4;
    reg [2:0] state;
    localparam integer RECORD_HALVES = SUMMARY_CHANNELS/16 + 1;
    localparam integer BURSTS_W = SUMMARY_CHANNELS == 128 ? 14 : 13;
    reg [BURSTS_W-1:0] issue_index, retire_index, summary_bursts;
    reg [ADDR_W-1:0] summary_addr, k_region, v_region, page_addr;
    reg [10:0] last_page;
    reg [5:0] tail_count, records;
    reg [4:0] token;
    reg k_full;
    reg [255:0] k_scales [0:7];
    reg [255:0] k_zps [0:3];
    reg [511:0] code;
    reg [10:0] v_page_cache;
    reg [2:0] scale_index;
    reg [1:0] zp_index;
    reg scale_live, zp_live, fetch_scale, fetch_zp;
    reg [255:0] v_scale_cache, v_zp_cache;

    wire [11:0] pages = 12'((history_tokens + 17'd31) >> 5);
    wire [3:0] scale_blocks = 4'((7'(records) + 7'd3) >> 2);
    wire [2:0] zp_blocks = 3'((7'(records) + 7'd7) >> 3);
    wire [BURSTS_W-1:0] metadata_bursts = BURSTS_W'(scale_blocks) + BURSTS_W'(zp_blocks);
    wire [ADDR_W-1:0] scale_base = page_addr + (ADDR_W'(records) << 1);
    wire [ADDR_W-1:0] zp_base = scale_base + ADDR_W'(scale_blocks);
    wire [ADDR_W-1:0] code_addr = page_addr + (ADDR_W'(token) << 1);
    wire v_same_page = v_req_page == v_page_cache;
    wire v_scale_hit = scale_live && v_same_page && v_req_offset[4:2] == scale_index;
    wire v_zp_hit = zp_live && v_same_page && v_req_offset[4:3] == zp_index;
    wire [BURSTS_W-1:0] v_meta = BURSTS_W'(fetch_scale) + BURSTS_W'(fetch_zp);
    wire [BURSTS_W-1:0] phase_bursts = state == SUMMARY ? summary_bursts :
        state == K_PAGE ? metadata_bursts + (BURSTS_W'(records) << 1) :
        state == V_TOKEN ? v_meta + BURSTS_W'(2) : '0;
    wire [BURSTS_W-1:0] outstanding = issue_index - retire_index;
    wire response = rsp_valid && rsp_ready;
    wire [BURSTS_W-1:0] k_code_index = retire_index - metadata_bursts;
    wire [BURSTS_W-1:0] k_zp_index = retire_index - BURSTS_W'(scale_blocks);

    wire using_prefetch = V_PREFETCH_DEPTH != 0 && state == IDLE;
    wire prefetch_rd_valid, prefetch_rsp_ready, prefetch_token_ready, prefetch_valid;
    wire [ADDR_W-1:0] prefetch_addr;
    wire [607:0] prefetch_data;
    assign rd_valid = using_prefetch ? prefetch_rd_valid :
        rst_n && issue_index < phase_bursts && outstanding < BURSTS_W'(READ_WINDOW);
    assign rsp_ready = using_prefetch ? prefetch_rsp_ready : rst_n && outstanding != 0 &&
        (state != SUMMARY || summary_ready) && (state != K_PAGE || !k_full);
    assign summary_valid = rst_n && state == SUMMARY && outstanding != 0 && rsp_valid;
    assign summary_data = rsp_data;
    assign k_req_ready = rst_n && state == IDLE && !start;
    assign v_req_ready = k_req_ready && !k_req_valid &&
                         (V_PREFETCH_DEPTH == 0 || prefetch_token_ready);
    assign k_valid = rst_n && state == K_PAGE && k_full;
    assign v_valid = V_PREFETCH_DEPTH != 0 ? prefetch_valid : rst_n && state == V_OUT;
    assign k_data = {k_zps[token[4:3]][32*token[2:0] +: 32],
                     k_scales[token[4:2]][64*token[1:0] +: 64],code};
    assign v_data = V_PREFETCH_DEPTH != 0 ? prefetch_data :
                     {v_zp_cache[32*token[2:0] +: 32],v_scale_cache[64*token[1:0] +: 64],code};

    if (V_PREFETCH_DEPTH != 0) begin : stream_v
        r14_v_prefetch #(.ADDR_W(ADDR_W), .READ_WINDOW(READ_WINDOW), .DEPTH(V_PREFETCH_DEPTH)) queue (
            .clk(clk), .rst_n(rst_n), .start(start), .v_base(v_region), .tail_page(last_page),
            .tail_count(tail_count), .token_valid(v_req_valid && k_req_ready && !k_req_valid),
            .token_ready(prefetch_token_ready), .token_page(v_req_page), .token_offset(v_req_offset),
            .rd_valid(prefetch_rd_valid), .rd_ready(rd_ready && using_prefetch), .rd_address(prefetch_addr),
            .rsp_valid(rsp_valid && using_prefetch), .rsp_ready(prefetch_rsp_ready), .rsp_data(rsp_data),
            .out_valid(prefetch_valid), .out_ready(v_ready), .out_data(prefetch_data)
        );
    end else begin : demand_v
        assign prefetch_rd_valid = 1'b0;
        assign prefetch_rsp_ready = 1'b0;
        assign prefetch_token_ready = 1'b0;
        assign prefetch_valid = 1'b0;
        assign prefetch_addr = 0;
        assign prefetch_data = 0;
    end

    // Contiguous spans issue once per burst. A K or V code is demanded only
    // after its page or token request is accepted by this reader.
    always @* begin
        case (state)
            IDLE: rd_address = prefetch_addr;
            SUMMARY: rd_address = summary_addr + ADDR_W'(issue_index);
            K_PAGE: rd_address = issue_index < metadata_bursts ?
                scale_base + ADDR_W'(issue_index) : page_addr + ADDR_W'(issue_index - metadata_bursts);
            V_TOKEN: begin
                if (fetch_scale && issue_index == 0)
                    rd_address = scale_base + ADDR_W'(token[4:2]);
                else if (fetch_zp && issue_index == BURSTS_W'(fetch_scale))
                    rd_address = zp_base + ADDR_W'(token[4:3]);
                else
                    rd_address = code_addr + ADDR_W'(issue_index - v_meta);
            end
            default: rd_address = 0;
        endcase
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
            issue_index <= 0;
            retire_index <= 0;
            issued_bursts <= 0;
            scale_live <= 0;
            zp_live <= 0;
            k_full <= 0;
        end else begin
            if (rd_valid && rd_ready) begin
                issue_index <= issue_index + 1'b1;
                issued_bursts <= issued_bursts + 1'b1;
            end
            if (response)
                retire_index <= retire_index + 1'b1;

            case (state)
                IDLE: begin
                    issue_index <= 0;
                    retire_index <= 0;
                    if (start) begin
                        summary_addr <= summary_base;
                        k_region <= k_base;
                        v_region <= v_base;
                        summary_bursts <= BURSTS_W'((16'(pages)*RECORD_HALVES+1) >> 1);
                        last_page <= 11'(pages - 1'b1);
                        tail_count <= history_tokens[4:0] == 0 ? 6'd32 : {1'b0,history_tokens[4:0]};
                        issued_bursts <= 0;
                        scale_live <= 0;
                        zp_live <= 0;
                        if (pages != 0 && history_tokens <= 17'd65536)
                            state <= SUMMARY;
                    end else if (k_req_valid && k_req_ready) begin
                        page_addr <= k_region + ADDR_W'(k_req_page)*76;
                        records <= k_req_records;
                        token <= 0;
                        state <= K_PAGE;
                    end else if (V_PREFETCH_DEPTH == 0 && v_req_valid && v_req_ready) begin
                        page_addr <= v_region + ADDR_W'(v_req_page)*76;
                        records <= v_req_page == last_page ? tail_count : 6'd32;
                        token <= v_req_offset;
                        v_page_cache <= v_req_page;
                        fetch_scale <= !v_scale_hit;
                        fetch_zp <= !v_zp_hit;
                        state <= V_TOKEN;
                    end
                end
                SUMMARY: if (response && retire_index + 1'b1 == phase_bursts)
                    state <= IDLE;
                K_PAGE: begin
                    if (response) begin
                        if (retire_index < BURSTS_W'(scale_blocks))
                            k_scales[retire_index[2:0]] <= rsp_data;
                        else if (retire_index < metadata_bursts)
                            k_zps[k_zp_index[1:0]] <= rsp_data;
                        else if (!k_code_index[0])
                            code[255:0] <= rsp_data;
                        else begin
                            code[511:256] <= rsp_data;
                            k_full <= 1;
                        end
                    end
                    if (k_valid && k_ready) begin
                        token <= token + 1'b1;
                        k_full <= 0;
                        if ({1'b0,token}+1'b1 == records)
                            state <= IDLE;
                    end
                end
                V_TOKEN: if (response) begin
                    if (fetch_scale && retire_index == 0) begin
                        v_scale_cache <= rsp_data;
                        scale_live <= 1;
                        scale_index <= token[4:2];
                    end else if (fetch_zp && retire_index == BURSTS_W'(fetch_scale)) begin
                        v_zp_cache <= rsp_data;
                        zp_live <= 1;
                        zp_index <= token[4:3];
                    end else if (retire_index == v_meta)
                        code[255:0] <= rsp_data;
                    else begin
                        code[511:256] <= rsp_data;
                        state <= V_OUT;
                    end
                end
                V_OUT: if (v_valid && v_ready)
                    state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
