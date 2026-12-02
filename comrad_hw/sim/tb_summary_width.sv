// Directed integration test of packed S4 writes and full-history attention.
`timescale 1ns/1ps
module tb_summary_width #(
    parameter integer CHANNELS = 128
);
    localparam integer RECORD_BYTES = CHANNELS + 16;
    localparam integer WRITE_BURSTS = (RECORD_BYTES+31)/32;
    localparam integer WINDOW = 32;
    localparam logic signed [47:0] FULL_LENGTH_BIAS = 48'sd58145400;
    localparam integer K_BASE = 20000, V_BASE = 200000;
    localparam [127:0] MASK = CHANNELS == 128 ? '0 : (128'd1 << CHANNELS)-1;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    integer pages, tail, cap, expected_k, expected_v, summary_bursts, first_tail;
    integer sent, returned, scanned, writes, k_pages, scores, fence_cycles, early_reads, cycle;
    reg [2047:0] seen_k;
    reg [V_BASE+2048*76-1:0] seen_reads;
    reg [255:0] summaries [0:9215];
    reg [255:0] responses [0:WINDOW-1];
    reg [8*RECORD_BYTES-1:0] expected_record;
    reg start = 0, q_valid = 0, begin_page = 0, key_valid = 0, prefill = 0;
    reg [511:0] q_data;
    reg [607:0] key;
    wire start_ready, q_ready, begin_ready, key_ready, s4_busy;
    wire rd_valid, rsp_ready, wr_valid, pv_valid, error, fallback;
    wire [26:0] rd_address, wr_address;
    wire [255:0] wr_data;
    wire unused_restore_ready;
    wire [31:0] wr_mask;
    wire [17:0] read_bursts;
    wire [10239:0] pv_data;
    wire rd_ready = sent-returned < WINDOW && cycle%7 != 0;
    wire rsp_valid = sent != returned && cycle%5 != 0;
    wire wr_ready = fence_cycles != 0 && cycle%7 >= 4;

    r14_engine_top #(.SUMMARY_CHANNELS(CHANNELS), .PV_ENABLE_UINT8(0),
                     .READ_WINDOW(WINDOW), .V_PREFETCH_DEPTH(8)) dut (
        .clk(clk), .rst_n(rst_n), .history_tokens(17'((pages-1)*32+tail)),
        .bits16(1'b1), .start_valid(start), .start_ready(start_ready),
        .channel_mask(MASK), .q_scale({4{32'h39800000}}),
        .summary_gains({4{64'h3fc0000000000000}}),
        .summary_base(27'd0), .k_base(27'(K_BASE)), .v_base(27'(V_BASE)),
        .s4_begin_valid(begin_page), .s4_begin_ready(begin_ready), .s4_first_page(11'(pages-1)),
        .s4_restore_tail(1'b0), .s4_restore_count(5'd0), .s4_restore_valid(1'b0),
        .s4_restore_data(64'd0), .s4_restore_ready(unused_restore_ready), .s4_save_valid(1'b0), .s4_save_row_ready(1'b0),
        .s4_key_valid(key_valid), .s4_key_ready(key_ready), .s4_prefill(prefill),
        .s4_prefill_last(1'b0), .s4_key(key), .s4_busy(s4_busy),
        .wr_valid(wr_valid), .wr_ready(wr_ready), .wr_address(wr_address),
        .wr_data(wr_data), .wr_mask(wr_mask), .q_valid(q_valid), .q_ready(q_ready), .q_data(q_data),
        .rd_valid(rd_valid), .rd_ready(rd_ready), .rd_address(rd_address),
        .rsp_valid(rsp_valid), .rsp_ready(rsp_ready), .rsp_data(responses[returned%WINDOW]),
        .pv_valid(pv_valid), .pv_ready(1'b1), .pv_data(pv_data),
        .error(error), .fallback(fallback), .read_bursts(read_bursts)
    );

    function automatic integer page_bursts(input integer count);
        return 2*count+(count+3)/4+(count+7)/8;
    endfunction

    function automatic [255:0] read_data(input integer address);
        integer offset, page, tokens, beat;
        begin
            if (address < K_BASE)
                return summaries[address];
            offset = address - (address >= V_BASE ? V_BASE : K_BASE);
            page = offset/76;
            tokens = page == pages-1 ? tail : 32;
            beat = offset%76;
            if (!seen_k[page] || beat >= page_bursts(tokens))
                $fatal(1, "read outside planned page payload: %0d", address);
            if (beat < 2*tokens) begin
                if (address >= V_BASE) return {64{4'h1}};
                return page == pages-1 ? key[256*(beat%2) +: 256] : '0;
            end
            if (beat < 2*tokens+(tokens+3)/4)
                return {16{16'h3c00}};
            return '0;
        end
    endfunction

    integer lane, byte_index;
    reg [31:0] mask;
    always @(posedge clk) if (rst_n) begin
        cycle <= cycle+1;
        if (error) $fatal(1, "engine fault at cycle %0d", cycle);
        if (dut.attention_rd_valid && dut.tail_read_blocked)
            fence_cycles <= fence_cycles+1;
        if (wr_valid && wr_ready) begin
            if (int'(wr_address) != first_tail+writes)
                $fatal(1, "unexpected S4 write address");
            mask = '0;
            for (lane=0; lane<32; lane=lane+1) begin
                byte_index = 32*(first_tail+writes)+lane-(pages-1)*RECORD_BYTES;
                if (byte_index >= 0 && byte_index < RECORD_BYTES) begin
                    mask[lane] = 1;
                    if (wr_data[8*lane +: 8] !== expected_record[8*byte_index +: 8])
                        $fatal(1, "bad summary byte %0d: %h", byte_index, wr_data[8*lane +: 8]);
                end
                if (wr_mask[lane])
                    summaries[14'(wr_address)][8*lane +: 8] <= wr_data[8*lane +: 8];
            end
            if (wr_mask !== mask)
                $fatal(1, "incorrect write mask");
            writes <= writes+1;
        end
        if (dut.attention.k_req_valid && dut.attention.k_req_ready) begin
            if (seen_k[dut.attention.k_req_page])
                $fatal(1, "duplicate K page");
            seen_k[dut.attention.k_req_page] <= 1;
            k_pages <= k_pages+1;
        end
        if (rd_valid && rd_ready) begin
            if (int'(rd_address) >= $bits(seen_reads) || seen_reads[19'(rd_address)] || sent >= cap)
                $fatal(1, "out-of-range, duplicate or over-budget read: %0d", rd_address);
            seen_reads[19'(rd_address)] <= 1;
            if (rd_address < K_BASE) begin
                if (int'(rd_address) != scanned || scanned >= summary_bursts)
                    $fatal(1, "non-contiguous summary scan");
                if (s4_busy && int'(rd_address) >= first_tail)
                    $fatal(1, "summary read before S4 commit");
                if (s4_busy) early_reads <= early_reads+1;
                scanned <= scanned+1;
            end
            responses[sent%WINDOW] <= read_data(int'(rd_address));
            sent <= sent+1;
        end
        if (rsp_valid && rsp_ready)
            returned <= returned+1;

        if (dut.attention.attention.score_valid && dut.attention.attention.score_ready) begin
            if (dut.attention.attention.score_tag != scores)
                $fatal(1, "summary score tag");
            if (scores == pages-1) begin
                for (integer h=0; h<4; h=h+1)
                    if ($signed(dut.attention.attention.scores[48*h +: 48]) <= (tail == 32 ? FULL_LENGTH_BIAS : 48'sd0))
                        $fatal(1, "the final retained Query lane did not contribute");
            end
            scores <= scores+1;
        end
    end

    task automatic submit_key(input bit is_prefill);
        prefill = is_prefill;
        key_valid = 1;
        do @(posedge clk); while (!key_ready);
        @(negedge clk);
        key_valid = 0;
    endtask

    task automatic run_group(input integer n_pages, input integer n_tail);
        integer dense, pins, pinned, a_scan, a_quota, c_quota, safe, expected_total, offset;
        rst_n = 0;
        pages = n_pages;
        tail = n_tail;
        summary_bursts = (pages*RECORD_BYTES+31)/32;
        first_tail = (pages-1)*RECORD_BYTES/32;
        dense = (pages-1)*76 + page_bursts(tail);
        cap = dense/10;
        pins = tail == 32 ? 5 : 6;
        pinned = (pins-1)*76 + page_bursts(tail);
        a_scan = (pages*144+31)/32;
        a_quota = pins+((dense*32/10-(a_scan+2*pinned)*32)*5)/(9*76*32);
        c_quota = pins+((dense*32/10-(summary_bursts+2*pinned)*32)*5)/(9*76*32);
        expected_k = CHANNELS == 128 ? a_quota : c_quota < a_quota+4 ? c_quota : a_quota+4;
        safe = pins+(cap-summary_bursts-2*pinned-(expected_k-pins)*76)/76;
        expected_v = safe < expected_k ? safe : expected_k;
        expected_total = summary_bursts+2*pinned+(expected_k+expected_v-2*pins)*76;
        sent = 0; returned = 0; scanned = 0; writes = 0; k_pages = 0;
        scores = 0; fence_cycles = 0; early_reads = 0; cycle = 0;
        seen_k = '0;
        seen_reads = '0;
        for (integer i=0; i<summary_bursts; i=i+1) summaries[i] = '0;
        for (integer p=0; p<pages; p=p+1) begin
            offset = p*RECORD_BYTES+CHANNELS+4;
            summaries[offset/32][8*(offset%32) +: 8] = 8'd32;
        end
        key = {32'd0,{4{16'h3c00}},{128{4'h1}}};
        key[4*(CHANNELS-1) +: 4] = 4'd15;
        expected_record = {88'd0,8'(tail),16'h0001,16'h37be,{CHANNELS{8'd2}}};
        expected_record[8*(CHANNELS-1) +: 8] = 8'd31;
        repeat (3) @(negedge clk);
        rst_n = 1;
        begin_page = 1;
        do @(posedge clk); while (!begin_ready);
        @(negedge clk);
        begin_page = 0;
        repeat (n_tail-1) submit_key(1);
        submit_key(0);

        start = 1;
        do @(posedge clk); while (!start_ready);
        @(negedge clk);
        start = 0;
        for (integer beat=0; beat<8; beat=beat+1) begin
            q_data = '0;
            if (beat%2 == 1) q_data[8*(CHANNELS-65) +: 8] = 8'd1;
            q_valid = 1;
            do @(posedge clk); while (!q_ready);
            @(negedge clk);
        end
        q_valid = 0;

        do @(posedge clk); while (!pv_valid);
        if (pv_data !== {512{20'd4096}} || scanned != summary_bursts || scores != pages ||
            writes != WRITE_BURSTS || k_pages != expected_k || fallback != (expected_v < expected_k) ||
            int'(read_bursts) != expected_total || sent != expected_total || returned != expected_total ||
            fence_cycles == 0 || early_reads == 0)
            $fatal(1, "group mismatch: reads %0d/%0d K %0d/%0d fallback %0d scans %0d scores %0d writes %0d",
                   sent, expected_total, k_pages, expected_k, fallback, scanned, scores, writes);
        $display("PASS %0dB history=%0d summaries=%0d K_pages=%0d V_pages=%0d read_bursts=%0d writes=%0d fence_cycles=%0d Q12=512",
                 RECORD_BYTES, (pages-1)*32+tail, scanned, k_pages, expected_v, sent, writes, fence_cycles);
        @(negedge clk);
    endtask

    initial begin
        if (CHANNELS == 128) begin
            run_group(2048, 32);
            run_group(2047, 1);
        end else
            run_group(1024, 1);
        $finish;
    end
    initial #4000000 $fatal(1, "timeout");
endmodule

module tb_summary_width_112;
    tb_summary_width #(.CHANNELS(96)) run();
endmodule
