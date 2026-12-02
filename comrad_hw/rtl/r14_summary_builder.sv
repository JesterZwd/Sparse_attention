`timescale 1ns/1ps
`default_nettype none

package r14_summary_math;
    // Q56 covers the FP32 significand of any nonzero mean of 32 affine keys.
    localparam integer WIDTH = 82;
    localparam integer FRAC = 56;
    typedef logic [WIDTH-1:0] magnitude;
    typedef logic signed [WIDTH:0] signed_value;

    function automatic integer leading_bit(input magnitude value);
        integer index;
        begin
            leading_bit = 0;
            for (index = 0; index < WIDTH; index = index + 1)
                if (value[index]) leading_bit = index;
        end
    endfunction

    function automatic magnitude rne_shift(input magnitude value, input integer distance);
        magnitude truncated, discarded;
        begin
            if (distance <= 0)
                rne_shift = value << -distance;
            else begin
                truncated = value >> distance;
                discarded = value << (WIDTH - distance);
                rne_shift = truncated + WIDTH'(discarded[WIDTH-1] &&
                            ((|discarded[WIDTH-2:0]) || truncated[0]));
            end
        end
    endfunction

    function automatic magnitude round_significand(input magnitude value, input integer precision);
        integer distance;
        begin
            distance = leading_bit(value) - precision + 1;
            round_significand = distance > 0 ? rne_shift(value, distance) << distance : value;
        end
    endfunction

    function automatic signed_value fp32_round(input signed_value value);
        magnitude absolute, rounded;
        begin
            absolute = magnitude'(value < 0 ? -value : value);
            rounded = round_significand(absolute, 24);
            fp32_round = value < 0 ? -signed_value'({1'b0, rounded}) : signed_value'({1'b0, rounded});
        end
    endfunction

    function automatic [15:0] half_scale(input magnitude value);
        integer exponent;
        magnitude rounded;
        begin
            exponent = leading_bit(value) - FRAC;
            if (exponent < -14) begin
                rounded = rne_shift(value, FRAC - 24);
                half_scale = rounded == 0 ? 16'h0001 : 16'(rounded);
            end else begin
                rounded = rne_shift(value, FRAC + exponent - 10);
                // Adding the rounded significand also handles its carry.
                half_scale = exponent > 15 ? 16'h7c00 :
                             (16'(exponent + 14) << 10) + 16'(rounded);
            end
        end
    endfunction

endpackage

// Count is constant across this scan. floor(2^32/count) yields a
// tentative quotient at most one low for the 29-bit normalized dividend.
module r14_summary_mean (
    input wire clk, rst_n, in_valid,
    input wire [5:0] count,
    input wire [49:0] absolute_sum,
    output wire out_valid,
    output reg [r14_summary_math::WIDTH-1:0] mean
);
    import r14_summary_math::*;
    function automatic [31:0] reciprocal(input [5:0] n);
        case (n)
            6'd2: reciprocal = 32'h80000000;
            6'd3: reciprocal = 32'h55555555;
            6'd4: reciprocal = 32'h40000000;
            6'd5: reciprocal = 32'h33333333;
            6'd6: reciprocal = 32'h2aaaaaaa;
            6'd7: reciprocal = 32'h24924924;
            6'd8: reciprocal = 32'h20000000;
            6'd9: reciprocal = 32'h1c71c71c;
            6'd10: reciprocal = 32'h19999999;
            6'd11: reciprocal = 32'h1745d174;
            6'd12: reciprocal = 32'h15555555;
            6'd13: reciprocal = 32'h13b13b13;
            6'd14: reciprocal = 32'h12492492;
            6'd15: reciprocal = 32'h11111111;
            6'd16: reciprocal = 32'h10000000;
            6'd17: reciprocal = 32'h0f0f0f0f;
            6'd18: reciprocal = 32'h0e38e38e;
            6'd19: reciprocal = 32'h0d79435e;
            6'd20: reciprocal = 32'h0ccccccc;
            6'd21: reciprocal = 32'h0c30c30c;
            6'd22: reciprocal = 32'h0ba2e8ba;
            6'd23: reciprocal = 32'h0b21642c;
            6'd24: reciprocal = 32'h0aaaaaaa;
            6'd25: reciprocal = 32'h0a3d70a3;
            6'd26: reciprocal = 32'h09d89d89;
            6'd27: reciprocal = 32'h097b425e;
            6'd28: reciprocal = 32'h09249249;
            6'd29: reciprocal = 32'h08d3dcb0;
            6'd30: reciprocal = 32'h08888888;
            6'd31: reciprocal = 32'h08421084;
            6'd32: reciprocal = 32'h08000000;
            default: reciprocal = 0;
        endcase
    endfunction

    wire [5:0] sum_top = 6'(leading_bit(magnitude'(absolute_sum)));
    wire [2:0] count_top = 3'(leading_bit(magnitude'(count)));
    wire [23:0] mantissa = 24'(rne_shift(magnitude'(absolute_sum), int'(sum_top)-23));
    wire [23:0] divisor_mantissa = 24'(count) << (23-int'(count_top));
    wire [3:0] normalize = {1'b0,count_top} + 4'(mantissa < divisor_mantissa);
    reg [2:0] valid;
    reg [28:0] dividend_a, dividend_b;
    reg [5:0] shift_a, shift_b;
    reg [60:0] product;
    wire [23:0] q0 = count == 1 ? dividend_b[23:0] : product[55:32];
    wire [28:0] remainder = dividend_b - (29'(q0) * 29'(count));
    wire correct = remainder >= 29'(count);
    wire [5:0] residue = correct ? 6'(remainder - 29'(count)) : 6'(remainder);
    wire [24:0] floor_q = {1'b0,q0} + 25'(correct);
    wire [6:0] twice = {residue,1'b0};
    wire [24:0] rounded = floor_q + 25'((twice > {1'b0,count}) ||
                                       (twice == {1'b0,count} && floor_q[0]));
    assign out_valid = valid[2];

    always @(posedge clk) begin
        if (!rst_n)
            valid <= 0;
        else begin
            valid <= {valid[1:0],in_valid};
            if (in_valid) begin
                dividend_a <= 29'(mantissa) << normalize;
                shift_a <= sum_top + 6'd9 - 6'(normalize); // Q24 to Q56, minus 23 fraction bits
            end
            if (valid[0]) begin
                product <= dividend_a * reciprocal(count);
                dividend_b <= dividend_a;
                shift_b <= shift_a;
            end
            if (valid[1])
                mean <= magnitude'(rounded) << shift_b;
        end
    end
endmodule

// For FP16 scale, each midpoint (k+1/2)*scale is exact in FP32.
// Comparing the FP32 input against it preserves divide-then-round.
module r14_summary_codes (
    input wire clk, rst_n, in_valid, negative,
    input wire [r14_summary_math::WIDTH-1:0] mean, radius,
    input wire [15:0] mean_scale, radius_scale,
    output wire out_valid,
    output wire [7:0] code
);
    import r14_summary_math::*;
    typedef logic [17:0] probe_word;
    function automatic probe_word make_probe(input magnitude value, input [15:0] scale);
        integer shift;
        magnitude aligned, discarded;
        begin
            shift = 30 + (scale[14:10] == 0 ? 1 : int'(scale[14:10]));
            aligned = value >> shift;
            discarded = value << (WIDTH-shift);
            make_probe = {(|aligned[WIDTH-1:17]) ? 17'h1ffff : aligned[16:0], |discarded};
        end
    endfunction

    function automatic [4:0] choose_code(input probe_word probe, input [10:0] significand,
                                         input [4:0] prefix, input [4:0] bit_value);
        reg [4:0] trial;
        reg [5:0] midpoint;
        reg [16:0] threshold;
        begin
            trial = prefix | bit_value;
            midpoint = {trial,1'b0} - 1'b1;
            threshold = midpoint * significand;
            choose_code = ((probe[17:1] > threshold) ||
                           (probe[17:1] == threshold && (probe[0] || !trial[0]))) ? trial : prefix;
        end
    endfunction

    wire [10:0] mean_mantissa = {mean_scale[14:10] != 0,mean_scale[9:0]};
    wire [10:0] radius_mantissa = {radius_scale[14:10] != 0,radius_scale[9:0]};
    reg [5:0] valid;
    reg sign_pipe [0:5];
    probe_word mean_probe [0:5];
    probe_word radius_probe [0:2];
    reg [4:0] mean_rank [0:5], radius_rank [0:5];
    assign out_valid = valid[5];
    assign code = {radius_rank[5][1:0], sign_pipe[5] ? -6'(mean_rank[5]) : 6'(mean_rank[5])};

    always @(posedge clk) begin
        if (!rst_n)
            valid <= 0;
        else begin
            valid <= {valid[4:0],in_valid};
            if (in_valid) begin
                sign_pipe[0] <= negative;
                mean_probe[0] <= make_probe(mean,mean_scale);
                radius_probe[0] <= radius_scale == 16'h7c00 ? 18'd0 : make_probe(radius,radius_scale);
                mean_rank[0] <= 0;
                radius_rank[0] <= 0;
            end
        end
    end

    for (genvar stage=1; stage<=5; stage=stage+1) begin : quantize
        always @(posedge clk) if (valid[stage-1]) begin
            sign_pipe[stage] <= sign_pipe[stage-1];
            mean_rank[stage] <= choose_code(mean_probe[stage-1],mean_mantissa,mean_rank[stage-1],5'd1 << (5-stage));
            mean_probe[stage] <= mean_probe[stage-1];
        end
        if (stage <= 2) begin : radius_bits
            always @(posedge clk) if (valid[stage-1]) begin
                radius_rank[stage] <= choose_code(radius_probe[stage-1],radius_mantissa,radius_rank[stage-1],5'd1 << (2-stage));
                radius_probe[stage] <= radius_probe[stage-1];
            end
        end else begin : radius_delay
            always @(posedge clk) if (valid[stage-1])
                radius_rank[stage] <= radius_rank[stage-1];
        end
    end
endmodule

// Shared positive scalar divider. Operands are FP32 values on the Q56 lattice.
// Normalize the significands, then generate one mantissa bit per clock.
module r14_summary_divide (
    input wire clk, rst_n, start,
    input wire [r14_summary_math::WIDTH-1:0] numerator, denominator,
    output reg valid,
    output reg [r14_summary_math::WIDTH-1:0] result
);
    import r14_summary_math::*;
    reg [23:0] divisor, quotient;
    reg [24:0] remainder;
    reg [4:0] bits_left;
    reg signed [8:0] exponent;
    reg busy;
    integer n_top, d_top, output_shift;
    reg [23:0] n_mant, d_mant;
    wire [24:0] trial = remainder << 1;
    wire next_bit = trial >= {1'b0, divisor};
    wire [24:0] rounded = {1'b0, quotient} + 25'(
                          trial > {1'b0, divisor} || (trial == {1'b0, divisor} && quotient[0]));

    always @* begin
        n_top = leading_bit(numerator);
        d_top = leading_bit(denominator);
        n_mant = 24'(rne_shift(numerator, n_top-23));
        d_mant = 24'(rne_shift(denominator, d_top-23));
        output_shift = int'(exponent) + FRAC - 23;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 0;
            valid <= 0;
        end else begin
            valid <= 0;
            if (start) begin
                if (numerator == 0) begin
                    result <= 0;
                    valid <= 1;
                end else begin
                    divisor <= d_mant;
                    quotient <= 1;
                    bits_left <= 23;
                    exponent <= 9'(n_top-d_top-int'(n_mant < d_mant));
                    remainder <= (n_mant < d_mant ? {n_mant,1'b0} : {1'b0,n_mant})
                                 - {1'b0,d_mant};
                    busy <= 1;
                end
            end else if (busy) begin
                if (bits_left != 0) begin
                    quotient <= {quotient[22:0],next_bit};
                    remainder <= next_bit ? trial - {1'b0,divisor} : trial;
                    bits_left <= bits_left - 1'b1;
                end else begin
                    result <= output_shift < 0 ? magnitude'(rounded) >> -output_shift :
                                                 magnitude'(rounded) << output_shift;
                    busy <= 0;
                    valid <= 1;
                end
            end
        end
    end
endmodule

// One KV group's P32 summaries. Input is the write-side affine32 K record.
// Full pages and the final prefill tail publish, then every decode append
// replaces that page's record until it seals. All channels are visited in order.
module r14_summary_builder #(
    parameter bit TAIL_STATE_IO = 1'b0,
    parameter integer SUMMARY_CHANNELS = 96
)(
    input wire clk, rst_n,
    input wire begin_valid,
    output wire begin_ready,
    input wire [10:0] first_page,
    input wire [127:0] channel_mask,
    input wire restore_tail,
    input wire [4:0] restore_count,
    input wire restore_valid,
    output wire restore_ready,
    input wire [63:0] restore_data,
    input wire save_valid,
    output wire save_ready,
    output wire save_row_valid,
    input wire save_row_ready,
    output wire [63:0] save_row_data,
    output wire [5:0] tail_count,
    output wire tail_exhausted,
    input wire key_valid,
    output wire key_ready,
    input wire key_prefill, key_prefill_last,
    input wire [607:0] key_data,
    output wire record_valid,
    input wire record_ready,
    output wire [10:0] record_page,
    output wire [8*(SUMMARY_CHANNELS+16)-1:0] record_data,
    output wire idle,
    output reg dirty, error
);
    import r14_summary_math::*;
    typedef logic signed [44:0] key_value;
    typedef logic signed [49:0] key_sum;
    typedef enum logic [4:0] {
        WAIT_KEY, ACC_READ, ACCUMULATE, MEAN_STREAM, MS_REQ, MS_WAIT,
        RS_REQ, RS_WAIT, CODE_STREAM, OUTPUT_RECORD, RESTORE, SAVE_READ, SAVE_ROW
    } phase;
    phase state;

    reg active, exhausted, saw_decode, token_prefill, publish, first_decode;
    reg [10:0] page;
    reg [5:0] count;
    localparam integer LANE_W = $clog2(SUMMARY_CHANNELS+1);
    localparam [6:0] LAST_CHANNEL = 7'(SUMMARY_CHANNELS-1);
    reg [6:0] channel, kept, written;
    reg [LANE_W-1:0] lane;
    reg [127:0] mask;
    reg [511:0] codes;
    reg [63:0] scales;
    reg [31:0] zeros;
    typedef struct packed {
        key_sum sum, pair_sum;
        key_value lo, hi, previous;
    } channel_stats;
    channel_stats stats, updated_stats;
    localparam integer STATS_WIDTH = $bits(channel_stats);
    localparam integer CODE_WIDTH = 1 + 2*WIDTH;
    wire key_sum stored_sum = stats.sum;
    wire key_sum stored_pairs = stats.pair_sum;
    wire key_value stored_lo = stats.lo;
    wire key_value stored_hi = stats.hi;
    wire key_value stored_previous = stats.previous;
    wire [CODE_WIDTH-1:0] code_row;
    wire mean_negative = code_row[2*WIDTH];
    magnitude max_mean, max_radius;
    reg [15:0] sm, sr;
    reg [8*SUMMARY_CHANNELS-1:0] packed_codes;
    wire keep_channel = SUMMARY_CHANNELS == 128 || mask[channel];
    wire mask_valid = SUMMARY_CHANNELS == 128 || $countones(channel_mask) == SUMMARY_CHANNELS;

    // Persist the canonical Decode state in 64 bits per retained channel.
    // Prefill's unfinished pair reduction lives only in the active session.
    function automatic [31:0] uniform_fp32(input key_sum value);
        magnitude rounded, absolute;
        integer top;
        reg [23:0] significand;
        begin
            absolute = value < 0 ? magnitude'(-value) : magnitude'(value);
            rounded = round_significand(absolute,24);
            top = leading_bit(rounded);
            significand = 24'(rne_shift(rounded,top-23));
            uniform_fp32 = rounded == 0 ? 0 : {value < 0,8'(top+103),significand[22:0]};
        end
    endfunction

    function automatic key_sum state_q24(input [31:0] encoding);
        integer shift;
        key_sum value;
        begin
            shift = int'(encoding[30:23])-126;
            value = key_sum'({encoding[30:23]!=0,encoding[22:0]});
            value = shift < 0 ? value >> -shift : value << shift;
            state_q24 = encoding[31] ? -value : value;
        end
    endfunction

    function automatic key_value decode_key(input [3:0] code, input [15:0] scale, input [3:0] zp);
        reg signed [4:0] centered;
        reg [3:0] absolute;
        reg [14:0] product;
        magnitude value;
        integer shift;
        begin
            centered = $signed({1'b0,code}) - $signed({1'b0,zp});
            absolute = 4'(centered < 0 ? -centered : centered);
            product = absolute * {scale[14:10] != 0,scale[9:0]};
            shift = scale[14:10] == 0 ? 0 : int'(scale[14:10])-1;
            // Dequantization first rounds to BF16, then converts exactly to Q24.
            value = round_significand(magnitude'(product), 8) << shift;
            decode_key = centered < 0 ? -key_value'(value) : key_value'(value);
        end
    endfunction

    wire [1:0] affine_group = channel[6:5];
    key_value sample;
    key_sum raw_sum, prefill_sum, sum_for_mean;
    signed_value mean_signed, lo_gap, hi_gap;
    magnitude radius;
    magnitude dividend, divisor, quotient, mean;
    wire divide_valid;
    wire divide_start = state == MS_REQ || state == RS_REQ;
    wire feed_mean = state == MEAN_STREAM && lane < LANE_W'(SUMMARY_CHANNELS);
    wire feed_codes = state == CODE_STREAM && lane < LANE_W'(SUMMARY_CHANNELS);
    reg mean_read_valid, code_read_valid;
    wire mean_valid, code_valid;
    wire [7:0] encoded_code;
    reg [2:0] mean_sign;
    key_value mean_lo [0:2], mean_hi [0:2];
    integer stage;
    wire full = count == 32;
    wire key_accept = key_valid && key_ready;

    assign idle = state == WAIT_KEY;
    assign begin_ready = idle && (!dirty || error);
    assign key_ready = idle && active && !exhausted && !error && !begin_valid && !(TAIL_STATE_IO && save_valid);
    assign record_valid = state == OUTPUT_RECORD;
    assign record_page = page;
    assign record_data = {88'b0,2'b0,count,sr,sm,packed_codes};
    assign tail_count = count;
    assign tail_exhausted = exhausted;
    assign restore_ready = TAIL_STATE_IO && state == RESTORE;
    assign save_ready = TAIL_STATE_IO && idle && active && !dirty && !error && !begin_valid;
    assign save_row_valid = TAIL_STATE_IO && state == SAVE_ROW;
    wire [31:0] saved_lo = uniform_fp32(key_sum'(stored_lo));
    wire [31:0] saved_hi = uniform_fp32(key_sum'(stored_hi));
    assign save_row_data = TAIL_STATE_IO ? {saved_hi[31:16],saved_lo[31:16],uniform_fp32(stored_sum)} : 0;

    channel_stats restore_row;
    always @* begin
        restore_row = '0;
        restore_row.sum = state_q24(restore_data[31:0]);
        restore_row.lo = key_value'(state_q24({restore_data[47:32],16'b0}));
        restore_row.hi = key_value'(state_q24({restore_data[63:48],16'b0}));
    end

    always @* begin
        sample = decode_key(codes[3:0], scales[16*affine_group +: 16], zeros[8*affine_group +: 4]);
        raw_sum = count == 0 ? key_sum'(sample) : stored_sum + key_sum'(sample);
        if (first_decode && count != 0)
            raw_sum = key_sum'(fp32_round(signed_value'(stored_sum))) + key_sum'(sample);
        prefill_sum = key_sum'(fp32_round(signed_value'(stored_previous) + signed_value'(sample)));
        updated_stats = count == 0 ? '0 : stats;
        updated_stats.sum = token_prefill ? raw_sum : key_sum'(fp32_round(signed_value'(raw_sum)));
        if (token_prefill) begin
            if (!count[0])
                updated_stats.previous = sample;
            else
                updated_stats.pair_sum = count == 1 ? prefill_sum : stored_pairs + prefill_sum;
        end
        if (count == 0 || sample < stored_lo) updated_stats.lo = sample;
        if (count == 0 || sample > stored_hi) updated_stats.hi = sample;
        sum_for_mean = token_prefill ? key_sum'(fp32_round(signed_value'(full ? stored_pairs : stored_sum))) :
                                      stored_sum;
        mean_signed = mean_sign[2] ? -signed_value'({1'b0,mean}) : signed_value'({1'b0,mean});
        lo_gap = fp32_round(mean_signed - (signed_value'(mean_lo[2]) <<< (FRAC-24)));
        hi_gap = fp32_round((signed_value'(mean_hi[2]) <<< (FRAC-24)) - mean_signed);
        radius = magnitude'(lo_gap > hi_gap ? lo_gap : hi_gap);
        dividend = state == MS_REQ ? max_mean : max_radius;
        divisor = magnitude'(state == MS_REQ ? 31 : 3) << FRAC;
    end

    r14_summary_divide divide(
        .clk(clk), .rst_n(rst_n), .start(divide_start), .numerator(dividend), .denominator(divisor),
        .valid(divide_valid), .result(quotient)
    );
    r14_summary_mean mean_pipe(
        .clk(clk), .rst_n(rst_n), .in_valid(mean_read_valid), .count(count),
        .absolute_sum(sum_for_mean < 0 ? -sum_for_mean : sum_for_mean),
        .out_valid(mean_valid), .mean(mean)
    );
    r14_summary_codes code_pipe(
        .clk(clk), .rst_n(rst_n), .in_valid(code_read_valid), .negative(mean_negative),
        .mean(code_row[WIDTH +: WIDTH]), .radius(code_row[WIDTH-1:0]),
        .mean_scale(sm), .radius_scale(sr), .out_valid(code_valid), .code(encoded_code)
    );

    always @(posedge clk) begin
        mean_read_valid <= rst_n && feed_mean;
        code_read_valid <= rst_n && feed_codes;
        if (mean_read_valid) begin
            mean_sign[0] <= sum_for_mean < 0;
            mean_lo[0] <= stored_lo;
            mean_hi[0] <= stored_hi;
        end
        for (stage=1; stage<3; stage=stage+1) begin
            mean_sign[stage] <= mean_sign[stage-1];
            mean_lo[stage] <= mean_lo[stage-1];
            mean_hi[stage] <= mean_hi[stage-1];
        end
    end

    wire restore_row_fire = restore_valid && restore_ready;
    wire stats_write = (state == ACCUMULATE && keep_channel) || restore_row_fire;
    wire stats_read = (state == ACC_READ && keep_channel && count != 0) || feed_mean || state == SAVE_READ;
    r14_sram_1p #(.WIDTH(STATS_WIDTH), .DEPTH(SUMMARY_CHANNELS), .ADDR_W(7)) stats_bank (
        .clk(clk), .en(stats_read || stats_write), .we(stats_write),
        .addr(feed_mean || state == RESTORE || state == SAVE_READ ? lane[6:0] : kept),
        .d(restore_row_fire ? restore_row : updated_stats), .q(stats)
    );
    r14_sram_1p #(.WIDTH(CODE_WIDTH), .DEPTH(SUMMARY_CHANNELS), .ADDR_W(7)) code_bank (
        .clk(clk), .en(mean_valid || feed_codes), .we(mean_valid),
        .addr(mean_valid ? written : lane[6:0]), .d({mean_sign[2],mean,radius}), .q(code_row)
    );

    integer g;
    reg legal_key;
    always @* begin
        legal_key = !(key_prefill && saw_decode) && (!key_prefill_last || key_prefill);
        for (g = 0; g < 4; g = g + 1)
            if (key_data[512+16*g+15] || key_data[512+16*g+10 +: 5] == 31 ||
                key_data[576+8*g+4 +: 4] != 0)
                legal_key = 0;
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= WAIT_KEY;
            active <= 0;
            error <= 0;
            dirty <= 0;
            exhausted <= 0;
            saw_decode <= 0;
            count <= 0;
        end else begin
            case (state)
                WAIT_KEY: if (begin_valid && begin_ready) begin
                    mask <= channel_mask;
                    page <= first_page;
                    count <= 0;
                    active <= mask_valid;
                    error <= !mask_valid;
                    dirty <= 0;
                    exhausted <= 0;
                    saw_decode <= 0;
                    if (TAIL_STATE_IO && restore_tail) begin
                        count <= {1'b0,restore_count};
                        lane <= 0;
                        saw_decode <= 1;
                        if (restore_count != 0 && mask_valid)
                            state <= RESTORE;
                    end
                end else if (save_valid && save_ready && count != 0) begin
                    lane <= 0;
                    state <= SAVE_READ;
                end else if (key_accept) begin
                    if (!legal_key)
                        error <= 1;
                    else begin
                        {zeros,scales,codes} <= key_data;
                        token_prefill <= key_prefill;
                        first_decode <= !key_prefill && !saw_decode;
                        saw_decode <= saw_decode || !key_prefill;
                        publish <= count == 31 || !key_prefill || key_prefill_last;
                        kept <= 0;
                        channel <= 0;
                        dirty <= 1;
                        state <= ACC_READ;
                    end
                end
                ACC_READ: state <= ACCUMULATE;
                ACCUMULATE: begin
                    codes <= codes >> 4;
                    channel <= channel + 1'b1;
                    if (keep_channel)
                        kept <= kept + 1'b1;
                    if (channel == 127) begin
                        count <= count + 1'b1;
                        lane <= 0;
                        written <= 0;
                        max_mean <= 0;
                        max_radius <= 0;
                        state <= publish ? MEAN_STREAM : WAIT_KEY;
                    end else
                        state <= ACC_READ;
                end
                MEAN_STREAM: begin
                    if (feed_mean) lane <= lane + 1'b1;
                    if (mean_valid) begin
                        if (mean > max_mean) max_mean <= mean;
                        if (radius > max_radius) max_radius <= radius;
                        written <= written + 1'b1;
                        if (written == LAST_CHANNEL)
                            state <= MS_REQ;
                    end
                end
                MS_REQ: state <= MS_WAIT;
                MS_WAIT: if (divide_valid) begin
                    sm <= half_scale(quotient);
                    state <= RS_REQ;
                end
                RS_REQ: state <= RS_WAIT;
                RS_WAIT: if (divide_valid) begin
                    sr <= half_scale(quotient);
                    lane <= 0;
                    written <= 0;
                    state <= CODE_STREAM;
                end
                CODE_STREAM: begin
                    if (feed_codes) lane <= lane + 1'b1;
                    if (code_valid) begin
                        packed_codes[8*written +: 8] <= encoded_code;
                        written <= written + 1'b1;
                        if (written == LAST_CHANNEL)
                            state <= OUTPUT_RECORD;
                    end
                end
                OUTPUT_RECORD: if (record_ready) begin
                    if (full) begin
                        exhausted <= page == 2047;
                        page <= page + 1'b1;
                        count <= 0;
                    end
                    dirty <= 0;
                    state <= WAIT_KEY;
                end
                RESTORE: if (restore_row_fire) begin
                    lane <= lane + 1'b1;
                    if (lane == LANE_W'(LAST_CHANNEL))
                        state <= WAIT_KEY;
                end
                SAVE_READ: state <= SAVE_ROW;
                SAVE_ROW: if (save_row_ready) begin
                    lane <= lane + 1'b1;
                    state <= lane == LANE_W'(LAST_CHANNEL) ? WAIT_KEY : SAVE_READ;
                end
                default: state <= WAIT_KEY;
            endcase
        end
    end
endmodule
`default_nettype wire
