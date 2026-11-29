// Logic-die partial-sum reduction and requantization unit (SkipStack logic die, block L1).
//
// Every output of a crossbar layer arrives as T partial sums, one per 128-row tile (T = in_dim / 128, e.g. 64 for a
// Llama-3.1-70B q_proj). LANES partial sums enter per cycle; an adder tree sums them, an accumulator adds the
// T / LANES beats of one output, and the last beat triggers requantization to int8 for the next layer:
//     q = saturate_int8( (acc * scale + 2^(shift-1)) >>> shift )
// Pipeline: [tree levels 1-2] reg [tree levels 3-4] reg [accumulate] reg [multiply] reg [round-shift-saturate] reg.
// (The multiply has its own stage: inside the connected logic die, multiply + shift + saturate in one 5 ns cycle
// failed timing on sky130hd by 3.6 ns.)
module psum_reduce #(
    parameter LANES = 16,          // partial sums per cycle (fixed at 16: the tree below has 4 levels)
    parameter W_IN  = 22,          // one tile's signed partial sum: 128 rows x int8 x int8 fits in 22 bits
    parameter W_ACC = 32
) (
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     in_valid,
    input  wire                     in_first,      // first beat of one output's partial sums
    input  wire                     in_last,       // last beat: requantize after accumulating it
    input  wire [LANES*W_IN-1:0]    in_psum,       // LANES signed partial sums, lane 0 in the low bits
    input  wire [15:0]              scale,         // per-layer requantization scale (unsigned)
    input  wire [4:0]               shift,         // per-layer right shift (>= 1)
    output reg                      out_valid,
    output reg        [7:0]         out_q,     // int8 (two's complement); ports unsigned for OpenSTA
    output reg        [W_ACC-1:0]   out_acc
);
    // ---- tree levels 1-2: 16 -> 4
    wire signed [W_IN-1:0] p [0:15];
    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin : unpack
            assign p[g] = in_psum[g*W_IN +: W_IN];
        end
    endgenerate
    wire signed [W_IN+1:0] l2 [0:3];
    generate
        for (g = 0; g < 4; g = g + 1) begin : lvl12
            assign l2[g] = (p[4*g] + p[4*g+1]) + (p[4*g+2] + p[4*g+3]);
        end
    endgenerate
    reg signed [W_IN+1:0] r2 [0:3];
    reg v2, f2, e2;
    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v2 <= 1'b0; f2 <= 1'b0; e2 <= 1'b0;
            for (i = 0; i < 4; i = i + 1) r2[i] <= 0;
        end else begin
            v2 <= in_valid; f2 <= in_first; e2 <= in_last;
            if (in_valid) for (i = 0; i < 4; i = i + 1) r2[i] <= l2[i];
        end
    end

    // ---- tree levels 3-4: 4 -> 1
    wire signed [W_IN+3:0] l4 = (r2[0] + r2[1]) + (r2[2] + r2[3]);
    reg  signed [W_IN+3:0] r4;
    reg v4, f4, e4;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v4 <= 1'b0; f4 <= 1'b0; e4 <= 1'b0; r4 <= 0;
        end else begin
            v4 <= v2; f4 <= f2; e4 <= e2;
            if (v2) r4 <= l4;
        end
    end

    // ---- accumulate the beats of one output
    reg signed [W_ACC-1:0] acc;
    reg                    acc_done;
    wire signed [W_ACC-1:0] r4x = {{(W_ACC-W_IN-4){r4[W_IN+3]}}, r4};
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc <= 0; acc_done <= 1'b0;
        end else begin
            acc_done <= v4 & e4;
            if (v4) acc <= f4 ? r4x : acc + r4x;
        end
    end

    // ---- requantize: multiply (own stage), then round, arithmetic shift, saturate to int8
    reg signed [W_ACC+16:0] prod_r;
    reg        [W_ACC-1:0]  acc_r;
    reg                     mul_done;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prod_r <= 0; acc_r <= 0; mul_done <= 1'b0;
        end else begin
            mul_done <= acc_done;
            if (acc_done) begin
                prod_r <= acc * $signed({1'b0, scale});
                acc_r  <= acc;
            end
        end
    end
    wire signed [W_ACC+16:0] rounded = prod_r + ($signed({{(W_ACC+16){1'b0}}, 1'b1}) <<< (shift - 5'd1));
    wire signed [W_ACC+16:0] shifted = rounded >>> shift;
    wire signed [7:0] sat = (shifted > 127) ? 8'sd127 : (shifted < -128) ? -8'sd128 : shifted[7:0];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0; out_q <= 0; out_acc <= 0;
        end else begin
            out_valid <= mul_done;
            if (mul_done) begin
                out_q   <= sat;
                out_acc <= acc_r;
            end
        end
    end
endmodule
