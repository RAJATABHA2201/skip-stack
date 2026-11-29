// Logic-die weight-sparsity programmer (SkipStack logic die, block L3). Runs once, when the weights are written.
//
// Input: the int8 weights of one projection, one COLUMN SEGMENT per beat (the K = 32 weights of one output column in
// one OU row group of one 128 x 128 tile), tiles in order. For each segment it builds the cell levels of the 8 arrays
// that hold it: positive and negative array (signed weights are split by sign) x four 2-bit slices of the magnitude.
// Then, per array:
//   * zero detection: a segment whose 32 cells are all level 0 is NOT written (the cells stay in the high-resistance
//     state) and gets ADC code 0, which tells the crossbar die to skip that column's conversion for this row group;
//   * weight-aware ADC code for the non-zero ones: bound = sum of the 32 cell levels (the largest column sum any
//     input can produce), code = ceil(log2(bound + 1)) = the SAR bits that conversion needs (exact, no clipping);
//   * lazy array allocation: a physical crossbar array is taken from the free pool only when the first non-zero
//     segment of that (tile, sign, slice) arrives, so an all-zero array is never allocated (store only non-zero).
// Output: one PROG packet per non-zero segment and array, onto the down-link TSVs to the crossbar die:
//   [127:126] 2'b10  [125:110] physical array  [109:102] proj  [101:94] row tile  [93:86] column tile  [85] sign
//   [84:83] slice  [82:81] row group  [80:74] column  [73:71] ADC code  [70:68] 0  [67:64] physical array bits
//   19:16  [63:32] level bit 1  [31:0] level
//   bit 0 (row r of the group in bit r)
module sparse_prog #(
    parameter K = 32
) (
    input  wire           clk,
    input  wire           rst_n,
    input  wire           clear,      // start of programming: empty the allocator
    input  wire           in_valid,
    output wire           in_ready,
    input  wire [K*8-1:0] in_w,       // row r of the row group in byte r, int8
    input  wire [7:0]     in_proj,
    input  wire [7:0]     in_t,
    input  wire [7:0]     in_u,
    input  wire [6:0]     in_c,
    input  wire [1:0]     in_g,
    input  wire           in_first,   // first segment of a new tile (proj, t, u)
    output wire           out_valid,
    input  wire           out_ready,
    output wire [127:0]   out_pkt,
    output reg  [19:0]    n_alloc,    // physical arrays allocated (up to 2^20)
    output reg  [31:0]    n_seg,      // segments seen
    output reg  [31:0]    n_written   // (segment, array) pairs written
);
    // ---- input stage: the segment is registered first (inside the connected logic die the detection logic directly
    //      on the input pins missed 200 MHz on sky130hd)
    reg           v0, first0;
    reg [K*8-1:0] w0;
    reg [7:0]     proj0, t0, u0;
    reg [6:0]     c0;
    reg [1:0]     g0;
    wire          take0;                  // stage 1 takes the registered segment
    assign in_ready = !v0;

    // ---- cell levels of the 8 arrays: array a = sign*4 + slice
    wire [8*K-1:0] LO, HI;
    genvar r, s;
    generate
        for (r = 0; r < K; r = r + 1) begin : row
            wire [7:0] x   = w0[8*r +: 8];
            wire [7:0] mag = x[7] ? (~x + 8'd1) : x;
            wire [7:0] mp  = x[7] ? 8'd0 : mag;
            wire [7:0] mn  = x[7] ? mag : 8'd0;
            for (s = 0; s < 4; s = s + 1) begin : sl
                assign LO[s*K + r]     = mp[2*s];
                assign HI[s*K + r]     = mp[2*s+1];
                assign LO[(4+s)*K + r] = mn[2*s];
                assign HI[(4+s)*K + r] = mn[2*s+1];
            end
        end
    endgenerate

    function [6:0] popc(input [K-1:0] v);
        integer i;
        begin
            popc = 0;
            for (i = 0; i < K; i = i + 1) popc = popc + v[i];
        end
    endfunction
    function [2:0] code_of(input [7:0] bound);
        begin
            casez (bound)
                8'b00000000: code_of = 3'd0;
                8'b00000001: code_of = 3'd1;
                8'b0000001?: code_of = 3'd2;
                8'b000001??: code_of = 3'd3;
                8'b00001???: code_of = 3'd4;
                8'b0001????: code_of = 3'd5;
                8'b001?????: code_of = 3'd6;
                default:     code_of = 3'd7;
            endcase
        end
    endfunction

    wire [23:0] CODE;
    wire [7:0]  NZ;
    genvar a;
    generate
        for (a = 0; a < 8; a = a + 1) begin : arr
            wire [7:0] bound = {1'b0, popc(LO[a*K +: K])} + {popc(HI[a*K +: K]), 1'b0};
            assign CODE[3*a +: 3] = code_of(bound);
            assign NZ[a] = bound != 8'd0;
        end
    endgenerate

    // ---- registered segment, packets still to send
    reg [8*K-1:0] lo_r, hi_r;
    reg [23:0]    code_r;
    reg [7:0]     pend;
    reg [7:0]     proj_r, t_r, u_r;
    reg [6:0]     c_r;
    reg [1:0]     g_r;
    reg [7:0]     alloc_v;
    reg [159:0]   alloc_id;       // 8 x 20
    assign take0     = v0 && pend == 8'd0;
    assign out_valid = pend != 8'd0;

    reg [2:0] sel;                // lowest pending array
    always @* begin
        casez (pend)
            8'b???????1: sel = 3'd0;
            8'b??????10: sel = 3'd1;
            8'b?????100: sel = 3'd2;
            8'b????1000: sel = 3'd3;
            8'b???10000: sel = 3'd4;
            8'b??100000: sel = 3'd5;
            8'b?1000000: sel = 3'd6;
            default:     sel = 3'd7;
        endcase
    end
    wire [19:0] phys = alloc_v[sel] ? alloc_id[20*sel +: 20] : n_alloc;
    assign out_pkt = {2'b10, phys[15:0], proj_r, t_r, u_r, sel[2], sel[1:0], g_r, c_r, code_r[3*sel +: 3], 3'd0, phys[19:16],
                      hi_r[K*sel +: K], lo_r[K*sel +: K]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lo_r <= 0; hi_r <= 0; code_r <= 0; pend <= 0; proj_r <= 0; t_r <= 0; u_r <= 0; c_r <= 0; g_r <= 0;
            alloc_v <= 0; alloc_id <= 0; n_alloc <= 0; n_seg <= 0; n_written <= 0;
            v0 <= 1'b0; first0 <= 1'b0; w0 <= 0; proj0 <= 0; t0 <= 0; u0 <= 0; c0 <= 0; g0 <= 0;
        end else begin
            if (in_valid && in_ready) begin
                v0 <= 1'b1; w0 <= in_w; proj0 <= in_proj; t0 <= in_t; u0 <= in_u; c0 <= in_c; g0 <= in_g;
                first0 <= in_first;
            end else if (take0) v0 <= 1'b0;
            if (clear) begin
                n_alloc <= 0; alloc_v <= 0; n_seg <= 0; n_written <= 0;
            end else if (take0) begin
                lo_r <= LO; hi_r <= HI; code_r <= CODE; pend <= NZ;
                proj_r <= proj0; t_r <= t0; u_r <= u0; c_r <= c0; g_r <= g0;
                if (first0) alloc_v <= 8'd0;
                n_seg <= n_seg + 1;
            end else if (out_valid && out_ready) begin
                pend[sel] <= 1'b0;
                n_written <= n_written + 1;
                if (!alloc_v[sel]) begin
                    alloc_v[sel] <= 1'b1;
                    alloc_id[20*sel +: 20] <= n_alloc;
                    n_alloc <= n_alloc + 1'b1;
                end
            end
        end
    end
endmodule
