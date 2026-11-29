// Behavioral model of the ReRAM crossbar dies (the analog part is characterized separately in SPICE: sim/sky130).
// Bit-true to the circuit's function: 1T1R 128 x 128 arrays, 2-bit cells, OU of 32 rows, ideal column current
// summation, SAR ADC with the per-segment weight-aware code (0 = conversion skipped), digital shift-and-add.
//   PROG  packet: allocate the physical array on first use (tag = proj, row tile, column tile, sign, slice), write
//                 the 32 cell levels of one column segment and its ADC code into the array periphery
//   PLANE packet: every array of (proj, row tile) senses the driven 32 wordlines of that row group; each column with
//                 code > 0 converts (count = popcount(bits & level0) + 2 popcount(bits & level1)) and the result is
//                 shifted and added into that column's partial sum with weight (+/-) 4^slice x (+/-) 2^bit
//   READ  packet: the partial sums go back to the logic die. With NDIE > 0 the row tiles are spread over NDIE ReRAM
//                 dies and each die first adds up its own tiles (local adder tree) -> one partial sum per die per
//                 output on the up-link; with NDIE = 0 every row tile's partial sum crosses the TSVs.
// It checks that no conversion exceeds its code (the weight-aware bound) and counts conversions per code, skipped
// conversions, codes above the 6-bit ADC, array passes and allocated arrays.
`timescale 1ns/1ps
module xbar_die #(
    parameter NARR = 4096,
    parameter W_IN = 24,
    parameter NDIE = 4,
    parameter PMAX = 16,
    parameter TMAX = 16,
    parameter OMAX = 2048
) (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                dn_tsv_valid,
    input  wire [127:0]        dn_tsv_data,
    output wire                dn_tsv_credit,
    output wire                up_tsv_valid,
    output wire [16*W_IN+1:0]  up_tsv_data,
    input  wire                up_tsv_credit
);
    wire         dv;
    wire [127:0] pk;
    tsv_rx #(.W(128)) rx (.clk(clk), .rst_n(rst_n), .tsv_valid(dn_tsv_valid), .tsv_data(dn_tsv_data),
                          .tsv_credit(dn_tsv_credit), .out_valid(dv), .out_data(pk), .out_ready(1'b1));
    reg                uv;
    reg  [16*W_IN+1:0] ub;
    wire               ur;
    tsv_tx #(.W(16*W_IN+2)) tx (.clk(clk), .rst_n(rst_n), .in_valid(uv), .in_data(ub), .in_ready(ur),
                                .tsv_valid(up_tsv_valid), .tsv_data(up_tsv_data), .tsv_credit(up_tsv_credit));

    reg [63:0] seg  [0:NARR*512-1];          // {level bit 1, level bit 0} per (array, row group, column)
    reg [2:0]  code [0:NARR*512-1];
    reg        tv   [0:NARR-1];
    reg [7:0]  tu   [0:NARR-1];
    reg        tsg  [0:NARR-1];
    reg [1:0]  tsl  [0:NARR-1];
    integer    dir_n [0:PMAX*TMAX-1];        // arrays of (proj, row tile): ids dir_lo .. dir_lo + dir_n - 1
    integer    dir_lo [0:PMAX*TMAX-1];
    integer    ps    [0:TMAX*OMAX-1];        // partial sum per (row tile, output)

    // statistics
    integer n_alloc = 0, n_prog = 0, n_plane = 0, n_pass = 0, n_skip = 0, n_over6 = 0, n_bound_err = 0;
    integer n_ovf = 0, n_beats = 0, n_psums = 0, n_dir_err = 0;
    integer hist [0:7];

    integer i, j, c, p, idx, s, a, lanes;
    integer pc8 [0:255];                     // popcount table (simulation speed)
    function integer pop32(input [31:0] v);
        pop32 = pc8[v[7:0]] + pc8[v[15:8]] + pc8[v[23:16]] + pc8[v[31:24]];
    endfunction

    initial begin
        for (i = 0; i < NARR*512; i = i + 1) begin seg[i] = 64'd0; code[i] = 3'd0; end
        for (i = 0; i < NARR; i = i + 1) tv[i] = 1'b0;
        for (i = 0; i < PMAX*TMAX; i = i + 1) dir_n[i] = 0;
        for (i = 0; i < TMAX*OMAX; i = i + 1) ps[i] = 0;
        for (i = 0; i < 8; i = i + 1) hist[i] = 0;
        for (i = 0; i < 256; i = i + 1) begin
            pc8[i] = 0;
            for (j = 0; j < 8; j = j + 1) pc8[i] = pc8[i] + ((i >> j) & 1);
        end
    end

    // readout state
    reg        rd;
    integer    rd_proj, rd_nt, rd_nout, rd_o, rd_b, rd_nb;
    task make_beat;                          // ub <= beat rd_b of output rd_o
        integer l, t, v;
        reg [16*W_IN-1:0] lane;
        begin
            lane = 0;
            for (l = 0; l < 16; l = l + 1) begin
                v = 0;
                if (NDIE > 0) begin
                    if (l < NDIE) for (t = l; t < rd_nt; t = t + NDIE) v = v + ps[t*OMAX + rd_o];
                end else if (rd_b*16 + l < rd_nt) v = ps[(rd_b*16 + l)*OMAX + rd_o];
                if (v >= (1 << (W_IN-1)) || v < -(1 << (W_IN-1))) n_ovf = n_ovf + 1;
                lane[l*W_IN +: W_IN] = v;
            end
            ub <= {rd_b == rd_nb - 1, rd_b == 0, lane};
            n_psums = n_psums + ((NDIE > 0) ? ((rd_nt < NDIE) ? rd_nt : NDIE)
                                            : ((rd_nt - rd_b*16 < 16) ? rd_nt - rd_b*16 : 16));
        end
    endtask

    reg [1:0] op;
    integer   pr, t, u, g, b, bit_, neg, lo, hi, cnt, cd, sgn, sh, lst;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            uv <= 1'b0; ub <= 0; rd = 1'b0;
        end else begin
            // ---- readout stream
            if (uv && ur) begin
                n_beats = n_beats + 1;
                rd_b = rd_b + 1;
                if (rd_b == rd_nb) begin rd_b = 0; rd_o = rd_o + 1; end
                if (rd_o == rd_nout) begin
                    uv <= 1'b0; rd = 1'b0;
                    for (t = 0; t < rd_nt; t = t + 1) for (i = 0; i < rd_nout; i = i + 1) ps[t*OMAX + i] = 0;
                end else begin make_beat; end
            end
            // ---- incoming packet
            if (dv) begin
                op = pk[127:126];
                if (op == 2'b10) begin                                 // PROG
                    p = {pk[67:64], pk[125:110]}; pr = pk[109:102]; t = pk[101:94]; u = pk[93:86];
                    g = pk[82:81]; c = pk[80:74];
                    if (!tv[p]) begin
                        tv[p] = 1'b1; tu[p] = u; tsg[p] = pk[85]; tsl[p] = pk[84:83];
                        if (dir_n[pr*TMAX + t] == 0) dir_lo[pr*TMAX + t] = p;
                        else if (p != dir_lo[pr*TMAX + t] + dir_n[pr*TMAX + t]) n_dir_err = n_dir_err + 1;
                        dir_n[pr*TMAX + t] = dir_n[pr*TMAX + t] + 1;
                        n_alloc = n_alloc + 1;
                    end
                    idx = (p*4 + g)*128 + c;
                    seg[idx] = pk[63:0]; code[idx] = pk[73:71];
                    n_prog = n_prog + 1;
                end else if (op == 2'b01) begin                        // PLANE
                    pr = pk[125:118]; t = pk[117:110]; g = pk[109:108]; bit_ = pk[107:105]; neg = pk[104];
                    n_plane = n_plane + 1;
                    for (j = 0; j < dir_n[pr*TMAX + t]; j = j + 1) begin
                        p = dir_lo[pr*TMAX + t] + j;
                        n_pass = n_pass + 1;
                        sgn = (tsg[p] ^ neg) ? -1 : 1;
                        sh = 2*tsl[p] + bit_;
                        for (c = 0; c < 128; c = c + 1) begin
                            idx = (p*4 + g)*128 + c;
                            cd = code[idx];
                            if (cd == 0) n_skip = n_skip + 1;
                            else begin
                                cnt = pop32(pk[102:71] & seg[idx][31:0]) + 2*pop32(pk[102:71] & seg[idx][63:32]);
                                if (cnt > (1 << cd) - 1) n_bound_err = n_bound_err + 1;
                                if (cd == 7) begin n_over6 = n_over6 + 1; if (cnt > 63) cnt = 63; end
                                hist[cd] = hist[cd] + 1;
                                ps[t*OMAX + tu[p]*128 + c] = ps[t*OMAX + tu[p]*128 + c] + sgn * (cnt << sh);
                            end
                        end
                    end
                end else if (op == 2'b11) begin                        // READ
                    rd_proj = pk[125:118]; rd_nt = pk[117:110]; rd_nout = pk[109:94];
                    rd_nb = (NDIE > 0) ? 1 : (rd_nt + 15) / 16;
                    rd_o = 0; rd_b = 0; rd = 1'b1;
                    make_beat;
                    uv <= 1'b1;
                end
            end
        end
    end
endmodule
