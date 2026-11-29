// Logic-die GEMV engine (SkipStack logic die): runs one crossbar projection y = x W for one token.
//
//   activation buffer (int8 x, 32-byte chunks)
//     -> NT input bit-plane schedulers (L2, one per 128-row tile, all tiles in parallel; activation sparsity: only the
//        bit planes a 32-input group needs are driven, zero planes and sign-extension planes are skipped)
//     -> round-robin onto the down-link TSVs, one PLANE packet per cycle; a tile gets its next plane only after its
//        arrays finish the analog pass (T_OU cycles: the 6-bit SAR conversion time)
//   then a READ packet; the crossbar die returns, per output, the partial sums of the row tiles (pre-reduced per
//   ReRAM die) on the up-link TSVs
//     -> partial-sum reduce + requantize (L1) -> results (int8 and the 32-bit accumulator) out
// PLANE packet: [127:126] 2'b01 [125:118] proj [117:110] row tile [109:108] row group [107:105] bit [104] sign plane
//               [103] last plane of the group [102:71] wordline enables (32), rest 0
// READ packet:  [127:126] 2'b11 [125:118] proj [117:110] row tiles [109:94] outputs, rest 0
// Up-link beat: [16*W_IN+1] last beat of this output [16*W_IN] first beat [16*W_IN-1:0] 16 partial sums
module ld_gemv #(
    parameter NT   = 12,          // row tiles in parallel (= largest input / 128)
    parameter T_OU = 24,          // cycles per analog pass
    parameter W_IN = 24
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 x_we,
    input  wire [7:0]           x_waddr,      // 32-byte chunk
    input  wire [255:0]         x_wdata,
    input  wire                 start,
    input  wire [7:0]           proj,
    input  wire [15:0]          in_len,       // multiple of 32
    input  wire [15:0]          out_len,
    input  wire [15:0]          scale,
    input  wire [4:0]           shift,
    output wire                 busy,
    output wire                 dn_valid,
    output reg  [127:0]         dn_pkt,
    input  wire                 dn_ready,
    input  wire                 up_valid,
    input  wire [16*W_IN+1:0]   up_beat,
    output wire                 up_ready,
    output wire                 out_valid,
    output reg  [15:0]          out_idx,
    output wire [7:0]           out_q,
    output wire [31:0]          out_acc,
    output reg  [31:0]          n_planes,     // PLANE packets sent (all projections)
    output reg  [31:0]          n_groups      // row groups scheduled (all projections)
);
    localparam IDLE = 3'd0, RUN = 3'd1, READ = 3'd2, RECV = 3'd3;
    reg [2:0] state;
    assign busy = state != IDLE;

    reg [NT*1024-1:0] xb;                    // NT x 128 bytes
    always @(posedge clk) if (x_we) xb[x_waddr*256 +: 256] <= x_wdata;

    reg [7:0]  proj_r;
    reg [15:0] ngrp, nout;                    // row groups with data, outputs
    reg [7:0]  ntile;
    reg [15:0] scale_r;
    reg [4:0]  shift_r;

    // ---- per tile: feeder, L2, pass timer
    reg  [2:0]  gcnt [0:NT-1];
    reg  [1:0]  curg [0:NT-1];
    reg  [5:0]  bt   [0:NT-1];
    wire [NT-1:0] feed_v, feed_r, plv, pll, pln, grant;
    wire [32*NT-1:0] plb;
    wire [3*NT-1:0]  pli;
    genvar t;
    generate
        for (t = 0; t < NT; t = t + 1) begin : tile
            wire [15:0] gi = t * 4 + gcnt[t];
            wire [255:0] xg = (gi < ngrp) ? xb[(t * 4 + gcnt[t][1:0]) * 256 +: 256] : 256'd0;
            assign feed_v[t] = (state == RUN) && (t < ntile) && (gcnt[t] < 3'd4);
            bitplane_sched #(.K(32)) l2 (
                .clk(clk), .rst_n(rst_n), .in_valid(feed_v[t]), .in_x(xg), .in_ready(feed_r[t]),
                .grp_valid(), .grp_width(), .grp_npass(), .pl_ready(grant[t]), .pl_valid(plv[t]),
                .pl_bits(plb[32*t +: 32]), .pl_idx(pli[3*t +: 3]), .pl_neg(pln[t]), .pl_last(pll[t]));
        end
    endgenerate

    // ---- round-robin arbiter over tiles with a plane ready and idle arrays
    reg [7:0] rr, sel;
    reg       found;
    integer i, j;
    always @* begin
        found = 1'b0; sel = 8'd0;
        for (i = 0; i < NT; i = i + 1) begin
            j = rr + i;
            if (j >= NT) j = j - NT;
            if (!found && plv[j] && bt[j] == 6'd0 && state == RUN) begin
                found = 1'b1; sel = j;
            end
        end
    end
    generate
        for (t = 0; t < NT; t = t + 1) begin : gr
            assign grant[t] = found && dn_ready && (sel == t);
        end
    endgenerate

    reg [7:0] n_acc;                         // row groups accepted this cycle (statistics)
    always @* begin
        n_acc = 8'd0;
        for (i = 0; i < NT; i = i + 1) n_acc = n_acc + (feed_v[i] && feed_r[i]);
    end
    reg all_done;
    always @* begin
        all_done = 1'b1;
        for (i = 0; i < NT; i = i + 1)
            if (i < ntile && (gcnt[i] != 3'd4 || plv[i] || bt[i] != 6'd0)) all_done = 1'b0;
    end

    always @* begin
        if (state == READ) dn_pkt = {2'b11, proj_r, ntile, nout, 94'd0};
        else dn_pkt = {2'b01, proj_r, sel, curg[sel], pli[3*sel +: 3], pln[sel], pll[sel], plb[32*sel +: 32], 71'd0};
    end
    assign dn_valid = (state == RUN && found) || state == READ;

    // ---- L1: partial-sum reduce + requantize
    wire l1_v = (state == RECV) && up_valid;
    assign up_ready = state == RECV;
    psum_reduce #(.LANES(16), .W_IN(W_IN), .W_ACC(32)) l1 (
        .clk(clk), .rst_n(rst_n), .in_valid(l1_v), .in_first(up_beat[16*W_IN]), .in_last(up_beat[16*W_IN+1]),
        .in_psum(up_beat[16*W_IN-1:0]), .scale(scale_r), .shift(shift_r), .out_valid(out_valid), .out_q(out_q),
        .out_acc(out_acc));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE; proj_r <= 0; ngrp <= 0; nout <= 0; ntile <= 0; scale_r <= 0; shift_r <= 0; rr <= 0;
            out_idx <= 0; n_planes <= 0; n_groups <= 0;
            for (i = 0; i < NT; i = i + 1) begin gcnt[i] <= 0; curg[i] <= 0; bt[i] <= 0; end
        end else begin
            for (i = 0; i < NT; i = i + 1) begin
                if (feed_v[i] && feed_r[i]) begin
                    gcnt[i] <= gcnt[i] + 1'b1;
                    curg[i] <= gcnt[i][1:0];
                end
                if (grant[i]) bt[i] <= T_OU;
                else if (bt[i] != 6'd0) bt[i] <= bt[i] - 1'b1;
            end
            if (found && dn_ready) begin
                rr <= (sel + 1 >= NT) ? 8'd0 : sel + 1'b1;
                n_planes <= n_planes + 1;
            end
            n_groups <= n_groups + n_acc;
            if (out_valid) out_idx <= out_idx + 1'b1;
            case (state)
                IDLE: if (start) begin
                    state <= RUN; proj_r <= proj; ngrp <= in_len >> 5; nout <= out_len;
                    ntile <= (in_len + 16'd127) >> 7; scale_r <= scale; shift_r <= shift; out_idx <= 0; rr <= 0;
                    for (i = 0; i < NT; i = i + 1) gcnt[i] <= 0;
                end
                RUN:  if (all_done && !(found && dn_ready)) state <= READ;
                READ: if (dn_ready) state <= RECV;
                RECV: if (out_valid && out_idx == nout - 1'b1) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
