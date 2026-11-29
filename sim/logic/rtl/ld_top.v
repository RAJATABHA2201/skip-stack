// SkipStack base logic die, top level: the blocks connected to each other and to the TSV links.
//
//   host / stack interface ----> sparse_prog (L3, weight sparsity, at programming) --\
//                          ----> ld_gemv (L2 x NT + L1, activation sparsity) --------+--> DN TSVs --> ReRAM dies
//                                       ^ <------------------------------------------------- UP TSVs <--
//                                       | copy (attention output -> activation buffer, for o_proj)
//                          ----> kv_ctrl ------------------------------------------------> KV TSVs --> DRAM dies
//                                       <------------------------------------------------- KV TSVs <--
// The non-linear operations (RMSNorm, RoPE, SiLU, residual adds, per-token activation quantization) are done by the
// host for now and enter through the buffer write ports.
module ld_top #(
`ifdef PNR_SMALL                  // place-and-route configuration: 4 row tiles, small buffers (real ones are SRAM)
    parameter NT   = 4,
    parameter T_OU = 24,
    parameter W_IN = 24,
    parameter KCH  = 4,
    parameter QCH  = 8
`else
    parameter NT   = 12,
    parameter T_OU = 24,
    parameter W_IN = 24,
    parameter KCH  = 16,
    parameter QCH  = 32
`endif
) (
    input  wire                clk,
    input  wire                rst_n,
    // programming (weights, once)
    input  wire                p_clear,
    input  wire                p_valid,
    output wire                p_ready,
    input  wire [255:0]        p_w,
    input  wire [7:0]          p_proj, p_t, p_u,
    input  wire [6:0]          p_c,
    input  wire [1:0]          p_g,
    input  wire                p_first,
    output wire [19:0]         p_n_alloc,
    output wire [31:0]         p_n_seg,
    output wire [31:0]         p_n_written,
    // GEMV
    input  wire                x_we,
    input  wire [7:0]          x_waddr,
    input  wire [255:0]        x_wdata,
    input  wire                g_start,
    input  wire [7:0]          g_proj,
    input  wire [15:0]         g_in_len, g_out_len, g_scale,
    input  wire [4:0]          g_shift,
    output wire                g_busy,
    output wire                out_valid,
    output wire [15:0]         out_idx,
    output wire [7:0]          out_q,
    output wire [31:0]         out_acc,
    output wire [31:0]         n_planes, n_groups,
    // copy attention output -> activation buffer
    input  wire                c_start,
    input  wire [7:0]          c_nch,
    output wire                c_busy,
    // KV cache
    input  wire                k_buf_we,
    input  wire [1:0]          k_buf_sel,
    input  wire [7:0]          k_buf_addr,
    input  wire [255:0]        k_buf_wdata,
    input  wire [7:0]          k_o_raddr,
    output wire [255:0]        k_o_rdata,
    input  wire                k_st_start, k_at_start,
    input  wire [7:0]          k_layer,
    input  wire [15:0]         k_pos,
    input  wire [3:0]          k_nkvh, k_nqh,
    input  wire [2:0]          k_nch,
    input  wire [63:0]         k_qscale,
    output wire                k_busy,
    // TSVs
    output wire                dn_tsv_valid,
    output wire [127:0]        dn_tsv_data,
    input  wire                dn_tsv_credit,
    input  wire                up_tsv_valid,
    input  wire [16*W_IN+1:0]  up_tsv_data,
    output wire                up_tsv_credit,
    output wire                kd_tsv_valid,
    output wire [289:0]        kd_tsv_data,
    input  wire                kd_tsv_credit,
    input  wire                ku_tsv_valid,
    input  wire [262:0]        ku_tsv_data,
    output wire                ku_tsv_credit
);
    // ---- down-link: programming packets first, then GEMV planes
    wire         sp_v, g_dv, dn_rdy;
    wire [127:0] sp_pkt, g_pkt;
    wire         dn_v   = sp_v | g_dv;
    wire [127:0] dn_pkt = sp_v ? sp_pkt : g_pkt;
    tsv_tx #(.W(128)) dn_tx (.clk(clk), .rst_n(rst_n), .in_valid(dn_v), .in_data(dn_pkt), .in_ready(dn_rdy),
                             .tsv_valid(dn_tsv_valid), .tsv_data(dn_tsv_data), .tsv_credit(dn_tsv_credit));

    sparse_prog #(.K(32)) l3 (
        .clk(clk), .rst_n(rst_n), .clear(p_clear), .in_valid(p_valid), .in_ready(p_ready), .in_w(p_w),
        .in_proj(p_proj), .in_t(p_t), .in_u(p_u), .in_c(p_c), .in_g(p_g), .in_first(p_first), .out_valid(sp_v),
        .out_ready(dn_rdy), .out_pkt(sp_pkt), .n_alloc(p_n_alloc), .n_seg(p_n_seg), .n_written(p_n_written));

    // ---- up-link into the GEMV engine
    wire                up_v, up_rdy;
    wire [16*W_IN+1:0]  up_beat;
    tsv_rx #(.W(16*W_IN+2)) up_rx (.clk(clk), .rst_n(rst_n), .tsv_valid(up_tsv_valid), .tsv_data(up_tsv_data),
                                   .tsv_credit(up_tsv_credit), .out_valid(up_v), .out_data(up_beat),
                                   .out_ready(up_rdy));

    // ---- activation buffer write: host, or the copy engine (attention output -> o_proj input)
    reg  [7:0]   cp_i, cp_n;
    reg          cp_busy;
    assign c_busy = cp_busy;
    wire [255:0] k_o_int;
    wire         xw    = cp_busy | x_we;
    wire [7:0]   xwa   = cp_busy ? cp_i : x_waddr;
    wire [255:0] xwd   = cp_busy ? k_o_int : x_wdata;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin cp_i <= 0; cp_n <= 0; cp_busy <= 1'b0; end
        else if (!cp_busy) begin
            cp_i <= 0; cp_n <= c_nch;
            if (c_start) cp_busy <= 1'b1;
        end else begin
            cp_i <= cp_i + 1'b1;
            if (cp_i == cp_n - 1'b1) cp_busy <= 1'b0;
        end
    end

    ld_gemv #(.NT(NT), .T_OU(T_OU), .W_IN(W_IN)) gemv (
        .clk(clk), .rst_n(rst_n), .x_we(xw), .x_waddr(xwa), .x_wdata(xwd), .start(g_start), .proj(g_proj),
        .in_len(g_in_len), .out_len(g_out_len), .scale(g_scale), .shift(g_shift), .busy(g_busy),
        .dn_valid(g_dv), .dn_pkt(g_pkt), .dn_ready(dn_rdy & ~sp_v), .up_valid(up_v), .up_beat(up_beat),
        .up_ready(up_rdy), .out_valid(out_valid), .out_idx(out_idx), .out_q(out_q), .out_acc(out_acc),
        .n_planes(n_planes), .n_groups(n_groups));

    // ---- KV cache controller and its TSV link
    wire         kd_v, kd_rdy, ku_v, ku_rdy;
    wire [289:0] kd_pkt;
    wire [262:0] ku_beat;
    kv_ctrl #(.KCH(KCH), .QCH(QCH)) kvc (
        .clk(clk), .rst_n(rst_n), .buf_we(k_buf_we), .buf_sel(k_buf_sel), .buf_addr(k_buf_addr),
        .buf_wdata(k_buf_wdata), .o_raddr(cp_busy ? cp_i : k_o_raddr), .o_rdata(k_o_int), .st_start(k_st_start),
        .at_start(k_at_start), .layer(k_layer), .pos(k_pos), .n_kvh(k_nkvh), .n_qh(k_nqh), .n_ch(k_nch),
        .qscale(k_qscale), .busy(k_busy), .dn_valid(kd_v), .dn_pkt(kd_pkt), .dn_ready(kd_rdy), .up_valid(ku_v),
        .up_beat(ku_beat), .up_ready(ku_rdy));
    assign k_o_rdata = k_o_int;
    tsv_tx #(.W(290)) kd_tx (.clk(clk), .rst_n(rst_n), .in_valid(kd_v), .in_data(kd_pkt), .in_ready(kd_rdy),
                             .tsv_valid(kd_tsv_valid), .tsv_data(kd_tsv_data), .tsv_credit(kd_tsv_credit));
    tsv_rx #(.W(263)) ku_rx (.clk(clk), .rst_n(rst_n), .tsv_valid(ku_tsv_valid), .tsv_data(ku_tsv_data),
                             .tsv_credit(ku_tsv_credit), .out_valid(ku_v), .out_data(ku_beat), .out_ready(ku_rdy));
endmodule
