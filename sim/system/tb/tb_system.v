// SkipStack connected system: logic die (RTL) + ReRAM crossbar dies + DRAM dies (behavioral), joined by TSV links.
// 1. Programming: every weight segment of the selected layers streams into the logic die's sparsity programmer,
//    which writes only the non-zero segments (and their ADC codes) to the crossbar dies over the TSVs.
// 2. Decode: a command list from the Python reference runs, token by token and layer by layer, the q/k/v GEMVs, the
//    KV-cache store and attention in the DRAM dies, o_proj fed directly by the attention output, and the MLP GEMVs.
//    Every GEMV output (32-bit accumulator and int8 requantized value) and every attention output byte is checked
//    against the reference. Non-linear operations come from the reference (host).
// Prints RESULT/STAT lines for sim/system/run_system.py.
`timescale 1ns/1ps
`ifndef CLK_NS
`define CLK_NS 5.0
`endif
module tb;
    localparam W_IN = 24;
    reg clk = 1'b0, rst_n = 1'b0;
    always #(`CLK_NS / 2.0) clk = ~clk;

    // ---- host-side signals
    reg          p_clear = 0, p_valid = 0, p_first = 0;
    reg  [255:0] p_w = 0;
    reg  [7:0]   p_proj = 0, p_t = 0, p_u = 0;
    reg  [6:0]   p_c = 0;
    reg  [1:0]   p_g = 0;
    wire         p_ready;
    wire [19:0]  p_n_alloc;
    wire [31:0]  p_n_seg, p_n_written;
    reg          x_we = 0, g_start = 0, c_start = 0;
    reg  [7:0]   x_waddr = 0, g_proj = 0, c_nch = 0;
    reg  [255:0] x_wdata = 0;
    reg  [15:0]  g_in_len = 0, g_out_len = 0, g_scale = 0;
    reg  [4:0]   g_shift = 0;
    wire         g_busy, c_busy, out_valid;
    wire [15:0]  out_idx;
    wire [7:0]   out_q;
    wire [31:0]  out_acc, n_planes, n_groups;
    reg          k_buf_we = 0, k_st_start = 0, k_at_start = 0;
    reg  [1:0]   k_buf_sel = 0;
    reg  [7:0]   k_buf_addr = 0, k_o_raddr = 0, k_layer = 0;
    reg  [255:0] k_buf_wdata = 0;
    reg  [15:0]  k_pos = 0;
    reg  [63:0]  k_qscale = 0;
    wire [255:0] k_o_rdata;
    wire         k_busy;

    // ---- TSV wires
    wire               dn_v, dn_cr, up_v, up_cr, kd_v, kd_cr, ku_v, ku_cr;
    wire [127:0]       dn_d;
    wire [16*W_IN+1:0] up_d;
    wire [289:0]       kd_d;
    wire [262:0]       ku_d;

    ld_top #(.NT(`NT), .T_OU(`T_OU), .W_IN(W_IN)) logic_die (
        .clk(clk), .rst_n(rst_n), .p_clear(p_clear), .p_valid(p_valid), .p_ready(p_ready), .p_w(p_w),
        .p_proj(p_proj), .p_t(p_t), .p_u(p_u), .p_c(p_c), .p_g(p_g), .p_first(p_first), .p_n_alloc(p_n_alloc),
        .p_n_seg(p_n_seg), .p_n_written(p_n_written), .x_we(x_we), .x_waddr(x_waddr), .x_wdata(x_wdata),
        .g_start(g_start), .g_proj(g_proj), .g_in_len(g_in_len), .g_out_len(g_out_len), .g_scale(g_scale),
        .g_shift(g_shift), .g_busy(g_busy), .out_valid(out_valid), .out_idx(out_idx), .out_q(out_q),
        .out_acc(out_acc), .n_planes(n_planes), .n_groups(n_groups), .c_start(c_start), .c_nch(c_nch),
        .c_busy(c_busy), .k_buf_we(k_buf_we), .k_buf_sel(k_buf_sel), .k_buf_addr(k_buf_addr),
        .k_buf_wdata(k_buf_wdata), .k_o_raddr(k_o_raddr), .k_o_rdata(k_o_rdata), .k_st_start(k_st_start),
        .k_at_start(k_at_start), .k_layer(k_layer), .k_pos(k_pos), .k_nkvh(`NKVH), .k_nqh(`NQH), .k_nch(`NCH),
        .k_qscale(k_qscale), .k_busy(k_busy),
        .dn_tsv_valid(dn_v), .dn_tsv_data(dn_d), .dn_tsv_credit(dn_cr), .up_tsv_valid(up_v), .up_tsv_data(up_d),
        .up_tsv_credit(up_cr), .kd_tsv_valid(kd_v), .kd_tsv_data(kd_d), .kd_tsv_credit(kd_cr),
        .ku_tsv_valid(ku_v), .ku_tsv_data(ku_d), .ku_tsv_credit(ku_cr));
    xbar_die #(.NARR(`NARR), .W_IN(W_IN), .NDIE(`NDIE), .PMAX(`XPMAX), .OMAX(`OMAX)) reram (
        .clk(clk), .rst_n(rst_n), .dn_tsv_valid(dn_v), .dn_tsv_data(dn_d), .dn_tsv_credit(dn_cr),
        .up_tsv_valid(up_v), .up_tsv_data(up_d), .up_tsv_credit(up_cr));
    dram_die #(.NL(`NL), .NKVH(`NKVH), .NQH(`NQH), .HD(`NCH*32), .PMAX(`PMAX)) dram (
        .clk(clk), .rst_n(rst_n), .kd_tsv_valid(kd_v), .kd_tsv_data(kd_d), .kd_tsv_credit(kd_cr),
        .ku_tsv_valid(ku_v), .ku_tsv_data(ku_d), .ku_tsv_credit(ku_cr));

    // ---- stimulus and golden data
    reg [303:0] wseg  [0:`N_SEG-1];
    reg [159:0] cmd   [0:`N_CMD-1];
    reg [255:0] vec   [0:`N_VEC-1];
    reg [31:0]  gold  [0:`N_GOLD-1];
    reg [7:0]   goldq [0:`N_GOLD-1];
    reg [63:0]  reals [0:`N_REAL-1];

    // ---- checks
    integer errors = 0, n_out = 0, gbase = 0, att_err = 0, att_bytes = 0, i, k, s;
    always @(posedge clk) if (out_valid) begin
        if (out_acc !== gold[gbase + out_idx] || out_q !== goldq[gbase + out_idx]) begin
            if (errors < 8) $display("MISMATCH gemv out %0d: acc %0d q %0d (want %0d %0d)", out_idx, $signed(out_acc),
                                     $signed(out_q), $signed(gold[gbase + out_idx]), $signed(goldq[gbase + out_idx]));
            errors = errors + 1;
        end
        n_out = n_out + 1;
    end

    // ---- TSV traffic: beats, transferred bits that carry information, and toggles per link
    integer dn_beats = 0, up_beats = 0, kd_beats = 0, ku_beats = 0;
    reg [63:0] dn_bits = 0, up_bits = 0, kd_bits = 0, ku_bits = 0;   // 64-bit: a whole model's PROG > 2^31 bits
    integer dn_tog = 0, up_tog = 0, kd_tog = 0, ku_tog = 0;
    integer dn_plane = 0, dn_prog = 0, dn_read = 0;
    reg [127:0] dn_p = 0;
    reg [16*W_IN+1:0] up_p = 0;
    reg [289:0] kd_p = 0;
    reg [262:0] ku_p = 0;
    function integer popc(input [399:0] v);   // toggles are counted only with +define+TOGGLES (slow)
        integer q;
        begin
            popc = 0;
`ifdef TOGGLES
            for (q = 0; q < 400; q = q + 1) popc = popc + v[q];
`endif
        end
    endfunction
    always @(posedge clk) begin
        if (dn_v) begin
            dn_beats = dn_beats + 1; dn_tog = dn_tog + popc(dn_d ^ dn_p); dn_p = dn_d;
            case (dn_d[127:126])
                2'b01: begin dn_plane = dn_plane + 1; dn_bits = dn_bits + 57; end
                2'b10: begin dn_prog  = dn_prog + 1;  dn_bits = dn_bits + 125; end
                2'b11: begin dn_read  = dn_read + 1;  dn_bits = dn_bits + 34; end
                default: ;
            endcase
        end
        if (up_v) begin up_beats = up_beats + 1; up_tog = up_tog + popc(up_d ^ up_p); up_p = up_d; end
        if (kd_v) begin
            kd_beats = kd_beats + 1; kd_tog = kd_tog + popc(kd_d ^ kd_p); kd_p = kd_d;
            kd_bits = kd_bits + ((kd_d[289:288] == 2'b11) ? 98 : 290);
        end
        if (ku_v) begin ku_beats = ku_beats + 1; ku_tog = ku_tog + popc(ku_d ^ ku_p); ku_p = ku_d; ku_bits = ku_bits + 263; end
    end

    // ---- command execution
    reg [7:0]  op;
    integer    a1, a2, a3, a4, a5, a6, a7, a8, ncyc, t0, t_prog;
    integer    cyc_gemv = 0, cyc_kv = 0, cyc_attn = 0, cyc_load = 0, n_gemv = 0;
    task tick; begin @(posedge clk); #(`CLK_NS / 4.0); end endtask

    initial begin
        $readmemh(`WSEG, wseg);
        $readmemh(`CMDS, cmd);
        $readmemh(`VEC, vec);
        $readmemh(`GOLD, gold);
        $readmemh(`GOLDQ, goldq);
        $readmemh(`REALS, reals);
        repeat (3) @(posedge clk);
        #(`CLK_NS / 4.0) rst_n = 1'b1;
        tick;
        // ---------------- programming
        p_clear = 1; tick; p_clear = 0;
        t0 = $time;
        for (s = 0; s < `N_SEG; s = s + 1) begin
            {p_proj, p_t, p_u} = wseg[s][303:280];
            p_c = wseg[s][278:272]; p_g = wseg[s][265:264]; p_first = wseg[s][256]; p_w = wseg[s][255:0];
            p_valid = 1;
            while (p_ready !== 1'b1) tick;
            tick;
        end
        p_valid = 0;
        while (reram.n_prog != p_n_written) tick;
        repeat (4) tick;
        t_prog = ($time - t0) / `CLK_NS;
        $display("PROG segments=%0d written=%0d alloc=%0d xbar_alloc=%0d cycles=%0d", p_n_seg, p_n_written,
                 p_n_alloc, reram.n_alloc, t_prog);
        // ---------------- decode commands
        for (k = 0; k < `N_CMD; k = k + 1) begin
            op = cmd[k][159:152]; a1 = cmd[k][151:144]; a2 = cmd[k][143:128]; a3 = cmd[k][127:112];
            a4 = cmd[k][111:96]; a5 = cmd[k][95:88]; a6 = cmd[k][87:64]; a7 = cmd[k][63:40]; a8 = cmd[k][39:16];
            if (op == 8'd1) begin                                   // GEMV proj in_len out_len scale shift x gold
                t0 = $time;
                if (a6 == 24'hFFFFFF) begin                         // input = attention output, on-die copy
                    c_nch = a2 / 32; c_start = 1; tick; c_start = 0;
                    while (c_busy) tick;
                end else begin
                    for (i = 0; i < a2 / 32; i = i + 1) begin x_we = 1; x_waddr = i; x_wdata = vec[a6 + i]; tick; end
                    x_we = 0;
                end
                cyc_load = cyc_load + ($time - t0) / `CLK_NS;
                t0 = $time;
                gbase = a7;
                g_proj = a1; g_in_len = a2; g_out_len = a3; g_scale = a4; g_shift = a5; g_start = 1; tick; g_start = 0;
                while (g_busy) tick;
                ncyc = ($time - t0) / `CLK_NS;
                cyc_gemv = cyc_gemv + ncyc; n_gemv = n_gemv + 1;
                $display("GEMV proj=%0d in=%0d out=%0d cycles=%0d", a1, a2, a3, ncyc);
            end else if (op == 8'd2) begin                          // KV store: layer pos k v
                for (i = 0; i < `NKVH * `NCH; i = i + 1) begin
                    k_buf_we = 1; k_buf_sel = 0; k_buf_addr = i; k_buf_wdata = vec[a6 + i]; tick;
                    k_buf_sel = 1; k_buf_wdata = vec[a7 + i]; tick;
                end
                k_buf_we = 0;
                t0 = $time;
                k_layer = a1; k_pos = a2; k_st_start = 1; tick; k_st_start = 0;
                while (k_busy) tick;
                cyc_kv = cyc_kv + ($time - t0) / `CLK_NS;
            end else if (op == 8'd3) begin                          // attention: layer pos q gold_o qscale
                for (i = 0; i < `NQH * `NCH; i = i + 1) begin
                    k_buf_we = 1; k_buf_sel = 2; k_buf_addr = i; k_buf_wdata = vec[a6 + i]; tick;
                end
                k_buf_we = 0;
                t0 = $time;
                k_layer = a1; k_pos = a2; k_qscale = reals[a8]; k_at_start = 1; tick; k_at_start = 0;
                while (k_busy) tick;
                cyc_attn = cyc_attn + ($time - t0) / `CLK_NS;
                for (i = 0; i < `NQH * `NCH; i = i + 1) begin
                    k_o_raddr = i; #0.1;
                    for (s = 0; s < 32; s = s + 1) begin
                        att_bytes = att_bytes + 1;
                        if (k_o_rdata[8*s +: 8] !== vec[a7 + i][8*s +: 8]) begin
                            if (att_err < 8) $display("MISMATCH attention layer %0d pos %0d byte %0d: %0d want %0d",
                                                      a1, a2, i*32 + s, $signed(k_o_rdata[8*s +: 8]),
                                                      $signed(vec[a7 + i][8*s +: 8]));
                            att_err = att_err + 1;
                        end
                    end
                end
            end
        end
        repeat (8) tick;
        $display("STAT prog_cycles %0d", t_prog);
        $display("STAT gemv_cycles %0d", cyc_gemv);
        $display("STAT gemvs %0d", n_gemv);
        $display("STAT kv_store_cycles %0d", cyc_kv);
        $display("STAT attn_cycles %0d", cyc_attn);
        $display("STAT load_cycles %0d", cyc_load);
        $display("STAT planes %0d", n_planes);
        $display("STAT groups %0d", n_groups);
        $display("STAT array_passes %0d", reram.n_pass);
        $display("STAT conv_skipped %0d", reram.n_skip);
        for (i = 0; i < 8; i = i + 1) $display("STAT conv_code%0d %0d", i, reram.hist[i]);
        $display("STAT conv_over6 %0d", reram.n_over6);
        $display("STAT bound_errors %0d", reram.n_bound_err);
        $display("STAT lane_overflow %0d", reram.n_ovf);
        $display("STAT psums_sent %0d", reram.n_psums);
        $display("STAT arrays_alloc %0d", reram.n_alloc);
        $display("STAT dir_errors %0d", reram.n_dir_err);
        $display("STAT prog_packets %0d", reram.n_prog);
        $display("STAT dn_beats %0d", dn_beats);  $display("STAT dn_bits %0d", dn_bits);  $display("STAT dn_toggles %0d", dn_tog);
        $display("STAT dn_plane %0d", dn_plane);  $display("STAT dn_prog %0d", dn_prog);  $display("STAT dn_read %0d", dn_read);
        $display("STAT up_beats %0d", up_beats);  $display("STAT up_toggles %0d", up_tog);
        $display("STAT up_bits %0d", up_beats * 2 + reram.n_psums * W_IN);
        $display("STAT kd_beats %0d", kd_beats);  $display("STAT kd_bits %0d", kd_bits);  $display("STAT kd_toggles %0d", kd_tog);
        $display("STAT ku_beats %0d", ku_beats);  $display("STAT ku_bits %0d", ku_bits);  $display("STAT ku_toggles %0d", ku_tog);
        $display("STAT kv_wr_packets %0d", dram.n_kvwr);
        $display("STAT kv_bytes_read_attn %0d", dram.kv_bytes_rd);
        $display("STAT attn_bytes %0d", att_bytes);
        $display("STAT attn_mismatch %0d", att_err);
        $display("RESULT gemv_outputs=%0d errors=%0d attn_mismatch=%0d bound_errors=%0d overflow=%0d", n_out, errors,
                 att_err, reram.n_bound_err, reram.n_ovf);
        $finish;
    end
endmodule
