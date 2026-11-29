// Behavioral model of the DRAM dies holding the KV cache, with attention computed next to the banks (as in AttAcc;
// its timing and energy come from the separate Ramulator/AttAcc runs in sim/dram). Function only:
//   KV_WR: store one 32-byte chunk of K or V at (layer, KV head, position)
//   Q:     store one chunk of the query
//   GO:    for every query head h (KV head h / group, grouped-query attention), over positions 0..pos:
//            s_p = (q . k_p) * q_scale * k_scale / sqrt(head_dim)       (integer dot product, then IEEE double)
//            softmax over p (max-subtracted exp), o_d = sum_p prob_p * v_pd * v_scale
//            o_q = clip(floor(o_d / o_scale + 0.5), -127, 127)
//          in exactly this order (the Python reference repeats it operation by operation), then send o back.
// Per-layer static K, V and output scales are loaded from CFG (IEEE double bits: kscale, vscale, oscale per layer).
`timescale 1ns/1ps
module dram_die #(
    parameter NL   = 2,
    parameter NKVH = 3,
    parameter NQH  = 9,
    parameter HD   = 64,
    parameter PMAX = 16
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          kd_tsv_valid,
    input  wire [289:0]  kd_tsv_data,
    output wire          kd_tsv_credit,
    output wire          ku_tsv_valid,
    output wire [262:0]  ku_tsv_data,
    input  wire          ku_tsv_credit
);
    wire         dv;
    wire [289:0] pk;
    tsv_rx #(.W(290)) rx (.clk(clk), .rst_n(rst_n), .tsv_valid(kd_tsv_valid), .tsv_data(kd_tsv_data),
                          .tsv_credit(kd_tsv_credit), .out_valid(dv), .out_data(pk), .out_ready(1'b1));
    reg          uv;
    reg  [262:0] ub;
    wire         ur;
    tsv_tx #(.W(263)) tx (.clk(clk), .rst_n(rst_n), .in_valid(uv), .in_data(ub), .in_ready(ur),
                          .tsv_valid(ku_tsv_valid), .tsv_data(ku_tsv_data), .tsv_credit(ku_tsv_credit));

    reg signed [7:0] km [0:NL*NKVH*PMAX*HD-1];
    reg signed [7:0] vm [0:NL*NKVH*PMAX*HD-1];
    reg signed [7:0] qm [0:NQH*HD-1];
    reg signed [7:0] om [0:NQH*HD-1];
    reg [63:0] cfg [0:3*NL-1];
    real ks [0:NL-1], vs [0:NL-1], os [0:NL-1];
    real sc [0:PMAX-1], e [0:PMAX-1];
    real qs, m, den, acc, x;
    integer i, l, h, kh, p, d, si, xi, pos, ch, base, n_kvwr = 0, n_q = 0, n_go = 0, n_out = 0;
    integer kv_bytes_rd = 0;
    initial begin
        $readmemh(`DRAM_CFG, cfg);
        for (l = 0; l < NL; l = l + 1) begin
            ks[l] = $bitstoreal(cfg[3*l]); vs[l] = $bitstoreal(cfg[3*l+1]); os[l] = $bitstoreal(cfg[3*l+2]);
        end
    end
    function integer kidx(input integer l, input integer h, input integer p, input integer d);
        kidx = ((l*NKVH + h)*PMAX + p)*HD + d;
    endfunction

    integer rb, nrb;                          // readout beat
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            uv <= 1'b0; ub <= 0;
        end else begin
            if (uv && ur) begin
                rb = rb + 1;
                n_out = n_out + 1;
                if (rb == nrb) uv <= 1'b0;
                else begin
                    h = rb / (HD/32); ch = rb % (HD/32);
                    for (i = 0; i < 32; i = i + 1) ub[8*i +: 8] <= om[h*HD + ch*32 + i];
                    ub[262:256] <= {h[3:0], ch[2:0]};
                end
            end
            if (dv) begin
                l = pk[286:279]; h = pk[278:275]; pos = pk[274:259]; ch = pk[258:256];
                case (pk[289:288])
                    2'b01: begin                                        // KV_WR
                        for (i = 0; i < 32; i = i + 1)
                            if (pk[287]) vm[kidx(l, h, pos, ch*32 + i)] = pk[8*i +: 8];
                            else         km[kidx(l, h, pos, ch*32 + i)] = pk[8*i +: 8];
                        n_kvwr = n_kvwr + 1;
                    end
                    2'b10: begin                                        // Q
                        for (i = 0; i < 32; i = i + 1) qm[h*HD + ch*32 + i] = pk[8*i +: 8];
                        n_q = n_q + 1;
                    end
                    2'b11: begin                                        // GO: attention
                        n_go = n_go + 1;
                        qs = $bitstoreal(pk[63:0]);
                        for (h = 0; h < NQH; h = h + 1) begin
                            kh = h / (NQH / NKVH);
                            m = -1.0e300;
                            for (p = 0; p <= pos; p = p + 1) begin
                                si = 0;
                                for (d = 0; d < HD; d = d + 1) si = si + qm[h*HD + d] * km[kidx(l, kh, p, d)];
                                sc[p] = si * qs * ks[l] / `ATT_DIV;
                                if (sc[p] > m) m = sc[p];
                            end
                            den = 0.0;
                            for (p = 0; p <= pos; p = p + 1) begin e[p] = $exp(sc[p] - m); den = den + e[p]; end
                            for (d = 0; d < HD; d = d + 1) begin
                                acc = 0.0;
                                for (p = 0; p <= pos; p = p + 1) acc = acc + (e[p] / den) * (vm[kidx(l, kh, p, d)] * vs[l]);
                                x = $floor(acc / os[l] + 0.5);
                                xi = (x > 127.0) ? 127 : (x < -127.0) ? -127 : $rtoi(x);
                                om[h*HD + d] = xi;
                            end
                        end
                        kv_bytes_rd = kv_bytes_rd + 2 * NKVH * (pos + 1) * HD;
                        rb = 0; nrb = NQH * (HD/32);
                        for (i = 0; i < 32; i = i + 1) ub[8*i +: 8] <= om[i];
                        ub[262:256] <= 7'd0;
                        uv <= 1'b1;
                    end
                    default: ;
                endcase
            end
        end
    end
endmodule
