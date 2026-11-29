// Testbench for bitplane_sched: streams real int8 activation row groups, checks every group's width and pass count
// against the Python golden model, and checks EXACTNESS: the emitted planes, weighted 2^b (or -2^b on the sign plane),
// must rebuild every input value. The OU sequencer takes a plane every cycle (full throughput). Dumps a VCD of the
// device for power. Works on the RTL and on the routed gate netlist.
`timescale 1ns/1ps
`ifndef CLK_NS
`define CLK_NS 5.0
`endif
module tb;
    localparam K = 32;
    reg clk = 1'b0, rst_n = 1'b0;
    reg in_valid = 1'b0, pl_ready = 1'b1;
    reg [K*8-1:0] in_x = 0;
    wire in_ready, grp_valid, pl_valid, pl_neg, pl_last;
    wire [3:0] grp_width, grp_npass;
    wire [K-1:0] pl_bits;
    wire [2:0] pl_idx;

    bitplane_sched dut (.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_x(in_x), .in_ready(in_ready),
                        .grp_valid(grp_valid), .grp_width(grp_width), .grp_npass(grp_npass), .pl_ready(pl_ready),
                        .pl_valid(pl_valid), .pl_bits(pl_bits), .pl_idx(pl_idx), .pl_neg(pl_neg), .pl_last(pl_last));

    always #(`CLK_NS / 2.0) clk = ~clk;

    reg [K*8-1:0] x_mem [0:`N_GRP-1];
    reg [7:0]     gold  [0:`N_GRP-1];      // {width, npass}
    integer g, i, n_grp = 0, n_pl = 0, e = 0, cnt = 0, errors = 0, done = 0;
    integer recon [0:K-1];
    real t0, t1;

    task next_e;                            // next group that has passes
        begin
            while (e < `N_GRP && gold[e][3:0] == 4'd0) e = e + 1;
        end
    endtask

    initial begin
        $readmemh(`STIM_X, x_mem);
        $readmemh(`GOLD, gold);
        for (i = 0; i < K; i = i + 1) recon[i] = 0;
        next_e;
        repeat (3) @(posedge clk);
        #(`CLK_NS / 4.0) rst_n = 1'b1;
        repeat (2) @(posedge clk);
        t0 = $realtime;
`ifdef VCD
        $dumpfile(`VCD);
        $dumpvars(0, dut);
`endif
        g = 0;
        while (g < `N_GRP) begin
            @(negedge clk);
            in_valid = 1'b1; in_x = x_mem[g];
            #(`CLK_NS / 4.0);
            if (in_ready === 1'b1) g = g + 1;     // accepted at the next rising edge
        end
        @(negedge clk) in_valid = 1'b0;
        while (pl_valid === 1'b1) @(negedge clk);
        repeat (4) @(posedge clk);
        t1 = $realtime;
`ifdef VCD
        $dumpoff;
`endif
        if (n_grp != `N_GRP || e != `N_GRP) errors = errors + 1;
        $display("WINDOW_NS %0.3f", t1 - t0);
        $display("RESULT outputs=%0d errors=%0d beats=%0d", n_grp, errors, n_pl);
        $finish;
    end

    always @(posedge clk) if (rst_n) begin
        if (grp_valid === 1'b1) begin
            if ({grp_width, grp_npass} !== gold[n_grp]) begin
                if (errors < 5) $display("MISMATCH group %0d: width %0d npass %0d (want %0d %0d)", n_grp, grp_width,
                                         grp_npass, gold[n_grp][7:4], gold[n_grp][3:0]);
                errors = errors + 1;
            end
            n_grp = n_grp + 1;
        end
        if (pl_valid === 1'b1 && pl_ready) begin
            n_pl = n_pl + 1;
            cnt = cnt + 1;
            for (i = 0; i < K; i = i + 1)
                if (pl_bits[i]) recon[i] = recon[i] + (pl_neg ? -(1 << pl_idx) : (1 << pl_idx));
            if (cnt == gold[e][3:0]) begin
                if (pl_last !== 1'b1) errors = errors + 1;
                for (i = 0; i < K; i = i + 1) begin
                    if (recon[i] != $signed(x_mem[e][i*8 +: 8])) begin
                        if (errors < 5) $display("MISMATCH group %0d input %0d: rebuilt %0d, want %0d", e, i, recon[i],
                                                 $signed(x_mem[e][i*8 +: 8]));
                        errors = errors + 1;
                    end
                    recon[i] = 0;
                end
                cnt = 0;
                e = e + 1;
                next_e;
            end else if (pl_last === 1'b1) begin
                if (errors < 5) $display("MISMATCH group %0d: last plane after %0d passes", e, cnt);
                errors = errors + 1;
            end
        end
    end
endmodule
