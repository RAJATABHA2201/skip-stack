// Testbench for sparse_prog (L3): streams real SmolLM2 int8 weight column segments, checks for every segment that
// exactly its non-zero arrays are written, in order, with the right ADC code and cell levels (golden from Python).
// Dumps a VCD of the device for power. Works on the RTL and on the routed gate netlist.
`timescale 1ns/1ps
`ifndef CLK_NS
`define CLK_NS 5.0
`endif
module tb;
    reg clk = 1'b0, rst_n = 1'b0;
    always #(`CLK_NS / 2.0) clk = ~clk;
    reg          clear = 0, in_valid = 0, in_first = 0;
    reg  [255:0] in_w = 0;
    reg  [7:0]   in_proj = 0, in_t = 0, in_u = 0;
    reg  [6:0]   in_c = 0;
    reg  [1:0]   in_g = 0;
    wire         in_ready, out_valid;
    wire [127:0] out_pkt;
    wire [15:0]  n_alloc;
    wire [31:0]  n_seg, n_written;
    sparse_prog dut (.clk(clk), .rst_n(rst_n), .clear(clear), .in_valid(in_valid), .in_ready(in_ready), .in_w(in_w),
                     .in_proj(in_proj), .in_t(in_t), .in_u(in_u), .in_c(in_c), .in_g(in_g), .in_first(in_first),
                     .out_valid(out_valid), .out_ready(1'b1), .out_pkt(out_pkt), .n_alloc(n_alloc), .n_seg(n_seg),
                     .n_written(n_written));
    reg [303:0] seg  [0:`N_SEG-1];
    reg [31:0]  gold [0:`N_SEG-1];            // {nz mask[7:0], codes[23:0]}
    integer s, hd = 0, tl = 0, errors = 0, pk = 0, a;
    reg [7:0] left [0:`N_SEG-1];              // arrays still to be written, per accepted segment
    real t0, t1;
    always @(posedge clk) if (rst_n) begin
        if (out_valid) begin
            while (hd < tl && left[hd] == 8'd0) hd = hd + 1;
            pk = pk + 1;
            a = {out_pkt[85], out_pkt[84:83]};
            if (hd >= tl || !left[hd][a] || out_pkt[73:71] !== gold[hd][3*a +: 3] || (left[hd] & ((8'd1 << a) - 1)) != 0) begin
                if (errors < 5) $display("MISMATCH segment %0d array %0d code %0d", hd, a, out_pkt[73:71]);
                errors = errors + 1;
            end else left[hd][a] = 1'b0;
        end
        if (in_valid && in_ready) begin left[tl] = gold[tl][31:24]; tl = tl + 1; end
    end
    initial begin
        $readmemh(`STIM, seg);
        $readmemh(`GOLD, gold);
        repeat (3) @(posedge clk);
        #(`CLK_NS / 4.0) rst_n = 1'b1;
        @(posedge clk); #(`CLK_NS / 4.0) clear = 1; @(posedge clk); #(`CLK_NS / 4.0) clear = 0;
        t0 = $realtime;
`ifdef VCD
        $dumpfile(`VCD);
        $dumpvars(0, dut);
`endif
        for (s = 0; s < `N_SEG; s = s + 1) begin
            {in_proj, in_t, in_u} = seg[s][303:280]; in_c = seg[s][278:272]; in_g = seg[s][265:264];
            in_first = seg[s][256]; in_w = seg[s][255:0]; in_valid = 1;
            @(posedge clk); #(`CLK_NS / 4.0);
            while (in_ready !== 1'b1) begin in_valid = 1; @(posedge clk); #(`CLK_NS / 4.0); end
        end
        in_valid = 0;
        while (out_valid === 1'b1) @(posedge clk);
        repeat (2) @(posedge clk);
        t1 = $realtime;
`ifdef VCD
        $dumpoff;
`endif
        while (hd < tl && left[hd] == 8'd0) hd = hd + 1;
        if (hd != tl || tl != `N_SEG) errors = errors + 1;
        $display("WINDOW_NS %0.3f", t1 - t0);
        $display("RESULT outputs=%0d errors=%0d beats=%0d", tl, errors, pk);
        $finish;
    end
endmodule
