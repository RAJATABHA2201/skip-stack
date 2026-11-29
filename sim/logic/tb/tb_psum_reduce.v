// Testbench for psum_reduce: streams beats from hex files, checks every output bit-exactly against the Python golden
// model, and dumps a VCD of the device for power analysis. Works on the RTL and on the routed gate netlist.
`timescale 1ns/1ps
`ifndef CLK_NS
`define CLK_NS 4.0
`endif
module tb;
    localparam LANES = 16, W_IN = 22;
    reg clk = 1'b0, rst_n = 1'b0;
    reg in_valid = 1'b0, in_first = 1'b0, in_last = 1'b0;
    reg [LANES*W_IN-1:0] in_psum = 0;
    reg [15:0] scale;
    reg [4:0] shift;
    wire out_valid;
    wire [7:0] out_q;
    wire [31:0] out_acc;

    psum_reduce dut (.clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_first(in_first), .in_last(in_last),
                     .in_psum(in_psum), .scale(scale), .shift(shift),
                     .out_valid(out_valid), .out_q(out_q), .out_acc(out_acc));

    always #(`CLK_NS / 2.0) clk = ~clk;

    reg [LANES*W_IN-1:0] psum_mem [0:`N_BEATS-1];
    reg [1:0]            flag_mem [0:`N_BEATS-1];
    reg [7:0]            q_mem    [0:`N_OUT-1];
    reg [31:0]           acc_mem  [0:`N_OUT-1];
    reg [20:0]           cfg_mem  [0:0];
    integer b, n_out = 0, errors = 0;

    initial begin
        $readmemh(`STIM_PSUM, psum_mem);
        $readmemh(`STIM_FLAGS, flag_mem);
        $readmemh(`GOLD_Q, q_mem);
        $readmemh(`GOLD_ACC, acc_mem);
        $readmemh(`CFG, cfg_mem);
        {scale, shift} = cfg_mem[0];
        repeat (3) @(posedge clk);
        #(`CLK_NS / 4.0) rst_n = 1'b1;
        repeat (2) @(posedge clk);
`ifdef VCD
        $dumpfile(`VCD);
        $dumpvars(0, dut);
`endif
        for (b = 0; b < `N_BEATS; b = b + 1) begin
            @(negedge clk);
            in_valid = 1'b1; in_psum = psum_mem[b]; {in_first, in_last} = flag_mem[b];
        end
        @(negedge clk) in_valid = 1'b0;
        repeat (8) @(posedge clk);
`ifdef VCD
        $dumpoff;
`endif
        $display("RESULT outputs=%0d errors=%0d beats=%0d", n_out, errors, `N_BEATS);
        $finish;
    end

    always @(posedge clk) if (rst_n && out_valid === 1'b1) begin
        if (out_q !== q_mem[n_out] || out_acc !== acc_mem[n_out]) begin
            if (errors < 5) $display("MISMATCH out %0d: q=%0d (want %0d) acc=%0d (want %0d)",
                                     n_out, $signed(out_q), $signed(q_mem[n_out]), $signed(out_acc), $signed(acc_mem[n_out]));
            errors = errors + 1;
        end
        n_out = n_out + 1;
    end
endmodule
