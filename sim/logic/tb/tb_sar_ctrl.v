// Testbench for sar_ctrl: the conversion schedule of sim/sky130/tb_adc.py (B + 2 clock cycles per conversion, reset low
// for the first 0.75 cycle, the comparator decision for bit k set half a cycle before edge k + 2). Checks that every
// conversion ends with b == the comparator decisions, and dumps a VCD for power. Works on RTL and gate netlists.
`timescale 1ns/1ps
module tb;
    localparam N = 6;
    reg clk = 1'b0, rst_n = 1'b1, comp = 1'b0;
    wire [N-1:0] b;
    wire done;
    sar_ctrl dut (.clk(clk), .rst_n(rst_n), .comp(comp), .b(b), .done(done));

    reg [N-1:0] dec [0:`N_CONV-1];
    integer m, k, errors = 0;
    real T = `CLK_NS, t0;

    initial begin
        #(T) forever begin clk = 1'b1; #(T / 2.0); clk = 1'b0; #(T / 2.0); end   // rising edges at T, 2T, ...
    end
    initial begin
        $readmemh(`DEC, dec);
`ifdef VCD
        $dumpfile(`VCD);
        $dumpvars(0, dut);
`endif
        for (m = 0; m < `N_CONV; m = m + 1) begin
            t0 = m * (N + 2) * T;
            #(t0 + 0.05 - $realtime) rst_n = 1'b0;
            #(0.75 * T - 0.05) rst_n = 1'b1;
            for (k = 0; k < N; k = k + 1) begin
                #(t0 + (k + 1.5) * T - $realtime) comp = dec[m][N-1-k];    // decision for bit k (b[0] = MSB)
            end
            #(t0 + (N + 1.75) * T - $realtime);
            // b[k] must equal the decision for bit k, i.e. dec[m][N-1-k] (N = 6 spelled out)
            if (b !== {dec[m][0], dec[m][1], dec[m][2], dec[m][3], dec[m][4], dec[m][5]}) begin
                if (errors < 5) $display("MISMATCH conv %0d: b=%b want %b", m, b, dec[m]);
                errors = errors + 1;
            end
        end
        #((N + 2) * T * `N_CONV - $realtime + 0.2 * T);
`ifdef VCD
        $dumpoff;
`endif
        $display("RESULT outputs=%0d errors=%0d beats=%0d", `N_CONV, errors, `N_CONV * (N + 2));
        $finish;
    end
endmodule
