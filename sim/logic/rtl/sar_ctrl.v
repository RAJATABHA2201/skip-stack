// SAR ADC control logic, the same logic as the transistor-level SAR in sim/sky130/tb_adc.py (sar_logic):
//   ts          start flag: set by reset, cleared at the first clock edge           (dfstp in the transistor version)
//   t[0..N]     token chain: t[i] is high while bit i is under trial; t[N] = done  (dfrtp)
//   b[0..N-1]   bit registers, b[0] = MSB: set when the bit's trial starts, then keep the comparator decision
//               b[i] <= before_i | (t[i] ? comp : b[i]),  before_0 = ts, before_i = t[i-1]   (mux2 + or2 + dfrtp)
// Every flip-flop is clocked every cycle (no clock gating), as in the transistor version. One conversion =
// 1 reset cycle + N trials + 1 capture edge.
module sar_ctrl #(parameter N = 6) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         comp,
    output reg  [N-1:0] b,
    output wire         done
);
    reg         ts;
    reg [N:0]   t;
    integer     i;
    assign done = t[N];
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ts <= 1'b1;
            t  <= {(N+1){1'b0}};
            b  <= {N{1'b0}};
        end else begin
            ts   <= 1'b0;
            t[0] <= ts;
            for (i = 1; i <= N; i = i + 1) t[i] <= t[i-1];
            b[0] <= ts | (t[0] ? comp : b[0]);
            for (i = 1; i < N; i = i + 1) b[i] <= t[i-1] | (t[i] ? comp : b[i]);
        end
    end
endmodule
