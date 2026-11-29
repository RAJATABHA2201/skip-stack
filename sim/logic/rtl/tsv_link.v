// TSV link between two dies of the SkipStack stack (logic die <-> ReRAM crossbar die, logic die <-> DRAM die).
//
//   tsv_tx (sending die)  --tsv_valid, tsv_data[W]-->  tsv_rx (receiving die)
//                         <-------tsv_credit---------
// One beat of W bits per cycle over W + 1 data/valid TSVs, plus one credit TSV back. Both ends are registered (one
// cycle of flight each way). Credit flow control: the receiver has a DEPTH-entry FIFO and returns one credit per
// beat it hands on, so the sender never overruns it; DEPTH >= 4 keeps one beat per cycle. tsv_data holds its value
// when no beat is sent, so idle TSVs do not toggle (the testbench counts beats and toggles per link for energy).
module tsv_tx #(
    parameter W     = 128,
    parameter DEPTH = 4
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         in_valid,
    input  wire [W-1:0] in_data,
    output wire         in_ready,
    output reg          tsv_valid,
    output reg  [W-1:0] tsv_data,
    input  wire         tsv_credit
);
    reg [3:0] cred;
    wire      send = in_valid && in_ready;
    assign in_ready = cred != 4'd0;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cred <= DEPTH; tsv_valid <= 1'b0; tsv_data <= {W{1'b0}};
        end else begin
            tsv_valid <= send;
            if (send) tsv_data <= in_data;
            cred <= cred - {3'd0, send} + {3'd0, tsv_credit};
        end
    end
endmodule

module tsv_rx #(
    parameter W     = 128,
    parameter DEPTH = 4
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         tsv_valid,
    input  wire [W-1:0] tsv_data,
    output reg          tsv_credit,
    output wire         out_valid,
    output wire [W-1:0] out_data,
    input  wire         out_ready
);
    localparam AW = $clog2(DEPTH);
    reg [W-1:0] mem [0:DEPTH-1];
    reg [AW-1:0] wp, rp;
    reg [AW:0]   cnt;
    wire pop = out_valid && out_ready;
    assign out_valid = cnt != 0;
    assign out_data  = mem[rp];
    always @(posedge clk) if (tsv_valid) mem[wp] <= tsv_data;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wp <= 0; rp <= 0; cnt <= 0; tsv_credit <= 1'b0;
        end else begin
            if (tsv_valid) wp <= wp + 1'b1;
            if (pop) rp <= rp + 1'b1;
            cnt <= cnt + {{AW{1'b0}}, tsv_valid} - {{AW{1'b0}}, pop};
            tsv_credit <= pop;
        end
    end
endmodule
