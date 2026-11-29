// Logic-die input bit-plane scheduler (SkipStack logic die, block L2).
//
// One instance serves one OU row group: K int8 activations that drive the same K wordlines of every array holding
// these input rows. Instead of the fixed 8 bit-serial passes (two's complement, plane 7 negative), it schedules only
// the passes the group needs, exactly:
//   width   w = the group's two's-complement width (bits for its [min, max]); planes w..7 only repeat the sign bit, so
//           plane w-1 becomes the sign plane with weight -2^(w-1)
//   skip    planes below w whose bit is 0 in all K inputs (the sign plane is empty when no input is negative)
// The detection is combinational on the accepted group:
//   orx = OR of the K inputs (plane b non-empty <=> orx[b]);  orm = OR of (x XOR sign(x)) (magnitude-like, 7 bits)
//   w   = (index of orm's top set bit) + 2, or 1 if orm == 0 and some input is -1, or 0 if all inputs are 0
//   mask = orx & (2^w - 1): the planes to drive
// Then one plane per cycle (when the OU sequencer takes it), lowest first: the K wordline enables, the shift b and
// whether it is the sign plane. A new group is accepted when the last plane of the current one is taken.
module bitplane_sched #(
    parameter K = 32
) (
    input  wire           clk,
    input  wire           rst_n,
    input  wire           in_valid,
    input  wire [K*8-1:0] in_x,       // K int8 activations, input 0 in the low byte
    output wire           in_ready,
    output reg            grp_valid,  // one cycle after a group is accepted: its width and pass count
    output reg  [3:0]     grp_width,
    output reg  [3:0]     grp_npass,
    input  wire           pl_ready,   // the OU sequencer takes the current plane
    output wire           pl_valid,
    output wire [K-1:0]   pl_bits,    // wordline enables of this pass
    output wire [2:0]     pl_idx,     // shift b
    output wire           pl_neg,     // sign plane: weight -2^b
    output wire           pl_last     // last pass of this group
);
    // ---- detection (combinational on the incoming group)
    reg [7:0] orx, orm;
    integer i;
    always @* begin
        orx = 8'd0;
        orm = 8'd0;
        for (i = 0; i < K; i = i + 1) begin
            orx = orx | in_x[i*8 +: 8];
            orm = orm | (in_x[i*8 +: 8] ^ {8{in_x[i*8+7]}});
        end
    end
    reg [3:0] w;
    always @* begin
        casez (orm[6:0])
            7'b1??????: w = 4'd8;
            7'b01?????: w = 4'd7;
            7'b001????: w = 4'd6;
            7'b0001???: w = 4'd5;
            7'b00001??: w = 4'd4;
            7'b000001?: w = 4'd3;
            7'b0000001: w = 4'd2;
            default:    w = orx[7] ? 4'd1 : 4'd0;
        endcase
    end
    wire [8:0] lowmask = (9'd1 << w) - 9'd1;
    wire [7:0] mask = orx & lowmask[7:0];
    wire [3:0] npass = mask[0] + mask[1] + mask[2] + mask[3] + mask[4] + mask[5] + mask[6] + mask[7];

    // ---- emission
    reg [K*8-1:0] xr;
    reg [7:0]     rem;                // planes still to drive
    reg [3:0]     wr;
    reg [2:0]     b;
    always @* begin
        casez (rem)
            8'b???????1: b = 3'd0;
            8'b??????10: b = 3'd1;
            8'b?????100: b = 3'd2;
            8'b????1000: b = 3'd3;
            8'b???10000: b = 3'd4;
            8'b??100000: b = 3'd5;
            8'b?1000000: b = 3'd6;
            default:     b = 3'd7;
        endcase
    end
    genvar g;
    generate
        for (g = 0; g < K; g = g + 1) begin : wl
            assign pl_bits[g] = xr[g*8 + b];
        end
    endgenerate
    assign pl_valid = rem != 8'd0;
    assign pl_idx   = b;
    assign pl_neg   = ({1'b0, b} == wr - 4'd1);
    assign pl_last  = (rem & (rem - 8'd1)) == 8'd0;
    assign in_ready = !pl_valid || (pl_ready && pl_last);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            xr <= 0; rem <= 8'd0; wr <= 4'd0;
            grp_valid <= 1'b0; grp_width <= 4'd0; grp_npass <= 4'd0;
        end else begin
            grp_valid <= 1'b0;
            if (pl_valid && pl_ready) rem <= rem & (rem - 8'd1);
            if (in_valid && in_ready) begin
                xr <= in_x; rem <= mask; wr <= w;
                grp_valid <= 1'b1; grp_width <= w; grp_npass <= npass;
            end
        end
    end
endmodule
