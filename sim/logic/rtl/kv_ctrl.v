// Logic-die KV-cache controller (SkipStack logic die). Moves the KV cache between the logic die and the DRAM dies
// over the KV TSV link; attention itself runs next to the DRAM banks.
//   STORE (every token, every layer): the new token's K and V (int8, one head = NCH 32-byte chunks) are written to
//          the DRAM dies at (layer, KV head, position) -- one KV_WR packet per chunk, K and V interleaved.
//   ATTN:  the query (all query heads) goes down as Q packets, then GO (layer, position, query scale); the DRAM-die
//          attention units read K and V of positions 0..pos in place and send back the attention output (int8), one
//          chunk per beat, into the output buffer, which feeds the o_proj GEMV.
// KV down packet (290 bits): [289:288] op (01 KV_WR, 10 Q, 11 GO) [287] 0 = K, 1 = V [286:279] layer [278:275] head
//                            (GO: query heads) [274:259] position [258:256] chunk (GO: chunks per head) [255:0] data
//                            (32 bytes, element j of the chunk in byte j; GO: [63:0] = query scale, IEEE double)
// KV up beat (263 bits): [262:259] head [258:256] chunk [255:0] data
module kv_ctrl #(
    parameter KCH = 16,           // K (and V) buffer, 32-byte chunks
    parameter QCH = 32            // Q and output buffers, 32-byte chunks
) (
    input  wire          clk,
    input  wire          rst_n,
    input  wire          buf_we,
    input  wire [1:0]    buf_sel,     // 0 K, 1 V, 2 Q
    input  wire [7:0]    buf_addr,
    input  wire [255:0]  buf_wdata,
    input  wire [7:0]    o_raddr,
    output wire [255:0]  o_rdata,
    input  wire          st_start,
    input  wire          at_start,
    input  wire [7:0]    layer,
    input  wire [15:0]   pos,
    input  wire [3:0]    n_kvh,
    input  wire [3:0]    n_qh,
    input  wire [2:0]    n_ch,
    input  wire [63:0]   qscale,
    output wire          busy,
    output reg           dn_valid,
    output reg  [289:0]  dn_pkt,
    input  wire          dn_ready,
    input  wire          up_valid,
    input  wire [262:0]  up_beat,
    output wire          up_ready
);
    reg [KCH*256-1:0] kb, vb;
    reg [QCH*256-1:0] qb, ob;
    assign o_rdata = ob[o_raddr*256 +: 256];

    localparam IDLE = 3'd0, ST = 3'd1, AQ = 3'd2, AGO = 3'd3, ARX = 3'd4;
    reg [2:0]  state;
    reg [7:0]  layer_r;
    reg [15:0] pos_r;
    reg [3:0]  nkvh_r, nqh_r, h;
    reg [2:0]  nch_r, ch;
    reg        kv;                 // STORE: 0 = sending K, 1 = sending V
    reg [7:0]  ci, ri;             // chunk index (send), receive index
    reg [63:0] qs_r;
    assign busy = state != IDLE;
    assign up_ready = state == ARX;

    always @* begin
        dn_valid = 1'b0; dn_pkt = 290'd0;
        case (state)
            ST:  begin dn_valid = 1'b1;
                       dn_pkt = {2'b01, kv, layer_r, h, pos_r, ch, kv ? vb[ci*256 +: 256] : kb[ci*256 +: 256]}; end
            AQ:  begin dn_valid = 1'b1; dn_pkt = {2'b10, 1'b0, layer_r, h, pos_r, ch, qb[ci*256 +: 256]}; end
            AGO: begin dn_valid = 1'b1; dn_pkt = {2'b11, 1'b0, layer_r, nqh_r, pos_r, nch_r, 192'd0, qs_r}; end
            default: ;
        endcase
    end

    always @(posedge clk) begin
        if (buf_we && buf_sel == 2'd0) kb[buf_addr*256 +: 256] <= buf_wdata;
        if (buf_we && buf_sel == 2'd1) vb[buf_addr*256 +: 256] <= buf_wdata;
        if (buf_we && buf_sel == 2'd2) qb[buf_addr*256 +: 256] <= buf_wdata;
        if (state == ARX && up_valid) ob[ri*256 +: 256] <= up_beat[255:0];
    end

    // next (head, chunk) after the current one
    wire       last_ch = ch == nch_r - 1'b1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE; layer_r <= 0; pos_r <= 0; nkvh_r <= 0; nqh_r <= 0; nch_r <= 0; h <= 0; ch <= 0; kv <= 0;
            ci <= 0; ri <= 0; qs_r <= 0;
        end else case (state)
            IDLE: begin
                layer_r <= layer; pos_r <= pos; nkvh_r <= n_kvh; nqh_r <= n_qh; nch_r <= n_ch; qs_r <= qscale;
                h <= 0; ch <= 0; kv <= 0; ci <= 0; ri <= 0;
                if (st_start) state <= ST;
                else if (at_start) state <= AQ;
            end
            ST: if (dn_ready) begin
                kv <= ~kv;
                if (kv) begin                               // V of this chunk sent: next chunk
                    ci <= ci + 1'b1;
                    ch <= last_ch ? 3'd0 : ch + 1'b1;
                    if (last_ch) h <= h + 1'b1;
                    if (last_ch && h == nkvh_r - 1'b1) state <= IDLE;
                end
            end
            AQ: if (dn_ready) begin
                ci <= ci + 1'b1;
                ch <= last_ch ? 3'd0 : ch + 1'b1;
                if (last_ch) h <= h + 1'b1;
                if (last_ch && h == nqh_r - 1'b1) state <= AGO;
            end
            AGO: if (dn_ready) state <= ARX;
            ARX: if (up_valid) begin
                ri <= ri + 1'b1;
                if (ri == nqh_r * nch_r - 1'b1) state <= IDLE;
            end
            default: state <= IDLE;
        endcase
    end
endmodule
