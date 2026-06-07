// 双端口SRAM Wrapper
// 用于存储Q/K/V分块数据

`include "flash_attn_params.vh"

module sram_dp #(
    parameter DEPTH = BLOCK_SIZE * D_HEAD,
    parameter DW    = DATA_WIDTH,
    parameter AW    = $clog2(DEPTH)
)(
    input  wire          clk,
    // Port A (写)
    input  wire          wen_a,
    input  wire [AW-1:0] addr_a,
    input  wire [DW-1:0] din_a,
    // Port B (读)
    input  wire          ren_b,
    input  wire [AW-1:0] addr_b,
    output reg  [DW-1:0] dout_b
);

    reg [DW-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (wen_a)
            mem[addr_a] <= din_a;
    end

    always @(posedge clk) begin
        if (ren_b)
            dout_b <= mem[addr_b];
    end

endmodule
