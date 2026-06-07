// Exp近似模块 — 查找表
// 输入范围: [-8, 0] (定点 Q8.8)
// 输出范围: [0, 1] (定点 Q8.8)

`include "flash_attn_params.vh"

module exp_approx #(
    parameter DW = DATA_WIDTH,
    parameter FW = FRAC_BITS
)(
    input  wire              clk,
    input  wire              rst_n,
    input  wire              valid_in,
    input  wire signed [DW-1:0] x_in,
    output reg               valid_out,
    output reg  [DW-1:0]     exp_out  // 无符号输出 (exp值总为正)
);

    // 查找表 (在综合时初始化)
    reg [DW-1:0] exp_lut [0:EXP_LUT_DEPTH-1];

    initial begin
        $readmemh("vectors/exp_lut.hex", exp_lut);
    end

    // 将输入映射到LUT地址
    // x范围[-8,0] 映射到 [0, 255]
    wire [7:0] lut_addr;
    wire [8:0] lut_addr_raw;
    wire signed [DW-1:0] x_clamped;

    assign x_clamped = (x_in < -16'sd2048) ? -16'sd2048 :
                       (x_in > 0) ? 0 : x_in;

    // 地址 = (x + 8.0) * 32 = (x_fixed + 2048) >> 3
    // x=0 produces 256 before saturation; clamp it to the final LUT entry.
    assign lut_addr_raw = (x_clamped + 16'sd2048) >> 3;
    assign lut_addr = (lut_addr_raw > 9'd255) ? 8'd255 : lut_addr_raw[7:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            exp_out   <= 0;
            valid_out <= 0;
        end else begin
            valid_out <= valid_in;
            exp_out   <= exp_lut[lut_addr];
        end
    end

endmodule
