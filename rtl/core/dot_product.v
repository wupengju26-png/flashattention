// 向量点积单元
// 计算两个 D_HEAD 维向量的内积 (流水线化)

`include "flash_attn_params.vh"

module dot_product #(
    parameter VEC_LEN = D_HEAD,
    parameter DW      = DATA_WIDTH
)(
    input  wire                clk,
    input  wire                rst_n,
    input  wire                valid_in,
    input  wire [VEC_LEN*DW-1:0] vec_a,  // 向量A (打包)
    input  wire [VEC_LEN*DW-1:0] vec_b,  // 向量B (打包)
    output reg                 valid_out,
    output reg  signed [ACC_WIDTH-1:0] result
);

    // 乘法结果
    wire signed [2*DW-1:0] products [0:VEC_LEN-1];

    genvar i;
    generate
        for (i = 0; i < VEC_LEN; i = i + 1) begin : mult_stage
            wire signed [DW-1:0] a = vec_a[(i+1)*DW-1 -: DW];
            wire signed [DW-1:0] b = vec_b[(i+1)*DW-1 -: DW];
            assign products[i] = a * b;
        end
    endgenerate

    // 加法树 (组合逻辑, 可根据时序要求插入流水线)
    integer j;
    reg signed [ACC_WIDTH-1:0] sum;

    always @(*) begin
        sum = 0;
        for (j = 0; j < VEC_LEN; j = j + 1) begin
            sum = sum + {{(ACC_WIDTH-2*DW){products[j][2*DW-1]}}, products[j]};
        end
    end

    // 输出寄存 + 截断回定点
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            result    <= 0;
            valid_out <= 0;
        end else begin
            valid_out <= valid_in;
            result    <= sum >>> FRAC_BITS;
        end
    end

endmodule
