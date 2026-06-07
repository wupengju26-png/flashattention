// 定点缩放乘法器
// 将点积结果乘以 1/sqrt(d) 缩放因子

`include "flash_attn_params.vh"

module scale_mult #(
    parameter DW  = DATA_WIDTH,
    parameter AW  = ACC_WIDTH,
    parameter FW  = FRAC_BITS
)(
    input  wire              clk,
    input  wire              rst_n,
    input  wire              valid_in,
    input  wire signed [AW-1:0] data_in,
    input  wire signed [DW-1:0] scale_factor, // 1/sqrt(d) in Q8.8
    output reg               valid_out,
    output reg  signed [DW-1:0] data_out
);

    wire signed [AW+DW-1:0] product;
    assign product = data_in * scale_factor;

    wire signed [DW-1:0] scaled;
    assign scaled = product[AW+DW-2:FW] > {1'b0, {(DW-2){1'b1}}} ?
                    {1'b0, {(DW-1){1'b1}}} :
                    product[AW+DW-2:FW] < {1'b1, {(DW-2){1'b0}}} ?
                    {1'b1, {(DW-1){1'b0}}} :
                    product[FW +: DW];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            data_out  <= 0;
            valid_out <= 0;
        end else begin
            valid_out <= valid_in;
            data_out  <= scaled;
        end
    end

endmodule
