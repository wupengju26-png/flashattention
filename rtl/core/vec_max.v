// 向量最大值模块
// 在BLOCK_SIZE个元素中找最大值

`include "flash_attn_params.vh"

module vec_max #(
    parameter VEC_LEN = BLOCK_SIZE,
    parameter DW      = DATA_WIDTH
)(
    input  wire              clk,
    input  wire              rst_n,
    input  wire              valid_in,
    input  wire signed [DW-1:0] data_in [0:VEC_LEN-1],
    output reg               valid_out,
    output reg  signed [DW-1:0] max_out
);

    integer i;
    reg signed [DW-1:0] max_comb;

    always @(*) begin
        max_comb = data_in[0];
        for (i = 1; i < VEC_LEN; i = i + 1) begin
            if (data_in[i] > max_comb)
                max_comb = data_in[i];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            max_out   <= {1'b1, {(DW-1){1'b0}}};
            valid_out <= 0;
        end else begin
            valid_out <= valid_in;
            max_out   <= max_comb;
        end
    end

endmodule
