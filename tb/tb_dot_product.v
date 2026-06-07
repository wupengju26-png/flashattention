// dot_product 模块 Testbench

`timescale 1ns/1ps
`include "flash_attn_params.vh"

module tb_dot_product;

    parameter VEC_LEN = 8;  // 先用小向量测试
    parameter DW = DATA_WIDTH;

    reg clk, rst_n, valid_in;
    reg [VEC_LEN*DW-1:0] vec_a, vec_b;
    wire valid_out;
    wire signed [ACC_WIDTH-1:0] result;

    dot_product #(.VEC_LEN(VEC_LEN)) uut (
        .clk(clk), .rst_n(rst_n), .valid_in(valid_in),
        .vec_a(vec_a), .vec_b(vec_b),
        .valid_out(valid_out), .result(result)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    integer i;
    reg signed [DW-1:0] a_arr [0:VEC_LEN-1];
    reg signed [DW-1:0] b_arr [0:VEC_LEN-1];
    integer expected;

    initial begin
        $dumpfile("tb_dot_product.vcd");
        $dumpvars(0, tb_dot_product);

        rst_n = 0;
        valid_in = 0;
        vec_a = 0;
        vec_b = 0;
        #20 rst_n = 1;

        // 测试1: 简单向量 [1,1,1,...] dot [1,1,1,...]
        for (i = 0; i < VEC_LEN; i = i + 1) begin
            a_arr[i] = 16'h0100;  // 1.0 in Q8.8
            b_arr[i] = 16'h0100;  // 1.0 in Q8.8
        end
        pack_vectors;
        valid_in = 1;
        @(posedge clk);
        valid_in = 0;
        @(posedge clk);

        expected = VEC_LEN * 256;  // VEC_LEN * 1.0 in Q8.8
        if (result == expected)
            $display("TEST 1 PASSED: result=%0d, expected=%0d", result, expected);
        else
            $display("TEST 1 FAILED: result=%0d, expected=%0d", result, expected);

        #100 $finish;
    end

    task pack_vectors;
        integer k;
        begin
            vec_a = 0; vec_b = 0;
            for (k = 0; k < VEC_LEN; k = k + 1) begin
                vec_a[(k+1)*DW-1 -: DW] = a_arr[k];
                vec_b[(k+1)*DW-1 -: DW] = b_arr[k];
            end
        end
    endtask

endmodule
