// exp_approx 模块 Testbench

`timescale 1ns/1ps
`include "flash_attn_params.vh"

module tb_exp_approx;

    reg clk, rst_n, valid_in;
    reg signed [DATA_WIDTH-1:0] x_in;
    wire valid_out;
    wire [DATA_WIDTH-1:0] exp_out;

    exp_approx uut (
        .clk(clk), .rst_n(rst_n),
        .valid_in(valid_in), .x_in(x_in),
        .valid_out(valid_out), .exp_out(exp_out)
    );

    initial clk = 0;
    always #5 clk = ~clk;

    initial begin
        $dumpfile("tb_exp_approx.vcd");
        $dumpvars(0, tb_exp_approx);

        rst_n = 0; valid_in = 0; x_in = 0;
        #20 rst_n = 1;

        // Test: exp(0) should be ~256 (1.0 in Q8.8)
        x_in = 16'sd0;
        valid_in = 1;
        @(posedge clk); valid_in = 0;
        @(posedge clk);
        $display("exp(0) = %0d (expected ~256)", exp_out);

        // Test: exp(-1) ≈ 0.368 -> ~94 in Q8.8
        @(posedge clk);
        x_in = -16'sd256; // -1.0 in Q8.8
        valid_in = 1;
        @(posedge clk); valid_in = 0;
        @(posedge clk);
        $display("exp(-1) = %0d (expected ~94)", exp_out);

        // Test: exp(-2) ≈ 0.135 -> ~35 in Q8.8
        @(posedge clk);
        x_in = -16'sd512; // -2.0 in Q8.8
        valid_in = 1;
        @(posedge clk); valid_in = 0;
        @(posedge clk);
        $display("exp(-2) = %0d (expected ~35)", exp_out);

        #50 $finish;
    end

endmodule
