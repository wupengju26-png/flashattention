// Flash Attention 顶层集成测试
// 从hex文件加载Q/K/V, 运行计算, 对比输出

`timescale 1ns/1ps
`include "flash_attn_params.vh"

module tb_flash_attention_top;

    parameter CAUSAL_EN = 0;
    parameter SPARSE_EN = 0;
    parameter signed [DATA_WIDTH-1:0] SPARSE_THRESHOLD = 16'sd1024;

    reg clk, rst_n;
    reg start;
    wire done, busy;

    // 写接口
    reg              wr_valid;
    reg [DATA_WIDTH-1:0] wr_data;
    reg [1:0]        wr_sel;
    reg [$clog2(SEQ_LEN*D_HEAD)-1:0] wr_addr;

    // 读接口
    reg              rd_req;
    reg [$clog2(SEQ_LEN*D_HEAD)-1:0] rd_addr;
    wire [DATA_WIDTH-1:0] rd_data;
    wire             rd_valid;

    flash_attention_top #(
        .CAUSAL_EN(CAUSAL_EN),
        .SPARSE_EN(SPARSE_EN),
        .SPARSE_THRESHOLD(SPARSE_THRESHOLD)
    ) uut (
        .clk(clk), .rst_n(rst_n),
        .start(start), .done(done), .busy(busy),
        .wr_valid(wr_valid), .wr_data(wr_data),
        .wr_sel(wr_sel), .wr_addr(wr_addr),
        .rd_req(rd_req), .rd_addr(rd_addr),
        .rd_data(rd_data), .rd_valid(rd_valid)
    );

    initial clk = 0;
    always #5 clk = ~clk; // 100MHz

    // 测试向量存储
    reg [DATA_WIDTH-1:0] q_mem [0:SEQ_LEN*D_HEAD-1];
    reg [DATA_WIDTH-1:0] k_mem [0:SEQ_LEN*D_HEAD-1];
    reg [DATA_WIDTH-1:0] v_mem [0:SEQ_LEN*D_HEAD-1];
    reg [DATA_WIDTH-1:0] o_exp [0:SEQ_LEN*D_HEAD-1];

    integer i, errors;
    reg signed [DATA_WIDTH-1:0] diff;

    initial begin
        $dumpfile("tb_flash_attention_top.vcd");
        $dumpvars(0, tb_flash_attention_top);
        $display("CAUSAL_EN=%0d, SPARSE_EN=%0d, SPARSE_THRESHOLD=%0d",
                 CAUSAL_EN, SPARSE_EN, SPARSE_THRESHOLD);

        // 加载测试向量
        $readmemh("vectors/q_input.hex", q_mem);
        $readmemh("vectors/k_input.hex", k_mem);
        $readmemh("vectors/v_input.hex", v_mem);
        $readmemh("vectors/o_expected.hex", o_exp);

        // 初始化
        rst_n = 0; start = 0;
        wr_valid = 0; wr_data = 0; wr_sel = 0; wr_addr = 0;
        rd_req = 0; rd_addr = 0;
        #100 rst_n = 1;
        #20;

        // === 加载Q ===
        $display("[%0t] Loading Q matrix...", $time);
        for (i = 0; i < SEQ_LEN * D_HEAD; i = i + 1) begin
            @(posedge clk);
            wr_valid = 1;
            wr_sel   = 2'b00;
            wr_addr  = i;
            wr_data  = q_mem[i];
        end
        @(posedge clk); wr_valid = 0;

        // === 加载K ===
        $display("[%0t] Loading K matrix...", $time);
        for (i = 0; i < SEQ_LEN * D_HEAD; i = i + 1) begin
            @(posedge clk);
            wr_valid = 1;
            wr_sel   = 2'b01;
            wr_addr  = i;
            wr_data  = k_mem[i];
        end
        @(posedge clk); wr_valid = 0;

        // === 加载V ===
        $display("[%0t] Loading V matrix...", $time);
        for (i = 0; i < SEQ_LEN * D_HEAD; i = i + 1) begin
            @(posedge clk);
            wr_valid = 1;
            wr_sel   = 2'b10;
            wr_addr  = i;
            wr_data  = v_mem[i];
        end
        @(posedge clk); wr_valid = 0;

        // === 启动计算 ===
        $display("[%0t] Starting computation...", $time);
        @(posedge clk); start = 1;
        @(posedge clk); start = 0;

        // 等待完成
        wait(done);
        $display("[%0t] Computation done!", $time);
        #20;

        // === 验证输出 ===
        errors = 0;
        for (i = 0; i < SEQ_LEN * D_HEAD; i = i + 1) begin
            @(posedge clk);
            rd_req  = 1;
            rd_addr = i;
            @(posedge clk);
            rd_req = 0;
            // 等待rd_valid
            @(posedge clk);
            while (!rd_valid) @(posedge clk);

            diff = $signed(rd_data) - $signed(o_exp[i]);
            if (diff > 5 || diff < -5) begin // 允许±5的定点误差
                errors = errors + 1;
                if (errors <= 10)
                    $display("MISMATCH [%0d]: got=%0d, exp=%0d, diff=%0d",
                             i, $signed(rd_data), $signed(o_exp[i]), diff);
            end
        end

        $display("=== Test Complete ===");
        $display("Total errors: %0d / %0d", errors, SEQ_LEN * D_HEAD);
        if (errors == 0)
            $display("ALL TESTS PASSED!");
        else
            $display("SOME TESTS FAILED (tolerance=5)");

        #100 $finish;
    end

    // 超时保护
    initial begin
        #100_000_000; // 100ms
        $display("TIMEOUT!");
        $finish;
    end

endmodule
