// Online Softmax 控制器
// Flash Attention核心: 逐块更新 running max (m) 和 running sum (l)
// 对每一行Q, 遍历所有K块, 维护在线统计量

`include "flash_attn_params.vh"

module online_softmax #(
    parameter DW  = DATA_WIDTH,
    parameter AW  = ACC_WIDTH,
    parameter FW  = FRAC_BITS,
    parameter BLK = BLOCK_SIZE
)(
    input  wire              clk,
    input  wire              rst_n,

    // 控制信号
    input  wire              row_start,     // 新的一行Q开始
    input  wire              blk_valid,     // 当前块score有效
    input  wire              row_done,      // 当前行所有块处理完毕

    // Score输入 (当前块的BLK个score值, 已缩放)
    input  wire signed [DW-1:0] scores [0:BLK-1],

    // 输出
    output reg  signed [DW-1:0] m_cur,       // 当前running max
    output reg  signed [AW-1:0] l_cur,       // 当前running sum (宽位宽)
    output reg  [DW-1:0]     correction,     // exp(m_old - m_new)
    output reg               correction_valid,
    output reg  [DW-1:0]     p_exp [0:BLK-1], // exp(score - m_new)
    output reg               p_valid,
    output reg               row_complete    // 归一化可以开始
);

    // 内部寄存器
    reg signed [DW-1:0] m_reg;
    reg signed [AW-1:0] l_reg;

    // 求当前块最大值 (组合逻辑)
    integer i;
    reg signed [DW-1:0] block_max;
    always @(*) begin
        block_max = scores[0];
        for (i = 1; i < BLK; i = i + 1) begin
            if (scores[i] > block_max)
                block_max = scores[i];
        end
    end

    // 新的max
    wire signed [DW-1:0] m_new;
    assign m_new = (block_max > m_reg) ? block_max : m_reg;

    // exp模块接口 (需要外部exp_approx实例)
    // 这里用简化的组合逻辑表示, 实际综合时替换为exp_approx实例
    // correction = exp(m_old - m_new)
    wire signed [DW-1:0] diff_correction;
    assign diff_correction = m_reg - m_new;

    // 状态机
    localparam S_IDLE = 2'd0, S_PROCESS = 2'd1, S_DONE = 2'd2;
    reg [1:0] state;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state            <= S_IDLE;
            m_reg            <= {1'b1, {(DW-1){1'b0}}}; // 最小值
            l_reg            <= 0;
            correction_valid <= 0;
            p_valid          <= 0;
            row_complete     <= 0;
        end else begin
            correction_valid <= 0;
            p_valid          <= 0;
            row_complete     <= 0;

            case (state)
                S_IDLE: begin
                    if (row_start) begin
                        m_reg <= {1'b1, {(DW-1){1'b0}}};
                        l_reg <= 0;
                        state <= S_PROCESS;
                    end
                end

                S_PROCESS: begin
                    if (blk_valid) begin
                        // 更新running max
                        m_reg <= m_new;
                        m_cur <= m_new;

                        // 输出correction因子 (需要经过exp)
                        correction <= diff_correction[DW-1:0];
                        correction_valid <= 1;
                        p_valid <= 1;
                    end

                    if (row_done) begin
                        l_cur <= l_reg;
                        row_complete <= 1;
                        state <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
