// Flash Attention 顶层模块
// 实现完整的分块Flash Attention推理加速器
// 数据流: 加载Q/K/V -> 分块计算 -> 输出O

`include "flash_attn_params.vh"

module flash_attention_top #(
    parameter CAUSAL_EN = 0,
    parameter SPARSE_EN = 0,
    parameter signed [DATA_WIDTH-1:0] SPARSE_THRESHOLD = 16'sd1024
) (
    input  wire              clk,
    input  wire              rst_n,

    // 控制接口
    input  wire              start,
    output reg               done,
    output reg               busy,

    // 数据加载接口
    input  wire              wr_valid,
    input  wire [DATA_WIDTH-1:0] wr_data,
    input  wire [1:0]        wr_sel,    // 00:Q, 01:K, 10:V
    input  wire [$clog2(SEQ_LEN*D_HEAD)-1:0] wr_addr,

    // 结果输出接口
    input  wire              rd_req,
    input  wire [$clog2(SEQ_LEN*D_HEAD)-1:0] rd_addr,
    output reg  [DATA_WIDTH-1:0] rd_data,
    output reg               rd_valid
);

    // === 参数 ===
    localparam NUM_BLOCKS = SEQ_LEN / BLOCK_SIZE;
    localparam SRAM_DEPTH = SEQ_LEN * D_HEAD;
    localparam SRAM_AW    = $clog2(SRAM_DEPTH);
    localparam DOT_PAR    = 4;
    localparam DOT_PAR_AW = $clog2(DOT_PAR);
    localparam DOT_GROUPS = D_HEAD / DOT_PAR;
    localparam QK_BANK_DEPTH = SEQ_LEN * DOT_GROUPS;
    localparam QK_BANK_AW    = $clog2(QK_BANK_DEPTH);
    localparam signed [DATA_WIDTH-1:0] MIN_SCORE = {1'b1, {(DATA_WIDTH-1){1'b0}}};

    // === 状态机 ===
    localparam S_IDLE      = 5'd0;
    localparam S_COMP_INIT = 5'd1;
    localparam S_ROW_INIT  = 5'd2;
    localparam S_DOT_RD    = 5'd3;
    localparam S_DOT_ACC   = 5'd4;
    localparam S_SCALE_ST  = 5'd5;
    localparam S_SM_MAX    = 5'd6;
    localparam S_SM_CORR   = 5'd7;
    localparam S_SM_CORR_W = 5'd8;
    localparam S_SM_EXP    = 5'd9;
    localparam S_SM_EXP_W  = 5'd10;
    localparam S_ACCUM_RD  = 5'd11;
    localparam S_ACCUM_MAC = 5'd12;
    localparam S_NEXT_BLK  = 5'd13;
    localparam S_NORMALIZE = 5'd14;
    localparam S_NEXT_ROW  = 5'd15;
    localparam S_DONE      = 5'd16;
    localparam S_DOT_WAIT  = 5'd17;
    localparam S_ACCUM_WAIT = 5'd18;
    localparam S_RECIP_CALC = 5'd19;

    reg [4:0] state, next_state;

    // === 块索引计数器 ===
    reg [$clog2(NUM_BLOCKS)-1:0] blk_i;  // Q块索引
    reg [$clog2(NUM_BLOCKS)-1:0] blk_j;  // K/V块索引
    reg [$clog2(BLOCK_SIZE)-1:0] row_cnt; // 块内行计数
    reg [$clog2(BLOCK_SIZE)-1:0] col_cnt; // 块内列计数
    reg [$clog2(D_HEAD)-1:0]     dim_cnt; // 维度计数

    // === Q/K/V SRAM实例 ===
    // Q/K采用4-bank结构, 每拍并行读取4个维度用于点积。
    reg  [DOT_PAR-1:0]       q_wen;
    reg  [QK_BANK_AW-1:0]    q_waddr [0:DOT_PAR-1];
    reg  [DATA_WIDTH-1:0]    q_wdata [0:DOT_PAR-1];
    reg  [DOT_PAR-1:0]       q_ren;
    reg  [QK_BANK_AW-1:0]    q_raddr [0:DOT_PAR-1];
    wire [DATA_WIDTH-1:0]    q_rdata [0:DOT_PAR-1];

    reg  [DOT_PAR-1:0]       k_wen;
    reg  [QK_BANK_AW-1:0]    k_waddr [0:DOT_PAR-1];
    reg  [DATA_WIDTH-1:0]    k_wdata [0:DOT_PAR-1];
    reg  [DOT_PAR-1:0]       k_ren;
    reg  [QK_BANK_AW-1:0]    k_raddr [0:DOT_PAR-1];
    wire [DATA_WIDTH-1:0]    k_rdata [0:DOT_PAR-1];

    genvar qk_bank;
    generate
        for (qk_bank = 0; qk_bank < DOT_PAR; qk_bank = qk_bank + 1) begin : gen_qk_banks
            sram_dp #(.DEPTH(QK_BANK_DEPTH), .DW(DATA_WIDTH)) u_q_sram (
                .clk(clk),
                .wen_a(q_wen[qk_bank]),
                .addr_a(q_waddr[qk_bank]),
                .din_a(q_wdata[qk_bank]),
                .ren_b(q_ren[qk_bank]),
                .addr_b(q_raddr[qk_bank]),
                .dout_b(q_rdata[qk_bank])
            );

            sram_dp #(.DEPTH(QK_BANK_DEPTH), .DW(DATA_WIDTH)) u_k_sram (
                .clk(clk),
                .wen_a(k_wen[qk_bank]),
                .addr_a(k_waddr[qk_bank]),
                .din_a(k_wdata[qk_bank]),
                .ren_b(k_ren[qk_bank]),
                .addr_b(k_raddr[qk_bank]),
                .dout_b(k_rdata[qk_bank])
            );
        end
    endgenerate

    reg               v_wen;
    reg  [SRAM_AW-1:0] v_waddr;
    reg  [DATA_WIDTH-1:0] v_wdata;
    reg               v_ren;
    reg  [SRAM_AW-1:0] v_raddr;
    wire [DATA_WIDTH-1:0] v_rdata;

    sram_dp #(.DEPTH(SRAM_DEPTH), .DW(DATA_WIDTH)) u_v_sram (
        .clk(clk),
        .wen_a(v_wen), .addr_a(v_waddr), .din_a(v_wdata),
        .ren_b(v_ren), .addr_b(v_raddr), .dout_b(v_rdata)
    );

    reg               o_wen;
    reg  [SRAM_AW-1:0] o_waddr;
    reg  [DATA_WIDTH-1:0] o_wdata;
    reg               o_ren;
    reg  [SRAM_AW-1:0] o_raddr;
    wire [DATA_WIDTH-1:0] o_rdata;

    sram_dp #(.DEPTH(SRAM_DEPTH), .DW(DATA_WIDTH)) u_o_sram (
        .clk(clk),
        .wen_a(o_wen), .addr_a(o_waddr), .din_a(o_wdata),
        .ren_b(o_ren), .addr_b(o_raddr), .dout_b(o_rdata)
    );

    // === 计算中间寄存器 ===
    reg signed [ACC_WIDTH-1:0] dot_acc;
    reg signed [DATA_WIDTH-1:0] score_buf [0:BLOCK_SIZE-1];
    reg signed [DATA_WIDTH-1:0] m_running;        // running max
    reg signed [DATA_WIDTH-1:0] m_new_reg;        // 新的max (暂存)
    reg signed [ACC_WIDTH-1:0]  l_running;        // running sum
    reg signed [ACC_WIDTH-1:0]  o_acc [0:D_HEAD-1]; // 输出累加器
    reg [DATA_WIDTH-1:0] p_buf [0:BLOCK_SIZE-1];  // softmax概率缓存

    // 缩放因子: 1/sqrt(32) ≈ 0.1768, Q8.8 ≈ 45
    localparam signed [DATA_WIDTH-1:0] SCALE_FACTOR = 16'sd45;
    localparam RECIP_FRAC = 24;
    reg [31:0] l_recip;

    // === exp_approx 实例 ===
    reg               exp_valid_in;
    reg signed [DATA_WIDTH-1:0] exp_x_in;
    wire              exp_valid_out;
    wire [DATA_WIDTH-1:0] exp_result;

    exp_approx u_exp (
        .clk(clk),
        .rst_n(rst_n),
        .valid_in(exp_valid_in),
        .x_in(exp_x_in),
        .valid_out(exp_valid_out),
        .exp_out(exp_result)
    );

    // === 数据加载逻辑 ===
    integer bank_idx;
    always @(*) begin
        q_wen = 0; k_wen = 0; v_wen = 0;
        v_waddr = 0;
        v_wdata = 0;

        for (bank_idx = 0; bank_idx < DOT_PAR; bank_idx = bank_idx + 1) begin
            q_waddr[bank_idx] = 0;
            k_waddr[bank_idx] = 0;
            q_wdata[bank_idx] = 0;
            k_wdata[bank_idx] = 0;
        end

        if (wr_valid && state == S_IDLE) begin
            case (wr_sel)
                2'b00: begin
                    q_wen[wr_addr[DOT_PAR_AW-1:0]] = 1;
                    q_waddr[wr_addr[DOT_PAR_AW-1:0]] = wr_addr >> DOT_PAR_AW;
                    q_wdata[wr_addr[DOT_PAR_AW-1:0]] = wr_data;
                end
                2'b01: begin
                    k_wen[wr_addr[DOT_PAR_AW-1:0]] = 1;
                    k_waddr[wr_addr[DOT_PAR_AW-1:0]] = wr_addr >> DOT_PAR_AW;
                    k_wdata[wr_addr[DOT_PAR_AW-1:0]] = wr_data;
                end
                2'b10: begin v_wen = 1; v_waddr = wr_addr; v_wdata = wr_data; end
                default: ;
            endcase
        end
    end

    // === 状态机转移 ===
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= S_IDLE;
        else
            state <= next_state;
    end

    always @(*) begin
        next_state = state;
        case (state)
            S_IDLE:      if (start) next_state = S_COMP_INIT;
            S_COMP_INIT: next_state = S_ROW_INIT;
            S_ROW_INIT:  next_state = S_DOT_RD;
            S_DOT_RD:    next_state = S_DOT_WAIT;
            S_DOT_WAIT:  next_state = S_DOT_ACC;
            S_DOT_ACC: begin
                if (dim_cnt == D_HEAD - DOT_PAR)
                    next_state = S_SCALE_ST;
                else
                    next_state = S_DOT_RD;
            end
            S_SCALE_ST: begin
                if (col_cnt == BLOCK_SIZE - 1)
                    next_state = S_SM_MAX;
                else
                    next_state = S_DOT_RD;
            end
            S_SM_MAX: begin
                if (sparse_skip_comb)
                    next_state = S_NEXT_BLK;
                else
                    next_state = S_SM_CORR;
            end
            S_SM_CORR:   next_state = S_SM_CORR_W;
            S_SM_CORR_W: begin
                if (exp_valid_out)
                    next_state = S_SM_EXP;
            end
            S_SM_EXP:    next_state = S_SM_EXP_W;
            S_SM_EXP_W: begin
                if (exp_valid_out) begin
                    if (col_cnt == BLOCK_SIZE - 1)
                        next_state = S_ACCUM_RD;
                    else
                        next_state = S_SM_EXP;
                end
            end
            S_ACCUM_RD:  next_state = S_ACCUM_WAIT;
            S_ACCUM_WAIT: next_state = S_ACCUM_MAC;
            S_ACCUM_MAC: begin
                if (dim_cnt == D_HEAD - 1) begin
                    if (col_cnt == BLOCK_SIZE - 1)
                        next_state = S_NEXT_BLK;
                    else
                        next_state = S_ACCUM_RD;
                end else
                    next_state = S_ACCUM_RD;
            end
            S_NEXT_BLK: begin
                if (blk_j == NUM_BLOCKS - 1)
                    next_state = S_RECIP_CALC;
                else
                    next_state = S_DOT_RD;
            end
            S_RECIP_CALC: next_state = S_NORMALIZE;
            S_NORMALIZE: begin
                if (dim_cnt == D_HEAD - 1)
                    next_state = S_NEXT_ROW;
            end
            S_NEXT_ROW: begin
                if (row_cnt == BLOCK_SIZE - 1) begin
                    if (blk_i == NUM_BLOCKS - 1)
                        next_state = S_DONE;
                    else
                        next_state = S_COMP_INIT;
                end else
                    next_state = S_ROW_INIT;
            end
            S_DONE:      next_state = S_IDLE;
            default:     next_state = S_IDLE;
        endcase
    end

    // === 数据通路控制 ===
    integer k;
    integer dot_lane;
    reg signed [DATA_WIDTH-1:0] block_max_comb;
    reg signed [ACC_WIDTH-1:0] dot_parallel_sum;
    reg signed [ACC_WIDTH-1:0] scaled_dot;
    reg signed [63:0] norm_product;
    wire [31:0] q_abs_idx;
    wire [31:0] kv_abs_idx;
    wire        causal_mask_comb;
    wire signed [ACC_WIDTH-1:0] sparse_cutoff_ext;
    wire signed [ACC_WIDTH-1:0] m_running_ext;
    wire signed [ACC_WIDTH-1:0] sparse_threshold_ext;
    wire signed [ACC_WIDTH-1:0] block_max_ext;
    wire        sparse_skip_comb;

    assign q_abs_idx = blk_i * BLOCK_SIZE + row_cnt;
    assign kv_abs_idx = blk_j * BLOCK_SIZE + col_cnt;
    assign causal_mask_comb = (CAUSAL_EN != 0) && (q_abs_idx < kv_abs_idx);
    assign m_running_ext = {{(ACC_WIDTH-DATA_WIDTH){m_running[DATA_WIDTH-1]}}, m_running};
    assign sparse_threshold_ext = {{(ACC_WIDTH-DATA_WIDTH){SPARSE_THRESHOLD[DATA_WIDTH-1]}}, SPARSE_THRESHOLD};
    assign block_max_ext = {{(ACC_WIDTH-DATA_WIDTH){block_max_comb[DATA_WIDTH-1]}}, block_max_comb};
    assign sparse_cutoff_ext = m_running_ext - sparse_threshold_ext;
    assign sparse_skip_comb = (SPARSE_EN != 0) &&
                              (m_running != MIN_SCORE) &&
                              (block_max_ext < sparse_cutoff_ext);

    function signed [DATA_WIDTH-1:0] sat_acc_to_data;
        input signed [ACC_WIDTH-1:0] value;
        begin
            if (value > $signed({{(ACC_WIDTH-DATA_WIDTH){1'b0}}, {1'b0, {(DATA_WIDTH-1){1'b1}}}}))
                sat_acc_to_data = {1'b0, {(DATA_WIDTH-1){1'b1}}};
            else if (value < $signed({{(ACC_WIDTH-DATA_WIDTH){1'b1}}, {1'b1, {(DATA_WIDTH-1){1'b0}}}}))
                sat_acc_to_data = {1'b1, {(DATA_WIDTH-1){1'b0}}};
            else
                sat_acc_to_data = value[DATA_WIDTH-1:0];
        end
    endfunction

    function signed [DATA_WIDTH-1:0] sat64_to_data;
        input signed [63:0] value;
        begin
            if (value > $signed({{(64-DATA_WIDTH){1'b0}}, {1'b0, {(DATA_WIDTH-1){1'b1}}}}))
                sat64_to_data = {1'b0, {(DATA_WIDTH-1){1'b1}}};
            else if (value < $signed({{(64-DATA_WIDTH){1'b1}}, {1'b1, {(DATA_WIDTH-1){1'b0}}}}))
                sat64_to_data = {1'b1, {(DATA_WIDTH-1){1'b0}}};
            else
                sat64_to_data = value[DATA_WIDTH-1:0];
        end
    endfunction

    // 组合逻辑: 求score_buf中的最大值
    integer m;
    always @(*) begin
        block_max_comb = score_buf[0];
        for (m = 1; m < BLOCK_SIZE; m = m + 1) begin
            if (score_buf[m] > block_max_comb)
                block_max_comb = score_buf[m];
        end
    end

    // 组合逻辑: 4路并行点积部分和
    always @(*) begin
        dot_parallel_sum = 0;
        for (dot_lane = 0; dot_lane < DOT_PAR; dot_lane = dot_lane + 1) begin
            dot_parallel_sum = dot_parallel_sum +
                ($signed(q_rdata[dot_lane]) * $signed(k_rdata[dot_lane]));
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            blk_i       <= 0;
            blk_j       <= 0;
            row_cnt     <= 0;
            col_cnt     <= 0;
            dim_cnt     <= 0;
            dot_acc     <= 0;
            m_running   <= MIN_SCORE;
            m_new_reg   <= 0;
            l_running   <= 0;
            l_recip     <= 0;
            norm_product <= 0;
            done        <= 0;
            busy        <= 0;
            q_ren       <= 0;
            k_ren       <= 0;
            v_ren       <= 0;
            o_wen       <= 0;
            exp_valid_in <= 0;
            exp_x_in    <= 0;
            for (k = 0; k < D_HEAD; k = k + 1)
                o_acc[k] <= 0;
            for (k = 0; k < BLOCK_SIZE; k = k + 1) begin
                score_buf[k] <= 0;
                p_buf[k]     <= 0;
            end
        end else begin
            done         <= 0;
            o_wen        <= 0;
            exp_valid_in <= 0;
            q_ren        <= 0;
            k_ren        <= 0;
            v_ren        <= 0;

            case (state)
                S_IDLE: begin
                    busy <= 0;
                    if (start) busy <= 1;
                end

                S_COMP_INIT: begin
                    blk_j   <= 0;
                    row_cnt <= 0;
                    col_cnt <= 0;
                    dim_cnt <= 0;
                end

                S_ROW_INIT: begin
                    blk_j     <= 0;
                    col_cnt   <= 0;
                    dim_cnt   <= 0;
                    dot_acc   <= 0;
                    m_running <= MIN_SCORE;
                    l_running <= 0;
                    for (k = 0; k < D_HEAD; k = k + 1)
                        o_acc[k] <= 0;
                end

                S_DOT_RD: begin
                    // 发起4-bank SRAM读: 每拍读取连续4个维度。
                    for (k = 0; k < DOT_PAR; k = k + 1) begin
                        q_ren[k]   <= 1;
                        k_ren[k]   <= 1;
                        q_raddr[k] <= (blk_i * BLOCK_SIZE + row_cnt) * DOT_GROUPS +
                                      (dim_cnt >> DOT_PAR_AW);
                        k_raddr[k] <= (blk_j * BLOCK_SIZE + col_cnt) * DOT_GROUPS +
                                      (dim_cnt >> DOT_PAR_AW);
                    end
                end

                S_DOT_ACC: begin
                    // SRAM数据在本周期有效, 一次累加4个维度的乘积。
                    dot_acc <= dot_acc + dot_parallel_sum;
                    dim_cnt <= dim_cnt + DOT_PAR;
                end

                S_SCALE_ST: begin
                    // 缩放并存入score_buf
                    scaled_dot = (dot_acc * SCALE_FACTOR) >>> (2 * FRAC_BITS);
                    if (causal_mask_comb)
                        score_buf[col_cnt] <= MIN_SCORE;
                    else
                        score_buf[col_cnt] <= sat_acc_to_data(scaled_dot);
                    // 准备下一列
                    if (col_cnt < BLOCK_SIZE - 1) begin
                        col_cnt <= col_cnt + 1;
                        dim_cnt <= 0;
                        dot_acc <= 0;
                    end
                end

                S_SM_MAX: begin
                    // 求当前块score最大值, 与running max比较
                    m_new_reg <= (block_max_comb > m_running) ?
                                  block_max_comb : m_running;
                    // 发起exp(m_old - m_new)计算
                    col_cnt <= 0;
                end

                S_SM_CORR: begin
                    // 输入correction: exp(m_running - m_new_reg)
                    exp_valid_in <= 1;
                    exp_x_in    <= m_running - m_new_reg;
                end

                S_SM_CORR_W: begin
                    // 等待exp结果, 用correction更新l和o_acc
                    if (exp_valid_out) begin
                        // l = l * correction
                        l_running <= (l_running * $signed({1'b0, exp_result})) >>> FRAC_BITS;
                        // o_acc[k] = o_acc[k] * correction
                        for (k = 0; k < D_HEAD; k = k + 1)
                            o_acc[k] <= (o_acc[k] * $signed({1'b0, exp_result})) >>> FRAC_BITS;
                        // 更新m_running
                        m_running <= m_new_reg;
                    end
                end

                S_SM_EXP: begin
                    // 计算 exp(score[col_cnt] - m_new_reg)
                    exp_valid_in <= 1;
                    exp_x_in    <= score_buf[col_cnt] - m_new_reg;
                end

                S_SM_EXP_W: begin
                    // 获取exp结果, 存入p_buf, 累加到l
                    if (exp_valid_out) begin
                        p_buf[col_cnt] <= exp_result;
                        l_running <= l_running + {{(ACC_WIDTH-DATA_WIDTH){1'b0}}, exp_result};
                        if (col_cnt < BLOCK_SIZE - 1)
                            col_cnt <= col_cnt + 1;
                        else begin
                            // 所有exp计算完毕, 准备进入累加阶段
                            col_cnt <= 0;
                            dim_cnt <= 0;
                        end
                    end
                end

                S_ACCUM_RD: begin
                    // 发起V读: V[blk_j*BS+col_cnt][dim_cnt]
                    v_ren   <= 1;
                    v_raddr <= (blk_j * BLOCK_SIZE + col_cnt) * D_HEAD + dim_cnt;
                end

                S_ACCUM_MAC: begin
                    // V数据有效, 累加 o_acc[dim] += p_buf[col] * V
                    o_acc[dim_cnt] <= o_acc[dim_cnt] +
                        (($signed({1'b0, p_buf[col_cnt]}) * $signed(v_rdata)) >>> FRAC_BITS);

                    if (dim_cnt == D_HEAD - 1) begin
                        dim_cnt <= 0;
                        if (col_cnt < BLOCK_SIZE - 1)
                            col_cnt <= col_cnt + 1;
                    end else begin
                        dim_cnt <= dim_cnt + 1;
                    end
                end

                S_NEXT_BLK: begin
                    col_cnt <= 0;
                    dim_cnt <= 0;
                    dot_acc <= 0;
                    if (blk_j < NUM_BLOCKS - 1)
                        blk_j <= blk_j + 1;
                end

                S_RECIP_CALC: begin
                    dim_cnt <= 0;
                    if (l_running != 0)
                        l_recip <= (64'd1 << RECIP_FRAC) / $unsigned(l_running);
                    else
                        l_recip <= 0;
                end

                S_NORMALIZE: begin
                    // O[row][dim] = o_acc[dim] * (1 / l_running)
                    o_wen   <= 1;
                    o_waddr <= (blk_i * BLOCK_SIZE + row_cnt) * D_HEAD + dim_cnt;
                    norm_product = $signed(o_acc[dim_cnt]) * $signed({1'b0, l_recip});
                    if (l_recip != 0)
                        o_wdata <= sat64_to_data(norm_product >>> (RECIP_FRAC - FRAC_BITS));
                    else
                        o_wdata <= 0;
                    dim_cnt <= dim_cnt + 1;
                end

                S_NEXT_ROW: begin
                    dim_cnt <= 0;
                    if (row_cnt < BLOCK_SIZE - 1)
                        row_cnt <= row_cnt + 1;
                    else if (blk_i < NUM_BLOCKS - 1)
                        blk_i <= blk_i + 1;
                end

                S_DONE: begin
                    done  <= 1;
                    busy  <= 0;
                    blk_i <= 0;
                end
            endcase
        end
    end

    // === 读取输出接口 ===
    reg [1:0] rd_latency;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_latency <= 0;
            rd_valid   <= 0;
            rd_data    <= 0;
            o_ren      <= 0;
        end else begin
            rd_valid <= 0;
            if (rd_req && state == S_IDLE && rd_latency == 0) begin
                o_ren      <= 1;
                o_raddr    <= rd_addr;
                rd_latency <= 1;
            end else if (rd_latency == 1) begin
                o_ren      <= 0;
                rd_latency <= 2;
            end else if (rd_latency == 2) begin
                rd_valid   <= 1;
                rd_data    <= o_rdata;
                rd_latency <= 0;
                o_ren      <= 0;
            end else begin
                o_ren <= 0;
            end
        end
    end

endmodule
