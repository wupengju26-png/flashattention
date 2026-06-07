# 基于 FPGA 的 Flash Attention 推理加速器设计报告

## 1. 项目背景

Transformer 模型已经成为自然语言处理、多模态理解和大模型推理中的主流网络结构。在 Transformer 中，Attention 机制负责计算 token 之间的相关性，是模型表达上下文关系的核心部分。标准 self-attention 的主要计算过程为：首先由输入特征生成 `Q`、`K`、`V` 三个矩阵，然后计算 `QK^T` 得到 attention score 矩阵，经过缩放和 softmax 后再与 `V` 相乘得到输出。

标准 attention 的问题在于中间 score 矩阵规模为 `N x N`。当序列长度 `N` 较大时，该矩阵会占用大量存储空间，并带来频繁的片外访存。对于 GPU 或 FPGA 等硬件平台而言，attention 的性能往往不仅受乘加运算数量限制，也受到中间结果存储和访存带宽限制。因此，如何减少 attention 中间矩阵存储、提高数据复用率，是硬件加速器设计中的重要问题。

Flash Attention 的核心思想是分块计算 attention，并使用 online softmax 维护每一行的 running max 和 running sum。它不需要一次性保存完整的 `N x N` score 矩阵，而是在处理每个 K/V block 时即时更新 softmax 的统计量和输出累加器。该方法与硬件实现较为契合：分块结构适合片上 SRAM 缓冲，online softmax 可以降低中间存储需求，指数计算可以用查找表近似实现。

本课程设计基于 Flash Attention 思想，实现了一个面向 FPGA 仿真和综合评估的 RTL 原型。项目重点是完成固定参数下的定点数据通路、Verilog 功能仿真、Python 参考模型比对以及后续优化方向分析，而不是实现完整的 SoC 接口或实际下板系统。

## 2. 项目概览

本设计采用 Verilog 编写，数据格式为 INT16 定点数，具体为 Q8.8 有符号格式，即 16 bit 中包含 8 bit 小数位。当前设计参数如下：

```text
序列长度 SEQ_LEN      = 64
Head 维度 D_HEAD      = 32
分块大小 BLOCK_SIZE   = 16
数据位宽 DATA_WIDTH   = 16
小数位 FRAC_BITS      = 8
累加器位宽 ACC_WIDTH  = 32
Exp LUT 深度          = 256
```

缩放因子 `1/sqrt(32)` 约为 0.1768，在 Q8.8 中近似表示为 45。指数函数输入范围被限制在 `[-8, 0]`，使用 256 项查找表生成近似结果。

项目目录结构如下：

```text
rtl/
  core/
    flash_attn_params.vh   全局参数定义
    exp_approx.v           指数查找表模块
    dot_product.v          独立点积模块
    scale_mult.v           定点缩放模块
    vec_max.v              向量最大值模块
    online_softmax.v       online softmax 草稿模块
  memory/
    sram_dp.v              双端口 SRAM wrapper
  top/
    flash_attention_top.v  顶层 Flash Attention 状态机
tb/
  tb_flash_attention_top.v 顶层集成测试
  tb_dot_product.v         点积单元测试
  tb_exp_approx.v          指数单元测试
ref_model/
  flash_attn_fixed.py      Python 定点参考模型
  gen_test_vectors.py      测试向量生成脚本
  gen_exp_lut.py           指数 LUT 生成脚本
```

顶层模块 `flash_attention_top` 提供 Q/K/V 写入接口、启动/完成控制接口和输出读取接口。计算开始前，testbench 通过写接口将 Q、K、V 三个矩阵依次写入片上 SRAM。启动后，顶层状态机按照 Q 块、块内行、K/V 块、块内列、维度的顺序串行遍历并完成计算。所有输出写入 O SRAM，最后由 testbench 逐项读取并与参考结果比较。

当前设计支持三种功能扩展：第一是普通 Flash Attention；第二是 causal mask，通过 `CAUSAL_EN` 参数屏蔽未来 token；第三是 block-sparse skip，通过 `SPARSE_EN` 和 `SPARSE_THRESHOLD` 参数在部分 block 权重很小时跳过后续指数和 V 累加。

## 3. Flash Attention 算法原理

普通 attention 可以写成：

```text
O = softmax(QK^T / sqrt(d)) V
```

如果直接实现，需要保存完整 score 矩阵。Flash Attention 将 K/V 按列方向分块，对每一行 query 逐块处理。对某一行而言，需要维护三个变量：

```text
m_running: 当前已经处理 block 中的最大 score
l_running: softmax 分母的累加值
O_acc:     未归一化的输出累加器
```

当新的 block 到来时，先计算当前 block 的 score 和 block 最大值，然后得到新的最大值：

```text
m_new = max(m_running, max(score_block))
```

由于 softmax 需要以最大值为基准进行数值稳定计算，历史累加值需要乘以修正项：

```text
correction = exp(m_running - m_new)
```

随后更新分母和输出累加器：

```text
l_running = l_running * correction + sum(exp(score - m_new))
O_acc = O_acc * correction + exp(score - m_new) * V
```

当所有 K/V block 处理完后，再计算：

```text
O = O_acc / l_running
```

该过程避免了完整 score 矩阵的存储，只需要保存当前 block 的 score、当前行的 softmax 统计量和输出累加器。

## 4. 顶层硬件架构

本设计的顶层目标是在固定参数下实现一条完整、可验证的 Flash Attention 数据通路。由于课程设计的重点是 RTL 功能正确性和硬件结构表达，因此顶层没有引入 AXI、DMA 或复杂的外部存储协议，而是采用简单的写入接口先将 Q/K/V 预加载到片上 SRAM，再由状态机完成计算，最后通过读接口取出 O。这样做可以把设计重点集中在 attention 算法本身，降低系统接口带来的额外复杂度。

从模块划分上看，顶层由五类硬件资源组成：

```text
1. Q/K banked SRAM      保存输入 Q 和 K，支持点积阶段多维并行读取
2. V/O 单 bank SRAM     保存输入 V 和输出 O，当前仍按维度串行访问
3. 主状态机             负责遍历 block、row、col、dim 并调度各阶段计算
4. Exp LUT              近似 softmax 中的指数函数
5. 中间寄存器组         保存 score_buf、p_buf、m_running、l_running、o_acc
```

其中 Q 和 K 采用 4-bank SRAM 结构，是本版本最主要的结构优化。原始串行点积每拍只能读取一个维度，计算一个 score 需要遍历 32 个维度；改成 4-bank 后，每拍可以读取 4 个连续维度并并行乘加，使点积循环次数从 32 次减少为 8 次。V 和 O 暂时仍采用单 bank SRAM，因为 V 累加涉及 `BLOCK_SIZE x D_HEAD` 的二维遍历，若同时改成并行结构会显著扩大状态机和地址控制复杂度。因此本设计采用“先优化点积瓶颈，再保留 V 路径稳定”的渐进式方案。

顶层控制方式采用集中式有限状态机。状态机按照 Flash Attention 的算法顺序拆成若干阶段，每个阶段只完成一种明确任务，例如点积读取、点积累加、score 缩放、softmax 最大值更新、指数查表、V 累加或输出归一化。这样设计有两个好处：第一，状态与算法步骤一一对应，便于调试和写报告；第二，同步 SRAM 和 Exp LUT 都存在一拍延迟，集中式状态机可以显式插入等待状态，避免读到旧数据。

状态机主要阶段如下：

```text
S_IDLE          等待写入和启动
S_COMP_INIT     初始化 Q block
S_ROW_INIT      初始化当前 query 行的 m、l、O_acc
S_DOT_RD        发起 4-bank Q/K SRAM 读
S_DOT_WAIT      等待同步 SRAM 数据
S_DOT_ACC       4 路乘加并累加 dot_acc
S_SCALE_ST      缩放 score，并处理 causal mask
S_SM_MAX        计算 block max 和 m_new
S_SM_CORR       发起 correction = exp(m_old - m_new)
S_SM_CORR_W     等待 correction 结果并修正历史累加值
S_SM_EXP        发起 exp(score - m_new)
S_SM_EXP_W      等待 exp 结果，写 p_buf 并累加 l_running
S_ACCUM_RD      发起 V SRAM 读
S_ACCUM_WAIT    等待 V 数据
S_ACCUM_MAC     累加 p * V
S_NEXT_BLK      切换到下一个 K/V block
S_RECIP_CALC    每行计算一次 reciprocal
S_NORMALIZE     逐维归一化并写 O SRAM
S_NEXT_ROW      切换到下一行 query
S_DONE          计算结束
```

该状态划分体现了本设计的基本思想：复杂的 attention 运算并不是一次性组合完成，而是被拆成一系列可综合、可观察、可验证的时序步骤。点积、softmax、V 累加和归一化之间通过寄存器传递中间结果，例如 `score_buf` 保存当前 block 的 score，`p_buf` 保存当前 block 的 softmax 权重，`o_acc` 保存当前行尚未归一化的输出累加结果。

## 5. 核心模块设计与源码说明

### 5.1 参数与定点格式设计

全局参数集中定义在 `flash_attn_params.vh` 中，保证 RTL、testbench 和参考模型使用一致的规模：

```verilog
parameter DATA_WIDTH    = 16;
parameter FRAC_BITS     = 8;
parameter SEQ_LEN       = 64;
parameter D_HEAD        = 32;
parameter BLOCK_SIZE    = 16;
parameter ACC_WIDTH     = 32;
parameter EXP_LUT_DEPTH = 256;
```

本设计选择 Q8.8 定点格式，是在精度、资源和实现复杂度之间的折中。Q8.8 可以表示约 `[-128, 127.996]` 的范围，对本项目随机输入和中间 softmax 权重已经足够；同时 16 bit 数据宽度便于映射到 FPGA DSP 和 BRAM。点积时两个 Q8.8 相乘得到 Q16.16，32 个维度累加后仍使用 32 bit `dot_acc` 保存，避免过早截断。score 缩放时再乘以 Q8.8 格式的 `SCALE_FACTOR=45`，最后右移 `2 * FRAC_BITS` 回到 Q8.8。

为了避免定点截断导致回绕，顶层对 score 写入和输出写回加入了 signed saturation。设计中采用两个函数分别处理 32 bit 和 64 bit 中间值：

```verilog
function signed [DATA_WIDTH-1:0] sat_acc_to_data;
function signed [DATA_WIDTH-1:0] sat64_to_data;
```

这两个函数的作用是将超出 INT16 范围的结果钳位到 `0x7fff` 或 `0x8000`，而不是直接截低 16 bit。这样在极端输入下，输出至少保持定点数值意义，不会因为二进制回绕产生符号错误。

### 5.2 Q/K 4-bank SRAM 设计

点积是 attention 中最主要的计算之一。若 Q/K SRAM 每拍只能读取一个元素，则每个 score 需要 32 次读和 32 次乘加。为了提高并行度，本设计将 Q 和 K 分别拆成 4 个 bank，每个 bank 存储一部分维度。外部写入接口仍保持原始线性地址，不增加 testbench 和顶层接口复杂度；内部根据地址低位决定写入哪个 bank。

地址映射关系如下：

```text
原始地址: addr = row * D_HEAD + dim
bank_id : dim % 4
bank_addr = row * (D_HEAD / 4) + dim / 4
```

由于 `D_HEAD=32` 且 `DOT_PAR=4`，每一行在每个 bank 中存储 8 个元素。连续 4 个维度会落在 4 个不同 bank 中，因此点积阶段可以无冲突地同时读取 `dim, dim+1, dim+2, dim+3`。

写入阶段的核心代码如下：

```verilog
q_wen[wr_addr[DOT_PAR_AW-1:0]] = 1;
q_waddr[wr_addr[DOT_PAR_AW-1:0]] = wr_addr >> DOT_PAR_AW;
q_wdata[wr_addr[DOT_PAR_AW-1:0]] = wr_data;
```

K 的写入逻辑与 Q 完全相同。这里 `DOT_PAR_AW=2`，因此 `wr_addr[1:0]` 正好对应 `dim % 4`。`wr_addr >> 2` 对应 `row * 8 + dim / 4`。这种映射方式不需要除法器，综合后只是位选择和移位。

### 5.3 4 路并行点积模块

本项目中虽然存在独立的 `dot_product.v`，但它要求一次性输入完整打包向量，不适合直接接到当前逐元素写入的 SRAM 结构。因此顶层采用 banked dot-product 思路：不改变外部接口，而是在 SRAM 内部提供 4 路并行读口。

点积读取阶段如下：

```verilog
S_DOT_RD: begin
    for (k = 0; k < DOT_PAR; k = k + 1) begin
        q_ren[k]   <= 1;
        k_ren[k]   <= 1;
        q_raddr[k] <= (blk_i * BLOCK_SIZE + row_cnt) * DOT_GROUPS +
                      (dim_cnt >> DOT_PAR_AW);
        k_raddr[k] <= (blk_j * BLOCK_SIZE + col_cnt) * DOT_GROUPS +
                      (dim_cnt >> DOT_PAR_AW);
    end
end
```

由于 SRAM 是同步读，读请求发出后不能立即使用数据，必须经过 `S_DOT_WAIT` 等待一拍。随后在 `S_DOT_ACC` 中使用 4 个 bank 的输出进行乘加。4 路乘积部分和由组合逻辑生成：

```verilog
always @(*) begin
    dot_parallel_sum = 0;
    for (dot_lane = 0; dot_lane < DOT_PAR; dot_lane = dot_lane + 1) begin
        dot_parallel_sum = dot_parallel_sum +
            ($signed(q_rdata[dot_lane]) * $signed(k_rdata[dot_lane]));
    end
end
```

状态机累加部分如下：

```verilog
S_DOT_ACC: begin
    dot_acc <= dot_acc + dot_parallel_sum;
    dim_cnt <= dim_cnt + DOT_PAR;
end
```

原始逐维点积中，`dim_cnt` 每次加 1，需要 32 轮；现在每次加 4，只需要 8 轮。当 `dim_cnt == D_HEAD - DOT_PAR` 时，说明最后一组 4 个维度已经读出并累加，下一状态进入 `S_SCALE_ST`。在同步 SRAM 三阶段结构下，点积阶段理论周期数从约 `32 x 3 = 96` 拍降低到 `8 x 3 = 24` 拍。

### 5.4 Score 缩放与 mask 处理

点积结果不能直接进入 softmax，因为 attention 需要乘以 `1/sqrt(d)` 缩放因子。对于 `D_HEAD=32`，该因子约为 0.1768，Q8.8 近似为 45。缩放代码如下：

```verilog
scaled_dot = (dot_acc * SCALE_FACTOR) >>> (2 * FRAC_BITS);
if (causal_mask_comb)
    score_buf[col_cnt] <= MIN_SCORE;
else
    score_buf[col_cnt] <= sat_acc_to_data(scaled_dot);
```

这里右移 `2 * FRAC_BITS` 的原因是：`dot_acc` 来源于 Q8.8 乘 Q8.8 的累加，带有 16 个小数位；再乘 Q8.8 缩放因子后，需要右移 16 位回到 Q8.8。若 causal mask 生效，则对应位置被写成 `MIN_SCORE`，使其在后续 softmax 中近似变为 0 权重。

`score_buf` 的作用是保存当前 query 行与当前 K block 中 16 个 key 的 score。保存整个 block 的 score 后，后续才能计算 block 最大值，并执行 online softmax 更新。

### 5.5 Exp 查找表设计

softmax 中的指数函数若直接用硬件实现，代价较高。因此本设计采用查找表近似。由于 online softmax 中输入形式为 `score - m_new` 或 `m_old - m_new`，理论上该值不大于 0，因此 LUT 只需要覆盖负数到 0 的区间。本项目选取 `[-8, 0]`，共 256 项。

输入裁剪和地址映射如下：

```verilog
assign x_clamped = (x_in < -16'sd2048) ? -16'sd2048 :
                   (x_in > 0) ? 0 : x_in;
assign lut_addr_raw = (x_clamped + 16'sd2048) >> 3;
assign lut_addr = (lut_addr_raw > 9'd255) ? 8'd255 : lut_addr_raw[7:0];
```

Q8.8 中 `-8.0` 对应 `-2048`。将输入加 2048 后，范围变为 `[0, 2048]`，右移 3 位相当于除以 8，得到约 256 个地址点。`x=0` 时原始地址可能为 256，因此需要饱和到 255，避免地址回绕。

该模块使用 `valid_in/valid_out` 表示一拍延迟。顶层状态机不会假定 exp 结果立即有效，而是在 `S_SM_CORR_W` 和 `S_SM_EXP_W` 中等待 `exp_valid_out`，这保证了同步时序的正确性。

### 5.6 Online Softmax 更新

online softmax 是本项目的算法核心。它允许设计在不保存完整 `N x N` score 矩阵的情况下得到正确 softmax 输出。对每一行 query，设计维护：

```text
m_running: 当前已经处理过的最大 score
l_running: 当前 softmax 分母
o_acc:     当前未归一化输出累加器
```

当前 block 的 16 个 score 写入 `score_buf` 后，组合逻辑求 block 最大值：

```verilog
always @(*) begin
    block_max_comb = score_buf[0];
    for (m = 1; m < BLOCK_SIZE; m = m + 1) begin
        if (score_buf[m] > block_max_comb)
            block_max_comb = score_buf[m];
    end
end
```

新的最大值为：

```verilog
m_new_reg <= (block_max_comb > m_running) ?
              block_max_comb : m_running;
```

如果 `m_new_reg` 大于旧的 `m_running`，历史 softmax 分母和历史输出累加器的基准发生变化，因此需要乘以 correction：

```verilog
correction = exp(m_running - m_new_reg)
```

RTL 中 correction 的作用体现在：

```verilog
l_running <= (l_running * $signed({1'b0, exp_result})) >>> FRAC_BITS;
for (k = 0; k < D_HEAD; k = k + 1)
    o_acc[k] <= (o_acc[k] * $signed({1'b0, exp_result})) >>> FRAC_BITS;
m_running <= m_new_reg;
```

随后状态机依次计算当前 block 中每个 `exp(score - m_new)`，写入 `p_buf`，并累加到 `l_running`。这种做法将 softmax 的分母更新和输出累加分开，使每一步都可以用定点乘法和加法实现。

### 5.7 V 累加与输出归一化

当当前 block 的 softmax 权重 `p_buf` 得到后，需要计算：

```text
O_acc += p * V
```

当前 V SRAM 仍然是单 bank，因此状态机逐列、逐维读取 V：

```verilog
o_acc[dim_cnt] <= o_acc[dim_cnt] +
    (($signed({1'b0, p_buf[col_cnt]}) * $signed(v_rdata)) >>> FRAC_BITS);
```

这里 `p_buf` 是 Q8.8 非负权重，`v_rdata` 是 Q8.8 有符号数，乘积右移 8 位后回到 Q8.8，再累加到 32 bit 的 `o_acc` 中。V 累加仍然串行，是当前设计后续可优化的主要部分之一。

所有 K/V block 处理结束后，需要执行：

```text
O = O_acc / l_running
```

如果每个维度都做一次除法，则每行需要 32 次除法，硬件资源开销较高。因此当前实现先在 `S_RECIP_CALC` 中每行计算一次倒数：

```verilog
if (l_running != 0)
    l_recip <= (64'd1 << RECIP_FRAC) / $unsigned(l_running);
else
    l_recip <= 0;
```

随后在 `S_NORMALIZE` 中使用乘法完成逐维归一化：

```verilog
norm_product = $signed(o_acc[dim_cnt]) * $signed({1'b0, l_recip});
if (l_recip != 0)
    o_wdata <= sat64_to_data(norm_product >>> (RECIP_FRAC - FRAC_BITS));
else
    o_wdata <= 0;
```

该设计将每行 32 次除法减少为 1 次倒数计算和 32 次乘法。虽然当前倒数仍然使用 `/` 运算符，但已经把除法数量大幅降低；后续可以将该 reciprocal 进一步替换成 LUT 初值加 Newton-Raphson 迭代。

### 5.8 输出读接口设计

计算完成后，输出矩阵 O 已经写入 O SRAM。为了让 testbench 能够逐项读取结果，顶层提供 `rd_req/rd_addr/rd_data/rd_valid` 接口。由于 O SRAM 同样是同步读，读请求发出后不能立即返回数据，因此设计中加入了 `rd_latency` 计数：

```verilog
if (rd_req && state == S_IDLE && rd_latency == 0) begin
    o_ren      <= 1;
    o_raddr    <= rd_addr;
    rd_latency <= 1;
end else if (rd_latency == 2) begin
    rd_valid   <= 1;
    rd_data    <= o_rdata;
    rd_latency <= 0;
end
```

该接口只允许在 `S_IDLE` 状态读取输出，避免计算过程中 O SRAM 被读写竞争。`rd_valid` 明确标识输出数据有效，testbench 可以等待该信号后再比较结果，从而避免早一拍采到旧数据。

## 6. Causal Mask 与 Sparse Skip

Causal mask 用于自回归模型推理，要求当前位置不能关注未来 token。顶层通过绝对位置比较生成 mask 条件：

```verilog
assign q_abs_idx = blk_i * BLOCK_SIZE + row_cnt;
assign kv_abs_idx = blk_j * BLOCK_SIZE + col_cnt;
assign causal_mask_comb = (CAUSAL_EN != 0) && (q_abs_idx < kv_abs_idx);
```

当 mask 生效时，对应 score 被写为 `MIN_SCORE`，从而在 softmax 中近似得到零权重。

Sparse skip 是一种近似优化。当当前 block 的最大 score 明显小于历史 running max 时，该 block 的 softmax 权重很小，可以跳过后续 exp 和 V 累加：

```verilog
assign m_running_ext = {{(ACC_WIDTH-DATA_WIDTH){m_running[DATA_WIDTH-1]}}, m_running};
assign sparse_threshold_ext = {{(ACC_WIDTH-DATA_WIDTH){SPARSE_THRESHOLD[DATA_WIDTH-1]}}, SPARSE_THRESHOLD};
assign block_max_ext = {{(ACC_WIDTH-DATA_WIDTH){block_max_comb[DATA_WIDTH-1]}}, block_max_comb};
assign sparse_cutoff_ext = m_running_ext - sparse_threshold_ext;
assign sparse_skip_comb = (SPARSE_EN != 0) &&
                          (m_running != MIN_SCORE) &&
                          (block_max_ext < sparse_cutoff_ext);
```

该优化默认关闭，开启后需要 Python 参考模型使用相同逻辑生成期望结果。它适合作为算法和硬件协同优化点，但会引入近似误差，因此需要单独评估精度和跳过率。

## 7. 参考模型与验证方法

项目使用 Python 定点参考模型生成测试向量。`gen_exp_lut.py` 生成指数 LUT，`gen_test_vectors.py` 生成 Q/K/V 输入和 `o_expected.hex`。参考模型中使用与 RTL 相同的定点格式、缩放因子和分块流程，从而保证对比标准一致。

Verilog 顶层 testbench 的流程如下：

```text
1. 从 hex 文件读取 Q/K/V 和期望输出
2. 复位 DUT
3. 依次写入 Q、K、V SRAM
4. 拉高 start 启动计算
5. 等待 done
6. 逐项读取 O SRAM
7. 与 o_expected.hex 比较
```

顶层输出共有 `64 x 32 = 2048` 个元素。testbench 对每个输出元素计算 `rd_data - o_exp[i]`，允许 `±5` 的 Q8.8 定点误差。README 中记录的仿真结果如下：

```text
tb_exp_approx: exp(0)=256, exp(-1)=97, exp(-2)=35
tb_dot_product: TEST 1 PASSED
tb_flash_attention_top: Total errors: 0 / 2048, ALL TESTS PASSED
tb_flash_attention_top_causal: Total errors: 0 / 2048, ALL TESTS PASSED
tb_flash_attention_top_sparse: Total errors: 0 / 2048, ALL TESTS PASSED
tb_flash_attention_top_causal_sparse: Total errors: 0 / 2048, ALL TESTS PASSED
```

结果说明，在当前随机测试向量和误差容忍范围内，普通模式、causal 模式、sparse 模式以及 causal+sparse 模式均能得到与参考模型一致的输出。

## 8. 当前不足

当前实现仍然是功能验证型原型。首先，点积阶段已经完成 4 路并行化，但整体 attention 计算还没有完全并行。V 累加阶段仍然逐列、逐维串行执行，每个 K/V block 仍需要遍历 `BLOCK_SIZE x D_HEAD` 个 V 元素；此外，Q 行在处理不同 K 列时仍会重复读取，尚未加入 Q tile buffer。因此当前优化主要降低了 score 点积阶段周期数，还没有完全消除整体数据通路瓶颈。

其次，部分辅助模块仍处于草稿或未集成状态。例如 `online_softmax.v` 没有真正完成 exp 接入和 `l_reg` 更新，`scale_mult.v` 的饱和逻辑也缺少单独测试。顶层目前主要采用手写状态机完成完整数据通路。

再次，虽然当前顶层已经对 score 缩放结果和最终输出写回加入了 signed saturation，并将 sparse skip 的阈值比较改为更宽位宽的 signed 运算，但边界验证仍需加强。现有随机测试能够覆盖基本功能，但对于极大极小输入、全 mask block、sparse 临界阈值等情况，还需要补充 directed test。

最后，综合流程已经做了基础整理，包括修正 Tcl 路径、只加入顶层实际使用的 RTL、添加 LUT 初始化文件和修正时钟约束。但由于当前环境没有 Vivado，也没有 Icarus Verilog 和 numpy，4 路并行点积改动仍需要在完整 WSL/conda 环境中实际运行 `make sim_top` 和 `make synth`，确认功能、资源、时序和 LUT 初始化均符合预期。

## 9. 后续优化方向

第一类优化是继续扩展计算并行化。当前已经将 Q/K SRAM 改为 4-bank 结构，使点积阶段每拍读取 4 个维度。后续可以将 `DOT_PAR` 扩展到 8 或 16，但需要评估乘加树时序和 DSP 资源。同时可以增加 Q/K tile buffer，将一行 Q 和一个 K block 缓存在寄存器或局部 SRAM 中，减少重复 SRAM 读取。V 累加阶段也可以参考 Q/K 的 bank 思路进行多路并行，从而进一步降低 `BLOCK_SIZE x D_HEAD` 串行累加开销。

第二类优化是 reciprocal 实现。目前 `S_RECIP_CALC` 中仍使用除法计算倒数。后续可以采用 LUT 初值加 Newton-Raphson 迭代的方法，用乘法和移位替代除法，在保证误差可控的同时降低资源开销。该优化也便于在报告中与原始除法实现进行资源和时序对比。

第三类优化是数值稳定性和验证覆盖。当前已加入基础饱和保护，但仍建议继续增加 directed test，包括全 0 输入、极大极小输入、causal 全 mask block、sparse 必跳和不跳边界、`l_running=0` 等情况。这样可以证明设计不仅在随机输入上正确，也能覆盖更多边界条件。

第四类优化是 sparse attention 的效果评估。当前 sparse skip 已经有参数化实现，但随机测试向量不一定能体现明显跳过率。后续可以构造具有明显局部注意力或块稀疏特征的输入，统计 skip block 数量、输出误差和周期减少比例，从而更完整地说明该优化的价值。

## 10. 总结

本课程设计完成了一个固定参数、定点化、可仿真的 Flash Attention RTL 加速器。设计实现了 Q/K/V 片上 SRAM 存储、4 路并行 score 点积计算、online softmax、指数 LUT、V 加权累加、输出归一化、causal mask 和 block-sparse skip 等关键功能。通过 Python 定点参考模型和 Verilog testbench，基础版本在多种模式下均能得到与参考模型一致的输出；4 路并行点积版本还需要在完整仿真环境中重新复验。

从硬件设计角度看，该项目已经形成了完整的数据通路和验证框架，能够体现 Flash Attention 减少中间矩阵存储的核心思想。同时，当前实现也保留了明确的优化空间，包括更高维度的点积并行、V 累加并行、访存带宽提升、Newton-Raphson reciprocal、数值边界测试和更完善的综合流程。后续若继续扩展，可以在保持现有验证框架的基础上逐步替换串行计算模块，最终形成性能更高、工程完整性更强的 FPGA attention 加速器原型。
