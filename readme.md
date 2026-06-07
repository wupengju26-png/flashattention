# Flash Attention 硬件加速器

数字集成电路课程设计 - 基于 FPGA 的 Flash Attention 推理加速器。

基础版本曾在 WSL + conda + Icarus Verilog 环境下完成 RTL 功能仿真：

```text
tb_exp_approx: exp(0)=256, exp(-1)=97, exp(-2)=35
tb_dot_product: TEST 1 PASSED
tb_flash_attention_top: Total errors: 0 / 2048, ALL TESTS PASSED
tb_flash_attention_top_causal: Total errors: 0 / 2048, ALL TESTS PASSED
tb_flash_attention_top_sparse: Total errors: 0 / 2048, ALL TESTS PASSED
tb_flash_attention_top_causal_sparse: Total errors: 0 / 2048, ALL TESTS PASSED
```

注意：当前版本在此基础上新增了 Q/K 4-bank、4 路并行点积和数值饱和保护。由于当前 Windows 环境缺少 `iverilog/vvp/numpy`，这些新增改动需要在 WSL/conda 环境中重新运行 `make all` 以及各优化模式仿真确认。

## 设计规格

- 数据格式：INT16 定点，Q8.8 有符号
- 序列长度：64
- Head 维度：32
- 分块大小：16
- 累加器位宽：32-bit
- Exp 查找表：256 项，覆盖 [-8, 0]
- 缩放因子：1/sqrt(32) 约等于 0.1768，Q8.8 表示为 45
- 目标平台：Xilinx Zynq-7020，当前重点为仿真和综合评估，不下板

## 算法原理

Flash Attention 通过分块和 online softmax 避免存储完整的 N x N attention score 矩阵。

```text
对每个 Q 块 i:
  对每行 row:
    初始化 m=-inf, l=0, O_acc=0
    对每个 K/V 块 j:
      1. S[row,:] = Q[row] * K_block_j^T
      2. S = S / sqrt(d)
      3. m_new = max(m, max(S))
      4. correction = exp(m_old - m_new)
      5. l = l * correction + sum(exp(S - m_new))
      6. O_acc = O_acc * correction + exp(S - m_new) * V_j
    归一化: O[row] = O_acc / l
```

RTL 顶层采用逐行、逐 K/V 块、逐列的计算方式。当前 Q/K SRAM 已改为 4-bank 结构，点积阶段每拍并行读取 4 个维度并累加；V 累加和输出归一化仍保持逐维串行。仓库中的 `rtl/core/dot_product.v` 仍是独立单元测试模块，顶层没有直接实例化该全向量打包点积模块，而是在状态机中实现 4 路 banked dot-product。

## 项目结构

```text
flashattention/
├── rtl/
│   ├── core/
│   │   ├── flash_attn_params.vh
│   │   ├── dot_product.v
│   │   ├── scale_mult.v
│   │   ├── exp_approx.v
│   │   ├── online_softmax.v
│   │   └── vec_max.v
│   ├── memory/
│   │   └── sram_dp.v
│   └── top/
│       └── flash_attention_top.v
├── tb/
│   ├── tb_flash_attention_top.v
│   ├── tb_dot_product.v
│   └── tb_exp_approx.v
├── ref_model/
│   ├── flash_attn_fixed.py
│   ├── gen_test_vectors.py
│   └── gen_exp_lut.py
├── scripts/
│   ├── run_sim.sh
│   └── synth.tcl
├── constraints/
│   └── timing.xdc
└── Makefile
```

## 当前实现状态

### 已完成

- Q/K 4-bank SRAM wrapper，V/O 单 bank SRAM wrapper
- Q/K/V 数据加载接口
- 输出读接口
- 顶层 Flash Attention 状态机
- Q8.8 定点点积、缩放、online softmax、V 累加和归一化
- 4 路并行 Q/K 点积读取与乘加
- Exp LUT 查表模块
- 顶层集成 testbench
- Causal mask 参数化开关
- Block-sparse skip 参数化开关
- 每行一次 reciprocal + 乘法归一化
- Python 定点参考模型和测试向量生成脚本
- Icarus Verilog 仿真流程

### 已修正的关键时序和定点问题

- `exp_approx.v` 中 `x=0` 时 LUT 地址由 256 回绕到 0 的问题已经修正为饱和到 255。
- `flash_attention_top.v` 中 exp 输出等待状态已经根据 `exp_valid_out` 停留，避免错过有效结果。
- `flash_attention_top.v` 中同步 SRAM 读已经增加等待状态：
  - `S_DOT_RD -> S_DOT_WAIT -> S_DOT_ACC`
  - `S_ACCUM_RD -> S_ACCUM_WAIT -> S_ACCUM_MAC`
- 输出 SRAM 读接口增加 `rd_latency`，避免 `rd_data` 早一拍采到旧值。
- V 累加表达式已加括号，确保执行 `o_acc += (p * V) >> FRAC_BITS`。
- 点积缩放已修正为 `(dot_acc * SCALE_FACTOR) >> (2 * FRAC_BITS)`，与参考模型一致。
- `S_NORMALIZE` 中原本每个维度一次的除法已经改为 `S_RECIP_CALC` 中每行计算一次 reciprocal，再在各维度用乘法归一化。
- Q/K 存储已由单 bank 改为 4-bank，点积阶段每次处理 4 个维度，`S_DOT_ACC` 循环次数由 32 次减少为 8 次。
- score 写入和输出写回已加入 signed saturation，避免 16-bit 截断回绕。
- sparse skip 阈值比较已改为 32-bit signed 扩展后计算，避免 `m_running - SPARSE_THRESHOLD` 下溢。
- `scripts/synth.tcl` 已改为基于脚本位置推导项目根目录，并添加 Vivado include 路径和 exp LUT 初始化文件。

### 仍需注意

- `rtl/core/online_softmax.v` 是独立模块草稿，当前没有被顶层实例化，功能也不完整。
- `rtl/core/scale_mult.v` 当前没有被顶层实例化，饱和逻辑仍建议后续单独 lint 和单测。
- `scripts/run_sim.sh` 目前只跑 `tb_dot_product`，完整仿真应优先使用 Makefile。
- 当前 Windows PowerShell 环境未安装 `iverilog/vvp/numpy/Vivado`，4 路并行点积改动需要在 WSL/conda 环境中重新运行完整仿真确认。

## 顶层状态机

当前顶层状态机包含同步 SRAM 和 exp 查表等待状态：

```text
S_IDLE
  -> S_COMP_INIT
  -> S_ROW_INIT
  -> S_DOT_RD -> S_DOT_WAIT -> S_DOT_ACC       重复 D_HEAD / 4 次
  -> S_SCALE_ST                                重复 BLOCK_SIZE 列
  -> S_SM_MAX
  -> S_SM_CORR -> S_SM_CORR_W                  等待 correction exp_valid_out
  -> S_SM_EXP -> S_SM_EXP_W                    重复 BLOCK_SIZE 列，等待 exp_valid_out
  -> S_ACCUM_RD -> S_ACCUM_WAIT -> S_ACCUM_MAC 重复 BLOCK_SIZE x D_HEAD
  -> S_NEXT_BLK                                重复 NUM_BLOCKS 个 K/V 块
  -> S_RECIP_CALC                              每行计算一次 1/l_running
  -> S_NORMALIZE                               重复 D_HEAD 次
  -> S_NEXT_ROW
  -> S_DONE
```

状态编码：

```text
0  S_IDLE          1  S_COMP_INIT     2  S_ROW_INIT
3  S_DOT_RD        4  S_DOT_ACC       5  S_SCALE_ST
6  S_SM_MAX        7  S_SM_CORR       8  S_SM_CORR_W
9  S_SM_EXP        10 S_SM_EXP_W      11 S_ACCUM_RD
12 S_ACCUM_MAC     13 S_NEXT_BLK      14 S_NORMALIZE
15 S_NEXT_ROW      16 S_DONE          17 S_DOT_WAIT
18 S_ACCUM_WAIT    19 S_RECIP_CALC
```

## 环境配置

推荐在 WSL/Linux 环境中运行。Windows 原生 PowerShell 可以查看文件，但 Makefile 和 shell 脚本更适合 Linux 环境。

```bash
conda create -n flashattn-hdl -c conda-forge python=3.11 numpy make iverilog verilator yosys
conda activate flashattn-hdl
```

进入项目目录：

```bash
cd /mnt/e/codex/flashattention-main
```

检查工具：

```bash
python --version
python -c "import numpy; print(numpy.__version__)"
make --version
iverilog -V
vvp -V
```

## 使用方法

### 1. 生成测试向量

```bash
make vectors
```

该目标会生成：

```text
sim/vectors/exp_lut.hex
sim/vectors/q_input.hex
sim/vectors/k_input.hex
sim/vectors/v_input.hex
sim/vectors/o_expected.hex
sim/vectors/o_float.npy
```

### 2. 运行单元仿真

```bash
make sim_exp
make sim_dot
```

### 3. 运行顶层仿真

```bash
make sim_top
```

通过时应看到：

```text
Total errors: 0 / 2048
ALL TESTS PASSED!
```

### 4. 一次性运行常用仿真

```bash
make vectors && make sim_exp && make sim_dot && make sim_top
```

注意：当前 `make all` 只包含 `vectors sim_dot sim_exp`，不会运行顶层仿真。

### 5. 运行优化模式仿真

```bash
make sim_top_causal
make sim_top_sparse
make sim_top_causal_sparse
```

这些目标会先用对应模式重新生成 `sim/vectors/o_expected.hex`，再用 iverilog 参数覆盖顶层 testbench 参数：

```text
CAUSAL_EN
SPARSE_EN
SPARSE_THRESHOLD
```

### 6. 查看波形

仿真会生成 VCD 波形文件：

```text
sim/tb_exp_approx.vcd
sim/tb_dot_product.vcd
sim/tb_flash_attention_top.vcd
```

可以用 GTKWave 打开：

```bash
gtkwave sim/tb_flash_attention_top.vcd
```

Windows 下也可以用 GTKWave 直接打开：

```text
E:\codex\flashattention-main\sim\tb_flash_attention_top.vcd
```

### 7. 综合

```bash
make synth
```

综合依赖 Vivado。`scripts/synth.tcl` 会根据脚本位置推导项目根目录，并把报告输出到 `sim/`。综合前应先运行 `make vectors`，确保 `sim/vectors/exp_lut.hex` 已生成。

## 优化方向可实现性评估

### 优化一：多维并行点积

已完成第一阶段：4 路 banked dot-product。

原始顶层点积是逐维串行读取 SRAM：

```text
每个 score 需要 D_HEAD 次 Q/K 读和累加
```

当前实现将 Q/K 存储拆成 4 个 bank。外部写入接口仍使用原始线性地址，内部按维度低 2 位选 bank：

```text
bank_id   = dim % 4
bank_addr = row * (D_HEAD / 4) + dim / 4
```

计算时，`S_DOT_RD` 每拍从 4 个 Q bank 和 4 个 K bank 读取连续 4 个维度，`S_DOT_ACC` 一次累加 4 个乘积：

```verilog
dot_acc <= dot_acc + dot_parallel_sum;
dim_cnt <= dim_cnt + DOT_PAR;
```

因此每个 score 的点积循环次数从 `D_HEAD=32` 次减少为 `D_HEAD/DOT_PAR=8` 次。由于同步 SRAM 仍保留 `S_DOT_RD -> S_DOT_WAIT -> S_DOT_ACC` 三阶段，点积阶段理论周期数约从 96 拍降低到 24 拍。

`rtl/core/dot_product.v` 仍没有直接接入顶层，因为它需要一次性输入打包后的完整向量；当前选择 banked dot-product 是为了在不改变外部写入接口的前提下获得并行度。

后续可继续优化：

- 将 `DOT_PAR` 从 4 扩展到 8 或 16，但需要评估乘加树时序和 DSP 资源。
- 对 V 累加也做多 bank 并行，进一步降低 `BLOCK_SIZE x D_HEAD` 的串行累加开销。
- 增加 Q/K tile buffer，减少重复读取同一行 Q 的次数。

完成度：第一阶段已实现，待重新仿真验证  
主要风险：bank 地址映射、乘加树时序和资源占用  
推荐程度：高，适合作为性能优化主线

### 优化二：Newton-Raphson 迭代求倒数

已经完成第一阶段实现，后续可继续替换为完整 Newton-Raphson。

原始归一化阶段在 `S_NORMALIZE` 中每个维度使用一次 `/`：

```verilog
o_wdata <= ((o_acc[dim_cnt] <<< FRAC_BITS) / l_running);
```

当前代码已经改为：

```text
S_RECIP_CALC: 每行计算一次 l_recip = 1 / l_running
S_NORMALIZE:  每个维度执行 O = o_acc * l_recip
```

这已经把每行 32 次除法减少为 1 次 reciprocal 计算和 32 次乘法。严格来说，当前实现还不是完整 Newton-Raphson 迭代；下一步可以把 `S_RECIP_CALC` 里的 reciprocal 计算替换成 LUT 初值 + 2 到 3 次 Newton-Raphson 迭代。

推荐实现方式：

```text
1. 根据 l_running 的高位做初值 LUT
2. 使用 2 到 3 次 Newton-Raphson 迭代
3. 得到 reciprocal
4. O = o_acc * reciprocal
```

完成度：第一阶段已实现并通过仿真  
可实现性：高  
剩余工作量：中  
主要风险：Newton-Raphson 初值 LUT、定点格式设计、误差验证  
推荐程度：高，适合继续做面积/时序优化对比

### 优化三：Block-Sparse Attention 跳过

已经完成参数化实现，并同步更新参考模型和 testbench。

基本判断逻辑可以放在 `S_SM_MAX` 之后：

```verilog
if (block_max_comb < m_running - SPARSE_THRESHOLD)
    next_state = S_NEXT_BLK;
```

当当前 K/V 块的最大 score 明显小于 running max 时，该块的 softmax 权重接近 0，可以跳过 exp 和 V 累加。

当前实现：

- RTL 参数：`SPARSE_EN`、`SPARSE_THRESHOLD`
- 默认关闭，不影响精确基线仿真
- `make sim_top_sparse` 和 `make sim_top_causal_sparse` 已通过

需要注意：

- 该优化会改变数值结果，不能继续用当前精确参考输出直接比较。
- 需要在 Python 参考模型中加入同样的 sparse skip 逻辑。
- 阈值应做成参数，例如 Q8.8 下 `4.0 = 1024`。
- 随机测试向量不一定能体现明显跳过率，最好增加专门构造的稀疏 attention 测试。

完成度：已实现并通过仿真  
可实现性：中到高  
剩余工作量：中  
主要风险：精度下降、测试标准变化、跳过率不稳定  
推荐程度：中到高，适合作为报告中的算法-硬件协同创新点

### 优化四：Causal Mask 支持

已经完成参数化实现，并同步更新参考模型和 testbench。

可在 `S_SCALE_ST` 写入 `score_buf[col_cnt]` 时判断当前位置是否为未来 token：

```verilog
if ((blk_i * BLOCK_SIZE + row_cnt) < (blk_j * BLOCK_SIZE + col_cnt))
    score_buf[col_cnt] <= 16'sh8000;
else
    score_buf[col_cnt] <= scaled_score;
```

当前实现：

- RTL 参数：`CAUSAL_EN`
- 默认关闭，不影响非 causal 基线仿真
- `make sim_top_causal` 和 `make sim_top_causal_sparse` 已通过

已经同步修改：

- Python 参考模型增加 causal mask 模式。
- 测试向量增加 causal expected output。
- testbench 可加入 `causal_en` 配置，或者固定测试 causal 版本。

完成度：已实现并通过仿真  
可实现性：高  
剩余工作量：小  
主要风险：后续如增加 runtime 控制接口，需要重新定义顶层控制寄存器  
推荐程度：高，功能完整性强

### 优化五：Double Buffering

理论上可实现，但当前架构下收益有限，工作量较大。

当前设计的 Q/K/V 在计算开始前已经全部加载到片上 SRAM，计算阶段没有外部存储预取接口。因此简单加入 ping-pong buffer 并不会自动隐藏外部访存延迟。

要让 double buffering 真正有意义，需要先引入：

- 外部数据流或 AXI/stream 加载接口
- K/V tile buffer
- 独立预取状态机
- 计算状态机和预取状态机之间的 buffer valid/ready 协议

可实现性：中  
工作量：高  
主要风险：接口复杂度明显增加，当前 testbench 也要重写  
推荐程度：低到中，不建议作为当前版本的首选优化

## 推荐优化路线

如果目标是课程设计报告和可验证结果，推荐优先级如下：

| 优化点 | 可实现性 | 工作量 | 推荐程度 | 说明 |
|--------|----------|--------|----------|------|
| Causal Mask | 已完成 | 小 | 高 | 参数化实现，已通过仿真 |
| Reciprocal 归一化 | 第一阶段完成 | 中 | 高 | 已从每维除法改为每行 reciprocal + 乘法 |
| 多维并行点积 | 第一阶段完成 | 中 | 高 | Q/K 已 4-bank，点积每拍 4 维乘加 |
| Block-Sparse 跳过 | 已完成 | 中 | 中到高 | 参数化近似跳过，已通过仿真 |
| Double Buffering | 中 | 高 | 低到中 | 当前架构缺少外部预取接口，性价比不高 |

推荐组合：

```text
第一优先级：Causal Mask + Newton-Raphson
第二优先级：继续扩展多维并行点积和 V 累加并行
第三优先级：Block-Sparse 跳过
暂缓：Double Buffering
```

理由：

- `Causal Mask` 最容易实现和验证，适合作为功能增强。
- `Newton-Raphson` 能直接替换当前 `/`，适合做综合面积和时序对比。
- `多维并行点积` 已完成 4 路第一阶段，后续收益主要来自更高并行度和 V 累加并行化。
- `Block-Sparse` 报告亮点强，但必须接受近似误差并更新参考模型。
- `Double Buffering` 更适合有外部存储流接口的版本，不适合当前全量预加载 SRAM 架构。

