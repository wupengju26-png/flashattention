# Flash Attention Hardware Accelerator - Makefile
# 支持 Icarus Verilog 仿真和 Vivado 综合

PROJ_ROOT := $(shell pwd)
RTL_DIR   := $(PROJ_ROOT)/rtl
TB_DIR    := $(PROJ_ROOT)/tb
SIM_DIR   := $(PROJ_ROOT)/sim
VEC_DIR   := $(SIM_DIR)/vectors

# Icarus Verilog
IVERILOG  := iverilog
VVP       := vvp
IV_FLAGS  := -g2012 -I $(RTL_DIR)/core -I $(RTL_DIR)/memory

# RTL源文件
RTL_CORE  := $(wildcard $(RTL_DIR)/core/*.v)
RTL_MEM   := $(wildcard $(RTL_DIR)/memory/*.v)
RTL_TOP   := $(wildcard $(RTL_DIR)/top/*.v)
RTL_ALL   := $(RTL_CORE) $(RTL_MEM) $(RTL_TOP)

.PHONY: all sim_dot sim_exp sim_top sim_top_causal sim_top_sparse sim_top_causal_sparse vectors vectors_causal vectors_sparse vectors_causal_sparse clean synth

all: vectors sim_dot sim_exp sim_top

# === 生成测试向量 ===
vectors:
	@echo "=== Generating test vectors ==="
	@mkdir -p $(VEC_DIR)
	cd ref_model && python3 gen_exp_lut.py
	cd ref_model && python3 gen_test_vectors.py

vectors_causal:
	@echo "=== Generating causal test vectors ==="
	@mkdir -p $(VEC_DIR)
	cd ref_model && python3 gen_exp_lut.py
	cd ref_model && CAUSAL_EN=1 python3 gen_test_vectors.py

vectors_sparse:
	@echo "=== Generating sparse test vectors ==="
	@mkdir -p $(VEC_DIR)
	cd ref_model && python3 gen_exp_lut.py
	cd ref_model && SPARSE_EN=1 SPARSE_THRESHOLD=1024 python3 gen_test_vectors.py

vectors_causal_sparse:
	@echo "=== Generating causal+sparse test vectors ==="
	@mkdir -p $(VEC_DIR)
	cd ref_model && python3 gen_exp_lut.py
	cd ref_model && CAUSAL_EN=1 SPARSE_EN=1 SPARSE_THRESHOLD=1024 python3 gen_test_vectors.py

# === 单元仿真 ===
sim_dot: $(SIM_DIR)/tb_dot_product.vvp
	@echo "=== Running dot_product simulation ==="
	cd $(SIM_DIR) && $(VVP) tb_dot_product.vvp

$(SIM_DIR)/tb_dot_product.vvp: $(RTL_DIR)/core/dot_product.v $(TB_DIR)/tb_dot_product.v
	@mkdir -p $(SIM_DIR)
	$(IVERILOG) $(IV_FLAGS) -o $@ $^

sim_exp: $(SIM_DIR)/tb_exp_approx.vvp
	@echo "=== Running exp_approx simulation ==="
	cd $(SIM_DIR) && $(VVP) tb_exp_approx.vvp

$(SIM_DIR)/tb_exp_approx.vvp: $(RTL_DIR)/core/exp_approx.v $(TB_DIR)/tb_exp_approx.v
	@mkdir -p $(SIM_DIR)
	$(IVERILOG) $(IV_FLAGS) -o $@ $^

# === 顶层仿真 ===
sim_top: vectors $(SIM_DIR)/tb_flash_attention_top.vvp
	@echo "=== Running top-level simulation ==="
	cd $(SIM_DIR) && $(VVP) tb_flash_attention_top.vvp

$(SIM_DIR)/tb_flash_attention_top.vvp: $(RTL_ALL) $(TB_DIR)/tb_flash_attention_top.v
	@mkdir -p $(SIM_DIR)
	$(IVERILOG) $(IV_FLAGS) -o $@ $^

sim_top_causal: vectors_causal $(SIM_DIR)/tb_flash_attention_top_causal.vvp
	@echo "=== Running causal top-level simulation ==="
	cd $(SIM_DIR) && $(VVP) tb_flash_attention_top_causal.vvp

$(SIM_DIR)/tb_flash_attention_top_causal.vvp: $(RTL_ALL) $(TB_DIR)/tb_flash_attention_top.v
	@mkdir -p $(SIM_DIR)
	$(IVERILOG) $(IV_FLAGS) -P tb_flash_attention_top.CAUSAL_EN=1 -o $@ $^

sim_top_sparse: vectors_sparse $(SIM_DIR)/tb_flash_attention_top_sparse.vvp
	@echo "=== Running sparse top-level simulation ==="
	cd $(SIM_DIR) && $(VVP) tb_flash_attention_top_sparse.vvp

$(SIM_DIR)/tb_flash_attention_top_sparse.vvp: $(RTL_ALL) $(TB_DIR)/tb_flash_attention_top.v
	@mkdir -p $(SIM_DIR)
	$(IVERILOG) $(IV_FLAGS) -P tb_flash_attention_top.SPARSE_EN=1 -P tb_flash_attention_top.SPARSE_THRESHOLD=1024 -o $@ $^

sim_top_causal_sparse: vectors_causal_sparse $(SIM_DIR)/tb_flash_attention_top_causal_sparse.vvp
	@echo "=== Running causal+sparse top-level simulation ==="
	cd $(SIM_DIR) && $(VVP) tb_flash_attention_top_causal_sparse.vvp

$(SIM_DIR)/tb_flash_attention_top_causal_sparse.vvp: $(RTL_ALL) $(TB_DIR)/tb_flash_attention_top.v
	@mkdir -p $(SIM_DIR)
	$(IVERILOG) $(IV_FLAGS) -P tb_flash_attention_top.CAUSAL_EN=1 -P tb_flash_attention_top.SPARSE_EN=1 -P tb_flash_attention_top.SPARSE_THRESHOLD=1024 -o $@ $^

# === Vivado综合 (不下板) ===
synth:
	@echo "=== Running Vivado synthesis ==="
	vivado -mode batch -source scripts/synth.tcl

# === 清理 ===
clean:
	rm -rf $(SIM_DIR)/*.vvp $(SIM_DIR)/*.vcd
	rm -rf $(VEC_DIR)
