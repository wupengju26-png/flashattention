#!/bin/bash
# 使用 Icarus Verilog 仿真 (开源免费)
# 安装: brew install icarus-verilog gtkwave

PROJ_ROOT=$(dirname $(dirname $(realpath $0)))
RTL_DIR=$PROJ_ROOT/rtl
TB_DIR=$PROJ_ROOT/tb
SIM_DIR=$PROJ_ROOT/sim

mkdir -p $SIM_DIR

echo "=== 编译 dot_product testbench ==="
iverilog -g2012 \
    -I $RTL_DIR/core \
    -o $SIM_DIR/tb_dot_product.vvp \
    $RTL_DIR/core/dot_product.v \
    $TB_DIR/tb_dot_product.v

if [ $? -eq 0 ]; then
    echo "=== 运行仿真 ==="
    cd $SIM_DIR && vvp tb_dot_product.vvp
    echo "=== 波形文件: $SIM_DIR/tb_dot_product.vcd ==="
    echo "查看波形: gtkwave $SIM_DIR/tb_dot_product.vcd"
else
    echo "编译失败!"
    exit 1
fi
