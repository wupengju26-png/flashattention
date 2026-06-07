"""
生成exp查找表的hex文件
供RTL中的exp_approx模块使用
"""

import numpy as np
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'sim', 'vectors')
os.makedirs(OUTPUT_DIR, exist_ok=True)

FRAC_BITS = 8
SCALE = 2 ** FRAC_BITS
LUT_DEPTH = 256

# 输入范围 [-8, 0], 均匀采样256个点
x_values = np.linspace(-8.0, 0.0, LUT_DEPTH)
exp_values = np.exp(x_values)

# 转为Q8.8定点
exp_fixed = np.clip(np.round(exp_values * SCALE), 0, 2**16 - 1).astype(np.uint16)

# 保存hex文件
filepath = os.path.join(OUTPUT_DIR, 'exp_lut.hex')
with open(filepath, 'w') as f:
    for val in exp_fixed:
        f.write(f"{val:04x}\n")

print(f"Generated exp LUT: {filepath}")
print(f"  Range: exp(-8)={exp_fixed[0]:04x} to exp(0)={exp_fixed[-1]:04x}")
print(f"  exp(0) = {exp_fixed[-1]} (should be ~{SCALE})")
