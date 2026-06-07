"""
生成测试向量并导出为hex文件供RTL仿真使用
"""

import numpy as np
import os
from flash_attn_fixed import *

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'sim', 'vectors')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def env_flag(name):
    """读取 0/1 风格的环境变量开关。"""
    return os.environ.get(name, '0').lower() in ('1', 'true', 'yes', 'on')


def save_hex(filename, data):
    """将定点数组保存为hex文件 (每行一个数据)"""
    filepath = os.path.join(OUTPUT_DIR, filename)
    with open(filepath, 'w') as f:
        for val in data.flatten():
            unsigned = int(val) & 0xFFFF
            f.write(f"{unsigned:04x}\n")
    print(f"Saved: {filepath} ({data.size} values)")


def generate_test_vectors():
    """生成一组完整的测试向量"""
    np.random.seed(42)

    # 生成随机输入 (浮点 -> 定点)
    Q_float = np.random.randn(SEQ_LEN, D_HEAD).astype(np.float32) * 0.5
    K_float = np.random.randn(SEQ_LEN, D_HEAD).astype(np.float32) * 0.5
    V_float = np.random.randn(SEQ_LEN, D_HEAD).astype(np.float32) * 0.5

    Q = float_to_fixed(Q_float)
    K = float_to_fixed(K_float)
    V = float_to_fixed(V_float)

    # 运行参考模型
    causal_en = env_flag('CAUSAL_EN')
    sparse_en = env_flag('SPARSE_EN')
    sparse_threshold = int(os.environ.get('SPARSE_THRESHOLD', str(4 * SCALE)))
    O = flash_attention_block(
        Q, K, V,
        causal=causal_en,
        sparse=sparse_en,
        sparse_threshold=sparse_threshold
    )

    # 保存测试向量
    save_hex('q_input.hex', Q)
    save_hex('k_input.hex', K)
    save_hex('v_input.hex', V)
    save_hex('o_expected.hex', O)

    # 同时保存浮点版本用于精度对比
    O_float = fixed_to_float(O)
    np.save(os.path.join(OUTPUT_DIR, 'o_float.npy'), O_float)

    print(f"\n设计参数:")
    print(f"  SEQ_LEN={SEQ_LEN}, D_HEAD={D_HEAD}, BLOCK_SIZE={BLOCK_SIZE}")
    print(f"  定点格式: Q{TOTAL_BITS-FRAC_BITS}.{FRAC_BITS}")
    print(f"  CAUSAL_EN={int(causal_en)}, SPARSE_EN={int(sparse_en)}, SPARSE_THRESHOLD={sparse_threshold}")
    print(f"  输出范围: [{O.min()}, {O.max()}]")


if __name__ == '__main__':
    generate_test_vectors()
