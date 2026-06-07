"""
Flash Attention 定点参考模型
用于生成RTL仿真的测试向量和期望输出
"""

import numpy as np
import os

# === 定点数配置 ===
TOTAL_BITS = 16
FRAC_BITS = 8  # Q8.8格式
SCALE = 2 ** FRAC_BITS
MIN_SCORE = -2**(TOTAL_BITS-1)

# === 设计参数 ===
SEQ_LEN = 64
D_HEAD = 32
BLOCK_SIZE = 16  # Flash Attention分块大小

def float_to_fixed(x):
    """浮点转定点"""
    return np.clip(np.round(x * SCALE), -2**(TOTAL_BITS-1), 2**(TOTAL_BITS-1)-1).astype(np.int16)

def fixed_to_float(x):
    """定点转浮点"""
    return x.astype(np.float64) / SCALE

def fixed_mul(a, b):
    """定点乘法 (带截断)"""
    result = a.astype(np.int32) * b.astype(np.int32)
    return (result >> FRAC_BITS).astype(np.int16)

def fixed_exp_approx(x):
    """
    exp近似 — 与硬件LUT一致的范围裁剪近似
    输入: 定点数 (Q8.8)
    输出: 定点数 (Q8.8)
    硬件中用查找表实现
    """
    x_float = fixed_to_float(x)
    x_float = np.clip(x_float, -8.0, 0.0)
    result = np.exp(x_float)
    return float_to_fixed(result)


def flash_attention_block(Q, K, V, causal=False, sparse=False, sparse_threshold=4 * SCALE):
    """
    Flash Attention 分块算法 (定点版本)
    核心思想: 分块计算softmax, 维护running max和running sum

    参数:
        Q: [SEQ_LEN, D_HEAD] 定点
        K: [SEQ_LEN, D_HEAD] 定点
        V: [SEQ_LEN, D_HEAD] 定点
    返回:
        O: [SEQ_LEN, D_HEAD] 定点
    """
    N = Q.shape[0]
    d = Q.shape[1]
    Bc = BLOCK_SIZE  # K/V分块大小
    Br = BLOCK_SIZE  # Q分块大小

    O = np.zeros((N, d), dtype=np.int16)

    # 缩放因子 1/sqrt(d)
    scale = 1.0 / np.sqrt(d)
    scale_fixed = float_to_fixed(np.array([scale]))[0]

    num_blocks_kv = N // Bc
    num_blocks_q = N // Br

    for i in range(num_blocks_q):
        qi = Q[i*Br:(i+1)*Br, :]  # [Br, d]

        # running statistics
        m_i = np.full(Br, MIN_SCORE, dtype=np.int16)  # running max
        l_i = np.zeros(Br, dtype=np.int32)  # running sum (用更宽位宽)
        o_i = np.zeros((Br, d), dtype=np.int32)  # 累加输出

        for j in range(num_blocks_kv):
            kj = K[j*Bc:(j+1)*Bc, :]  # [Bc, d]
            vj = V[j*Bc:(j+1)*Bc, :]  # [Bc, d]

            # S = Q_i @ K_j^T * scale
            s_ij = np.zeros((Br, Bc), dtype=np.int16)
            for r in range(Br):
                for c in range(Bc):
                    dot = np.sum(qi[r].astype(np.int32) * kj[c].astype(np.int32))
                    dot = dot >> FRAC_BITS
                    dot = (dot * scale_fixed) >> FRAC_BITS
                    if causal and (i * Br + r) < (j * Bc + c):
                        s_ij[r, c] = MIN_SCORE
                    else:
                        s_ij[r, c] = np.clip(dot, -2**(TOTAL_BITS-1), 2**(TOTAL_BITS-1)-1)

            # Online softmax update
            m_ij = np.max(s_ij, axis=1).astype(np.int16)
            m_new = np.maximum(m_i, m_ij)
            skip_row = np.zeros(Br, dtype=bool)
            if sparse:
                skip_row = (m_i != MIN_SCORE) & (m_ij < (m_i - sparse_threshold))

            # exp(m_old - m_new) 用于修正旧的累加值
            correction = fixed_exp_approx(m_i - m_new)

            # exp(s - m_new)
            p_ij = np.zeros_like(s_ij)
            for r in range(Br):
                if not skip_row[r]:
                    p_ij[r, :] = fixed_exp_approx(s_ij[r, :] - m_new[r])

            # 更新 l 和 O
            for r in range(Br):
                if skip_row[r]:
                    continue
                l_i[r] = (l_i[r] * correction[r].astype(np.int32)) >> FRAC_BITS
                l_i[r] = l_i[r] + np.sum(p_ij[r, :].astype(np.int32))
                o_i[r, :] = (o_i[r, :] * correction[r].astype(np.int32)) >> FRAC_BITS
                for c in range(Bc):
                    o_i[r, :] += (p_ij[r, c].astype(np.int32) * vj[c].astype(np.int32)) >> FRAC_BITS

            m_i = np.where(skip_row, m_i, m_new)

        # 归一化: O = O / l
        for r in range(Br):
            if l_i[r] != 0:
                o_i[r, :] = (o_i[r, :] * SCALE) // l_i[r]
            O[i*Br:(i+1)*Br, :] = np.clip(o_i, -2**(TOTAL_BITS-1), 2**(TOTAL_BITS-1)-1).astype(np.int16)

    return O
