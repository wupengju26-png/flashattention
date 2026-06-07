// Flash Attention 设计参数
// 数据格式: Q8.8 有符号定点

`ifndef FLASH_ATTN_PARAMS_VH
`define FLASH_ATTN_PARAMS_VH

parameter DATA_WIDTH   = 16;       // 总位宽
parameter FRAC_BITS    = 8;        // 小数位
parameter SEQ_LEN      = 64;       // 序列长度
parameter D_HEAD       = 32;       // head维度
parameter BLOCK_SIZE   = 16;       // 分块大小
parameter ACC_WIDTH    = 32;       // 累加器位宽 (防溢出)
parameter EXP_LUT_DEPTH = 256;    // exp查找表深度

`endif
