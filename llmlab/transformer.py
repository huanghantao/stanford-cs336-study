"""Week 7 · 组装 Transformer：你的第一个 GPT（战场版）。

依赖你在 Week 5-6 写好的部件（同包内的 modules.py / attention.py）——
先确保 `pytest tests -k "w05 or w06"` 全绿再开工。
"""

import torch
from torch import nn

from .attention import RotaryPositionalEmbedding, scaled_dot_product_attention
from .modules import Embedding, Linear, RMSNorm, SwiGLU


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力（带因果掩码，可选 RoPE）。

    提示（形状之旅：(B, T, d_model) → (B, H, T, d_k) → 注意力 → (B, T, d_model)）：
    - 四个投影：q/k/v/o_proj 都是 Linear(d_model, d_model)；
    - 投影后 .view(B, T, num_heads, d_k).transpose(1, 2) 让每个头独立成"批次"；
    - RoPE 只加在 q 和 k 上（v 不加！），positions = torch.arange(T)；
    - 因果掩码：torch.tril(torch.ones(T, T, dtype=torch.bool))；
    - 输出 .transpose(1, 2).reshape(B, T, d_model) 再过 o_proj。
    """

    def __init__(self, d_model: int, num_heads: int, rope: RotaryPositionalEmbedding | None = None):
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        raise NotImplementedError("TODO: Week 7 —— 多头注意力初始化")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Week 7 —— 多头注意力前向")


class TransformerBlock(nn.Module):
    """一个 Transformer 块（pre-norm 结构）：

        x = x + Attention(RMSNorm(x))
        x = x + SwiGLU(RMSNorm(x))
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int,
                 rope: RotaryPositionalEmbedding | None = None):
        super().__init__()
        raise NotImplementedError("TODO: Week 7 —— Block 初始化")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Week 7 —— Block 前向")


class TransformerLM(nn.Module):
    """完整的 Transformer 语言模型：

        token ids → Embedding → N × TransformerBlock → RMSNorm → Linear(lm head) → logits

    提示：blocks 用 nn.ModuleList；所有块共享同一份 RoPE 角度表；
    RoPE 的维度是 d_model // num_heads（每个头自己的 d_k）。
    """

    def __init__(self, vocab_size: int, d_model: int, num_layers: int, num_heads: int,
                 d_ff: int, rope_theta: float = 10000.0, max_seq_len: int = 256):
        super().__init__()
        raise NotImplementedError("TODO: Week 7 —— LM 初始化")

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Week 7 —— LM 前向")


def num_parameters(model: nn.Module) -> int:
    """数出模型一共有多少个可训练参数。提示：sum(p.numel() for p in model.parameters())。"""
    raise NotImplementedError("TODO: Week 7 —— 数参数")
