"""Week 6 · Transformer 部件（下）：softmax、注意力、RoPE（战场版）。

matrix-intuition Week 6 你写过玩具版，这一周升级成工业规格。
"""

import math

import torch
from torch import nn


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """数值稳定的 softmax：先减去该维最大值（不改变结果，防止 exp 溢出）。

    提示：x.max(dim=dim, keepdim=True).values → 减 → exp → 除以该维和。
    """
    raise NotImplementedError("TODO: Week 6 —— softmax")


def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                                 mask: torch.Tensor | None = None) -> torch.Tensor:
    """缩放点积注意力：softmax(QKᵀ/√d_k) V。

    Q: (..., n_q, d_k)，K/V: (..., n_k, d_k/d_v)
    mask: (..., n_q, n_k) bool 张量，False 的位置在 softmax 前置为 -inf。

    提示：scores.masked_fill(~mask, float("-inf"))；最后 @ V。
    """
    raise NotImplementedError("TODO: Week 6 —— 缩放点积注意力")


class RotaryPositionalEmbedding(nn.Module):
    """RoPE 旋转位置编码（真实版）：每两个维度组成一对，第 i 对按角度 pos/θ^(2i/d) 旋转。

    提示（教程 Week 6 第 4 章会带你推）：
    - inv_freq[i] = 1 / θ^(2i/d)，用 torch.arange(0, d_k, 2) 造 i 序列；
    - 角度表 angles = torch.outer(位置序列, inv_freq)，把 cos/sin 注册成 buffer：
      self.register_buffer("cos", angles.cos(), persistent=False)
    - forward：x_even = x[..., 0::2]、x_odd = x[..., 1::2]；
      out_even = x_even·cos − x_odd·sin；out_odd = x_even·sin + x_odd·cos；
      最后 torch.stack([out_even, out_odd], dim=-1).flatten(-2) 交错拼回。
    """

    def __init__(self, theta: float, d_k: int, max_seq_len: int):
        super().__init__()
        assert d_k % 2 == 0, "RoPE 要求维度是偶数（两两配对）"
        raise NotImplementedError("TODO: Week 6 —— RoPE 预计算")

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Week 6 —— RoPE 前向")
