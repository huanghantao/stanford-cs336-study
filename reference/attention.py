"""Week 6 · Transformer 部件（下）：softmax、注意力、RoPE（参考答案）。

对应 learning-guide/week06。matrix-intuition Week 6 你写过玩具版，
这一周把它升级成工业规格：数值稳定的 softmax、带 mask 的注意力、多维多频率的 RoPE。
"""

import math

import torch
from torch import nn


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """数值稳定的 softmax：先减去该维最大值（不改变结果，防止 exp 溢出）。"""
    x = x - x.max(dim=dim, keepdim=True).values
    ex = x.exp()
    return ex / ex.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                                 mask: torch.Tensor | None = None) -> torch.Tensor:
    """缩放点积注意力：softmax(QKᵀ/√d_k) V。

    Q: (..., n_q, d_k)，K/V: (..., n_k, d_k/d_v)
    mask: (..., n_q, n_k) 的 bool 张量，False 的位置在 softmax 前置为 -inf。
    """
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return softmax(scores, dim=-1) @ V


class RotaryPositionalEmbedding(nn.Module):
    """RoPE 旋转位置编码（真实版）：每两个维度组成一对，第 i 对按角度 pos/θ^(2i/d) 旋转。

    构造时预计算好所有位置、所有频率的 cos/sin（叫"查表法"，前向时不用现算）。
    forward(x, token_positions)：x 形状 (..., seq_len, d_k)，token_positions 形状 (..., seq_len)。
    """

    def __init__(self, theta: float, d_k: int, max_seq_len: int):
        super().__init__()
        assert d_k % 2 == 0, "RoPE 要求维度是偶数（两两配对）"
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        # 频率：inv_freq[i] = θ^(-2i/d)，i = 0..d/2-1
        inv_freq = 1.0 / (theta ** (torch.arange(0, d_k, 2).float() / d_k))
        # 角度表：angles[pos, i] = pos * inv_freq[i]
        angles = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        cos = self.cos[token_positions]  # (..., seq, d/2)
        sin = self.sin[token_positions]
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        # 旋转矩阵 [[cos, -sin], [sin, cos]] 作用在每一对 (even, odd) 上
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        # 交错拼回去：(e0, o0, e1, o1, ...)
        out = torch.stack([out_even, out_odd], dim=-1)
        return out.flatten(-2)
