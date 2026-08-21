"""Week 5 · Transformer 部件（上）：线性层、嵌入、归一化、前馈网络（战场版）。

按 learning-guide/week05 的指示实现。所有部件都不用 bias（现代 LLM 惯例）。
"""

import math

import torch
from torch import nn


def _trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0,
                   a: float = -3.0, b: float = 3.0) -> torch.Tensor:
    """截断正态初始化：超出 [a, b] 个标准差的值重采（已给定，直接用）。"""
    return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a * std, b=b * std)


class Linear(nn.Module):
    """线性层 y = xWᵀ（不接 bias）。

    提示：
    - self.weight = nn.Parameter(torch.empty(out_features, in_features))
    - 初始化 std = sqrt(2/(d_in+d_out))，用上面给的 _trunc_normal_
    - forward：x @ self.weight.T（想想为什么形状对得上）
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        raise NotImplementedError("TODO: Week 5 —— Linear 初始化")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Week 5 —— Linear 前向")


class Embedding(nn.Module):
    """嵌入层：给每个 token id 查一行向量。

    提示：weight 形状 (vocab_size, d_model)，标准正态截断 ±3σ；forward 就是
    self.weight[token_ids]（PyTorch 支持用整数张量当下标）。
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        raise NotImplementedError("TODO: Week 5 —— Embedding 初始化")

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Week 5 —— Embedding 前向")


class RMSNorm(nn.Module):
    """RMS 归一化：把每行向量缩放到"均方根≈1"，再逐维乘可学习的 gain。

    out = x / sqrt(mean(x²) + eps) * weight      （mean 沿最后一维）

    提示：
    - __init__：self.weight = nn.Parameter(torch.ones(d_model))
    - forward：先 x.float()，算完再 .to(原 dtype)；
      均方根 = (x.pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        raise NotImplementedError("TODO: Week 5 —— RMSNorm 初始化")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Week 5 —— RMSNorm 前向")


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU 激活：x * sigmoid(x)。提示：torch.sigmoid。"""
    raise NotImplementedError("TODO: Week 5 —— SiLU")


class SwiGLU(nn.Module):
    """SwiGLU 前馈网络：w2( silu(w1(x)) * w3(x) )。

    提示：三个 Linear（都不带 bias）：w1/w3 是 d_model→d_ff，w2 是 d_ff→d_model。
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        raise NotImplementedError("TODO: Week 5 —— SwiGLU 初始化")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Week 5 —— SwiGLU 前向")
