"""Week 5 · Transformer 部件（上）：线性层、嵌入、归一化、前馈网络（参考答案）。

每个类都和 learning-guide/week05 的一节对应。所有部件都不用 bias（现代 LLM 惯例）。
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

    权重 W 的形状是 (d_out, d_in)：第 i 行是"第 i 个输出特征"的配方。
    初始化：均值 0、标准差 sqrt(2/(d_in+d_out)) 的截断正态（±3σ）。
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        std = math.sqrt(2.0 / (in_features + out_features))
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        _trunc_normal_(self.weight, std=std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x 的最后一维是 d_in，其余维随便（batch、seq……）
        return x @ self.weight.T


class Embedding(nn.Module):
    """嵌入层：给每个 token id 查一行向量（查表 = one-hot @ W 的快捷方式）。

    权重形状 (vocab_size, d_model)：第 t 行就是 token t 的"坐标"。
    初始化：标准正态截断到 ±3σ。
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        _trunc_normal_(self.weight, std=1.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """RMS 归一化：把每行向量缩放到"均方根≈1"，再逐维乘可学习的 gain。

    out = x / sqrt(mean(x²) + eps) * weight      （mean 沿最后一维）

    注意工程细节：先在 float32 里算完再转回原 dtype，防止半精度下溢。
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.float()
        rms = (x.pow(2).mean(dim=-1, keepdim=True) + self.eps).sqrt()
        return (x / rms * self.weight.float()).to(in_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU 激活：x * sigmoid(x)。"""
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    """SwiGLU 前馈网络：w2( silu(w1(x)) * w3(x) )。

    三个 Linear 都不带 bias；d_ff 通常取 8/3·d_model 附近的 64 的倍数。
    直觉：w1 是"门"（决定放多少过去），w3 是"内容"，w2 把通过门的内容投回 d_model。
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))
