"""Week 1 · PyTorch 启蒙：从 numpy 到会"自己求导"的张量（参考答案）。

本模块的每个函数都对应 learning-guide/week01 的一节。
读法建议：先自己写 llmlab/torch_basics.py，再来对照。
"""

import torch


def make_tensor(data: list) -> torch.Tensor:
    """把嵌套 list 变成 float32 张量。"""
    return torch.tensor(data, dtype=torch.float32)


def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """逐元素相加（形状必须能广播）。"""
    return a + b


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """矩阵乘法：a 的列数必须等于 b 的行数。"""
    return a @ b


def row_sums(x: torch.Tensor) -> torch.Tensor:
    """对每一行求和（沿最后一维），结果少一维。"""
    return x.sum(dim=-1)


def broadcast_add_row(x: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """把行向量 row 加到 x 的每一行上（广播）。"""
    return x + row


def l2_normalize_rows(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """把每一行单位化：该行除以它的 L2 长度（用 eps 防除零）。"""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def cosine_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """两两余弦相似度矩阵：a 有 N 行、b 有 M 行，返回 (N, M)，第 (i, j) 格是 a[i] 与 b[j] 的夹角余弦。

    提示：这就是 attention 里 QK^T 的"归一化版"。
    """
    return l2_normalize_rows(a) @ l2_normalize_rows(b).T


def causal_mask(n: int) -> torch.Tensor:
    """n×n 的因果掩码（下三角为 True）：第 i 行只允许看 0..i 这些位置。"""
    return torch.tril(torch.ones(n, n, dtype=torch.bool))


def sum_of_squares(x: torch.Tensor) -> torch.Tensor:
    """f(x) = x 里所有元素的平方和（标量）。"""
    return (x * x).sum()


def value_and_grad(f, x: torch.Tensor):
    """对任意函数 f，返回 (f(x), f 在 x 处的梯度)。

    自动求导三步曲：requires_grad_(True) → 前向算出标量 y → y.backward() 后读 x.grad。
    """
    x = x.clone().detach().requires_grad_(True)
    y = f(x)
    y.backward()
    return y.detach(), x.grad.detach()


def gpu_available() -> bool:
    """本机有没有可用的 CUDA GPU。"""
    return torch.cuda.is_available()


def to_device(x: torch.Tensor, device: str | None = None) -> torch.Tensor:
    """把张量搬到指定设备；不传 device 时自动选 cuda（没有则 cpu）。"""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return x.to(device)
