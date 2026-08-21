"""Week 1 · PyTorch 启蒙：从 numpy 到会"自己求导"的张量（战场版：函数体待你实现）。

按 learning-guide/week01 的指示实现每个函数。提示都在 docstring 里。
"""

import torch


def make_tensor(data: list) -> torch.Tensor:
    """把嵌套 list 变成 float32 张量。

    提示：torch.tensor(...) ，记得指定 dtype。
    """
    raise NotImplementedError("TODO: Week 1 —— 造张量")


def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """逐元素相加（形状必须能广播）。"""
    raise NotImplementedError("TODO: Week 1 —— 逐元素加法")


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """矩阵乘法：a 的列数必须等于 b 的行数。提示：@ 运算符。"""
    raise NotImplementedError("TODO: Week 1 —— 矩阵乘法")


def row_sums(x: torch.Tensor) -> torch.Tensor:
    """对每一行求和（沿最后一维），结果少一维。提示：.sum(dim=...)。"""
    raise NotImplementedError("TODO: Week 1 —— 按行求和")


def broadcast_add_row(x: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """把行向量 row 加到 x 的每一行上（广播）。提示：直接加，PyTorch 会自动广播。"""
    raise NotImplementedError("TODO: Week 1 —— 广播加法")


def l2_normalize_rows(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """把每一行单位化：该行除以它的 L2 长度（用 eps 防除零）。

    提示：x.norm(dim=-1, keepdim=True) 得到每行长度；keepdim 让除法能广播。
    """
    raise NotImplementedError("TODO: Week 1 —— 行单位化")


def cosine_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """两两余弦相似度矩阵：a 有 N 行、b 有 M 行，返回 (N, M)。

    提示：先各自按行单位化，再一次矩阵乘。这就是 attention 里 QK^T 的"归一化版"。
    """
    raise NotImplementedError("TODO: Week 1 —— 余弦相似度矩阵")


def causal_mask(n: int) -> torch.Tensor:
    """n×n 的因果掩码（下三角为 True）：第 i 行只允许看 0..i 这些位置。

    提示：torch.ones(n, n, dtype=torch.bool) + torch.tril(...)。
    """
    raise NotImplementedError("TODO: Week 1 —— 因果掩码")


def sum_of_squares(x: torch.Tensor) -> torch.Tensor:
    """f(x) = x 里所有元素的平方和（标量）。"""
    raise NotImplementedError("TODO: Week 1 —— 平方和")


def value_and_grad(f, x: torch.Tensor):
    """对任意函数 f，返回 (f(x), f 在 x 处的梯度)。

    自动求导三步曲：requires_grad_(True) → 前向算出标量 y → y.backward() 后读 x.grad。
    注意先 clone().detach()，不要弄脏调用者的 x。
    """
    raise NotImplementedError("TODO: Week 1 —— 自动求导")


def gpu_available() -> bool:
    """本机有没有可用的 CUDA GPU。"""
    raise NotImplementedError("TODO: Week 1 —— GPU 检测")


def to_device(x: torch.Tensor, device: str | None = None) -> torch.Tensor:
    """把张量搬到指定设备；不传 device 时自动选 cuda（没有则 cpu）。"""
    raise NotImplementedError("TODO: Week 1 —— 设备迁移")
