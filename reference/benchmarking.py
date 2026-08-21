"""Week 10 · GPU 思维与性能剖析：算账与计时（参考答案）。

对应 learning-guide/week10。这一周的代码不多，重点是建立"算力/显存"的直觉。
"""

import time

import torch


def matmul_flops(m: int, n: int, k: int) -> int:
    """(m,k) @ (k,n) 矩阵乘的浮点运算次数：每个输出元素 k 次乘 + k 次加。"""
    return 2 * m * n * k


def tensor_bytes(shape: tuple[int, ...], dtype_bytes: int = 4) -> int:
    """一个张量占多少字节。"""
    n = 1
    for s in shape:
        n *= s
    return n * dtype_bytes


def adamw_memory_bytes(num_params: int, dtype_bytes: int = 4) -> int:
    """AdamW 训练的"静态显存"：参数 + 梯度 + 两个动量状态 = 4 份参数。"""
    return 4 * num_params * dtype_bytes


def arithmetic_intensity(flops: int, num_bytes: int) -> float:
    """算术强度：每读一个字节做几次浮点运算。越大越"计算受限"，越小越"带宽受限"。"""
    return flops / num_bytes


def time_operation(fn, warmup: int = 5, iters: int = 20) -> float:
    """测 fn 的平均耗时（秒）。CUDA 上先 synchronize 再计时才准。"""
    use_cuda = torch.cuda.is_available()
    for _ in range(warmup):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    if use_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters


def mixed_precision_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """在 autocast(bfloat16) 下做矩阵乘：PyTorch 自动把运算降到 bf16。"""
    device_type = "cuda" if a.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        return a @ b
