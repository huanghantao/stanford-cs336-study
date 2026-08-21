"""Week 10 · GPU 思维与性能剖析：算账与计时（战场版）。

对应 learning-guide/week10。这一周的代码不多，重点是建立"算力/显存"的直觉。
"""

import time

import torch


def matmul_flops(m: int, n: int, k: int) -> int:
    """(m,k) @ (k,n) 矩阵乘的浮点运算次数。提示：每个输出元素 k 次乘 + k 次加。"""
    raise NotImplementedError("TODO: Week 10 —— 数 FLOPs")


def tensor_bytes(shape: tuple[int, ...], dtype_bytes: int = 4) -> int:
    """一个张量占多少字节。"""
    raise NotImplementedError("TODO: Week 10 —— 数字节")


def adamw_memory_bytes(num_params: int, dtype_bytes: int = 4) -> int:
    """AdamW 训练的"静态显存"。提示：参数 + 梯度 + m + v 共 4 份。"""
    raise NotImplementedError("TODO: Week 10 —— AdamW 显存")


def arithmetic_intensity(flops: int, num_bytes: int) -> float:
    """算术强度：每读一个字节做几次浮点运算。"""
    raise NotImplementedError("TODO: Week 10 —— 算术强度")


def time_operation(fn, warmup: int = 5, iters: int = 20) -> float:
    """测 fn 的平均耗时（秒）。

    提示：先跑 warmup 次热身；CUDA 上计时要先 torch.cuda.synchronize()，
    用 time.perf_counter() 取时间，最后除以 iters。
    """
    raise NotImplementedError("TODO: Week 10 —— 计时器")


def mixed_precision_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """在 autocast(bfloat16) 下做矩阵乘。

    提示：with torch.autocast(device_type=..., dtype=torch.bfloat16): return a @ b。
    device_type 是 "cuda" 或 "cpu"（看 a.is_cuda）。
    """
    raise NotImplementedError("TODO: Week 10 —— 混合精度矩阵乘")
