"""Week 11 · Triton 入门：用 Python 写 GPU kernel（战场版）。

对应 learning-guide/week11。教程会逐行带你写这两个 kernel。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """每个 program 负责 BLOCK_SIZE 个元素。

    提示：
      pid = tl.program_id(axis=0)
      offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
      mask = offsets < n_elements
      tl.load(x_ptr + offsets, mask=mask) / tl.store(out_ptr + offsets, 值, mask=mask)
    """
    raise NotImplementedError("TODO: Week 11 —— vector add kernel")


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Triton 版逐元素加法（输入需为一维、CUDA 张量）。

    提示：out = torch.empty_like(a)；grid = (triton.cdiv(n, BLOCK_SIZE),)；
    启动 kernel：_add_kernel[grid](a, b, out, n, BLOCK_SIZE=1024)。
    """
    raise NotImplementedError("TODO: Week 11 —— vector add 启动器")


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    """一个 program 处理一行。

    提示：
      row = tl.program_id(axis=0)；cols = tl.arange(0, BLOCK_SIZE)；mask = cols < n_cols
      tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf"))
      减最大值（tl.max(x, axis=0)）→ tl.exp → 除以 tl.sum → tl.store。
    """
    raise NotImplementedError("TODO: Week 11 —— softmax kernel")


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Triton 版按行 softmax（要求：二维 CUDA 张量）。

    提示：BLOCK_SIZE = triton.next_power_of_2(n_cols)；grid = (n_rows,)。
    """
    raise NotImplementedError("TODO: Week 11 —— softmax 启动器")
