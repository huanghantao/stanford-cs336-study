"""Week 11 · Triton 入门：用 Python 写 GPU kernel（参考答案）。

对应 learning-guide/week11。两个 kernel：
  1. vector add —— 体验 grid/program/指针 的基本套路；
  2. 按行 softmax —— 体验"一个 program 处理一行"的分块归约。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """每个 program 负责 BLOCK_SIZE 个元素：算出自己管哪段 → 读 → 加 → 写。"""
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def vector_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Triton 版逐元素加法（输入需为一维、CUDA 张量）。"""
    assert a.is_cuda and b.is_cuda and a.shape == b.shape
    a = a.contiguous()
    b = b.contiguous()
    out = torch.empty_like(a)
    n = a.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _add_kernel[grid](a, b, out, n, BLOCK_SIZE=BLOCK_SIZE)
    return out


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    """一个 program 处理一行：整行读进 SRAM → 减最大值 → exp → 归一化 → 写回。"""
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float("-inf"))
    x = x - tl.max(x, axis=0)
    ex = tl.exp(x)
    out = ex / tl.sum(ex, axis=0)
    tl.store(out_ptr + row * n_cols + cols, out, mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Triton 版按行 softmax（要求：二维 CUDA 张量，列数不超过 BLOCK_SIZE）。"""
    assert x.is_cuda and x.dim() == 2
    x = x.contiguous()
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    out = torch.empty_like(x)
    _softmax_kernel[(n_rows,)](x, out, n_cols, BLOCK_SIZE=BLOCK_SIZE)
    return out
