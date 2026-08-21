"""Week 10 测试：算账与计时。"""

import time

import torch


def test_matmul_flops(mod):
    bm = mod("benchmarking")
    assert bm.matmul_flops(2, 3, 4) == 2 * 2 * 3 * 4
    assert bm.matmul_flops(1024, 1024, 1024) == 2 * 1024 ** 3


def test_tensor_bytes(mod):
    bm = mod("benchmarking")
    assert bm.tensor_bytes((2, 3), 4) == 24
    assert bm.tensor_bytes((1000, 1000), 4) == 4_000_000


def test_adamw_memory_bytes(mod):
    bm = mod("benchmarking")
    # 10 亿参数的模型，fp32 AdamW 静态显存 = 4 × 1e9 × 4 = 16 GB
    assert bm.adamw_memory_bytes(1_000_000_000, 4) == 16_000_000_000


def test_arithmetic_intensity(mod):
    bm = mod("benchmarking")
    assert bm.arithmetic_intensity(100, 50) == 2.0


def test_time_operation_measures_sleep(mod):
    bm = mod("benchmarking")
    t = bm.time_operation(lambda: time.sleep(0.005), warmup=1, iters=4)
    assert 0.004 < t < 0.05


def test_time_operation_returns_float(mod):
    bm = mod("benchmarking")
    x = torch.randn(64, 64)
    t = bm.time_operation(lambda: x @ x, warmup=1, iters=3)
    assert isinstance(t, float) and t >= 0


def test_mixed_precision_matmul(mod):
    bm = mod("benchmarking")
    a = torch.randn(32, 64)
    b = torch.randn(64, 16)
    out = bm.mixed_precision_matmul(a, b)
    assert out.dtype == torch.bfloat16
    # bf16 精度有限，和 fp32 结果比允许 ~5% 相对误差
    ref = a @ b
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 0.05
