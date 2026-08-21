"""Week 11 测试：Triton vector add 与按行 softmax。"""

import torch

requires_cuda = torch.cuda.is_available()


def _skip():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA GPU")


def test_vector_add_small(mod):
    _skip()
    tk = mod("triton_kernels")
    a = torch.arange(10, device="cuda", dtype=torch.float32)
    b = torch.arange(10, 20, device="cuda", dtype=torch.float32)
    out = tk.vector_add(a, b)
    assert torch.equal(out, a + b)


def test_vector_add_non_multiples_of_block(mod):
    _skip()
    tk = mod("triton_kernels")
    torch.manual_seed(0)
    a = torch.randn(5003, device="cuda")
    b = torch.randn(5003, device="cuda")
    assert torch.equal(tk.vector_add(a, b), a + b)


def test_triton_softmax_matches_torch(mod):
    _skip()
    tk = mod("triton_kernels")
    torch.manual_seed(0)
    x = torch.randn(64, 100, device="cuda")  # 列数不是 2 的幂，考验 mask
    out = tk.triton_softmax(x)
    ref = torch.softmax(x, dim=-1)
    assert torch.allclose(out, ref, atol=1e-6)


def test_triton_softmax_large_values(mod):
    _skip()
    tk = mod("triton_kernels")
    x = torch.full((4, 128), 1000.0, device="cuda")
    out = tk.triton_softmax(x)
    assert not torch.isnan(out).any()
    assert torch.allclose(out, torch.full((4, 128), 1 / 128, device="cuda"))
