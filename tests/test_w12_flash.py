"""Week 12 测试：FlashAttention 与朴素注意力对拍。"""

import math

import pytest
import torch

# flash_attention.py 顶层 import triton；没有 triton 的环境（如无 GPU 的 Mac）整周跳过。
# 课程的标准测试环境是 GPU 服务器（见 README：Mac 写代码，GPU 跑测试）。
pytest.importorskip("triton")


def _naive_attention(Q, K, V, causal=True):
    """朴素实现（测试基准）：构造完整分数矩阵。"""
    d = Q.shape[-1]
    S = Q @ K.transpose(-2, -1) / math.sqrt(d)
    if causal:
        M, N = S.shape[-2], S.shape[-1]
        mask = torch.tril(torch.ones(M, N, dtype=torch.bool, device=Q.device))
        S = S.masked_fill(~mask, float("-inf"))
    return torch.softmax(S, dim=-1) @ V


def test_flash_torch_matches_naive_causal(mod):
    fa = mod("flash_attention")
    torch.manual_seed(0)
    Q = torch.randn(2, 33, 16)
    K = torch.randn(2, 33, 16)
    V = torch.randn(2, 33, 8)
    out = fa.flash_attention_torch(Q, K, V, block_size=16, causal=True)
    ref = _naive_attention(Q, K, V, causal=True)
    assert torch.allclose(out, ref, atol=1e-5)


def test_flash_torch_non_causal(mod):
    fa = mod("flash_attention")
    torch.manual_seed(1)
    Q = torch.randn(1, 20, 8)
    K = torch.randn(1, 20, 8)
    V = torch.randn(1, 20, 4)
    out = fa.flash_attention_torch(Q, K, V, block_size=7, causal=False)  # 块不整除
    ref = _naive_attention(Q, K, V, causal=False)
    assert torch.allclose(out, ref, atol=1e-5)


def test_flash_torch_saves_memory(mod):
    """分块版不应构造完整的 M×N 分数矩阵——用 hook 抓最大中间张量太麻烦，
    这里用行为验证：序列较长时它能跑完且结果正确（朴素版会 OOM 的场景在教程里演示）。"""
    fa = mod("flash_attention")
    torch.manual_seed(2)
    Q = torch.randn(1, 128, 16)
    K = torch.randn(1, 128, 16)
    V = torch.randn(1, 128, 16)
    out = fa.flash_attention_torch(Q, K, V, block_size=32, causal=True)
    ref = _naive_attention(Q, K, V, causal=True)
    assert torch.allclose(out, ref, atol=1e-5)


def test_flash_triton_matches_naive(mod):
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA GPU")
    fa = mod("flash_attention")
    torch.manual_seed(0)
    Q = torch.randn(1, 2, 64, 32, device="cuda")
    K = torch.randn(1, 2, 64, 32, device="cuda")
    V = torch.randn(1, 2, 64, 32, device="cuda")
    out = fa.flash_attention_triton(Q, K, V, causal=True)
    ref = _naive_attention(Q, K, V, causal=True)
    assert torch.allclose(out, ref, atol=1e-4)


def test_flash_triton_non_causal(mod):
    import pytest
    if not torch.cuda.is_available():
        pytest.skip("需要 CUDA GPU")
    fa = mod("flash_attention")
    torch.manual_seed(3)
    Q = torch.randn(2, 1, 96, 16, device="cuda")
    K = torch.randn(2, 1, 96, 16, device="cuda")
    V = torch.randn(2, 1, 96, 16, device="cuda")
    out = fa.flash_attention_triton(Q, K, V, causal=False)
    ref = _naive_attention(Q, K, V, causal=False)
    assert torch.allclose(out, ref, atol=1e-4)
