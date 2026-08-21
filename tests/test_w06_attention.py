"""Week 6 测试：softmax、缩放点积注意力、RoPE。"""

import math

import torch


# ---------- softmax ----------

def test_softmax_sums_to_one(mod):
    at = mod("attention")
    x = torch.randn(3, 5)
    out = at.softmax(x, dim=-1)
    assert torch.allclose(out.sum(dim=-1), torch.ones(3), atol=1e-6)


def test_softmax_uniform(mod):
    at = mod("attention")
    x = torch.zeros(4)
    out = at.softmax(x)
    assert torch.allclose(out, torch.full((4,), 0.25))


def test_softmax_numerically_stable(mod):
    at = mod("attention")
    x = torch.tensor([1000.0, 1000.0, 1000.0])
    out = at.softmax(x)
    assert not torch.isnan(out).any()
    assert torch.allclose(out, torch.full((3,), 1 / 3))


def test_softmax_shift_invariant(mod):
    at = mod("attention")
    x = torch.tensor([1.0, 2.0, 3.0])
    assert torch.allclose(at.softmax(x), at.softmax(x + 100), atol=1e-6)


# ---------- scaled dot-product attention ----------

def test_sdpa_hand_computed(mod):
    at = mod("attention")
    Q = torch.tensor([[1.0, 0.0]])
    K = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    V = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    out = at.scaled_dot_product_attention(Q, K, V)
    # scores = [1/√2, 0] → softmax ≈ [0.6698, 0.3302] → out ≈ [1.6605, 2.6605]
    assert torch.allclose(out, torch.tensor([[1.6605, 2.6605]]), atol=1e-3)


def test_sdpa_mask_blocks_future(mod):
    at = mod("attention")
    torch.manual_seed(0)
    Q = torch.randn(4, 3)
    K = torch.randn(4, 3)
    V = torch.randn(4, 5)
    n = 4
    mask = torch.tril(torch.ones(n, n, dtype=torch.bool))
    out1 = at.scaled_dot_product_attention(Q, K, V, mask=mask)
    # 改动"未来"的 K/V，过去位置的输出不应变化
    K2, V2 = K.clone(), V.clone()
    K2[3] += 100
    V2[3] += 100
    out2 = at.scaled_dot_product_attention(Q, K2, V2, mask=mask)
    assert torch.allclose(out1[0], out2[0], atol=1e-5)
    assert torch.allclose(out1[2], out2[2], atol=1e-5)


def test_sdpa_batched(mod):
    at = mod("attention")
    Q = torch.randn(2, 3, 4, 8)
    K = torch.randn(2, 3, 4, 8)
    V = torch.randn(2, 3, 4, 6)
    out = at.scaled_dot_product_attention(Q, K, V)
    assert out.shape == (2, 3, 4, 6)


# ---------- RoPE ----------

def test_rope_position_zero_is_identity(mod):
    at = mod("attention")
    rope = at.RotaryPositionalEmbedding(theta=10000.0, d_k=4, max_seq_len=8)
    x = torch.randn(1, 8, 4)
    pos = torch.zeros(1, 8, dtype=torch.long)
    out = rope(x, pos)
    assert torch.allclose(out, x, atol=1e-6)


def test_rope_preserves_norm(mod):
    at = mod("attention")
    rope = at.RotaryPositionalEmbedding(theta=10000.0, d_k=8, max_seq_len=16)
    x = torch.randn(2, 16, 8)
    pos = torch.arange(16).unsqueeze(0).expand(2, 16)
    out = rope(x, pos)
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_hand_computed_pair(mod):
    at = mod("attention")
    # d_k=2：只有一对维度，pos=1 时转角 = 1/θ^0 = 1 弧度
    rope = at.RotaryPositionalEmbedding(theta=10000.0, d_k=2, max_seq_len=4)
    x = torch.tensor([[1.0, 0.0]])
    pos = torch.tensor([1])
    out = rope(x, pos)
    # 旋转 1 弧度：(cos1, sin1) ≈ (0.5403, 0.8415)
    assert torch.allclose(out, torch.tensor([[0.5403, 0.8415]]), atol=1e-3)


def test_rope_relative_position(mod):
    at = mod("attention")
    rope = at.RotaryPositionalEmbedding(theta=10000.0, d_k=8, max_seq_len=32)
    torch.manual_seed(0)
    q = torch.randn(8)
    k = torch.randn(8)
    # <R_m q, R_n k> 只应依赖相对位置 m-n
    def score(m, n):
        q_rot = rope(q.unsqueeze(0), torch.tensor([m]))[0]
        k_rot = rope(k.unsqueeze(0), torch.tensor([n]))[0]
        return (q_rot @ k_rot).item()
    assert abs(score(5, 2) - score(10, 7)) < 1e-4
    assert abs(score(7, 2) - score(12, 7)) < 1e-4
