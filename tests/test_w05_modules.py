"""Week 5 测试：线性层、嵌入、归一化、SwiGLU。"""

import math

import torch


def test_linear_forward(mod):
    m = mod("modules")
    lin = m.Linear(3, 2)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]]))
    x = torch.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
    out = lin(x)
    assert out.shape == (2, 2)
    # 手算：row1 = [1-3, 4+3] = [-2, 7]；row2 = [0, 2]
    assert torch.allclose(out, torch.tensor([[-2.0, 7.0], [0.0, 2.0]]))


def test_linear_no_bias_and_init(mod):
    m = mod("modules")
    lin = m.Linear(512, 1024)
    assert not hasattr(lin, "bias") or lin.bias is None
    # 初始化标准差应接近 sqrt(2/(d_in+d_out))，且被截断在 ±3σ 内
    expected_std = math.sqrt(2.0 / (512 + 1024))
    assert abs(lin.weight.std().item() - expected_std) < 0.005
    assert lin.weight.abs().max().item() <= 3 * expected_std + 1e-6


def test_embedding_lookup(mod):
    m = mod("modules")
    emb = m.Embedding(10, 4)
    with torch.no_grad():
        emb.weight.copy_(torch.arange(40, dtype=torch.float32).reshape(10, 4))
    ids = torch.tensor([[1, 3], [7, 0]])
    out = emb(ids)
    assert out.shape == (2, 2, 4)
    assert torch.equal(out[0, 0], torch.tensor([4.0, 5.0, 6.0, 7.0]))
    assert torch.equal(out[1, 1], torch.tensor([0.0, 1.0, 2.0, 3.0]))


def test_rmsnorm_unit_rms(mod):
    m = mod("modules")
    norm = m.RMSNorm(4)
    x = torch.tensor([[3.0, 4.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    out = norm(x)
    # weight 全 1 时，每行的均方根应 ≈ 1
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones(2), atol=1e-5)
    # 方向不变（只是缩放）
    assert torch.allclose(out[0] / out[0].norm(), x[0] / x[0].norm(), atol=1e-5)


def test_rmsnorm_gain(mod):
    m = mod("modules")
    norm = m.RMSNorm(2)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([2.0, 3.0]))
    x = torch.tensor([[1.0, 1.0]])
    out = norm(x)
    # rms = 1 → out ≈ [2, 3]
    assert torch.allclose(out, torch.tensor([[2.0, 3.0]]), atol=1e-5)


def test_silu(mod):
    m = mod("modules")
    x = torch.tensor([0.0, 10.0, -10.0, 1.0])
    out = m.silu(x)
    assert abs(out[0].item() - 0.0) < 1e-6
    assert abs(out[1].item() - 10.0) < 1e-3       # 大正数 ≈ x
    assert abs(out[2].item() - 0.0) < 1e-3        # 大负数 ≈ 0
    # silu(1) = 1 * sigmoid(1) ≈ 0.7311
    assert abs(out[3].item() - 0.7311) < 1e-3


def test_swiglu_forward(mod):
    m = mod("modules")
    ffn = m.SwiGLU(d_model=2, d_ff=3)
    with torch.no_grad():
        ffn.w1.weight.copy_(torch.ones(3, 2))
        ffn.w2.weight.copy_(torch.ones(2, 3))
        ffn.w3.weight.copy_(torch.ones(3, 2))
    x = torch.tensor([[1.0, 1.0]])
    out = ffn(x)
    assert out.shape == (1, 2)
    # 手算：w1(x) = [2,2,2] → silu ≈ 2·sigmoid(2) ≈ 1.7616；w3(x) = [2,2,2]
    # 乘积 ≈ 3.5232 → w2 求和 ≈ 10.5697
    assert torch.allclose(out, torch.full((1, 2), 10.5697), atol=1e-3)
