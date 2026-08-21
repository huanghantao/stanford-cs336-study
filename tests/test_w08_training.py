"""Week 8 测试：交叉熵、AdamW、学习率、裁剪、批次、存档。"""

import math

import numpy as np
import torch


# ---------- cross entropy / perplexity ----------

def test_cross_entropy_perfect_prediction(mod):
    tr = mod("training")
    logits = torch.tensor([[0.0, 0.0, 10.0]])  # 强烈预测 id=2
    targets = torch.tensor([2])
    assert tr.cross_entropy(logits, targets).item() < 1e-3


def test_cross_entropy_uniform(mod):
    tr = mod("training")
    logits = torch.zeros(2, 5)
    targets = torch.tensor([0, 3])
    # 均匀分布下交叉熵 = ln(5)
    assert abs(tr.cross_entropy(logits, targets).item() - math.log(5)) < 1e-5


def test_cross_entropy_hand_computed(mod):
    tr = mod("training")
    logits = torch.tensor([[2.0, 0.0, 0.0]])
    targets = torch.tensor([0])
    # softmax: e²/(e²+2) → -ln(e²/(e²+2)) = ln(1 + 2e⁻²) ≈ 0.2395
    assert abs(tr.cross_entropy(logits, targets).item() - 0.2395) < 1e-3


def test_cross_entropy_numerically_stable(mod):
    tr = mod("training")
    logits = torch.tensor([[1000.0, 1000.0, 1000.0]])
    targets = torch.tensor([1])
    loss = tr.cross_entropy(logits, targets)
    assert not torch.isnan(loss)
    assert abs(loss.item() - math.log(3)) < 1e-5


def test_perplexity(mod):
    tr = mod("training")
    logits = torch.zeros(4, 10)
    targets = torch.arange(4)
    assert abs(tr.perplexity(logits, targets) - 10.0) < 1e-4


# ---------- AdamW ----------

def test_adamw_quadratic_bowl(mod):
    tr = mod("training")
    # 最小化 f(x) = (x - c)²：参数应收敛到 c
    torch.manual_seed(0)
    x = torch.nn.Parameter(torch.zeros(5))
    c = torch.tensor([1.0, -2.0, 3.0, 0.5, -0.5])
    opt = tr.AdamW([x], lr=0.1, weight_decay=0.0)
    for _ in range(500):
        opt.zero_grad()
        loss = ((x - c) ** 2).sum()
        loss.backward()
        opt.step()
    assert torch.allclose(x.data, c, atol=1e-2)


def test_adamw_matches_torch_one_step(mod):
    tr = mod("training")
    torch.manual_seed(0)
    p1 = torch.nn.Parameter(torch.randn(4, 4))
    p2 = torch.nn.Parameter(p1.data.clone())
    grad = torch.randn(4, 4)
    p1.grad = grad.clone()
    p2.grad = grad.clone()
    mine = tr.AdamW([p1], lr=0.01, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)
    theirs = torch.optim.AdamW([p2], lr=0.01, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)
    mine.step()
    theirs.step()
    assert torch.allclose(p1.data, p2.data, atol=1e-6)


# ---------- lr schedule ----------

def test_cosine_schedule_shape(mod):
    tr = mod("training")
    lrs = [tr.cosine_lr_schedule(t, max_lr=1.0, min_lr=0.1, warmup_steps=10, total_steps=110)
           for t in range(0, 111)]
    assert abs(lrs[0] - 0.1) < 1e-9                 # warmup 起点
    assert abs(lrs[9] - 1.0) < 1e-9                 # warmup 终点到 max
    assert abs(lrs[110] - 0.1) < 1e-9               # 收尾到 min
    assert lrs[60] < lrs[10]                        # 中段在衰减
    assert all(b <= a + 1e-9 for a, b in zip(lrs[9:], lrs[10:]))  # 单调不增


# ---------- gradient clipping ----------

def test_gradient_clipping(mod):
    tr = mod("training")
    p = torch.nn.Parameter(torch.zeros(3))
    p.grad = torch.tensor([3.0, 4.0, 0.0])  # 范数 = 5
    norm = tr.gradient_clipping([p], max_norm=1.0)
    assert abs(norm - 5.0) < 1e-6
    assert abs(p.grad.norm().item() - 1.0) < 1e-5
    # 方向不变
    assert torch.allclose(p.grad / p.grad.norm(), torch.tensor([0.6, 0.8, 0.0]))


def test_gradient_clipping_noop_when_small(mod):
    tr = mod("training")
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([0.3, 0.4])  # 范数 0.5 < 1.0，不动
    tr.gradient_clipping([p], max_norm=1.0)
    assert torch.allclose(p.grad, torch.tensor([0.3, 0.4]))


# ---------- get_batch ----------

def test_get_batch_shapes_and_shift(mod):
    tr = mod("training")
    data = np.arange(1000)
    g = torch.Generator().manual_seed(0)
    x, y = tr.get_batch(data, batch_size=8, context_length=16, generator=g)
    assert x.shape == (8, 16) and y.shape == (8, 16)
    assert x.dtype == torch.long and y.dtype == torch.long
    # y 是 x 右移一位（在同一段数据上）
    for i in range(8):
        start = x[i, 0].item()
        assert torch.equal(y[i], x[i] + 1)
        assert torch.equal(y[i][:-1], x[i][1:])


def test_get_batch_deterministic_with_generator(mod):
    tr = mod("training")
    data = np.arange(500)
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    x1, _ = tr.get_batch(data, 4, 8, generator=g1)
    x2, _ = tr.get_batch(data, 4, 8, generator=g2)
    assert torch.equal(x1, x2)


# ---------- checkpoint ----------

def test_checkpoint_roundtrip(mod, tmp_path):
    tr = mod("training")
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 4)
    opt = tr.AdamW(model.parameters(), lr=0.01)
    # 走两步让 optimizer 有状态
    for _ in range(2):
        opt.zero_grad()
        model(torch.randn(2, 4)).sum().backward()
        opt.step()
    path = str(tmp_path / "ckpt.pt")
    tr.save_checkpoint(model, opt, 2, path)

    torch.manual_seed(123)  # 新模型权重不同
    model2 = torch.nn.Linear(4, 4)
    opt2 = tr.AdamW(model2.parameters(), lr=0.01)
    step = tr.load_checkpoint(path, model2, opt2)
    assert step == 2
    assert torch.allclose(model2.weight, model.weight)
    # 优化器状态（步数）也恢复了
    assert opt2.state[next(iter(opt2.param_groups[0]["params"]))]["t"] == 2
