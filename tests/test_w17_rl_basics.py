"""Week 17 测试：RL 基础零件。"""

import math

import torch


def test_discounted_returns_gamma_one(mod):
    rl = mod("rl_basics")
    assert rl.discounted_returns([1, 2, 3], gamma=1.0) == [6.0, 5.0, 3.0]


def test_discounted_returns_gamma_half(mod):
    rl = mod("rl_basics")
    # G_2 = 3；G_1 = 2 + 0.5·3 = 3.5；G_0 = 1 + 0.5·3.5 = 2.75
    assert rl.discounted_returns([1, 2, 3], gamma=0.5) == [2.75, 3.5, 3.0]


def test_normalize(mod):
    rl = mod("rl_basics")
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    out = rl.normalize(x)
    assert abs(out.mean().item()) < 1e-6
    assert abs(out.std().item() - 1.0) < 1e-3


def test_policy_gradient_loss(mod):
    rl = mod("rl_basics")
    log_probs = torch.tensor([math.log(0.5), math.log(0.25)])
    adv = torch.tensor([1.0, -2.0])
    # -(ln0.5·1 + ln0.25·(-2)) / 2 = -(-0.6931 + 2.7726)/2 = -1.0397
    assert abs(rl.policy_gradient_loss(log_probs, adv).item() - (-1.0397)) < 1e-3


def test_policy_gradient_sign(mod):
    """A>0 的样本，loss 下降应让 log p 变大（梯度方向检查）。"""
    rl = mod("rl_basics")
    log_probs = torch.tensor([math.log(0.2)], requires_grad=True)
    adv = torch.tensor([1.0])
    loss = rl.policy_gradient_loss(log_probs, adv)
    loss.backward()
    assert log_probs.grad.item() < 0  # 梯度为负 → 沿梯度反方向 log p 增大


def test_kl_divergence_same_distribution(mod):
    rl = mod("rl_basics")
    p = torch.log(torch.tensor([[0.5, 0.3, 0.2]]))
    assert abs(rl.kl_divergence(p, p).item()) < 1e-6


def test_kl_divergence_hand_computed(mod):
    rl = mod("rl_basics")
    # p = [0.5, 0.5], q = [0.25, 0.75]
    p = torch.log(torch.tensor([[0.5, 0.5]]))
    q = torch.log(torch.tensor([[0.25, 0.75]]))
    expected = 0.5 * math.log(0.5 / 0.25) + 0.5 * math.log(0.5 / 0.75)
    assert abs(rl.kl_divergence(p, q).item() - expected) < 1e-5
