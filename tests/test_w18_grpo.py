"""Week 18 测试：GRPO 零件。"""

import math

import torch


def test_sequence_logprobs(mod):
    gr = mod("grpo")
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    ids = torch.tensor([0, 1])
    out = gr.sequence_logprobs(logits, ids)
    lp = torch.log_softmax(logits, dim=-1)
    assert torch.allclose(out, lp[0, 0] + lp[1, 1])


def test_group_advantages(mod):
    gr = mod("grpo")
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    adv = gr.compute_group_advantages(rewards)
    # 组内均值应 ≈ 0
    assert abs(adv.mean().item()) < 1e-5
    # 奖励越高优势越大（保序）
    assert adv[0, 3] > adv[0, 2] > adv[0, 1] > adv[0, 0]
    # 手算第一个：(1 - 2.5) / std([1,2,3,4])
    assert torch.allclose(adv[0, 0], torch.tensor(-1.5) / torch.tensor([1.0, 2.0, 3.0, 4.0]).std(), atol=1e-4)


def test_group_advantages_rowwise(mod):
    gr = mod("grpo")
    rewards = torch.tensor([[1.0, 2.0], [10.0, 20.0]])
    adv = gr.compute_group_advantages(rewards)
    # 两行各自归一化 → 两行数值应相同（都是 [-1, +1] 除std）
    assert torch.allclose(adv[0], adv[1], atol=1e-5)


def test_clip_surrogate_no_change(mod):
    gr = mod("grpo")
    lp = torch.tensor([math.log(0.3), math.log(0.5)])
    adv = torch.tensor([1.0, -1.0])
    # new == old → ratio = 1 → loss = -mean(A)
    loss = gr.clip_surrogate_loss(lp, lp, adv, clip_eps=0.2)
    assert abs(loss.item() - (-(1.0 - 1.0) / 2)) < 1e-6


def test_clip_surrogate_clips(mod):
    gr = mod("grpo")
    old = torch.tensor([0.0])
    new = torch.tensor([math.log(2.0)])  # ratio = 2，远超 1+ε=1.2
    adv = torch.tensor([1.0])
    loss = gr.clip_surrogate_loss(new, old, adv, clip_eps=0.2)
    # min(2·1, 1.2·1) = 1.2 → loss = -1.2
    assert abs(loss.item() - (-1.2)) < 1e-6


def test_k3_kl_zero_when_same(mod):
    gr = mod("grpo")
    lp = torch.tensor([math.log(0.3), math.log(0.7)])
    assert abs(gr.k3_kl(lp, lp).item()) < 1e-6


def test_k3_kl_hand_computed(mod):
    gr = mod("grpo")
    new = torch.tensor([math.log(0.6)])
    ref = torch.tensor([math.log(0.5)])
    # log r = log(0.5) - log(0.6) = log(5/6) ≈ -0.1823 → k3 = (5/6) + 0.1823 - 1 ≈ 0.0157
    assert abs(gr.k3_kl(new, ref).item() - 0.0157) < 1e-3


def test_k3_kl_nonnegative(mod):
    gr = mod("grpo")
    torch.manual_seed(0)
    new = torch.log_softmax(torch.randn(32, 10), dim=-1).gather(-1, torch.randint(0, 10, (32, 1))).squeeze(-1)
    ref = torch.log_softmax(torch.randn(32, 10), dim=-1).gather(-1, torch.randint(0, 10, (32, 1))).squeeze(-1)
    assert gr.k3_kl(new, ref).item() >= 0


def test_grpo_loss_combines_terms(mod):
    gr = mod("grpo")
    new = torch.tensor([math.log(0.6)])
    old = torch.tensor([math.log(0.5)])
    ref = torch.tensor([math.log(0.5)])
    adv = torch.tensor([1.0])
    total = gr.grpo_loss(new, old, ref, adv, clip_eps=0.2, beta=0.1)
    part1 = gr.clip_surrogate_loss(new, old, adv, 0.2)
    part2 = gr.k3_kl(new, ref)
    assert torch.allclose(total, part1 + 0.1 * part2)
