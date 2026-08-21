"""Week 17 · RL 启蒙：奖励、策略与梯度（参考答案）。

对应 learning-guide/week17。把"强化学习"拆成四个能手算的小函数。
"""

import torch


def discounted_returns(rewards: list[float], gamma: float = 1.0) -> list[float]:
    """折扣回报：G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...

    从后往前扫最方便：G_t = r_t + γ·G_{t+1}。
    """
    out = [0.0] * len(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        out[t] = running
    return out


def normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """标准化：减均值除标准差（优势函数的标配处理）。"""
    return (x - x.mean()) / (x.std() + eps)


def policy_gradient_loss(log_probs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """策略梯度损失：-mean( log π(a|s) · A )。

    直觉：A > 0 的动作被"加概率"（梯度下降让 -logp·A 变小 → logp 变大），
    A < 0 的动作被"减概率"。
    """
    return -(log_probs * advantages).mean()


def kl_divergence(log_probs_p: torch.Tensor, log_probs_q: torch.Tensor) -> torch.Tensor:
    """精确 KL 散度 KL(p ‖ q) = Σ p·(log p − log q)，输入是 log 概率分布（最后一维是类别）。"""
    p = log_probs_p.exp()
    return (p * (log_probs_p - log_probs_q)).sum(dim=-1).mean()
