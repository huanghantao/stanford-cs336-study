"""Week 17 · RL 启蒙：奖励、策略与梯度（战场版）。

对应 learning-guide/week17。把"强化学习"拆成四个能手算的小函数。
"""

import torch


def discounted_returns(rewards: list[float], gamma: float = 1.0) -> list[float]:
    """折扣回报：G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + ...

    提示：从后往前扫，维护 running = r_t + γ·running。
    """
    raise NotImplementedError("TODO: Week 17 —— 折扣回报")


def normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """标准化：减均值除标准差（优势函数的标配处理）。"""
    raise NotImplementedError("TODO: Week 17 —— 标准化")


def policy_gradient_loss(log_probs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """策略梯度损失：-mean( log π(a|s) · A )。"""
    raise NotImplementedError("TODO: Week 17 —— 策略梯度损失")


def kl_divergence(log_probs_p: torch.Tensor, log_probs_q: torch.Tensor) -> torch.Tensor:
    """精确 KL 散度 KL(p ‖ q) = Σ p·(log p − log q)，输入是 log 概率分布（最后一维是类别）。

    提示：p = log_probs_p.exp()，乘差后在最后一维求和，再取平均。
    """
    raise NotImplementedError("TODO: Week 17 —— KL 散度")
