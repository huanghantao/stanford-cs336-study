"""Week 18 · GRPO 实战：组内相对优势 + 裁剪目标 + KL 约束（参考答案）。

对应 learning-guide/week18。GRPO 的三板斧：
  1. 每个问题采 G 个回答，用"组内相对好坏"当优势（省掉 value model）；
  2. PPO 式裁剪目标，防止一步迈太大；
  3. 对参考模型的 KL 惩罚（k3 估计），防止跑偏。
"""

import torch


def sequence_logprobs(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """模型给一整段 token 序列的 log 概率：把每位置正确 token 的 log p 加起来。

    logits: (T, V)（位置 t 预测 ids[t]，即外部已做好移位对齐）；ids: (T,)。
    """
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    log_probs = shifted - shifted.exp().sum(dim=-1).log().unsqueeze(-1)
    return log_probs.gather(-1, ids.unsqueeze(-1)).squeeze(-1).sum()


def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """组内相对优势：每个回答的奖励减去组均值、除以组标准差。

    rewards: (B, G)——B 个问题，每个问题 G 个回答；返回同形状的优势。
    同一个问题的 G 个回答互相比较：比组内平均好 → 正优势，差 → 负优势。
    """
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True)
    return (rewards - mean) / (std + eps)


def clip_surrogate_loss(new_logprobs: torch.Tensor, old_logprobs: torch.Tensor,
                        advantages: torch.Tensor, clip_eps: float = 0.2) -> torch.Tensor:
    """PPO/GRPO 的裁剪目标（取负号变成损失）：

    ratio = exp(new − old)；loss = −mean( min(ratio·A, clip(ratio, 1±ε)·A) )
    """
    ratio = (new_logprobs - old_logprobs).exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages
    return -torch.minimum(unclipped, clipped).mean()


def k3_kl(new_logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    """KL(新策略 ‖ 参考策略) 的 k3 估计：exp(log r) − log r − 1，其中 log r = ref − new。

    性质：永远非负，两个分布相同时为 0。
    """
    log_r = ref_logprobs - new_logprobs
    return (log_r.exp() - log_r - 1).mean()


def grpo_loss(new_logprobs: torch.Tensor, old_logprobs: torch.Tensor,
              ref_logprobs: torch.Tensor, advantages: torch.Tensor,
              clip_eps: float = 0.2, beta: float = 0.0) -> torch.Tensor:
    """GRPO 总损失 = 裁剪目标损失 + β · KL 惩罚。"""
    return clip_surrogate_loss(new_logprobs, old_logprobs, advantages, clip_eps) \
        + beta * k3_kl(new_logprobs, ref_logprobs)
