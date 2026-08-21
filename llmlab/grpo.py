"""Week 18 · GRPO 实战：组内相对优势 + 裁剪目标 + KL 约束（战场版）。

对应 learning-guide/week18。GRPO 的三板斧：
  1. 每个问题采 G 个回答，用"组内相对好坏"当优势（省掉 value model）；
  2. PPO 式裁剪目标，防止一步迈太大；
  3. 对参考模型的 KL 惩罚（k3 估计），防止跑偏。
"""

import torch


def sequence_logprobs(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """模型给一整段 token 序列的 log 概率：把每位置正确 token 的 log p 加起来。

    提示：和 Week 8 交叉熵同一套数值稳定写法，只是 gather 后取 sum 而不是 -mean。
    """
    raise NotImplementedError("TODO: Week 18 —— 序列 log 概率")


def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """组内相对优势：每个回答的奖励减去组均值、除以组标准差。

    rewards: (B, G)；提示：mean/std 都沿 dim=-1 并 keepdim。
    """
    raise NotImplementedError("TODO: Week 18 —— 组内优势")


def clip_surrogate_loss(new_logprobs: torch.Tensor, old_logprobs: torch.Tensor,
                        advantages: torch.Tensor, clip_eps: float = 0.2) -> torch.Tensor:
    """PPO/GRPO 的裁剪目标（取负号变成损失）。

    提示：ratio = (new - old).exp()；
    loss = -torch.minimum(ratio·A, ratio.clamp(1-ε, 1+ε)·A).mean()。
    """
    raise NotImplementedError("TODO: Week 18 —— 裁剪目标")


def k3_kl(new_logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
    """KL(新策略 ‖ 参考策略) 的 k3 估计：exp(log r) − log r − 1，其中 log r = ref − new。"""
    raise NotImplementedError("TODO: Week 18 —— k3 KL 估计")


def grpo_loss(new_logprobs: torch.Tensor, old_logprobs: torch.Tensor,
              ref_logprobs: torch.Tensor, advantages: torch.Tensor,
              clip_eps: float = 0.2, beta: float = 0.0) -> torch.Tensor:
    """GRPO 总损失 = 裁剪目标损失 + β · KL 惩罚。"""
    raise NotImplementedError("TODO: Week 18 —— GRPO 总损失")
