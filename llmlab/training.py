"""Week 8 · 训练：交叉熵、AdamW 与训练循环的零件（战场版）。

按 learning-guide/week08 的指示实现。Week 9 会把这些零件组装起来真训练。
"""

import math

import numpy as np
import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """交叉熵损失：-log p(正确 token)，对所有位置取平均。

    logits: (..., vocab_size)；targets: (...) 正确 token 的 id。
    提示（数值稳定版）：
      1. shifted = logits - 每行最大值；
      2. log_sum_exp = shifted.exp().sum(-1).log()；
      3. log_probs = shifted - log_sum_exp.unsqueeze(-1)；
      4. 用 gather 取正确 token 的 log 概率，取负、求平均。
    """
    raise NotImplementedError("TODO: Week 8 —— 交叉熵")


def perplexity(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """困惑度 = exp(交叉熵)。"""
    raise NotImplementedError("TODO: Week 8 —— 困惑度")


class AdamW(torch.optim.Optimizer):
    """从零实现 AdamW（继承 torch.optim.Optimizer 的壳，核心逻辑自己写）。

    提示（教程会带你从 SGD 一步步推到 Adam）：
      state 里为每个参数存 t（步数）、m（一阶矩）、v（二阶矩），初始全零；
      每步：m ← β1·m+(1-β1)·g；v ← β2·v+(1-β2)·g²；
      偏差修正 m̂ = m/(1-β1ᵗ)、v̂ = v/(1-β2ᵗ)；
      更新：p ← p·(1-lr·wd) − lr·m̂/(√v̂+eps)。
      原地操作用 mul_/add_/addcdiv_（在 @torch.no_grad() 下）。
    """

    def __init__(self, params, lr: float = 1e-3, betas: tuple = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        raise NotImplementedError("TODO: Week 8 —— AdamW 一步更新")


def cosine_lr_schedule(step: int, max_lr: float, min_lr: float,
                       warmup_steps: int, total_steps: int) -> float:
    """余弦学习率：先线性 warmup 到 max_lr，再按余弦曲线衰减到 min_lr。

    提示：warmup 段 lr = max_lr·(step+1)/warmup_steps；
    衰减段 progress = (step-warmup)/(total-warmup)，
    lr = min_lr + 0.5·(max_lr-min_lr)·(1+cos(π·progress))。
    """
    raise NotImplementedError("TODO: Week 8 —— 余弦学习率")


def gradient_clipping(parameters, max_norm: float) -> float:
    """把所有参数的梯度看成一个长向量，范数超过 max_norm 就整体等比缩小。返回裁剪前的总范数。"""
    raise NotImplementedError("TODO: Week 8 —— 梯度裁剪")


def get_batch(data: np.ndarray, batch_size: int, context_length: int,
              device: str = "cpu", generator: torch.Generator | None = None):
    """从一维 token 流里随机挖 batch_size 段，返回 (输入, 目标)：目标是输入右移一位。

    提示：starts = torch.randint(0, len(data)-context_length, (batch_size,), generator=generator)；
    x 取 data[s:s+T]，y 取 data[s+1:s+T+1]，堆成张量后 .to(device)。
    """
    raise NotImplementedError("TODO: Week 8 —— 取批次")


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    step: int, path: str):
    """把模型权重、优化器状态、训练步数打包存盘。提示：torch.save({"model": ..., ...}, path)。"""
    raise NotImplementedError("TODO: Week 8 —— 保存存档")


def load_checkpoint(path: str, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None) -> int:
    """从存档恢复模型（和优化器），返回保存时的步数。提示：torch.load + load_state_dict。"""
    raise NotImplementedError("TODO: Week 8 —— 读取存档")
