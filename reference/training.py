"""Week 8 · 训练：交叉熵、AdamW 与训练循环的零件（参考答案）。

对应 learning-guide/week08。这一周把"训练一个语言模型"拆成可测试的小零件，
Week 9 再把它们组装起来在 TinyStories 上真训练。
"""

import math

import numpy as np
import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """交叉熵损失：-log p(正确 token)，对所有位置取平均。

    logits: (..., vocab_size) 未归一化分数；targets: (...) 正确 token 的 id。
    数值稳定写法：先减最大值再算 log-sum-exp（和 softmax 一个道理）。
    """
    # log_softmax = logits - logsumexp(logits)
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    log_sum_exp = shifted.exp().sum(dim=-1).log()
    log_probs = shifted - log_sum_exp.unsqueeze(-1)
    # 取出正确 token 的 log 概率
    correct_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return -correct_log_probs.mean()


def perplexity(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """困惑度 = exp(交叉熵)：模型"平均在几个候选里犹豫"。"""
    return math.exp(cross_entropy(logits, targets).item())


class AdamW(torch.optim.Optimizer):
    """从零实现 AdamW（继承 torch.optim.Optimizer 的壳，核心逻辑自己写）。

    每个参数维护两个滑动平均：
        m ← β1·m + (1-β1)·g        （一阶矩：梯度的"惯性方向"）
        v ← β2·v + (1-β2)·g²       （二阶矩：梯度大小的"体温计"）
    偏差修正后更新：
        p ← p − lr · ( m̂ / (√v̂ + eps) + weight_decay · p )
    """

    def __init__(self, params, lr: float = 1e-3, betas: tuple = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["t"] += 1
                t = state["t"]
                m, v = state["m"], state["v"]
                m.mul_(beta1).add_(g, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                # AdamW：weight decay 直接作用在参数上，与自适应梯度解耦
                p.mul_(1 - lr * wd)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss


def cosine_lr_schedule(step: int, max_lr: float, min_lr: float,
                       warmup_steps: int, total_steps: int) -> float:
    """余弦学习率：先线性 warmup 到 max_lr，再按余弦曲线衰减到 min_lr。"""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def gradient_clipping(parameters, max_norm: float) -> float:
    """把所有参数的梯度看成一个长向量，范数超过 max_norm 就整体等比缩小。

    返回裁剪前的总范数（方便打日志观察）。
    """
    total_sq = 0.0
    for p in parameters:
        if p.grad is not None:
            total_sq += p.grad.pow(2).sum().item()
    total_norm = math.sqrt(total_sq)
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for p in parameters:
            if p.grad is not None:
                p.grad.mul_(scale)
    return total_norm


def get_batch(data: np.ndarray, batch_size: int, context_length: int,
              device: str = "cpu", generator: torch.Generator | None = None):
    """从一维 token 流里随机挖 batch_size 段，返回 (输入, 目标)：目标是输入右移一位。

    data: 一维整数数组（np.memmap 也行）；x[:, t] 的标签是 y[:, t] = x[:, t+1]。
    """
    n = len(data)
    starts = torch.randint(0, n - context_length, (batch_size,), generator=generator)
    x = torch.stack([torch.as_tensor(np.asarray(data[s:s + context_length]), dtype=torch.long)
                     for s in starts.tolist()])
    y = torch.stack([torch.as_tensor(np.asarray(data[s + 1:s + context_length + 1]), dtype=torch.long)
                     for s in starts.tolist()])
    return x.to(device), y.to(device)


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    step: int, path: str):
    """把模型权重、优化器状态、训练步数打包存盘。"""
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
    }, path)


def load_checkpoint(path: str, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None) -> int:
    """从存档恢复模型（和优化器），返回保存时的步数。"""
    ckpt = torch.load(path, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["step"]
