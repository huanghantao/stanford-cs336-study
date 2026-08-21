"""Week 9 · 生成与评估：让模型开口说话（参考答案）。

对应 learning-guide/week09。自回归生成循环：
    把 prompt 喂给模型 → 取最后一个位置的 logits → 加温度/top-p → 采样 → 接在后面 → 重复
"""

import torch


def softmax_with_temperature(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """带温度的 softmax：logits 先除以温度。

    温度 < 1 分布变尖锐（更自信），> 1 变平坦（更随机）。
    """
    scaled = logits / temperature
    scaled = scaled - scaled.max(dim=-1, keepdim=True).values
    ex = scaled.exp()
    return ex / ex.sum(dim=-1, keepdim=True)


def top_p_filter(probs: torch.Tensor, p: float) -> torch.Tensor:
    """top-p（核采样）截断：只保留累积概率达到 p 所需的最小 token 集合，其余置零后重新归一化。

    例：probs=[0.5, 0.3, 0.15, 0.05]，p=0.8 → 保留前两个（0.5+0.3=0.8），
    归一化得 [0.625, 0.375, 0, 0]。
    """
    if p >= 1.0:
        return probs
    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
    cumsum = sorted_probs.cumsum(dim=-1)
    # 累积概率超过 p 的（不含第一个超过的）都不要：
    # 先把 cumsum 右移一位（第一个永远保留），再与 p 比较
    keep = (cumsum - sorted_probs) < p
    filtered = sorted_probs * keep
    # 散回原来的顺序
    out = torch.zeros_like(probs).scatter(-1, sorted_idx, filtered)
    return out / out.sum(dim=-1, keepdim=True)


def sample_token(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    """按概率分布抽一个 token id。"""
    return torch.multinomial(probs, num_samples=1, generator=generator).item()


@torch.no_grad()
def generate(model, prompt_ids: list[int], max_new_tokens: int,
             temperature: float = 1.0, top_p: float = 1.0,
             eos_id: int | None = None, max_context: int | None = None,
             generator: torch.Generator | None = None,
             device: str = "cpu") -> list[int]:
    """自回归生成：一个 token 一个 token 往外蹦，直到 max_new_tokens 或遇到 eos_id。

    temperature 设为 0 表示贪心（永远取最大概率的 token）。
    max_context：每次前向只保留最后这么多 token（模型的上下文窗口）。
    """
    ids = list(prompt_ids)
    for _ in range(max_new_tokens):
        window = ids[-max_context:] if max_context is not None else ids
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(x)[0, -1]  # 最后一个位置对下一个 token 的预测 (vocab,)
        if temperature == 0:
            next_id = logits.argmax().item()
        else:
            probs = softmax_with_temperature(logits, temperature)
            probs = top_p_filter(probs, top_p)
            next_id = sample_token(probs, generator)
        ids.append(next_id)
        if eos_id is not None and next_id == eos_id:
            break
    return ids
