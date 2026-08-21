"""Week 9 · 生成与评估：让模型开口说话（战场版）。

对应 learning-guide/week09。自回归生成循环：
    把 prompt 喂给模型 → 取最后一个位置的 logits → 加温度/top-p → 采样 → 接在后面 → 重复
"""

import torch


def softmax_with_temperature(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """带温度的 softmax：logits 先除以温度。

    提示：和 Week 6 的 softmax 一样要减最大值防溢出。
    """
    raise NotImplementedError("TODO: Week 9 —— 温度 softmax")


def top_p_filter(probs: torch.Tensor, p: float) -> torch.Tensor:
    """top-p（核采样）截断：只保留累积概率达到 p 所需的最小 token 集合，其余置零后重新归一化。

    提示：sort(descending) → cumsum → 判断"去掉自己之后的累积"是否 < p（这样第一个必保留）
    → 置零 → scatter 回原顺序 → 重新归一化。
    """
    raise NotImplementedError("TODO: Week 9 —— top-p 截断")


def sample_token(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    """按概率分布抽一个 token id。提示：torch.multinomial(probs, num_samples=1, generator=...)。"""
    raise NotImplementedError("TODO: Week 9 —— 采样")


@torch.no_grad()
def generate(model, prompt_ids: list[int], max_new_tokens: int,
             temperature: float = 1.0, top_p: float = 1.0,
             eos_id: int | None = None, max_context: int | None = None,
             generator: torch.Generator | None = None,
             device: str = "cpu") -> list[int]:
    """自回归生成：一个 token 一个 token 往外蹦，直到 max_new_tokens 或遇到 eos_id。

    提示：
    - 每次把 ids 的最后 max_context 个（若给了）拼成 (1, T) 的张量喂 model，取 [0, -1] 的 logits；
    - temperature == 0 走 argmax 贪心；否则 softmax_with_temperature → top_p_filter → sample_token；
    - 追加到 ids，若等于 eos_id 就 break。
    """
    raise NotImplementedError("TODO: Week 9 —— 自回归生成")
