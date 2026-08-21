"""Week 16 · 指令微调 SFT：从"补全机器"到"助手"（战场版）。

对应 learning-guide/week16。核心技巧：loss mask——
prompt 部分的 token 不参与损失（labels 置 -100），只让模型学"怎么回答"。
"""

import torch


def tokenize_prompt_and_output(prompt: str, output: str, tokenizer,
                               eos_token: str = "<|endoftext|>") -> dict:
    """把一对 (prompt, output) 拼成训练样本。

    提示：
    - prompt_ids = tokenizer.encode(prompt)
    - output_ids = tokenizer.encode(output + eos_token)（回答末尾要有结束标记）
    - input_ids = prompt_ids + output_ids
    - labels = [-100] * len(prompt_ids) + output_ids
    """
    raise NotImplementedError("TODO: Week 16 —— 拼样本")


def sft_collate(batch: list[dict], pad_id: int = 0) -> dict:
    """把一批不等长样本右对齐填充到同一长度。

    提示：max_len 取本批最长；input_ids 先填 pad_id、labels 先填 -100，
    再逐条把真实内容写进前 n 列。返回 long 型张量字典。
    """
    raise NotImplementedError("TODO: Week 16 —— collate 填充")


def masked_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """只对 labels != -100 的位置算交叉熵（先做 LM 的"右移一位"对齐）。

    提示：
    - shift_logits = logits[:, :-1, :]；shift_labels = labels[:, 1:]
    - 用 Week 8 的数值稳定写法拿每位置 log p(label)；
    - mask = shift_labels != -100；损失 = -(logp * mask).sum() / mask.sum().clamp_min(1)；
      （clamp_min(1) 防止整批全 mask 时 0/0 变 nan）
    - 注意 gather 前把 -100 clamp 成 0（避免下标越界），反正会被 mask 掉。
    """
    raise NotImplementedError("TODO: Week 16 —— 带掩码的交叉熵")
