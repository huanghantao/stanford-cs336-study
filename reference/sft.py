"""Week 16 · 指令微调 SFT：从"补全机器"到"助手"（参考答案）。

对应 learning-guide/week16。核心技巧：loss mask——
prompt 部分的 token 不参与损失（labels 置 -100），只让模型学"怎么回答"。
"""

import torch


def tokenize_prompt_and_output(prompt: str, output: str, tokenizer,
                               eos_token: str = "<|endoftext|>") -> dict:
    """把一对 (prompt, output) 拼成训练样本：
    input_ids = prompt 的 id + output 的 id + eos 的 id
    labels    = prompt 部分置 -100（不学），其余 = input_ids

    返回 {"input_ids": [...], "labels": [...]}。
    """
    prompt_ids = tokenizer.encode(prompt)
    output_ids = tokenizer.encode(output + eos_token)
    input_ids = prompt_ids + output_ids
    labels = [-100] * len(prompt_ids) + output_ids
    return {"input_ids": input_ids, "labels": labels}


def sft_collate(batch: list[dict], pad_id: int = 0) -> dict:
    """把一批不等长样本右对齐填充到同一长度：
    input_ids 用 pad_id 填，labels 用 -100 填（填充处不学）。

    返回 {"input_ids": (B, T) long, "labels": (B, T) long}。
    """
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        input_ids[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(x["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "labels": labels}


def masked_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """只对 labels != -100 的位置算交叉熵（先做 LM 的"右移一位"对齐）。

    logits: (B, T, V)；labels: (B, T)。位置 t 的 logits 预测的是 labels[t+1]。
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    B, T, V = shift_logits.shape
    # 数值稳定的交叉熵（同 Week 8）
    shifted = shift_logits - shift_logits.max(dim=-1, keepdim=True).values
    log_probs = shifted - shifted.exp().sum(dim=-1).log().unsqueeze(-1)
    picked = log_probs.gather(-1, shift_labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    mask = shift_labels != -100
    # clamp_min(1)：整批都被 mask 掉时返回 0 而不是 nan
    return -(picked * mask).sum() / mask.sum().clamp_min(1)
