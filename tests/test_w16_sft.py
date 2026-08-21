"""Week 16 测试：SFT 数据拼装与掩码损失。"""

import torch


class _ToyTokenizer:
    """字符级玩具分词器：每个字符一个 id（ord 差），<|endoftext|> 是特殊 id 999。"""

    def encode(self, text):
        if text.endswith("<|endoftext|>"):
            body = text[: -len("<|endoftext|>")]
            return [ord(c) % 256 for c in body] + [999]
        return [ord(c) % 256 for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids if i != 999)


def test_tokenize_masks_prompt(mod):
    sft = mod("sft")
    tok = _ToyTokenizer()
    out = sft.tokenize_prompt_and_output("AB", "CD", tok)
    # "AB"→2 个 id；"CD"+eos→3 个 id
    assert len(out["input_ids"]) == 5
    assert out["labels"][:2] == [-100, -100]
    assert out["labels"][2:] == out["input_ids"][2:]
    assert out["input_ids"][-1] == 999  # eos


def test_sft_collate_padding(mod):
    sft = mod("sft")
    batch = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"input_ids": [4, 5], "labels": [4, 5]},
    ]
    out = sft.sft_collate(batch, pad_id=0)
    assert out["input_ids"].shape == (2, 3)
    assert out["input_ids"][1].tolist() == [4, 5, 0]
    assert out["labels"][1].tolist() == [4, 5, -100]
    assert out["labels"].dtype == torch.long


def test_masked_cross_entropy_ignores_prompt(mod):
    sft = mod("sft")
    torch.manual_seed(0)
    V = 10
    logits = torch.randn(1, 4, V)
    labels = torch.tensor([[-100, -100, 3, 7]])
    loss = sft.masked_cross_entropy(logits, labels)
    # 手算：位置 2、3 的 logits 分别预测 labels[3] 和下一位；
    # 对齐后参与计算的只有 shift_labels = [-100, 3, 7] 里非 -100 的两格
    sl = logits[:, :-1, :]
    lp = torch.log_softmax(sl, dim=-1)
    manual = -(lp[0, 1, 3] + lp[0, 2, 7]) / 2
    assert torch.allclose(loss, manual)


def test_masked_cross_entropy_all_masked_is_safe(mod):
    sft = mod("sft")
    logits = torch.randn(1, 3, 5)
    labels = torch.full((1, 3), -100)
    loss = sft.masked_cross_entropy(logits, labels)
    # 全部 mask 时不应 nan（0/0 防护：本实现对 mask.sum() 为 0 的情况给 0）
    assert not torch.isnan(loss) or loss.item() == 0.0
