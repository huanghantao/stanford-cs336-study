"""Week 16 配套实验：一个真正能跑的迷你 SFT（加法问答）。

流程：造指令数据（"问题：3+5=？|回答：8"）→ 训一个小 BPE → 先预训练一个迷你 LM
→ 用 loss mask 做 SFT → 对比 SFT 前后模型在"回答"位置上的损失。

在 GPU 服务器上运行：
    cd /root/stanford-cs336-study && /root/miniconda3/bin/python scripts/sft_example.py
"""

import importlib
import os
import sys
import pathlib

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

IMPL = os.environ.get("IMPL", "reference")
bpe = importlib.import_module(f"{IMPL}.bpe")
transformer = importlib.import_module(f"{IMPL}.transformer")
training = importlib.import_module(f"{IMPL}.training")
generation = importlib.import_module(f"{IMPL}.generation")
sft = importlib.import_module(f"{IMPL}.sft")

rng = np.random.default_rng(0)

# ---------- 1. 造数据 ----------
# 预训练语料：泛泛的"文本流"（包含问答格式但不保证答案对）
# SFT 数据：格式一致的 (prompt, output) 对，答案都是对的
def make_qa(n):
    pairs = []
    for _ in range(n):
        a, b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        pairs.append((f"问题：{a}+{b}=？回答：", f"{a + b}"))
    return pairs

pretrain_text = "。".join(
    f"问题：{a}+{b}=？回答：{a + b}" for a, b in
    [(int(rng.integers(0, 10)), int(rng.integers(0, 10))) for _ in range(3000)]
)
sft_pairs = make_qa(200)
print(f"预训练语料 {len(pretrain_text)} 字符；SFT 样本 {len(sft_pairs)} 条")

# ---------- 2. 词表 ----------
vocab, merges = bpe.train_bpe(pretrain_text, vocab_size=270, special_tokens=["<|endoftext|>"])
tok = bpe.Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])

# ---------- 3. 预训练一个迷你 LM ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
data = np.array(tok.encode(pretrain_text), dtype=np.uint16)
torch.manual_seed(0)
model = transformer.TransformerLM(vocab_size=len(vocab), d_model=64, num_layers=2,
                                  num_heads=4, d_ff=192, max_seq_len=64).to(device)
opt = training.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
gen = torch.Generator().manual_seed(0)
for step in range(300):
    x, y = training.get_batch(data, 32, 32, device=device, generator=gen)
    loss = training.cross_entropy(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"预训练完成，loss {loss.item():.4f}")

# ---------- 4. SFT：只在"回答"上算损失 ----------
def eval_answer_loss(model, pairs, n=50):
    """只衡量回答部分的交叉熵（越低说明模型越会给正确答案）。"""
    losses = []
    for prompt, output in pairs[:n]:
        sample = sft.tokenize_prompt_and_output(prompt, output, tok)
        ids = torch.tensor([sample["input_ids"]], device=device)
        labels = torch.tensor([sample["labels"]], device=device)
        with torch.no_grad():
            losses.append(sft.masked_cross_entropy(model(ids), labels).item())
    return float(np.mean(losses))

before = eval_answer_loss(model, sft_pairs)
print(f"SFT 前回答损失：{before:.4f}")

opt2 = training.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
for step in range(200):
    batch_pairs = [sft_pairs[i] for i in rng.integers(0, len(sft_pairs), 8)]
    batch = sft.sft_collate([sft.tokenize_prompt_and_output(p, o, tok) for p, o in batch_pairs])
    ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    loss = sft.masked_cross_entropy(model(ids), labels)
    opt2.zero_grad(); loss.backward(); opt2.step()
after = eval_answer_loss(model, sft_pairs)
print(f"SFT 后回答损失：{after:.4f}（{'下降 ✅' if after < before else '没降 ❌'}）")

# ---------- 5. 看效果 ----------
prompt = "问题：3+5=？回答："
ids = tok.encode(prompt)
out = generation.generate(model, ids, max_new_tokens=3, temperature=0,
                          max_context=64, device=device)
print(f"生成样例：{prompt}{tok.decode(out[len(ids):])}")
assert after < before, "SFT 后回答损失应下降"
print("✅ 迷你 SFT 实验通过")
