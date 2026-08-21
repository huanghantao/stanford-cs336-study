"""端到端冒烟测试：玩具语料 → 训 BPE → 编码 → 训 LM → 生成。

这是 Week 9 大作业的"学前预览"：证明整套零件能拼起来跑通。
在 GPU 服务器上运行：
    cd /root/stanford-cs336-study && /root/miniconda3/bin/python scripts/toy_end_to_end.py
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

# ---------- 1. 造玩具语料（几十个词的模板句，约 5 万词） ----------
SUBJECTS = ["the cat", "the dog", "a bird", "the fox", "a fish"]
VERBS = ["sat on", "jumped over", "ran past", "looked at", "slept on"]
OBJECTS = ["the mat", "a log", "the rock", "a box", "the hill"]
ENDINGS = ["and purred", "and barked", "then slept", "all day", "again"]

rng = np.random.default_rng(0)
sentences = []
for _ in range(6000):
    s = f"{SUBJECTS[rng.integers(5)]} {VERBS[rng.integers(5)]} {OBJECTS[rng.integers(5)]} {ENDINGS[rng.integers(5)]}."
    sentences.append(s)
corpus = "<|endoftext|>".join(sentences)
print(f"语料：{len(corpus)} 字符")

# ---------- 2. 训 BPE ----------
vocab, merges = bpe.train_bpe(corpus, vocab_size=280, special_tokens=["<|endoftext|>"])
tok = bpe.Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])
ids = tok.encode(corpus)
print(f"BPE：词表 {len(vocab)}，编码后 {len(ids)} tokens")
assert tok.decode(ids[:200]) == tok.decode(tok.encode(tok.decode(ids[:200])))

# ---------- 3. 训 LM ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
data = np.array(ids, dtype=np.uint16)
torch.manual_seed(0)
model = transformer.TransformerLM(vocab_size=len(vocab), d_model=64, num_layers=2,
                                  num_heads=4, d_ff=192, max_seq_len=64).to(device)
print(f"模型参数：{transformer.num_parameters(model) / 1e3:.0f}K | 设备 {device}")
opt = training.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
gen = torch.Generator().manual_seed(0)

steps = 300
losses = []
for step in range(steps):
    lr = training.cosine_lr_schedule(step, 3e-3, 3e-4, warmup_steps=20, total_steps=steps)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = training.get_batch(data, batch_size=32, context_length=32,
                              device=device, generator=gen)
    loss = training.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    training.gradient_clipping(model.parameters(), 1.0)
    opt.step()
    losses.append(loss.item())
    if step % 50 == 0:
        print(f"step {step:4d} | loss {loss.item():.4f}")

first = float(np.mean(losses[:20]))
last = float(np.mean(losses[-20:]))
print(f"loss: 头 20 步 {first:.4f} → 末 20 步 {last:.4f} | ppl {np.exp(last):.2f}")
assert last < first * 0.7, "训练没有显著下降！"

# ---------- 4. 生成 ----------
prompt = tok.encode("the cat")
out = generation.generate(model, prompt, max_new_tokens=12, temperature=0,
                          max_context=64, device=device)
print("生成样例：", tok.decode(out[len(prompt):]))
print("✅ 端到端冒烟测试通过")
