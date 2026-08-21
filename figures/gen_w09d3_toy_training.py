"""w09d3 图：玩具端到端训练的真实 loss 曲线 + 困惑度副轴。

用 reference 实现在本地 CPU 上真训一个小 LM（约几十秒），记录每步 loss。
"""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt

from figures._common import C_BLUE, C_ORANGE, save

import importlib
import torch

bpe = importlib.import_module("reference.bpe")
transformer = importlib.import_module("reference.transformer")
training = importlib.import_module("reference.training")

# ---- 玩具语料（与 scripts/toy_end_to_end.py 同款模板，句数缩减以便 CPU 快训） ----
SUBJECTS = ["the cat", "the dog", "a bird", "the fox", "a fish"]
VERBS = ["sat on", "jumped over", "ran past", "looked at", "slept on"]
OBJECTS = ["the mat", "a log", "the rock", "a box", "the hill"]
ENDINGS = ["and purred", "and barked", "then slept", "all day", "again"]

rng = np.random.default_rng(0)
sentences = [
    f"{SUBJECTS[rng.integers(5)]} {VERBS[rng.integers(5)]} {OBJECTS[rng.integers(5)]} {ENDINGS[rng.integers(5)]}."
    for _ in range(1500)
]
corpus = "<|endoftext|>".join(sentences)

vocab, merges = bpe.train_bpe(corpus, vocab_size=280, special_tokens=["<|endoftext|>"])
tok = bpe.Tokenizer(vocab, merges, special_tokens=["<|endoftext|>"])
data = np.array(tok.encode(corpus), dtype=np.uint16)
print(f"tokens: {len(data)}")

torch.manual_seed(0)
model = transformer.TransformerLM(vocab_size=len(vocab), d_model=64, num_layers=2,
                                  num_heads=4, d_ff=192, max_seq_len=64)
opt = training.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
gen = torch.Generator().manual_seed(0)

STEPS = 250
losses = []
for step in range(STEPS):
    lr = training.cosine_lr_schedule(step, 3e-3, 3e-4, warmup_steps=20, total_steps=STEPS)
    for g in opt.param_groups:
        g["lr"] = lr
    x, y = training.get_batch(data, 16, 32, generator=gen)
    loss = training.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    training.gradient_clipping(model.parameters(), 1.0)
    opt.step()
    losses.append(loss.item())
    if step % 50 == 0:
        print(f"step {step} loss {loss.item():.3f}")

# ---- 画图：loss 曲线 + 困惑度副轴 ----
fig, ax = plt.subplots(figsize=(8.5, 5))
xs = np.arange(STEPS)
ax.plot(xs, losses, color=C_BLUE, lw=1.2, alpha=0.35, zorder=2)
# 平滑曲线（滑动平均）
window = 15
smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
ax.plot(np.arange(window - 1, STEPS), smooth, color=C_BLUE, lw=2.5,
        label="训练损失（滑动平均）", zorder=3)
ax.set_xlabel("训练步数", fontsize=12)
ax.set_ylabel("交叉熵损失", fontsize=12, color=C_BLUE)
ax.tick_params(axis="y", labelcolor=C_BLUE)
ax.set_ylim(0, max(losses) * 1.05)
ax.grid(True, color="#dddddd", lw=0.6)
ax.set_axisbelow(True)

ax2 = ax.twinx()
ax2.set_ylim(ax.get_ylim())
ticks = ax.get_yticks()
ax2.set_yticks(ticks)
ax2.set_yticklabels([f"{np.exp(t):.1f}" for t in ticks])
ax2.set_ylabel("困惑度 ppl = exp(loss)", fontsize=12, color=C_ORANGE)
ax2.tick_params(axis="y", labelcolor=C_ORANGE)

ax.annotate(f"起点：loss≈{np.mean(losses[:10]):.2f}（ppl≈{np.exp(np.mean(losses[:10])):.0f}，等于瞎猜）",
            xy=(2, np.mean(losses[:10])), xytext=(60, max(losses) * 0.86),
            fontsize=10.5, color="#1a1a1a",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))
ax.annotate(f"终点：loss≈{np.mean(losses[-10:]):.2f}（ppl≈{np.exp(np.mean(losses[-10:])):.1f}）",
            xy=(STEPS - 2, np.mean(losses[-10:])), xytext=(STEPS * 0.45, max(losses) * 0.35),
            fontsize=10.5, color="#1a1a1a",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))

ax.set_title("Week 9 大作业的真实训练曲线：玩具语料上的小 GPT（143K 参数）", fontsize=13, pad=10)
ax.legend(loc="center right", fontsize=10.5, framealpha=0.95)
save(fig, "w09d3_toy_training.png")
print(f"first10={np.mean(losses[:10]):.3f} last10={np.mean(losses[-10:]):.3f}")
