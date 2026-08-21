"""w09d2 图：top-p（核采样）截断示意。"""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt

from figures._common import C_BLUE, C_GRAY, C_RED, save

# 排序后的概率分布（已按从大到小）
probs = np.array([0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.02])
tokens = ["的", "是", "在", "我", "了", "和", "就"]
P = 0.8
cumsum = np.cumsum(probs)
# 保留：累积概率（去掉自己）< p 的
keep = (cumsum - probs) < P

fig, ax = plt.subplots(figsize=(8.5, 5))
x = np.arange(len(probs))
colors = [C_BLUE if k else "#c9c9c9" for k in keep]
bars = ax.bar(x, probs, color=colors, width=0.62, zorder=3)
for xi, p, k in zip(x, probs, keep):
    ax.text(xi, p + 0.008, f"{p:.2f}", ha="center", va="bottom", fontsize=10,
            color="#1a1a1a" if k else "#999999", zorder=4)

ax2 = ax.twinx()
ax2.plot(x, cumsum, color=C_RED, lw=2, marker="o", ms=5, zorder=4, label="累积概率")
# 每个点的标注单独挑位置，避开柱子上的数值标签
offsets = [(0.10, 0.035), (-0.05, 0.045), (-0.30, -0.075), (-0.30, -0.075),
           (-0.30, -0.075), (-0.30, -0.075), (-0.42, -0.02)]
for xi, c, (dx, dy) in zip(x, cumsum, offsets):
    ax2.annotate(f"{c:.2f}", xy=(xi, c), xytext=(xi + dx, c + dy),
                 fontsize=9.5, color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                 zorder=5)
ax2.axhline(P, color="#888888", ls="--", lw=1.5)
ax2.text(len(probs) - 0.4, P + 0.02, f"p = {P}", color="#555555", fontsize=11,
         ha="right", va="bottom",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
ax2.set_ylim(0, 1.08)
ax2.set_ylabel("累积概率", fontsize=12, color=C_RED)
ax2.tick_params(axis="y", labelcolor=C_RED)

ax.set_xticks(x)
ax.set_xticklabels(tokens, fontsize=12)
ax.set_ylabel("概率（已按从高到低排序）", fontsize=12)
ax.set_ylim(0, 0.5)
ax.grid(True, axis="y", color="#dddddd", lw=0.6)
ax.set_axisbelow(True)

# 说明框（放在右侧中部空白区，避开累积曲线）
ax.text(0.985, 0.42,
        "蓝色 = 保留的词（累积概率刚到 0.8 就停）\n灰色 = 被截掉的词（概率归零）",
        transform=ax.transAxes, ha="right", va="top", fontsize=10.5,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cccccc"))
ax.set_title("top-p = 0.8 的核采样：只保留「攒够 80% 概率」的最小词集", fontsize=13, pad=10)
save(fig, "w09d2_top_p.png")
