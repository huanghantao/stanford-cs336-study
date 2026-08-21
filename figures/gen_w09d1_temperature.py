"""w09d1 图：温度对采样分布的影响（同一组 logits，三个温度）。"""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt

from figures._common import C_BLUE, C_ORANGE, C_GREEN, save

logits = np.array([2.0, 1.0, 0.5, 0.1, -1.0])
tokens = ["的", "是", "猫", "跑", "宇"]


def softmax_temp(z, T):
    z = z / T
    e = np.exp(z - z.max())
    return e / e.sum()


fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True)
temps = [0.5, 1.0, 2.0]
colors = [C_ORANGE, C_BLUE, C_GREEN]
notes = [
    "T=0.5：更尖锐\n（几乎总是选最高的）",
    "T=1.0：原始分布",
    "T=2.0：更平坦\n（冷门词也有机会）",
]
for ax, T, color, note in zip(axes, temps, colors, notes):
    probs = softmax_temp(logits, T)
    bars = ax.bar(tokens, probs, color=color, alpha=0.85, width=0.6)
    for bar, p in zip(bars, probs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{p:.2f}", ha="center", va="bottom", fontsize=10)
    ax.set_title(note, fontsize=11, pad=8)
    ax.set_ylim(0, 1.0)
    ax.grid(True, axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("采样概率", fontsize=12)
fig.suptitle("同一组 logits 在不同温度下的采样分布（logits = [2, 1, 0.5, 0.1, -1]）",
             fontsize=13)
fig.subplots_adjust(top=0.82)
save(fig, "w09d1_temperature.png")
