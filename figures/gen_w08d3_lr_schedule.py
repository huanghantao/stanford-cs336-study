"""w08d3 学习率调度：warmup 100 步线性升到 3e-3，再余弦退火到 3e-4。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from figures._common import save, C_BLUE, C_ORANGE, C_GREEN

PEAK, MIN_LR, WARMUP, TOTAL = 3e-3, 3e-4, 100, 1000

steps = np.arange(TOTAL + 1)
lr = np.where(
    steps < WARMUP,
    PEAK * steps / WARMUP,
    MIN_LR + 0.5 * (PEAK - MIN_LR) * (1 + np.cos(np.pi * (steps - WARMUP) / (TOTAL - WARMUP))),
)

fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(steps, lr, color=C_BLUE, lw=2.2)

# warmup 区间底色
ax.axvspan(0, WARMUP, color=C_ORANGE, alpha=0.10)
ax.axvline(WARMUP, color=C_ORANGE, lw=1.2, ls="--", alpha=0.8)

ax.annotate("warmup：线性升到 3e-3", xy=(WARMUP, PEAK), xytext=(150, 3.15e-3),
            fontsize=11, color=C_ORANGE,
            arrowprops=dict(arrowstyle="-|>", color=C_ORANGE, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.95))
ax.annotate("余弦退火", xy=(520, lr[520]), xytext=(430, 2.5e-3), fontsize=11,
            color=C_BLUE,
            arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.95))
ax.annotate("末尾保持 min lr = 3e-4", xy=(TOTAL, MIN_LR), xytext=(620, 0.9e-3),
            fontsize=11, color=C_GREEN,
            arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.95))

ax.set_xlabel("训练步数 step")
ax.set_ylabel("学习率 lr")
ax.set_xlim(0, TOTAL)
ax.set_ylim(0, 3.6e-3)
ax.grid(True, color="#e5e5e5", lw=0.6)
ax.set_axisbelow(True)
ax.set_title("学习率调度：线性 warmup + 余弦退火", fontsize=13)
save(fig, "w08d3_lr_schedule.png")
