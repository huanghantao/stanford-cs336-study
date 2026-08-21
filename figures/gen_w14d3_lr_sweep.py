import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, C_BLUE, C_GREEN, C_RED
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
t = np.linspace(0, 1000, 500)

L_small = 2.6 * np.exp(-t / 900) + 1.6 + rng.normal(0, 0.01, t.size)     # lr 太小：缓慢
L_good = 2.6 * np.exp(-t / 160) + 0.85 + rng.normal(0, 0.012, t.size)    # lr 合适
amp = 0.12 * np.exp(t / 500)                                             # lr 太大：震荡发散
L_big = 2.6 * np.exp(-t / 260) + 0.95 + amp * np.sin(t / 22) + rng.normal(0, 0.01, t.size)
L_big = np.clip(L_big, 0.4, 4.3)

fig, ax = plt.subplots(figsize=(8.5, 5.2))
ax.plot(t, L_small, color=C_BLUE, lw=2.0, label="lr 太小：下降缓慢，练不完")
ax.plot(t, L_good, color=C_GREEN, lw=2.0, label="lr 合适：快速稳定下降")
ax.plot(t, L_big, color=C_RED, lw=2.0, label="lr 太大：震荡甚至发散")

ax.annotate("震荡、下不去", xy=(760, L_big[380]), xytext=(520, 3.6),
            fontsize=11, color=C_RED,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9),
            arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.3), zorder=6)
ax.annotate("最快且稳", xy=(700, L_good[350] + 0.05), xytext=(680, 1.75),
            fontsize=11, color=C_GREEN,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9),
            arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.3), zorder=6)
ax.annotate("还在慢慢降", xy=(850, L_small[425]), xytext=(600, 2.65),
            fontsize=11, color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9),
            arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.3), zorder=6)

ax.set_xlabel("训练步数", fontsize=12)
ax.set_ylabel("训练损失 L", fontsize=12)
ax.set_title("学习率扫描：先小范围试 lr，再放大训练", fontsize=14)
ax.set_xlim(0, 1000)
ax.set_ylim(0.4, 4.4)
ax.grid(True, color="#dddddd", lw=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper right", fontsize=10)

fig.tight_layout()
save(fig, "w14d3_lr_sweep.png")
