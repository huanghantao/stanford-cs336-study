"""w05d2 RMSNorm 前后对比：随机向量 vs 归一化后（均方根=1）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from figures._common import save, C_BLUE, C_GREEN, C_RED

rng = np.random.default_rng(0)
x = rng.normal(0, 1, 8) * 3 + 2          # 一根“某行”的 8 维向量
rms = np.sqrt(np.mean(x ** 2))
x_norm = x / rms

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
dims = np.arange(8)

ax1.bar(dims, x, color=C_BLUE, alpha=0.85)
ax1.axhline(0, color="#333333", lw=0.8)
ax1.set_title(f"归一化前：RMS = {rms:.2f}", fontsize=12)
ax1.set_xlabel("维度")
ax1.set_ylabel("数值")
ax1.set_xticks(dims)

ax2.bar(dims, x_norm, color=C_GREEN, alpha=0.85)
ax2.axhline(0, color="#333333", lw=0.8)
ax2.axhline(1, color=C_RED, lw=1.2, ls="--", alpha=0.7)
ax2.axhline(-1, color=C_RED, lw=1.2, ls="--", alpha=0.7)
ax2.set_title("RMSNorm 后：RMS = 1.00", fontsize=12)
ax2.set_xlabel("维度")
ax2.set_xticks(dims)
ax2.text(7.4, 1.08, "RMS = 1", ha="right", fontsize=10, color=C_RED,
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))

fig.suptitle("RMSNorm：每一行除以它自己的均方根，RMS 被拉到 1", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "w05d2_rmsnorm.png")
