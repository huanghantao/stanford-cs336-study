"""Week12 Day3：朴素注意力 vs FlashAttention 的分数矩阵显存占用。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from figures._common import save, C_BLUE, C_RED, C_GRAY

fig, ax = plt.subplots(figsize=(8, 5.5))

N = np.array([512, 1024, 2048, 4096, 8192, 16384, 32768])
naive_gb = 4.0 * N.astype(float) ** 2 / 1e9          # fp32 N×N 矩阵，GB
flash_mb = 64.0 * N / 1e6                             # 只存几个 O(N) 状态向量，量级示意

ax.loglog(N, naive_gb, "-o", color=C_RED, lw=2.5, ms=6, label="朴素注意力：存 N×N 分数矩阵（fp32）")
ax.loglog(N, flash_mb / 1000, "-s", color=C_BLUE, lw=2.5, ms=6,
          label="FlashAttention：只存 O(N) 状态（近似平线）")

# N=32k 标注
gb32k = 4.0 * 32768**2 / 1e9
ax.annotate("N=32k 时朴素版要 ≈4 GB\n（仅仅一个分数矩阵！）",
            xy=(32768, gb32k), xytext=(650, 0.35),
            fontsize=10.5, color=C_RED, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_RED, alpha=0.95),
            zorder=6)
ax.annotate("Flash 只多存几个向量\n显存几乎不随 N 涨",
            xy=(32768, flash_mb[-1] / 1000), xytext=(1200, 0.006),
            fontsize=10.5, color=C_BLUE,
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_BLUE, alpha=0.95),
            zorder=6)

ax.set_xticks(N)
ax.set_xticklabels(["512", "1k", "2k", "4k", "8k", "16k", "32k"])
ax.minorticks_off()
ax.set_xlabel("序列长度 N（log）")
ax.set_ylabel("分数矩阵显存占用（GB，log）")
ax.set_title("朴素注意力 vs FlashAttention：显存随序列长度的增长")
ax.grid(True, which="both", color="#e5e5e5", lw=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper left", fontsize=10, framealpha=0.95)

save(fig, "w12d3_memory_compare.png")
