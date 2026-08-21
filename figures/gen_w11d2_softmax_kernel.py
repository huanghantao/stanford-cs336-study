"""Week11 Day2：Triton 按行 softmax——一个 program 处理一整行。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_GREEN, C_ORANGE, C_PURPLE

fig, ax = blank_ax(figsize=(9.5, 6.2), xlim=(0, 15), ylim=(0, 10))

rng = np.random.default_rng(0)
M = rng.uniform(0.1, 1.0, size=(4, 8))

# ---- 中间：4×8 矩阵 ----
gx0, gy0 = 4.6, 3.2
cw, ch = 0.85, 0.95
nrows, ncols = 4, 8
row_colors = ["#fde8e8", "#fff3d9", "#e2f3e2", "#e0edfa"]
row_ecs = ["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"]

for r in range(nrows):
    for c in range(ncols):
        ax.add_patch(Rectangle((gx0 + c*cw, gy0 + (nrows - 1 - r)*ch), cw - 0.04, ch - 0.04,
                               fc=row_colors[r], ec=row_ecs[r], lw=0.8, zorder=3))
        ax.text(gx0 + c*cw + (cw-0.04)/2, gy0 + (nrows - 1 - r)*ch + (ch-0.04)/2,
                f"{M[r, c]:.1f}", ha="center", va="center", fontsize=8, color="#444444",
                zorder=4)
ax.text(gx0 + ncols*cw/2, gy0 - 0.45, "输入矩阵（4 行 × 8 列）", ha="center", va="top",
        fontsize=10.5, color="#333333")

# ---- 左侧：4 个 program，各管一行 ----
for r in range(nrows):
    ymid = gy0 + (nrows - 1 - r)*ch + (ch-0.04)/2
    box(ax, (2.0, ymid), 2.6, 0.78, f"program {r}", fc=row_colors[r], ec=row_ecs[r],
        fontsize=10.5)
    arrow(ax, (3.35, ymid), (gx0 - 0.08, ymid), color=row_ecs[r], lw=1.6)
ax.text(2.0, gy0 + nrows*ch + 0.55, "一个 program 负责一整行", ha="center", va="center",
        fontsize=10, color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.95))

# ---- 右侧：行内三步 ----
sx = 12.3
steps = [
    ("① 求行最大值 m", "m = max(x)", C_ORANGE),
    ("② 平移后取指数", "p = exp(x − m)", C_GREEN),
    ("③ 归一化", "y = p / sum(p)", C_PURPLE),
]
for i, (t, f, c) in enumerate(steps):
    yy = 7.6 - i * 2.3
    box(ax, (sx, yy), 3.6, 0.95, t, fc="white", ec=c, fontsize=11)
    ax.text(sx, yy - 0.72, f, ha="center", va="center", fontsize=10, color=c,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
            zorder=5)
    if i < 2:
        arrow(ax, (sx, yy - 0.5), (sx, yy - 1.75), color="#777777", lw=1.6)

# 矩阵 → 步骤 的虚线指引（以第 0 行为例）
arrow(ax, (gx0 + ncols*cw + 0.1, gy0 + nrows*ch - ch/2), (10.45, 7.6),
      color="#999999", lw=1.4, connectionstyle="arc3,rad=-0.15",
      label="整行读入 SRAM", label_offset=(-0.4, 0.55), fontsize=9.5)

ax.set_title("Triton 按行 softmax：每个 program 读入一整行", fontsize=14, pad=10)
save(fig, "w11d2_softmax_kernel.png")
