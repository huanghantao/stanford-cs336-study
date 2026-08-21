"""w01d1 广播示意：(3,4) 矩阵 + (4,) 行向量逐行相加。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from matplotlib.patches import Rectangle
from figures._common import save, blank_ax, C_BLUE, C_ORANGE, C_GRAY

A = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8],
              [9, 10, 11, 12]])
b = np.array([10, 20, 30, 40])
C = A + b

CELL = 0.9
fig, ax = blank_ax(figsize=(10, 5.2), xlim=(0, 14.5), ylim=(0, 7))


def grid(x0, y0, mat, cmap_fc, ghost=False):
    """在 (x0, y0) 为左下角画一个网格，格子内写数值。返回 (w, h)。"""
    n, m = mat.shape
    vmax = 40.0
    for i in range(n):
        for j in range(m):
            v = mat[i, j]
            y = y0 + (n - 1 - i) * CELL
            alpha = 0.12 + 0.35 * min(v / vmax, 1.0)
            rect = Rectangle((x0 + j * CELL, y), CELL, CELL,
                             fc=cmap_fc, ec="#555555", lw=1.0,
                             alpha=alpha if not ghost else 0.25,
                             linestyle="--" if ghost else "-", zorder=2)
            ax.add_patch(rect)
            ax.text(x0 + j * CELL + CELL / 2, y + CELL / 2, str(v),
                    ha="center", va="center", fontsize=11, zorder=3,
                    color="#333333" if not ghost else "#888888")
    return m * CELL, n * CELL


# ---- A ----
ax.text(0.6 + 2 * CELL, 5.65, "A，形状 (3, 4)", ha="center", fontsize=12,
        color=C_BLUE, weight="bold")
grid(0.6, 2.0, A, "#1f77b4")

# ---- + 号 ----
ax.text(4.95, 3.4, "+", ha="center", va="center", fontsize=26, color="#333333")

# ---- b ----
ax.text(5.7 + 2 * CELL, 5.65, "b，形状 (4,)", ha="center", fontsize=12,
        color=C_ORANGE, weight="bold")
grid(5.7, 4.5, b.reshape(1, 4), "#ff7f0e")

# b 的幽灵副本（复制 3 次）
grid(5.7, 1.2, np.tile(b, (3, 1)), "#ff7f0e", ghost=True)

# 从 b 指向三个幽灵行的虚线箭头
for k in range(3):
    y_target = 1.2 + (2 - k) * CELL + CELL / 2
    ax.annotate("", xy=(5.75, y_target), xytext=(6.15, 4.45),
                arrowprops=dict(arrowstyle="-|>", color=C_GRAY, lw=1.2,
                                linestyle="--", shrinkA=0, shrinkB=0,
                                mutation_scale=12,
                                connectionstyle="arc3,rad=0.25"), zorder=1)
ax.text(4.95, 2.45, "沿行方向\n复制 3 次", ha="center", va="center", fontsize=10,
        color=C_GRAY,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb", lw=0.8),
        zorder=4)

# ---- = 号 ----
ax.text(10.1, 3.4, "=", ha="center", va="center", fontsize=26, color="#333333")

# ---- C ----
ax.text(10.7 + 2 * CELL, 5.65, "A + b，形状 (3, 4)", ha="center", fontsize=12,
        color=C_BLUE, weight="bold")
grid(10.7, 2.0, C, "#2ca02c")

# 说明文字
ax.text(7.25, 0.35, "每一行都是 A 的一行加上同一个 b",
        ha="center", fontsize=11, color="#555555")

fig.suptitle("广播：(3, 4) 矩阵 + (4,) 行向量，逐行相加", fontsize=14)
save(fig, "w01d1_broadcast.png")
