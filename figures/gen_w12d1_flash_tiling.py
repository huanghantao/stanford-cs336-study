"""Week12 Day1：FlashAttention 分块扫描——因果 mask 下只扫描下三角块。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from figures._common import save, blank_ax, C_BLUE, C_GRAY

N = 8  # 8×8 个块

fig, ax = blank_ax(figsize=(8.6, 7.4), xlim=(-3.2, N + 0.4), ylim=(-2.6, N + 1.6))

cs = 1.0  # 块边长
scan_no = 0
for r in range(N):            # r = Q 块行（0 在最上）
    y = N - 1 - r
    for c in range(N):        # c = K 块列
        x = c
        if c <= r:            # 下三角（含对角）：需要计算
            scan_no += 1
            ax.add_patch(Rectangle((x, y), cs - 0.06, cs - 0.06,
                                   fc="#dcebfb", ec=C_BLUE, lw=1.4, zorder=3))
            ax.text(x + cs/2, y + cs/2, str(scan_no), ha="center", va="center",
                    fontsize=12, fontweight="bold", color=C_BLUE, zorder=4)
        else:                 # 上三角：因果 mask 跳过
            ax.add_patch(Rectangle((x, y), cs - 0.06, cs - 0.06,
                                   fc="#f0f0f0", ec="#bbbbbb", lw=1.0,
                                   hatch="///", zorder=3))

# 行列标签
for c in range(N):
    ax.text(c + cs/2, N + 0.28, f"K{c}", ha="center", va="center", fontsize=10,
            color="#555555")
for r in range(N):
    ax.text(-0.35, N - 1 - r + cs/2, f"Q{r}", ha="center", va="center", fontsize=10,
            color="#555555")
ax.text(N/2, N + 1.05, "K 块（键/值）→", ha="center", va="center", fontsize=11.5,
        fontweight="bold", color="#333333")
ax.text(-1.35, N/2, "Q 块（查询）→", ha="center", va="center", fontsize=11.5,
        fontweight="bold", color="#333333", rotation=90)

# 说明
ax.text(N/2, -1.05, "数字 = 扫描顺序：按 Q 块逐行，行内从左到右扫 K 块；每块算完即更新在线 softmax",
        ha="center", va="center", fontsize=10.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbe8", ec="#e0d9a8", alpha=0.95),
        zorder=5)
ax.text(N/2, -1.85, "斜线块 = 因果 mask 掉的上三角，直接跳过、不算也不存（省一半计算）",
        ha="center", va="center", fontsize=10.5, color=C_GRAY,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#cccccc", alpha=0.95),
        zorder=5)

ax.set_title("FlashAttention：按块扫描分数矩阵（因果 mask）", fontsize=14, pad=10)
save(fig, "w12d1_flash_tiling.png")
