"""w06d1 因果掩码：6×6 网格，下三角允许看（填色），上三角禁止（打叉）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from matplotlib.patches import Rectangle
from figures._common import save, blank_ax, C_GREEN, C_RED

N = 6
CELL = 1.0
fig, ax = blank_ax(figsize=(7, 6.5), xlim=(-1.6, N + 0.4), ylim=(-1.8, N + 1.2))

for i in range(N):        # i：查询位置（行）
    for j in range(N):    # j：被看位置（列）
        x, y = j * CELL, (N - 1 - i) * CELL
        allowed = j <= i
        rect = Rectangle((x, y), CELL, CELL,
                         fc="#bfe3bf" if allowed else "white",
                         ec="#555555", lw=1.0, zorder=2)
        ax.add_patch(rect)
        if allowed:
            ax.text(x + CELL / 2, y + CELL / 2, "✓", ha="center", va="center",
                    fontsize=14, color=C_GREEN, zorder=3)
        else:
            ax.text(x + CELL / 2, y + CELL / 2, "×", ha="center", va="center",
                    fontsize=14, color=C_RED, zorder=3)

# 行列标注
for k in range(N):
    ax.text(k * CELL + CELL / 2, N + 0.35, f"{k}", ha="center", fontsize=11,
            color="#333333")
    ax.text(-0.35, (N - 1 - k) * CELL + CELL / 2, f"{k}", ha="center",
            va="center", fontsize=11, color="#333333")
ax.text(N / 2, N + 0.95, "被看位置 j →", ha="center", fontsize=12, color="#333333")
ax.text(-1.15, N / 2, "查询位置 i ↓", ha="center", va="center", fontsize=12,
        color="#333333", rotation=90)

# 图例
ax.text(0.0, -0.85, "■ 允许看（j ≤ i）", fontsize=11, color=C_GREEN, va="center")
ax.text(3.2, -0.85, "× 禁止看（j > i，softmax 前置为 -∞）", fontsize=11,
        color=C_RED, va="center")

ax.text(N / 2, -1.55, "第 i 行的查询只能看到第 0…i 列，看不到未来",
        ha="center", fontsize=11, color="#555555")

fig.suptitle("因果掩码：每个位置只能看自己及之前", fontsize=14)
save(fig, "w06d1_causal_mask.png")
