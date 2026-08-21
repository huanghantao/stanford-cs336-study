"""Week12 Day2：在线 softmax 的状态更新（m / l / O）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE, C_GREEN, C_PURPLE

fig, ax = blank_ax(figsize=(9.5, 6), xlim=(0, 15), ylim=(0, 10))

# 左侧：新来的块
box(ax, (1.9, 5.0), 2.9, 2.2, "新来一块\n分数 S_j\n（和对应的 V_j）",
    fc="#fdebd9", ec=C_ORANGE, fontsize=11.5)
ax.text(1.9, 3.45, "从 HBM 读入 SRAM", ha="center", va="center", fontsize=9.5,
        color="#777777")

# 中间：三个状态框
states = [
    ((7.3, 8.0), "m：运行最大值", C_BLUE, "#e0edfa"),
    ((7.3, 5.0), "l：运行分母", C_GREEN, "#e2f3e2"),
    ((7.3, 2.0), "O：未归一化输出", C_PURPLE, "#efe5f7"),
]
for (cx, cy), name, ec, fc in states:
    box(ax, (cx, cy), 3.6, 1.3, name, fc=fc, ec=ec, fontsize=12)

# 箭头：S_j → 三个状态
arrow(ax, (3.4, 5.6), (5.45, 7.7), color="#888888", lw=1.6)
arrow(ax, (3.4, 5.0), (5.45, 5.0), color="#888888", lw=1.6)
arrow(ax, (3.4, 4.4), (5.45, 2.3), color="#888888", lw=1.6)

# 右侧：更新公式（带指引箭头，小字，不压线）
formulas = [
    ((7.3, 8.0), "m_new = max(m, rowmax(S_j))"),
    ((7.3, 5.0), "l ← l · e^(m−m_new) + rowsum(P)"),
    ((7.3, 2.0), "O ← O · e^(m−m_new) + P · V_j"),
]
for (cx, cy), f in formulas:
    arrow(ax, (cx + 1.85, cy), (cx + 2.55, cy), color="#888888", lw=1.4)
    ax.text(cx + 2.75, cy, f, ha="left", va="center", fontsize=10.5, color="#1a1a1a",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec="#cccccc", alpha=0.95),
            zorder=5)

# 底部说明
ax.text(7.5, 0.55, "其中 P = e^(S_j − m_new)。三块状态始终很小，算完即可丢弃 S_j——不用存整个 N×N 分数矩阵",
        ha="center", va="center", fontsize=10.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbe8", ec="#e0d9a8", alpha=0.95),
        zorder=5)

ax.set_title("在线 softmax：来一块、更新一次状态", fontsize=14, pad=10)
save(fig, "w12d2_online_softmax.png")
