"""w03d1 UTF-8 编码示意：汉字「你」→ 3 个字节 0xE4 0xBD 0xA0。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from matplotlib.patches import Rectangle
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE

# 「你」= U+4F60，UTF-8: 11100100 10111101 10100000
bytes_info = [
    ("0xE4", "11100100", 4),   # 前缀 1110
    ("0xBD", "10111101", 2),   # 前缀 10
    ("0xA0", "10100000", 2),   # 前缀 10
]

fig, ax = blank_ax(figsize=(10, 4.6), xlim=(0, 13), ylim=(0, 6.4))

# 左侧：汉字
box(ax, (1.3, 3.6), 1.7, 1.7, "你", fc="#fdeee0", ec=C_ORANGE, fontsize=30)
ax.text(1.3, 2.25, "U+4F60", ha="center", fontsize=11, color="#555555")

arrow(ax, (2.4, 3.6), (3.15, 3.6), color="#555555", lw=2.2)

# 三个字节框
CELL = 0.34
GAP = 0.45
x0 = 3.4
for bi, (hexs, bits, n_prefix) in enumerate(bytes_info):
    bx = x0 + bi * (8 * CELL + GAP + 0.35)
    ax.text(bx + 4 * CELL, 5.35, hexs, ha="center", fontsize=13, weight="bold",
            color="#333333")
    for k, bit in enumerate(bits):
        is_prefix = k < n_prefix
        fc = "#ffd9b3" if is_prefix else "#cfe2f5"
        rect = Rectangle((bx + k * CELL, 3.6), CELL, CELL, fc=fc,
                         ec="#666666", lw=0.8, zorder=2)
        ax.add_patch(rect)
        ax.text(bx + k * CELL + CELL / 2, 3.6 + CELL / 2, bit,
                ha="center", va="center", fontsize=9, zorder=3)
    # 前缀说明（放在位格下方）
    label = "前缀 1110：表示共 3 字节" if bi == 0 else "前缀 10：表示是续字节"
    ax.text(bx + 4 * CELL, 3.15, label, ha="center", va="top", fontsize=9,
            color=C_ORANGE)

# 数据位拼接说明
ax.text(6.55, 1.75,
        "把所有蓝色数据位拼起来：0100 111101 100000 = 0b100111101100000 = U+4F60",
        ha="center", fontsize=11, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#cccccc"))

# 图例
ly = 0.75
ax.add_patch(Rectangle((3.3, ly), 0.34, 0.34, fc="#ffd9b3", ec="#666666", lw=0.8))
ax.text(3.75, ly + 0.17, "前缀标志位", va="center", fontsize=10, color="#555555")
ax.add_patch(Rectangle((5.6, ly), 0.34, 0.34, fc="#cfe2f5", ec="#666666", lw=0.8))
ax.text(6.05, ly + 0.17, "数据位（码点内容）", va="center", fontsize=10, color="#555555")

fig.suptitle("UTF-8：汉字「你」编码为 3 个字节", fontsize=14)
save(fig, "w03d1_utf8.png")
