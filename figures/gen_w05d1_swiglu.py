"""w05d1 SwiGLU 结构图：x 分两路 → SiLU(W1 x) ⊙ (W3 x) → W2 → 输出。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from matplotlib.patches import Circle
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE, C_GREEN

fig, ax = blank_ax(figsize=(10, 5), xlim=(0, 14), ylim=(0, 8))

# 输入
box(ax, (1.3, 4.0), 1.8, 1.0, "x", fc="#eaf2fb", ec=C_BLUE, fontsize=14)
ax.text(1.3, 3.15, "(…, d_model)", ha="center", fontsize=10, color="#666666")

# 上支路：W1 → SiLU
box(ax, (4.6, 6.0), 2.4, 1.1, "W1 x\n(…, d_ff)", fc="#eaf2fb", ec=C_BLUE, fontsize=11)
box(ax, (7.8, 6.0), 2.6, 1.1, "SiLU(W1 x)\n(…, d_ff)", fc="#eaf2fb", ec=C_BLUE, fontsize=11)

# 下支路：W3 直达
box(ax, (6.1, 2.0), 2.4, 1.1, "W3 x\n(…, d_ff)", fc="#eaf2fb", ec=C_GREEN, fontsize=11)

# 逐元素相乘
mul = Circle((10.2, 4.0), 0.45, fc="white", ec=C_ORANGE, lw=2.0, zorder=3)
ax.add_patch(mul)
ax.text(10.2, 4.0, "⊙", ha="center", va="center", fontsize=18, color=C_ORANGE,
        zorder=4)
ax.text(10.2, 3.05, "逐元素相乘", ha="center", fontsize=10, color="#666666")

# W2 与输出
box(ax, (12.0, 4.0), 1.7, 1.0, "W2", fc="#fdeee0", ec=C_ORANGE, fontsize=13)
ax.text(13.55, 4.0, "输出", ha="center", va="center", fontsize=12, color="#333333")
ax.text(13.55, 3.15, "(…, d_model)", ha="center", fontsize=10, color="#666666")

# 箭头
arrow(ax, (2.25, 4.3), (3.35, 5.7), color=C_BLUE)           # x → W1
arrow(ax, (2.25, 3.7), (4.85, 2.2), color=C_GREEN)          # x → W3
arrow(ax, (5.85, 6.0), (6.45, 6.0), color=C_BLUE)           # W1 → SiLU
arrow(ax, (9.15, 5.7), (9.95, 4.4), color=C_BLUE)           # SiLU → ⊙
arrow(ax, (7.35, 2.3), (9.9, 3.7), color=C_GREEN)           # W3 → ⊙
arrow(ax, (10.7, 4.0), (11.1, 4.0), color=C_ORANGE)         # ⊙ → W2
arrow(ax, (12.9, 4.0), (13.15, 4.0), color="#555555")       # W2 → 输出

# ⊙ 输出的形状标注（放在 ⊙ 下方空白处）
ax.text(10.2, 2.4, "(…, d_ff)", fontsize=10, color=C_ORANGE, ha="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))

# 公式
ax.text(7.0, 0.7, "SwiGLU(x) = W2 ( SiLU(W1 x) ⊙ W3 x )",
        ha="center", fontsize=12, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#cccccc"))

fig.suptitle("SwiGLU 前馈网络：两路分支，逐元素门控", fontsize=14)
save(fig, "w05d1_swiglu.png")
