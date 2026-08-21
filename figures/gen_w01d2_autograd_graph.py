"""w01d2 计算图：x →(x²)→ y →(sum)→ loss，前向算值、反向传梯度。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from figures._common import save, blank_ax, box, arrow, C_BLUE, C_RED, C_GREEN, C_GRAY

fig, ax = blank_ax(figsize=(9, 5.2), xlim=(0, 12), ylim=(0, 8))

# 前向节点
box(ax, (1.7, 5.3), 2.0, 1.1, "x = 3.0", fc="#eaf2fb", ec=C_BLUE, fontsize=12)
box(ax, (6.0, 5.3), 2.2, 1.1, "y = x² = 9.0", fc="#eaf2fb", ec=C_BLUE, fontsize=12)
box(ax, (10.3, 5.3), 2.2, 1.1, "loss = 9.0", fc="#fdeee0", ec=C_RED, fontsize=12)

# 前向箭头
arrow(ax, (2.8, 5.3), (4.8, 5.3), color=C_BLUE, label="前向：平方",
      label_offset=(0, 0.45), fontsize=11)
arrow(ax, (7.2, 5.3), (9.1, 5.3), color=C_BLUE, label="前向：sum 求和",
      label_offset=(0, 0.45), fontsize=11)

# 反向箭头（下方绕行，红色）
arrow(ax, (10.3, 4.35), (6.0, 4.35), color=C_RED, label="反向：∂loss/∂y = 1",
      label_offset=(0, -0.75), fontsize=11,
      connectionstyle="arc3,rad=0.25")
arrow(ax, (6.0, 4.35), (1.7, 4.35), color=C_RED, label="反向：∂loss/∂x = ∂loss/∂y · 2x = 6",
      label_offset=(0, -0.75), fontsize=11,
      connectionstyle="arc3,rad=0.25")

# 说明
ax.text(6.0, 1.6, "前向（蓝）：沿箭头算出每个节点的值\n"
                  "反向（红）：从 loss 出发，沿链式法则把梯度传回 x",
        ha="center", va="center", fontsize=11, color="#444444",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f7f7f7", ec="#cccccc"))

fig.suptitle("计算图：前向算值，反向传梯度", fontsize=14)
save(fig, "w01d2_autograd_graph.png")
