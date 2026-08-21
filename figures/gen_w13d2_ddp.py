"""Week13 Day2：数据并行 DDP——各自算梯度，all-reduce 求平均，参数保持一致。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE, C_GREEN, C_GRAY

fig, ax = blank_ax(figsize=(9.5, 6.4), xlim=(0, 15), ylim=(0, 10.4))

# 顶部：数据切分
box(ax, (7.5, 9.4), 5.4, 1.15, "一个 batch 的数据分成两份", fc="#f2f2f2", ec=C_GRAY,
    fontsize=11.5)

# 两个进程
box(ax, (3.6, 6.9), 4.6, 1.15, "进程 0：模型副本 A", fc="#e0edfa", ec=C_BLUE, fontsize=11.5)
box(ax, (11.4, 6.9), 4.6, 1.15, "进程 1：模型副本 B", fc="#fdebd9", ec=C_ORANGE, fontsize=11.5)
box(ax, (3.6, 4.9), 4.6, 1.15, "数据 0：forward + backward\n得到本地梯度 g_A", fc="white",
    ec=C_BLUE, fontsize=10.5)
box(ax, (11.4, 4.9), 4.6, 1.15, "数据 1：forward + backward\n得到本地梯度 g_B", fc="white",
    ec=C_ORANGE, fontsize=10.5)

arrow(ax, (6.0, 8.75), (4.3, 7.55), color="#777777", lw=1.7)
arrow(ax, (9.0, 8.75), (10.7, 7.55), color="#777777", lw=1.7)
arrow(ax, (3.6, 6.28), (3.6, 5.55), color=C_BLUE, lw=1.7)
arrow(ax, (11.4, 6.28), (11.4, 5.55), color=C_ORANGE, lw=1.7)

# 中间：all-reduce
box(ax, (7.5, 2.9), 5.6, 1.25, "All-Reduce：g = (g_A + g_B) / 2\n（梯度的跨进程平均）",
    fc="#e2f3e2", ec=C_GREEN, fontsize=11.5)
arrow(ax, (3.6, 4.28), (5.55, 3.35), color="#777777", lw=1.7)
arrow(ax, (11.4, 4.28), (9.45, 3.35), color="#777777", lw=1.7)

# 底部：更新参数
box(ax, (3.6, 0.95), 4.6, 1.1, "用 g 更新副本 A 的参数", fc="#e0edfa", ec=C_BLUE,
    fontsize=11)
box(ax, (11.4, 0.95), 4.6, 1.1, "用同一份 g 更新副本 B", fc="#fdebd9", ec=C_ORANGE,
    fontsize=11)
arrow(ax, (5.7, 2.25), (4.3, 1.55), color=C_GREEN, lw=1.7)
arrow(ax, (9.3, 2.25), (10.7, 1.55), color=C_GREEN, lw=1.7)

# 结论标注（右侧空白处放不下就放在两框之间上方）——放在 all-reduce 框下方中间
ax.text(7.5, 1.85, "⇓ 两边参数保持一致", ha="center", va="center", fontsize=11,
        fontweight="bold", color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_GREEN, alpha=0.95),
        zorder=5)

ax.set_title("数据并行（DDP）：各自算梯度，平均后同步更新", fontsize=14, pad=10)
save(fig, "w13d2_ddp.png")
