"""Week13 Day1：环形 All-Reduce——4 个 GPU 围成环传递梯度块。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from figures._common import save, blank_ax, C_BLUE, C_GREEN, C_ORANGE, C_PURPLE

fig, ax = blank_ax(figsize=(8.5, 7.5), xlim=(-6, 6), ylim=(-5.6, 6.0))

R = 3.4
colors = [C_BLUE, C_ORANGE, C_GREEN, C_PURPLE]
fcs = ["#e0edfa", "#fdebd9", "#e2f3e2", "#efe5f7"]
angles = [90, 0, -90, 180]  # 上、右、下、左

nodes = []
for i, (ang, c, fc) in enumerate(zip(angles, colors, fcs)):
    x, y = R * np.cos(np.deg2rad(ang)), R * np.sin(np.deg2rad(ang))
    nodes.append((x, y))
    ax.add_patch(FancyBboxPatch((x - 1.45, y - 0.95), 2.9, 1.9,
                                boxstyle="round,pad=0.08,rounding_size=0.15",
                                fc=fc, ec=c, lw=2.0, zorder=3))
    ax.text(x, y + 0.42, f"GPU {i}", ha="center", va="center", fontsize=12.5,
            fontweight="bold", color=c, zorder=4)
    ax.text(x, y - 0.32, f"梯度块 g{i}", ha="center", va="center", fontsize=10.5,
            color="#333333", zorder=4)

# 环上箭头（顺时针：GPU0→GPU1→GPU2→GPU3→GPU0），沿圆弧画
for i in range(4):
    a0 = np.deg2rad(angles[i]) 
    a1 = np.deg2rad(angles[(i + 1) % 4])
    # 弧的中点方向画箭头，留出节点框的空隙
    ts = np.linspace(a0, a1, 100)
    xs, ys = R * np.cos(ts), R * np.sin(ts)
    ax.plot(xs, ys, color="#888888", lw=1.8, zorder=2)
    # 在弧 60% 处放箭头
    tm = a0 + 0.62 * (a1 - a0)
    t2 = tm + 0.02 * (a1 - a0)
    ax.annotate("", xy=(R*np.cos(t2), R*np.sin(t2)), xytext=(R*np.cos(tm), R*np.sin(tm)),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=2.0,
                                mutation_scale=20), zorder=3)

# 弧中点标签（沿径向外移，避免压线）
mids = [(0, 1), (1, 0), (0, -1), (-1, 0)]
labels = ["g0 →", "g1 →", "g2 →", "g3 →"]
for i, ((dx, dy), lab) in enumerate(zip(mids, labels)):
    xm, ym = R * dx, R * dy
    ax.text(xm * 1.32, ym * 1.28, lab, ha="center", va="center", fontsize=10.5,
            color="#555555",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.9),
            zorder=5)

# 中心说明
ax.text(0, 0.35, "环形 All-Reduce", ha="center", va="center", fontsize=13,
        fontweight="bold", color="#333333")
ax.text(0, -0.55, "每个节点只和左右邻居通信\n2(N−1) 步后，人人拿到完整梯度之和",
        ha="center", va="center", fontsize=10.5, color="#555555")

# 底部补充
ax.text(0, -5.1, "通信量与节点数无关（每步只传一个梯度块）——这是环形的优点",
        ha="center", va="center", fontsize=10.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbe8", ec="#e0d9a8", alpha=0.95),
        zorder=5)

ax.set_title("环形 All-Reduce：梯度沿环流动求和", fontsize=14, pad=10)
save(fig, "w13d1_ring_allreduce.png")
