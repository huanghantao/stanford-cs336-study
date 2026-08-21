"""w06d2 RoPE 多频率：3 对维度各画单位圆 + 位置 0..3 的旋转箭头。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from figures._common import save, C_BLUE, C_ORANGE, C_GREEN, C_RED

pairs = [
    ("pair 0：频率 θ（转得快）", 1.0),
    ("pair 1：频率 θ/100", 0.01),
    ("pair 2：频率 θ/10000（几乎不转）", 0.0001),
]
THETA = np.deg2rad(55)     # 基准角度
positions = [0, 1, 2, 3]
colors = [C_BLUE, C_ORANGE, C_GREEN, C_RED]

fig, axs = plt.subplots(1, 3, figsize=(10, 4.2))

for ax, (title, factor) in zip(axs, pairs):
    # 单位圆
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color="#bbbbbb", lw=1.2)
    ax.axhline(0, color="#dddddd", lw=0.8)
    ax.axvline(0, color="#dddddd", lw=0.8)
    for p, c in zip(positions, colors):
        ang = p * THETA * factor
        ax.annotate("", xy=(np.cos(ang), np.sin(ang)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2.0,
                                    shrinkA=0, shrinkB=0, mutation_scale=14))
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)

# pair 0：在每个箭头尖端标位置
for p, c in zip(positions, colors):
    ang = p * THETA
    axs[0].text(1.22 * np.cos(ang), 1.22 * np.sin(ang), f"p={p}",
                ha="center", va="center", fontsize=10, color=c,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                          alpha=0.9))
# pair 1/2：箭头几乎重合，只标一个总说明
for ax, factor in [(axs[1], 0.01), (axs[2], 0.0001)]:
    ax.annotate("p=0,1,2,3\n几乎重合", xy=(np.cos(THETA * 0.01), np.sin(THETA * 0.01)),
                xytext=(0.05, -0.95), fontsize=9.5, color="#555555", ha="center",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc"))

# 公共图例
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], color=c, lw=2.5, label=f"位置 {p}")
           for p, c in zip(positions, colors)]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
           fontsize=10, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("RoPE：越靠后的维度对，旋转频率越低", fontsize=14)
fig.tight_layout(rect=(0, 0.05, 1, 0.93))
save(fig, "w06d2_rope_pairs.png")
