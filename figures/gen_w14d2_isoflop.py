import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, C_BLUE, C_ORANGE, C_GREEN, C_GRAY
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(7.0, 10.5, 300)   # log10(参数量 N)

# 三个算力档位：预算越大，谷底越靠右、越低
curves = [
    ("小算力（1e18 FLOPs）", 8.0, 2.60, C_BLUE),
    ("中算力（1e20 FLOPs）", 8.9, 2.25, C_ORANGE),
    ("大算力（1e22 FLOPs）", 9.8, 1.95, C_GREEN),
]

fig, ax = plt.subplots(figsize=(8.5, 5.5))
valleys = []
for name, center, bottom, color in curves:
    L = bottom + 0.35 * (x - center) ** 2
    ax.plot(x, L, color=color, lw=2.2, label=name)
    ax.scatter([center], [bottom], color=color, s=80, zorder=6,
               edgecolor="white", linewidth=1.2)
    valleys.append((center, bottom))

vx = [v[0] for v in valleys]
vy = [v[1] for v in valleys]
ax.plot(vx, vy, color=C_GRAY, lw=1.6, ls="--", zorder=5)

ax.annotate("谷底连线：\n最优模型大小随算力增大", xy=(vx[1], vy[1] - 0.02),
            xytext=(9.35, 3.15), fontsize=11, color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.4), zorder=7)
ax.text(7.25, 3.45, "每个算力档位都有一个\n最优模型大小（U 形谷底）",
        fontsize=11, color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fffbe6", ec="#cccc88", alpha=0.95), zorder=7)

ax.set_xlabel("log₁₀（参数量 N）", fontsize=12)
ax.set_ylabel("最终训练损失 L", fontsize=12)
ax.set_title("IsoFLOP 分析：固定算力，扫模型大小找最优点", fontsize=14)
ax.set_xlim(6.9, 10.6)
ax.set_ylim(1.75, 3.9)
ax.grid(True, color="#dddddd", lw=0.6)
ax.set_axisbelow(True)
ax.legend(loc="upper right", fontsize=10)

fig.tight_layout()
save(fig, "w14d2_isoflop.png")
