"""w08d1 交叉熵直觉：loss = -log(p)，p 是模型给正确答案的概率。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from figures._common import save, C_BLUE, C_RED, C_GREEN

p = np.linspace(0.01, 1.0, 400)
loss = -np.log(p)

fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot(p, loss, color=C_BLUE, lw=2.5)
ax.set_xlabel("p：模型给正确答案的概率")
ax.set_ylabel("loss = -log(p)")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 5)
ax.grid(True, color="#e5e5e5", lw=0.6)
ax.set_axisbelow(True)

# 关键点示例
for px, note, dy in [(0.9, "p=0.9 → loss≈0.11", 0.55),
                     (0.5, "p=0.5 → loss≈0.69", 0.55),
                     (0.1, "p=0.1 → loss≈2.30", 0.55)]:
    py = -np.log(px)
    ax.plot([px], [py], marker="o", ms=7, color=C_RED, zorder=5)
    ax.annotate(note, xy=(px, py), xytext=(px + 0.06, py + dy), fontsize=10.5,
                color="#333333",
                arrowprops=dict(arrowstyle="-|>", color="#999999", lw=1.0),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dddddd"))

ax.text(0.88, 0.35, "p → 1 时\nloss → 0", ha="center", fontsize=11, color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))
ax.text(0.16, 4.35, "p → 0 时\nloss → ∞", ha="center", fontsize=11, color=C_RED,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))

ax.set_title("交叉熵损失：模型越自信地答对，损失越小", fontsize=13)
save(fig, "w08d1_cross_entropy.png")
