import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, C_BLUE, C_RED
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)
C = np.logspace(18, 23, 26)                     # 算力（FLOPs）
L = 400 * C ** -0.05 * np.exp(rng.normal(0, 0.02, C.size))  # 幂律 + 噪声（示意数据）

logC, logL = np.log10(C), np.log10(L)
k, b = np.polyfit(logC, logL, 1)
xx = np.linspace(17.8, 23.2, 100)

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(logC, logL, s=30, color=C_BLUE, zorder=5, label="训练实验点（每组算力跑一次）")
ax.plot(xx, k * xx + b, color=C_RED, lw=2.2, zorder=4, label="最小二乘拟合直线")

ax.set_xlabel("log₁₀（算力 C / FLOPs）", fontsize=12)
ax.set_ylabel("log₁₀（测试损失 L）", fontsize=12)
ax.set_title("Scaling Law：取 log 之后，幂律变成一条直线", fontsize=14)
ax.grid(True, color="#dddddd", lw=0.6)
ax.set_axisbelow(True)
ax.legend(loc="lower left", fontsize=10)

ax.text(20.5, k * 20.5 + b + 0.045, "L = 400 · C^(-0.05)（示意数据）",
        fontsize=11, color=C_RED, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9), zorder=6)
ax.annotate("取 log 后幂律变成直线：\nlog L = log 400 − 0.05 · log C",
            xy=(21.5, k * 21.5 + b), xytext=(19.0, k * 22.5 + b + 0.10),
            fontsize=11, color="#333333",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.4),
            zorder=6)

fig.tight_layout()
save(fig, "w14d1_power_law.png")
