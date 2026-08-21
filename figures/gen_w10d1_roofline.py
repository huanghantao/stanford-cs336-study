"""Week10 Day1：Roofline 模型（A800：~300 TFLOPS bf16，~2 TB/s HBM）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from figures._common import save, C_BLUE, C_ORANGE, C_GREEN, C_RED, C_GRAY

PEAK_TFLOPS = 300.0          # bf16 峰值算力
BW_TBPS = 2.0                # HBM 带宽
RIDGE = PEAK_TFLOPS / BW_TBPS  # 拐点算术强度 ≈ 150 FLOP/byte

fig, ax = plt.subplots(figsize=(8, 5.5))

I = np.logspace(-1, 4, 400)
perf = np.minimum(BW_TBPS * I, PEAK_TFLOPS)
I_bw = np.logspace(-1, np.log10(RIDGE), 200)   # 带宽斜线只画到拐点
perf_bw = BW_TBPS * I_bw

ax.loglog(I_bw, perf_bw, color=C_BLUE, lw=2.2, ls="--", alpha=0.55)
ax.loglog(I, perf, color=C_BLUE, lw=3.0)

# 拐点
ax.axvline(RIDGE, color=C_GRAY, lw=1.0, ls=":")
ax.plot([RIDGE], [PEAK_TFLOPS], "o", color=C_RED, ms=7, zorder=5)
ax.annotate("拐点：算术强度 ≈ 150 FLOP/byte",
            xy=(RIDGE, PEAK_TFLOPS), xytext=(220, 55),
            fontsize=10, color=C_RED,
            arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_RED, alpha=0.95),
            zorder=6)

# 两个区域标注
ax.annotate("带宽受限区\n（斜率 = 带宽 2 TB/s）",
            xy=(3.0, BW_TBPS * 3.0), xytext=(0.35, 40),
            fontsize=11, color=C_ORANGE, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9),
            zorder=6)
ax.annotate("算力受限区\n（峰值 ≈ 300 TFLOPS）",
            xy=(3000, PEAK_TFLOPS), xytext=(900, 18),
            fontsize=11, color=C_GREEN, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9),
            zorder=6)

# 典型操作落点
ax.plot([0.5], [BW_TBPS * 0.5], "s", color=C_ORANGE, ms=9, zorder=6)
ax.text(0.75, BW_TBPS * 0.5 * 0.42, "逐元素操作在这边\n（带宽受限）",
        fontsize=10, color=C_ORANGE, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_ORANGE, alpha=0.95), zorder=6)
ax.plot([2500], [PEAK_TFLOPS], "^", color=C_GREEN, ms=11, zorder=6)
ax.text(650, PEAK_TFLOPS * 2.3, "矩阵乘在这边\n（计算受限）",
        fontsize=10, color=C_GREEN, ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_GREEN, alpha=0.95), zorder=6)

ax.set_xlim(0.1, 1e4)
ax.set_ylim(0.2, 2000)
ax.set_xlabel("算术强度（FLOP/byte，log）")
ax.set_ylabel("可达算力（TFLOPS，log）")
ax.set_title("Roofline 模型：算力与带宽谁卡住你（以 A800 为例）")
ax.grid(True, which="both", color="#e5e5e5", lw=0.6)
ax.set_axisbelow(True)

save(fig, "w10d1_roofline.png")
