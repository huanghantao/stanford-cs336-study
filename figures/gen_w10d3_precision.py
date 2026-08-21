"""Week10 Day3：fp32 / fp16 / bf16 位布局对比。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from figures._common import save, blank_ax, C_RED, C_BLUE, C_GREEN

fig, ax = blank_ax(figsize=(9, 5.8), xlim=(0, 14), ylim=(0, 10))

C_SIGN = "#f5c6c6"   # 符号位
C_EXP = "#c6dcf5"    # 指数位
C_MAN = "#cdeccd"    # 尾数位
EC_SIGN, EC_EXP, EC_MAN = C_RED, C_BLUE, C_GREEN

# (名称, 符号, 指数, 尾数, 特点)
formats = [
    ("fp32（单精度）", 1, 8, 23, "范围大、精度高：训练里的‘老前辈’，慢且占显存"),
    ("fp16（半精度）", 1, 5, 10, "范围小（±65504）易溢出，精度尚可：需配 loss scaling"),
    ("bf16（脑半精度）", 1, 8, 7, "范围与 fp32 相同，精度较低：LLM 训练的事实标准"),
]

x0, bar_w = 2.6, 9.6
bar_h = 1.15
ys = [7.6, 4.7, 1.8]

for (name, s, e, m, note), y in zip(formats, ys):
    total = s + e + m
    # 名称
    ax.text(x0 - 0.25, y + bar_h / 2, name, ha="right", va="center",
            fontsize=12, fontweight="bold", color="#1a1a1a")
    # 三段位条
    ws = [bar_w * s / total, bar_w * e / total, bar_w * m / total]
    xs = [x0, x0 + ws[0], x0 + ws[0] + ws[1]]
    parts = [(ws[0], C_SIGN, EC_SIGN, f"符号 {s}"),
             (ws[1], C_EXP, EC_EXP, f"指数 {e}"),
             (ws[2], C_MAN, EC_MAN, f"尾数 {m}")]
    for (w, fc, ec, label), x in zip(parts, xs):
        ax.add_patch(Rectangle((x, y), w, bar_h, fc=fc, ec=ec, lw=1.6, zorder=3))
        # 段内文字：段太窄就放到条上方/下方
        if w < 0.9:
            ax.text(x + w / 2, y + bar_h + 0.34, label, ha="center", va="bottom",
                    fontsize=9.5, color=ec, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
                    zorder=5)
        else:
            ax.text(x + w / 2, y + bar_h / 2, label, ha="center", va="center",
                    fontsize=10.5, color="#1a1a1a", fontweight="bold", zorder=4)
    # 特点说明（条下方，留白区域）
    ax.text(x0, y - 0.45, note, ha="left", va="top", fontsize=10, color="#444444",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dddddd", alpha=0.95),
            zorder=4)
    # 总位数
    ax.text(x0 + bar_w + 0.25, y + bar_h / 2, f"共 {total} 位", ha="left", va="center",
            fontsize=10, color="#666666")

# 图例
for i, (label, fc, ec) in enumerate([("符号位", C_SIGN, EC_SIGN),
                                     ("指数位", C_EXP, EC_EXP),
                                     ("尾数位", C_MAN, EC_MAN)]):
    lx = 7.6 + i * 2.2
    ax.add_patch(Rectangle((lx, 9.0), 0.55, 0.45, fc=fc, ec=ec, lw=1.4, zorder=3))
    ax.text(lx + 0.75, 9.22, label, ha="left", va="center", fontsize=10.5, color="#333333")

ax.set_title("三种浮点格式的位布局对比", fontsize=14, pad=10)
save(fig, "w10d3_precision.png")
