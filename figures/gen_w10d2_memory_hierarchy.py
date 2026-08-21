"""Week10 Day2：GPU 内存层级金字塔（越往上越快、越小）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from figures._common import save, blank_ax, C_BLUE, C_GREEN, C_ORANGE, C_RED, C_PURPLE

fig, ax = blank_ax(figsize=(9, 6.2), xlim=(0, 14), ylim=(0, 10))

# 金字塔 5 层（从下到上：SSD / HBM / L2 / SRAM / 寄存器）
levels = [
    ("SSD / 持久存储", "~数 TB", "延迟 ~100 µs 级", "#f2e3e3", C_RED),
    ("HBM 显存", "~80 GB", "延迟 ~500 周期", "#fdebd9", C_ORANGE),
    ("L2 缓存", "~40 MB", "延迟 ~200 周期", "#fff6cf", "#b8860b"),
    ("SRAM（共享内存/L1）", "~192 KB / SM", "延迟 ~30 周期", "#e2f3e2", C_GREEN),
    ("寄存器", "~256 KB / SM", "延迟 ~1 周期", "#e0edfa", C_BLUE),
]

n = len(levels)
apex_y, base_y = 8.8, 1.2
cx = 5.2
half_base = 4.2          # 底层半宽
apex_half = 0.35         # 顶部半宽
h = (apex_y - base_y) / n

for i, (name, cap, lat, fc, ec) in enumerate(levels):
    y0 = base_y + i * h
    y1 = y0 + h
    w0 = apex_half + (half_base - apex_half) * (1 - i / n)
    w1 = apex_half + (half_base - apex_half) * (1 - (i + 1) / n)
    poly = Polygon([(cx - w0, y0), (cx + w0, y0), (cx + w1, y1), (cx - w1, y1)],
                   closed=True, fc=fc, ec=ec, lw=1.8, zorder=3)
    ax.add_patch(poly)
    ax.text(cx, (y0 + y1) / 2, name, ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#1a1a1a", zorder=4)
    # 右侧容量/延迟标注（用指引线，避免压金字塔）
    ymid = (y0 + y1) / 2
    ax.plot([cx + max(w0, w1) + 0.15, 10.1], [ymid, ymid], color="#999999", lw=0.9, zorder=2)
    ax.text(10.3, ymid, f"{cap}，{lat}", ha="left", va="center",
            fontsize=10.5, color="#333333",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cccccc", alpha=0.95),
            zorder=4)

# 左侧方向箭头与说明
ax.annotate("", xy=(0.9, 8.6), xytext=(0.9, 1.4),
            arrowprops=dict(arrowstyle="-|>", color=C_PURPLE, lw=2.2), zorder=3)
ax.text(0.45, 5.0, "越快、越小、越贵", rotation=90, ha="center", va="center",
        fontsize=11, color=C_PURPLE, fontweight="bold")

ax.set_title("GPU 内存层级：从寄存器到 SSD", fontsize=14, pad=12)
save(fig, "w10d2_memory_hierarchy.png")
