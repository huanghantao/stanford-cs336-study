"""Week11 Day1：CUDA 编程模型——Host 启动 kernel，Grid 由 Block 组成，Block 由线程组成。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_GREEN, C_ORANGE, C_GRAY

fig, ax = blank_ax(figsize=(9.5, 6), xlim=(0, 15), ylim=(0, 10))

# ---- 左侧：CPU Host ----
box(ax, (2.0, 6.0), 2.8, 4.6, "", fc="#fdf3e3", ec=C_ORANGE, lw=1.8)
ax.text(2.0, 9.55, "CPU（Host）", ha="center", va="center", fontsize=12,
        fontweight="bold", color=C_ORANGE)
box(ax, (2.0, 7.6), 2.2, 0.9, "准备数据\n拷贝到显存", fc="white", ec=C_ORANGE, fontsize=10)
box(ax, (2.0, 6.0), 2.2, 0.9, "启动 kernel\n<<<grid, block>>>", fc="white", ec=C_ORANGE, fontsize=10)
box(ax, (2.0, 4.4), 2.2, 0.9, "取回结果", fc="white", ec=C_ORANGE, fontsize=10)

# ---- 右侧：GPU ----
box(ax, (9.7, 5.1), 9.0, 8.4, "", fc="#eef4fb", ec=C_BLUE, lw=1.8)
ax.text(9.7, 9.0, "GPU：一个 Grid（2×2 个 Block）", ha="center", va="center",
        fontsize=12, fontweight="bold", color=C_BLUE)

# Host → GPU 箭头
arrow(ax, (3.5, 6.0), (5.15, 6.0), color="#555555", lw=2.0, label="kernel 启动",
      label_offset=(0, 0.45), fontsize=10)

# ---- 2×2 Block，每个 Block 4×4 线程 ----
block_centers = [(7.2, 6.45), (12.2, 6.45), (7.2, 2.75), (12.2, 2.75)]
bw, bh = 3.6, 3.2
for idx, (cx, cy) in enumerate(block_centers):
    ax.add_patch(FancyBboxPatch((cx - bw/2, cy - bh/2), bw, bh,
                                boxstyle="round,pad=0.05,rounding_size=0.1",
                                fc="white", ec=C_GREEN, lw=1.8, zorder=3))
    ax.text(cx, cy + bh/2 + 0.22, f"Block {idx}", ha="center", va="bottom",
            fontsize=10, fontweight="bold", color=C_GREEN, zorder=4)
    # 4×4 线程小格
    tn = 4
    tw, th = (bw - 0.6) / tn, (bh - 0.6) / tn
    gx0, gy0 = cx - (bw - 0.6) / 2, cy - (bh - 0.6) / 2
    for r in range(tn):
        for c in range(tn):
            ax.add_patch(Rectangle((gx0 + c*tw + 0.02, gy0 + r*th + 0.02),
                                   tw - 0.04, th - 0.04,
                                   fc="#e2f3e2", ec="#8fc98f", lw=0.8, zorder=4))
ax.text(13.75, 1.25, "小格 = 一个线程", ha="right", va="center", fontsize=9.5,
        color=C_GRAY)

# 底部说明
ax.text(7.5, 0.45, "每个 Block 跑在一个 SM 上；Block 内线程共享 SRAM（shared memory），可同步协作",
        ha="center", va="center", fontsize=10.5, color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbe8", ec="#e0d9a8", alpha=0.95),
        zorder=5)

ax.set_title("CUDA 编程模型：Grid → Block → Thread", fontsize=14, pad=10)
save(fig, "w11d1_grid_block.png")
