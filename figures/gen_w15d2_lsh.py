import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, blank_ax, C_RED, C_GRAY
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

rng = np.random.default_rng(11)
NDOC, NHASH, NBAND = 4, 12, 3
R = NHASH // NBAND   # 每个 band 4 行

# 构造签名矩阵：0/1 两种取值；让 0 号和 2 号文档在 band1 完全相同
sig = rng.integers(0, 2, size=(NHASH, NDOC))
sig[0:R, 2] = sig[0:R, 0]            # band1：文档 0 == 文档 2
# 其余 band 保持不同
sig[R:2 * R, 2] = 1 - sig[R:2 * R, 0]

COLORS = {0: "#dbe9f6", 1: "#f6d9d9"}

fig, ax = blank_ax(figsize=(8, 7.5), xlim=(0, 10), ylim=(0, 11))
ax.text(5, 10.6, "LSH 分桶：把签名矩阵竖切成 band，band 内相同即成候选对",
        fontsize=14, ha="center", weight="bold")

gx0, gy1 = 3.2, 9.85       # 矩阵左上角（y 从高往低画）
cw, ch = 0.95, 0.62        # 单元格宽 / 高

# 列标题（文档编号）
for j in range(NDOC):
    ax.text(gx0 + j * cw + cw / 2, gy1 + 0.28, f"文档{j}", fontsize=11,
            ha="center", va="bottom", weight="bold")

# 画单元格（行 0 在最上面）
for i in range(NHASH):
    y = gy1 - (i + 1) * ch
    for j in range(NDOC):
        x = gx0 + j * cw
        ax.add_patch(Rectangle((x, y), cw, ch, fc=COLORS[sig[i, j]],
                               ec="white", lw=2.0, zorder=3))
        ax.text(x + cw / 2, y + ch / 2, str(sig[i, j]), fontsize=10,
                ha="center", va="center", color="#444444", zorder=4)

# band 分隔线 + 左侧标签
for bnd in range(NBAND):
    ytop = gy1 - bnd * R * ch
    ybot = ytop - R * ch
    ax.plot([gx0 - 0.12, gx0 + NDOC * cw + 0.12], [ytop, ytop],
            color="#333333", lw=2.2, zorder=5)
    ax.text(gx0 - 0.4, (ytop + ybot) / 2, f"band {bnd + 1}", fontsize=11,
            ha="right", va="center", weight="bold", color="#333333")
ax.plot([gx0 - 0.12, gx0 + NDOC * cw + 0.12], [gy1 - NHASH * ch, gy1 - NHASH * ch],
        color="#333333", lw=2.2, zorder=5)

# band1 中圈出文档 0 和文档 2 这一对
ytop1, ybot1 = gy1, gy1 - R * ch
for j in (0, 2):
    ax.add_patch(Rectangle((gx0 + j * cw - 0.04, ybot1 - 0.04), cw + 0.08, R * ch + 0.08,
                           fc="none", ec=C_RED, lw=2.6, zorder=6))
ax.annotate("band 1 内两列完全相同\n→ 进入同一个桶，成为候选对",
            xy=(gx0 + 2 * cw + cw / 2, (ytop1 + ybot1) / 2), xytext=(8.6, 8.0),
            fontsize=11, color=C_RED, ha="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_RED, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.5), zorder=8)

ax.text(5, 1.15, "不同 band 各用一套桶：任一 band 撞桶就算候选，再精确比对\n"
                 "→ 相似的文档至少有一个 band 完全相同（高概率）",
        fontsize=11, ha="center", color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f0f6ff", ec=C_GRAY, alpha=0.95), zorder=8)

save(fig, "w15d2_lsh.png")
