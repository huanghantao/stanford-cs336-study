"""w04d1 BPE 训练 pipeline 流程图。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from matplotlib.patches import FancyBboxPatch
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_GREEN, C_ORANGE, C_PURPLE

fig, ax = blank_ax(figsize=(8.5, 9), xlim=(0, 10), ylim=(0, 13))

# 主流程（竖直）
box(ax, (5, 12.1), 4.4, 1.0, "原始语料（大段文本）", fc="#eaf2fb", ec=C_BLUE)
box(ax, (5, 10.3), 4.4, 1.0, "预分词：GPT-2 正则切成“词”", fc="#eaf2fb", ec=C_BLUE)
box(ax, (5, 8.5), 4.4, 1.0, "词频表：每个词出现多少次", fc="#eaf2fb", ec=C_BLUE)

arrow(ax, (5, 11.55), (5, 10.9), color="#555555")
arrow(ax, (5, 9.75), (5, 9.1), color="#555555")

# 循环子框
loop = FancyBboxPatch((1.4, 3.3), 7.6, 4.1,
                      boxstyle="round,pad=0.1,rounding_size=0.2",
                      fc="#f6fbf2", ec=C_GREEN, lw=1.5, zorder=1)
ax.add_patch(loop)
ax.text(3.3, 7.05, "循环，直到词表达到目标大小", ha="center", fontsize=11,
        color=C_GREEN, weight="bold")

box(ax, (5, 6.0), 4.0, 0.95, "统计所有相邻 token 对的频率", fc="white", ec=C_GREEN)
box(ax, (5, 4.9), 4.0, 0.95, "选出最频繁的一对，合并", fc="white", ec=C_GREEN)
box(ax, (5, 3.8), 4.0, 0.95, "更新词频表与词表", fc="white", ec=C_GREEN)

arrow(ax, (5, 8.0), (5, 6.55), color="#555555")
arrow(ax, (5, 5.5), (5, 5.4), color="#555555", lw=1.4)
arrow(ax, (5, 4.4), (5, 4.3), color="#555555", lw=1.4)

# 循环回边：右侧绕回（保持在容器内）
arrow(ax, (7.3, 3.8), (7.3, 6.0), color=C_ORANGE, lw=1.8,
      connectionstyle="arc3,rad=-0.4", label="下一轮",
      label_offset=(0.95, 0), fontsize=11)

# 输出
arrow(ax, (5, 3.25), (5, 2.35), color="#555555")
box(ax, (5, 1.6), 5.6, 1.1, "输出：词表 vocab + 合并规则 merges",
    fc="#f3eafa", ec=C_PURPLE, fontsize=12)

fig.suptitle("BPE 训练 pipeline：从语料到词表", fontsize=14)
save(fig, "w04d1_pipeline.png")
