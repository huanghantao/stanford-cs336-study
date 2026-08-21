import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, blank_ax
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, Polygon

# 六个阶段：名称、周数范围、周数、关键词、颜色
STAGES = [
    ("地基", "W1–2", 2, "PyTorch · 张量\n数据加载", "#4e79a7"),
    ("A1 基础", "W3–9", 7, "从零实现 Transformer\nTokenizer · 注意力 · 训练", "#f28e2b"),
    ("A2 系统", "W10–13", 4, "分布式并行\n显存 · 推理优化", "#59a14f"),
    ("A3 扩展", "W14", 1, "Scaling Law", "#e15759"),
    ("A4 数据", "W15", 1, "清洗 · 去重", "#b07aa1"),
    ("A5 对齐", "W16–18", 3, "SFT · RL · GRPO", "#76b7b2"),
]

X0, X1 = 0.9, 15.2
ROAD_Y, ROAD_H = 3.2, 1.5
SCALE = (X1 - X0) / 18

fig, ax = blank_ax(figsize=(10, 6.2), xlim=(0, 17.2), ylim=(0, 10))
ax.text(8.6, 9.6, "《从零造一个大语言模型》18 周全景地图", fontsize=16,
        ha="center", weight="bold")
ax.text(8.6, 8.95, "从张量到对齐：五份作业，一条通关路线", fontsize=11.5,
        ha="center", color="#555555")

# 顶部成长箭头
arr = FancyArrowPatch((X0 + 0.4, 7.75), (X1 - 0.4, 7.75),
                      arrowstyle="-|>", mutation_scale=22, color="#999999", lw=2.0)
ax.add_patch(arr)
ax.text(8.05, 7.98, "能力一路升级：会写 → 会算 → 会省 → 会挑数据 → 会听话",
        fontsize=11, ha="center", va="bottom", color="#555555")

# 彩色分段路线
x = X0
segs = []
for name, weeks, span, kw, color in STAGES:
    w = span * SCALE
    ax.add_patch(Rectangle((x, ROAD_Y), w - 0.05, ROAD_H, fc=color, ec="white",
                           lw=2.0, zorder=3))
    segs.append((x, w, name, weeks, kw, color))
    x += w

def label_above(cx, y, text, color, fs=10.5):
    ax.text(cx, y, text, fontsize=fs, ha="center", va="bottom", color=color,
            weight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.95))

def kw_below(cx, y, kw, color, fs=10):
    ax.text(cx, y, kw, fontsize=fs, ha="center", va="top", color="#333333",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.28", fc="#f7f7f7", ec=color, alpha=0.95))

for i, (sx, w, name, weeks, kw, color) in enumerate(segs):
    cx = sx + w / 2
    if w > 2.2:  # 宽段：名字写在路面内，关键词在路下
        ax.text(cx, ROAD_Y + ROAD_H / 2 + 0.27, name, fontsize=13, ha="center",
                va="center", color="white", weight="bold", zorder=5)
        ax.text(cx, ROAD_Y + ROAD_H / 2 - 0.3, weeks, fontsize=10, ha="center",
                va="center", color="white", zorder=5)
        kw_below(cx, ROAD_Y - 0.5, kw, color)
    elif name == "A3 扩展":  # 窄段 1：标签在上层低位，关键词路下高位
        label_above(cx, ROAD_Y + ROAD_H + 0.3, f"{name} {weeks}", color)
        ax.plot([cx, cx], [ROAD_Y + ROAD_H, ROAD_Y + ROAD_H + 0.28],
                color=color, lw=1.0, zorder=4)
        kw_below(cx, ROAD_Y - 0.5, kw, color, fs=9.5)
    else:  # 窄段 2（A4）：标签抬到更高层，关键词沉到更下层，互相错开
        label_above(cx + 0.55, ROAD_Y + ROAD_H + 1.35, f"{name} {weeks}", color)
        ax.plot([cx, cx + 0.35], [ROAD_Y + ROAD_H, ROAD_Y + ROAD_H + 1.3],
                color=color, lw=1.0, zorder=4)
        kw_below(cx + 0.35, ROAD_Y - 1.7, kw, color, fs=9.5)
        ax.plot([cx, cx + 0.35], [ROAD_Y, ROAD_Y - 1.62],
                color=color, lw=1.0, zorder=4)

# 起点标记
start = Circle((0.55, ROAD_Y + ROAD_H / 2), 0.42, fc="white", ec="#4e79a7",
               lw=2.0, zorder=5)
ax.add_patch(start)
ax.text(0.55, ROAD_Y + ROAD_H / 2, "起点", fontsize=9.5, ha="center",
        va="center", color="#4e79a7", weight="bold", zorder=6)

# 终点小旗（手画，不用 emoji）
flag_x = X1 + 0.55
ax.plot([flag_x, flag_x], [ROAD_Y - 0.1, ROAD_Y + ROAD_H + 0.9], color="#8a6d1d",
        lw=2.4, zorder=5)
ax.add_patch(Polygon([(flag_x, ROAD_Y + ROAD_H + 0.9),
                      (flag_x + 1.05, ROAD_Y + ROAD_H + 0.55),
                      (flag_x, ROAD_Y + ROAD_H + 0.2)],
                     fc="#ffd966", ec="#c9a227", lw=1.8, zorder=5))
ax.text(flag_x + 0.62, ROAD_Y + 0.25, "结业！", fontsize=11.5, ha="center",
        va="center", color="#8a6d1d", weight="bold", zorder=6)

# 底部总结
ax.text(8.6, 0.55, "五份大作业全通关 = 亲手造出一个可训练、可扩展、可对齐的小 LLM",
        fontsize=11.5, ha="center", color="#333333",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fffbe6", ec="#cccc88", alpha=0.95),
        zorder=6)

save(fig, "w18d2_course_map.png")
