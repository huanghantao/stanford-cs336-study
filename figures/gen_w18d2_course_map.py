import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, blank_ax
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

# 六个阶段：名称、周数范围、关键词、颜色
STAGES = [
    ("地基", "W1–2", 2, "PyTorch · 张量\n数据加载", "#4e79a7"),
    ("A1 基础", "W3–9", 7, "从零实现 Transformer\nTokenizer · 注意力 · 训练", "#f28e2b"),
    ("A2 系统", "W10–13", 4, "分布式并行\n显存 · 推理优化", "#59a14f"),
    ("A3 扩展", "W14", 1, "Scaling\nLaw", "#e15759"),
    ("A4 数据", "W15", 1, "清洗\n去重", "#b07aa1"),
    ("A5 对齐", "W16–18", 3, "SFT · RL · GRPO", "#76b7b2"),
]

TOTAL_WEEKS = 18
X0, X1 = 0.6, 15.4
ROAD_Y, ROAD_H = 2.6, 1.5

fig, ax = blank_ax(figsize=(10, 6), xlim=(0, 16), ylim=(0, 10))
ax.text(8, 9.55, "《从零造一个大语言模型》18 周全景地图", fontsize=16,
        ha="center", weight="bold")
ax.text(8, 8.9, "从张量到对齐：五份作业，一条通关路线", fontsize=11.5,
        ha="center", color="#555555")

scale = (X1 - X0) / TOTAL_WEEKS
x = X0
centers = []
for name, weeks, span, kw, color in STAGES:
    w = span * scale
    ax.add_patch(Rectangle((x, ROAD_Y), w - 0.06, ROAD_H, fc=color, ec="white",
                           lw=2.0, zorder=3))
    cx = x + w / 2
    centers.append((cx, w, name, weeks, span, kw, color))
    x += w

for i, (cx, w, name, weeks, span, kw, color) in enumerate(centers):
    wide = w > 2.2
    # 阶段名与周数：宽带内放路上，窄带放路上方
    if wide:
        ax.text(cx, ROAD_Y + ROAD_H / 2 + 0.28, name, fontsize=13, ha="center",
                va="center", color="white", weight="bold", zorder=5)
        ax.text(cx, ROAD_Y + ROAD_H / 2 - 0.3, weeks, fontsize=10, ha="center",
                va="center", color="white", zorder=5)
        # 关键词放路下方
        ax.text(cx, ROAD_Y - 0.55, kw, fontsize=10, ha="center", va="top",
                color="#333333", zorder=5,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec=color, alpha=0.95))
    else:
        ax.text(cx, ROAD_Y + ROAD_H + 0.35, f"{name}\n{weeks}", fontsize=10.5,
                ha="center", va="bottom", color=color, weight="bold", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, alpha=0.95))
        ax.text(cx, ROAD_Y - 0.55, kw, fontsize=9.5, ha="center", va="top",
                color="#333333", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec=color, alpha=0.95))
    # 周刻度
    week_end = X0 + sum(s[2] for s in STAGES[:i + 1]) * scale
    ax.plot([week_end, week_end], [ROAD_Y - 0.12, ROAD_Y - 0.02], color="#555555",
            lw=1.2, zorder=4)

# 起点与终点
ax.text(X0, ROAD_Y - 0.35, "W1 出发", fontsize=10.5, ha="left", va="top",
        color="#333333", weight="bold")
ax.add_patch(Rectangle((X1 + 0.15, ROAD_Y + 0.1), 1.15, ROAD_H - 0.2,
                       fc="#ffd966", ec="#c9a227", lw=1.8, zorder=3))
ax.text(X1 + 0.72, ROAD_Y + ROAD_H / 2, "结业\n🏁", fontsize=11, ha="center",
        va="center", weight="bold", zorder=5)

# 顶部箭头：成长方向
arr = FancyArrowPatch((X0 + 0.3, 7.6), (X1 - 0.3, 7.6),
                      arrowstyle="-|>", mutation_scale=22, color="#888888", lw=2.0)
ax.add_patch(arr)
ax.text(8, 7.85, "能力一路升级：会写 → 会算 → 会省 → 会挑数据 → 会听话",
        fontsize=11, ha="center", va="bottom", color="#555555")

# 底部总结
ax.text(8, 0.75, "五份大作业全通关 = 亲手造出一个可训练、可扩展、可对齐的小 LLM",
        fontsize=11.5, ha="center", color="#333333",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fffbe6", ec="#cccc88", alpha=0.95),
        zorder=6)

save(fig, "w18d2_course_map.png")
