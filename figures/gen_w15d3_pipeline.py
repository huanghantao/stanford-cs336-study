import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_GREEN

STEPS = [
    ("① 网页抓取", "Common Crawl 等原始网页"),
    ("② 抽取文本", "去 HTML 标签留正文"),
    ("③ 质量过滤", "语言·长度·乱码筛选"),
    ("④ 有害过滤", "脏话·毒性·个人信息"),
    ("⑤ 精确去重", "删完全相同的文档"),
    ("⑥ 模糊去重", "MinHash+LSH 聚近似重复"),
    ("⑦ 去污染", "剔除评测集泄漏内容"),
    ("⑧ 干净语料", "可以放心拿去训练"),
]

fig, ax = blank_ax(figsize=(10, 5.0), xlim=(0, 16), ylim=(0, 8.6))
ax.text(8, 8.15, "预训练数据处理流水线：从脏网页到干净语料", fontsize=15,
        ha="center", weight="bold")

BW, BH = 3.3, 1.5
ROW1_Y, ROW2_Y = 6.2, 2.7
XS1 = [2.1, 5.9, 9.7, 13.5]          # 第一行：①→②→③→④（左到右）
XS2 = [13.5, 9.7, 5.9, 2.1]          # 第二行：⑤→⑥→⑦→⑧（右到左，蛇形）

# 画步骤框（注释放在框内第二行，彻底避开箭头）
pos = []
for i, (title, note) in enumerate(STEPS):
    if i < 4:
        x, y = XS1[i], ROW1_Y
    else:
        x, y = XS2[i - 4], ROW2_Y
    last = (i == len(STEPS) - 1)
    box(ax, (x, y), BW, BH, "",
        fc="#e6f4ea" if last else "#eaf2fb",
        ec=C_GREEN if last else C_BLUE, lw=2.0 if last else 1.5)
    ax.text(x, y + 0.32, title, fontsize=12.5, ha="center", va="center",
            weight="bold", color="#1a1a1a", zorder=5)
    ax.text(x, y - 0.32, note, fontsize=9.5, ha="center", va="center",
            color="#555555", zorder=5)
    pos.append((x, y))

# 第一行箭头：左→右
for i in range(3):
    arrow(ax, (pos[i][0] + BW / 2 + 0.15, ROW1_Y), (pos[i + 1][0] - BW / 2 - 0.15, ROW1_Y))
# 换行箭头：④ 正下方 → ⑤ 正上方（竖直，不穿任何框）
arrow(ax, (13.5, ROW1_Y - BH / 2 - 0.12), (13.5, ROW2_Y + BH / 2 + 0.12), lw=2.0)
# 第二行箭头：右→左
for i in range(4, 7):
    arrow(ax, (pos[i][0] - BW / 2 - 0.15, ROW2_Y), (pos[i + 1][0] + BW / 2 + 0.15, ROW2_Y))

ax.text(14.55, (ROW1_Y + ROW2_Y) / 2, "下一\n步", fontsize=9.5, ha="left",
        va="center", color="#777777",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=5)

save(fig, "w15d3_pipeline.png")
