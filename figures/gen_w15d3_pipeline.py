import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_GREEN

STEPS = [
    ("① 网页抓取", "Common Crawl\n等原始网页"),
    ("② 抽取文本", "去掉 HTML 标签\n留下正文"),
    ("③ 质量过滤", "语言 / 长度 /\n乱码比例筛选"),
    ("④ 有害过滤", "脏话、毒性、\n个人信息 PII"),
    ("⑤ 精确去重", "删掉完全相同\n的文档"),
    ("⑥ 模糊去重", "MinHash + LSH\n聚近似重复"),
    ("⑦ 去污染", "剔除评测集\n泄漏内容"),
    ("⑧ 干净语料", "可以放心\n拿去训练"),
]

fig, ax = blank_ax(figsize=(10, 5.2), xlim=(0, 16), ylim=(0, 8.4))
ax.text(8, 8.0, "预训练数据处理流水线：从脏网页到干净语料", fontsize=15,
        ha="center", weight="bold")

BW, BH = 3.0, 1.15
ROW1_Y, ROW2_Y = 6.1, 2.9
XS = [2.1, 5.9, 9.7, 13.5]

centers = []
for i, (title, note) in enumerate(STEPS):
    row = 0 if i < 4 else 1
    col = i % 4
    x = XS[col]
    y = ROW1_Y if row == 0 else ROW2_Y
    last = (i == len(STEPS) - 1)
    box(ax, (x, y), BW, BH, title,
        fc="#e6f4ea" if last else "#eaf2fb",
        ec=C_GREEN if last else C_BLUE, fontsize=12, lw=2.0 if last else 1.5)
    ax.text(x, y - BH / 2 - 0.62, note, fontsize=9, ha="center", va="center",
            color="#444444",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#dddddd", alpha=0.95),
            zorder=5)
    centers.append((x, y, row, col))

# 行内箭头（留空隙）
for i in range(3):
    x_a, y = centers[i][0], centers[i][1]
    x_b = centers[i + 1][0]
    arrow(ax, (x_a + BW / 2 + 0.15, y), (x_b - BW / 2 - 0.15, y))
for i in range(4, 7):
    x_a, y = centers[i][0], centers[i][1]
    x_b = centers[i + 1][0]
    arrow(ax, (x_a + BW / 2 + 0.15, y), (x_b - BW / 2 - 0.15, y))
# 换行箭头：④ 底部 → ⑤ 顶部
arrow(ax, (centers[3][0], ROW1_Y - BH / 2 - 1.25), (centers[4][0], ROW2_Y + BH / 2 + 1.25),
      connectionstyle="arc3,rad=-0.25")

save(fig, "w15d3_pipeline.png")
