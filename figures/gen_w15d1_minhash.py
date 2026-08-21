import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE, C_RED, C_GRAY
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# 元素与颜色（共享元素同色）
ELEMS = {
    "e1": ("#aec7e8", 0.55), "e2": ("#ffbb78", 0.75), "e3": ("#98df8a", 0.62),
    "e4": ("#ff9896", 0.15), "e5": ("#c5b0d5", 0.40), "e6": ("#c49c94", 0.85),
    "e7": ("#f7b6d2", 0.50), "e8": ("#9edae5", 0.70),
}
A = ["e1", "e2", "e3", "e4", "e5", "e6"]   # 集合 A
B = ["e3", "e4", "e5", "e7", "e8"]         # 集合 B（与 A 共享 e3/e4/e5）

fig, ax = blank_ax(figsize=(10, 5.2), xlim=(0, 10), ylim=(0, 6))
ax.text(5, 5.72, "MinHash 直觉：最小哈希值相撞的概率 = Jaccard 相似度",
        fontsize=14, ha="center", weight="bold")

def draw_set(cx, title, elems):
    box(ax, (cx, 2.9), 2.6, 3.3, "", fc="#f7f7f7", ec="#888888")
    ax.text(cx, 4.32, title, fontsize=12, ha="center", weight="bold")
    for i, e in enumerate(elems):
        col, row = i % 3, i // 3
        x = cx - 0.8 + col * 0.8
        y = 3.75 - row * 0.85
        color, _ = ELEMS[e]
        sq = plt.Rectangle((x - 0.28, y - 0.26), 0.56, 0.52, fc=color,
                           ec="#555555", lw=1.0, zorder=4)
        ax.add_patch(sq)
        ax.text(x, y, e, fontsize=10, ha="center", va="center", zorder=5)

draw_set(1.75, "集合 A", A)
draw_set(4.55, "集合 B", B)
ax.text(3.15, 1.0, "共享元素（同色）：e3, e4, e5\nJaccard(A,B) = 3 / 8",
        fontsize=10, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fffbe6", ec="#cccc88", alpha=0.95), zorder=6)

# 哈希函数箭头 → 数轴
arrow(ax, (6.05, 2.9), (6.75, 2.9), color="#555555", lw=2.2)
ax.text(6.4, 3.25, "哈希\nh(x)", fontsize=10, ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=6)

# 数轴 [0,1]
x0, x1, ly = 6.9, 9.8, 2.9
ax.annotate("", xy=(x1 + 0.15, ly), xytext=(x0 - 0.15, ly),
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.6))
for v, name in [(0.0, "0"), (1.0, "1")]:
    xv = x0 + v * (x1 - x0)
    ax.plot([xv, xv], [ly - 0.08, ly + 0.08], color="#333333", lw=1.4)
    ax.text(xv, ly - 0.3, name, fontsize=10, ha="center", va="top")
ax.text((x0 + x1) / 2, ly - 0.62, "h(x) ∈ [0, 1]（均匀随机）", fontsize=9.5,
        ha="center", va="top", color=C_GRAY)

# 每个元素的哈希点（按哈希值排序，标签高低交错避免互相遮挡）
order = sorted(ELEMS, key=lambda e: ELEMS[e][1])
for rank, e in enumerate(order):
    color, h = ELEMS[e]
    xv = x0 + h * (x1 - x0)
    ax.scatter([xv], [ly], s=110, color=color, ec="#555555", lw=1.0, zorder=5)
    dy = 0.55 if (e == "e4" or rank % 2 == 1) else 0.26
    ax.text(xv, ly + dy, e, fontsize=9.5, ha="center", va="bottom", zorder=6,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

# 最小哈希相撞：e4 是两个集合的最小值
hmin = ELEMS["e4"][1]
xvmin = x0 + hmin * (x1 - x0)
circ = Circle((xvmin, ly), 0.30, fc="none", ec=C_RED, lw=2.4, zorder=7)
ax.add_patch(circ)
ax.annotate("minHash(A) = minHash(B) = h(e4)\n两个集合的最小哈希撞在一起！",
            xy=(xvmin, ly + 0.32), xytext=(7.6, 4.6), fontsize=11, color=C_RED,
            ha="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_RED, alpha=0.95),
            arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.5), zorder=8)

ax.text(8.35, 0.95, "P( 最小哈希相撞 ) = |A∩B| / |A∪B| = Jaccard 相似度",
        fontsize=11, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eaf2fb", ec=C_BLUE, alpha=0.95), zorder=8)

save(fig, "w15d1_minhash.png")
