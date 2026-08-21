"""w06d3 注意力计算流程：Q,K,V → QKᵀ/√d → mask → softmax → ×V → out。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE, C_GREEN, C_PURPLE

fig, ax = blank_ax(figsize=(10, 5.6), xlim=(0, 14), ylim=(0, 8.6))

# 输入三个矩阵
box(ax, (1.4, 7.0), 1.7, 0.95, "Q\n(n, d)", fc="#eaf2fb", ec=C_BLUE, fontsize=11)
box(ax, (1.4, 5.2), 1.7, 0.95, "K\n(n, d)", fc="#eaf2fb", ec=C_BLUE, fontsize=11)
box(ax, (1.4, 1.6), 1.7, 0.95, "V\n(n, d)", fc="#eaf2fb", ec=C_GREEN, fontsize=11)

# 主流程（顶部横向）
box(ax, (4.6, 6.1), 2.5, 1.1, "QK$^T$ / √d\n(n, n)", fc="#eaf2fb", ec=C_BLUE, fontsize=11)
box(ax, (7.8, 6.1), 2.5, 1.1, "+ 因果掩码\n(n, n)", fc="#fdeee0", ec=C_ORANGE, fontsize=11)
box(ax, (11.0, 6.1), 2.5, 1.1, "softmax（按行）\n(n, n)", fc="#fdeee0", ec=C_ORANGE, fontsize=11)

# 乘 V 与输出
box(ax, (11.0, 2.6), 2.5, 1.1, "注意力权重 × V", fc="#f3eafa", ec=C_PURPLE, fontsize=11)
box(ax, (11.0, 0.9), 2.5, 0.9, "out（n, d）", fc="#eaf2fb", ec=C_GREEN, fontsize=11)

# 箭头
arrow(ax, (2.3, 6.8), (3.3, 6.35), color=C_BLUE)     # Q → QKᵀ
arrow(ax, (2.3, 5.5), (3.3, 5.9), color=C_BLUE)      # K → QKᵀ
arrow(ax, (5.9, 6.1), (6.5, 6.1), color="#555555")   # → mask
arrow(ax, (9.1, 6.1), (9.7, 6.1), color="#555555")   # → softmax
arrow(ax, (11.0, 5.5), (11.0, 3.2), color="#555555") # softmax → ×V
arrow(ax, (1.9, 1.6), (9.7, 2.6), color=C_GREEN)     # V → ×V
arrow(ax, (11.0, 2.0), (11.0, 1.4), color="#555555") # ×V → out

# 掩码说明
ax.text(7.8, 4.75, "上三角置为 -∞", ha="center", fontsize=10, color=C_ORANGE,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e0c9a6", lw=0.8))
# softmax 说明
ax.text(13.1, 5.0, "每行和为 1", ha="center", fontsize=10, color=C_ORANGE,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e0c9a6", lw=0.8))

# n 与 d 的说明
ax.text(4.3, 0.7, "n = 序列长度，d = 每个头的维度；中间矩阵 (n, n) 是“谁看谁多少”",
        ha="center", fontsize=11, color="#555555",
        bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#cccccc"))

fig.suptitle("缩放点积注意力：softmax(QK$^T$/√d + mask) · V", fontsize=14)
save(fig, "w06d3_sdpa_flow.png")
