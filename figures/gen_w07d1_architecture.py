"""w07d1 TransformerLM 完整架构图（pre-norm：RMSNorm→MHA→残差→RMSNorm→SwiGLU→残差）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from matplotlib.patches import FancyBboxPatch, Circle
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_GRAY

fig, ax = blank_ax(figsize=(8, 11), xlim=(0, 9.6), ylim=(0, 16))

SP = 4.0          # 主数据流的中轴 x
BW = 3.0
RES_X = 6.6       # 残差走线的竖直通道 x

# ---- 顶部：token ids 与 Embedding ----
box(ax, (SP, 15.3), BW, 0.95, "token ids\n(B, T)", fc="#fdeee0", ec=C_ORANGE, fontsize=11)
arrow(ax, (SP, 14.8), (SP, 14.4), color="#555555")
box(ax, (SP, 13.95), BW, 0.95, "Embedding\n(B, T, d_model)", fc="#eaf2fb", ec=C_BLUE,
    fontsize=11)

# ---- Transformer Block 容器（y: 5.2 ~ 12.95）----
container = FancyBboxPatch((1.5, 5.2), 7.0, 7.75,
                           boxstyle="round,pad=0.1,rounding_size=0.2",
                           fc="#f4f8fd", ec=C_BLUE, lw=1.6, zorder=1)
ax.add_patch(container)
# 容器名称竖排在右侧外，避开所有走线
ax.text(9.0, 9.0, "Transformer Block × N", rotation=90, ha="center", va="center",
        fontsize=12, color=C_BLUE, weight="bold")

arrow(ax, (SP, 13.45), (SP, 12.55), color="#555555")

# 块内：RMSNorm → MHA → ⊕ → RMSNorm → SwiGLU → ⊕
box(ax, (SP, 12.0), BW, 0.85, "RMSNorm", fc="white", ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 11.55), (SP, 11.2), color="#555555", lw=1.5)
box(ax, (SP, 10.55), BW, 0.95, "多头注意力 MHA\n（带因果掩码）", fc="white",
    ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 10.05), (SP, 9.75), color="#555555", lw=1.5)

add1 = Circle((SP, 9.35), 0.3, fc="white", ec=C_GREEN, lw=2.0, zorder=3)
ax.add_patch(add1)
ax.text(SP, 9.35, "+", ha="center", va="center", fontsize=15, color=C_GREEN, zorder=4)

arrow(ax, (SP, 9.03), (SP, 8.7), color="#555555", lw=1.5)
box(ax, (SP, 8.1), BW, 0.85, "RMSNorm", fc="white", ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 7.65), (SP, 7.3), color="#555555", lw=1.5)
box(ax, (SP, 6.7), BW, 0.85, "SwiGLU FFN", fc="white", ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 6.25), (SP, 6.1), color="#555555", lw=1.5)

add2 = Circle((SP, 5.7), 0.3, fc="white", ec=C_GREEN, lw=2.0, zorder=3)
ax.add_patch(add2)
ax.text(SP, 5.7, "+", ha="center", va="center", fontsize=15, color=C_GREEN, zorder=4)


def residual(tap_y, add_y, label_y):
    """从主路上 (SP, tap_y) 引出直角残差线，经 x=RES_X 通道，汇入 (SP, add_y) 的 ⊕。"""
    ax.plot([SP, RES_X], [tap_y, tap_y], color=C_GRAY, lw=1.6, zorder=2)
    ax.plot([RES_X, RES_X], [tap_y, add_y], color=C_GRAY, lw=1.6, zorder=2)
    ax.plot([SP], [tap_y], marker="o", ms=5, color=C_GRAY, zorder=3)
    arrow(ax, (RES_X, add_y), (SP + 0.34, add_y), color=C_GRAY, lw=1.6)
    ax.text(RES_X + 0.3, label_y, "残差", ha="left", va="center", fontsize=11,
            color=C_GRAY,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.8))


# 残差 1：块输入（RMSNorm1 之前）→ ⊕1
residual(tap_y=12.5, add_y=9.35, label_y=10.9)
# 残差 2：⊕1 输出（RMSNorm2 之前）→ ⊕2
residual(tap_y=8.87, add_y=5.7, label_y=7.2)

# ---- 底部：最终 RMSNorm → LM head → logits ----
arrow(ax, (SP, 5.35), (SP, 4.95), color="#555555")
box(ax, (SP, 4.4), BW, 0.85, "最终 RMSNorm", fc="#eaf2fb", ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 3.95), (SP, 3.6), color="#555555")
box(ax, (SP, 3.05), BW, 0.85, "LM head（线性层）", fc="#eaf2fb", ec=C_BLUE,
    fontsize=11)
arrow(ax, (SP, 2.6), (SP, 2.25), color="#555555")
box(ax, (SP, 1.7), BW, 0.85, "logits\n(B, T, vocab)", fc="#f3eafa", ec=C_PURPLE,
    fontsize=11)

fig.suptitle("TransformerLM 架构：从 token ids 到 logits", fontsize=14)
save(fig, "w07d1_architecture.png")
