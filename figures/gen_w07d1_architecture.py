"""w07d1 TransformerLM 完整架构图（pre-norm：RMSNorm→MHA→残差→RMSNorm→SwiGLU→残差）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from matplotlib.patches import FancyBboxPatch, Circle
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_GRAY

fig, ax = blank_ax(figsize=(8, 11), xlim=(0, 10), ylim=(0, 16))

SP = 4.2          # 主数据流的中轴 x
BW, BH = 3.1, 0.95

# ---- 顶部：token ids 与 Embedding ----
box(ax, (SP, 15.2), BW, BH, "token ids\n(B, T)", fc="#fdeee0", ec=C_ORANGE, fontsize=11)
arrow(ax, (SP, 14.65), (SP, 14.15), color="#555555")
box(ax, (SP, 13.6), BW, BH, "Embedding\n(B, T, d_model)", fc="#eaf2fb", ec=C_BLUE,
    fontsize=11)

# ---- Transformer Block 容器 ----
container = FancyBboxPatch((1.55, 5.6), 6.9, 7.1,
                           boxstyle="round,pad=0.1,rounding_size=0.2",
                           fc="#f4f8fd", ec=C_BLUE, lw=1.6, zorder=1)
ax.add_patch(container)
ax.text(2.15, 12.25, "Transformer Block × N", ha="left", fontsize=11.5,
        color=C_BLUE, weight="bold")

arrow(ax, (SP, 13.05), (SP, 12.55), color="#555555")

# 块内：RMSNorm → MHA → ⊕ → RMSNorm → SwiGLU → ⊕
box(ax, (SP, 11.9), BW, 0.85, "RMSNorm", fc="white", ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 11.45), (SP, 11.0), color="#555555", lw=1.5)
box(ax, (SP, 10.35), BW, 0.95, "多头注意力 MHA\n（带因果掩码）", fc="white",
    ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 9.85), (SP, 9.35), color="#555555", lw=1.5)

add1 = Circle((SP, 8.95), 0.3, fc="white", ec=C_GREEN, lw=2.0, zorder=3)
ax.add_patch(add1)
ax.text(SP, 8.95, "+", ha="center", va="center", fontsize=15, color=C_GREEN, zorder=4)

arrow(ax, (SP, 8.6), (SP, 8.15), color="#555555", lw=1.5)
box(ax, (SP, 7.55), BW, 0.85, "RMSNorm", fc="white", ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 7.1), (SP, 6.65), color="#555555", lw=1.5)
box(ax, (SP, 6.05), BW, 0.85, "SwiGLU FFN", fc="white", ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 5.6 - 0.0), (SP, 5.25), color="#555555", lw=1.5)

add2 = Circle((SP, 4.9), 0.3, fc="white", ec=C_GREEN, lw=2.0, zorder=3)
ax.add_patch(add2)
ax.text(SP, 4.9, "+", ha="center", va="center", fontsize=15, color=C_GREEN, zorder=4)

# ---- 残差弧线（右侧绕行）----
# 残差 1：块输入 → ⊕1
arrow(ax, (SP + 0.25, 12.45), (SP + 0.32, 8.95), color=C_GRAY, lw=1.6,
      connectionstyle="arc3,rad=-0.38")
ax.text(6.9, 10.7, "残差", ha="center", fontsize=11, color=C_GRAY,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.8))
# 残差 2：⊕1 输出 → ⊕2
arrow(ax, (SP + 0.3, 8.7), (SP + 0.32, 4.95), color=C_GRAY, lw=1.6,
      connectionstyle="arc3,rad=-0.35")
ax.text(6.75, 6.8, "残差", ha="center", fontsize=11, color=C_GRAY,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.8))

# ---- 底部：最终 RMSNorm → LM head → logits ----
arrow(ax, (SP, 4.55), (SP, 4.1), color="#555555")
box(ax, (SP, 3.55), BW, 0.85, "最终 RMSNorm", fc="#eaf2fb", ec=C_BLUE, fontsize=11)
arrow(ax, (SP, 3.1), (SP, 2.65), color="#555555")
box(ax, (SP, 2.05), BW, 0.85, "LM head（线性层）", fc="#eaf2fb", ec=C_BLUE,
    fontsize=11)
arrow(ax, (SP, 1.6), (SP, 1.15), color="#555555")
box(ax, (SP, 0.6), BW, 0.85, "logits\n(B, T, vocab)", fc="#f3eafa", ec=C_PURPLE,
    fontsize=11)

fig.suptitle("TransformerLM 架构：从 token ids 到 logits", fontsize=14)
save(fig, "w07d1_architecture.png")
