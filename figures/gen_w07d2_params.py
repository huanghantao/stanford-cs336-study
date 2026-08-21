"""w07d2 小模型参数构成堆叠条形图（d_model=128, 2 层, d_ff=320, vocab=1000，真实计算）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from figures._common import save, C_BLUE, C_ORANGE, C_GREEN, C_PURPLE

# ---- 真实计算参数量（无偏置，与 reference/transformer.py 一致）----
d_model, n_layers, d_ff, vocab = 128, 2, 320, 1000

embedding = vocab * d_model                       # token embedding
attn = n_layers * 4 * d_model * d_model           # 每层 q/k/v/o 四个方阵
ffn = n_layers * 3 * d_model * d_ff               # SwiGLU：w1/w2/w3
other = (vocab * d_model                          # LM head
         + d_model                                # 最终 RMSNorm 增益
         + n_layers * 2 * d_model)                # 每层两个 RMSNorm 增益

parts = [("Embedding", embedding, C_BLUE),
         ("注意力", attn, C_ORANGE),
         ("FFN (SwiGLU)", ffn, C_GREEN),
         ("其他（LM head+Norm）", other, C_PURPLE)]
total = sum(p for _, p, _ in parts)

fig, ax = plt.subplots(figsize=(9, 2.8))
left = 0
for name, cnt, color in parts:
    ax.barh(0, cnt, left=left, height=0.55, color=color, alpha=0.9,
            edgecolor="white", linewidth=1.5)
    pct = cnt / total * 100
    ax.text(left + cnt / 2, 0, f"{name}\n{cnt / 1000:.0f}K（{pct:.1f}%）",
            ha="center", va="center", fontsize=10, color="white", weight="bold")
    left += cnt

ax.text(total / 2, 0.62, f"总参数 ≈ {total / 1000:.0f}K", ha="center",
        fontsize=12, color="#333333")
ax.set_xlim(0, total * 1.02)
ax.set_ylim(-0.6, 1.0)
ax.set_yticks([])
ax.set_xlabel("参数量")
ax.set_title(f"小模型参数构成：d_model={d_model}, {n_layers} 层, d_ff={d_ff}, "
             f"vocab={vocab}", fontsize=13)
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)

save(fig, "w07d2_params.png")
