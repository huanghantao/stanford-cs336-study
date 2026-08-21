import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, blank_ax
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

TOKENS = ["问", "题", "：", "1", "+", "1", "=", "？", "回", "答", "：", "2"]
NPROMPT = 8   # 前 8 个是 prompt，后 4 个是 response

C_PROMPT = "#d9d9d9"
C_RESP = "#8fd19e"

fig, ax = blank_ax(figsize=(10, 4.6), xlim=(0, 15.6), ylim=(0, 6))
ax.text(7.8, 5.7, "SFT 的损失掩码（loss mask）：只在回答部分计算损失",
        fontsize=14, ha="center", weight="bold")

TW, TH, GAP = 1.0, 0.95, 0.18
x0, y0 = 1.0, 2.9

for i, tok in enumerate(TOKENS):
    x = x0 + i * (TW + GAP)
    is_prompt = i < NPROMPT
    ax.add_patch(Rectangle((x, y0), TW, TH,
                           fc=C_PROMPT if is_prompt else C_RESP,
                           ec="#555555", lw=1.2, zorder=4))
    ax.text(x + TW / 2, y0 + TH / 2 + 0.12, tok, fontsize=15, ha="center",
            va="center", zorder=5)
    ax.text(x + TW / 2, y0 + 0.16, f"t{i}", fontsize=8, ha="center",
            va="center", color="#666666", zorder=5)
    # 下方 mask 值行
    ax.text(x + TW / 2, y0 - 0.5, "0" if is_prompt else "1", fontsize=12,
            ha="center", va="center",
            color="#888888" if is_prompt else "#1a7a2e", weight="bold", zorder=5)

ax.text(x0 - 0.25, y0 - 0.5, "mask =", fontsize=11, ha="right", va="center",
        color="#333333")
ax.text(x0 - 0.25, y0 + TH / 2, "token", fontsize=11, ha="right", va="center",
        color="#333333")

# prompt / response 区域标注
px_mid = x0 + (NPROMPT - 1) * (TW + GAP) / 2 + TW / 2 - 0.09
rx_mid = x0 + (NPROMPT + len(TOKENS) - 1) * (TW + GAP) / 2 + TW / 2 - 0.09
ax.text(px_mid, y0 + TH + 0.55, "prompt（问题）\n不算损失", fontsize=11,
        ha="center", va="bottom", color="#444444",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f0f0f0", ec="#999999", alpha=0.95),
        zorder=6)
ax.text(rx_mid, y0 + TH + 0.55, "response（回答）\n算损失 ✓", fontsize=11,
        ha="center", va="bottom", color="#1a7a2e",
        bbox=dict(boxstyle="round,pad=0.3", fc="#e6f4ea", ec="#1a7a2e", alpha=0.95),
        zorder=6)

# 分隔虚线
xsep = x0 + NPROMPT * (TW + GAP) - GAP / 2
ax.plot([xsep, xsep], [y0 - 0.9, y0 + TH + 0.35], color="#999999", lw=1.4,
        ls="--", zorder=3)

ax.text(7.8, 0.55, "loss = 只对 mask=1 的 token 求 −log p（模型不用学会复述问题）",
        fontsize=11.5, ha="center", color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbe6", ec="#cccc88", alpha=0.95),
        zorder=6)

save(fig, "w16d1_loss_mask.png")
