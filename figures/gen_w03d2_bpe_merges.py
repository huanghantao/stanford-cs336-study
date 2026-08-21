"""w03d2 BPE 合并过程：[l,o,w,e,s,t] 逐步合并成 [lowest]。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE

rows = [
    (["l", "o", "w", "e", "s", "t"], None, None),
    (["lo", "w", "e", "s", "t"], "合并 (l, o)", "lo"),
    (["low", "e", "s", "t"], "合并 (lo, w)", "low"),
    (["low", "es", "t"], "合并 (e, s)", "es"),
    (["low", "est"], "合并 (es, t)", "est"),
    (["lowest"], "合并 (low, est)", "lowest"),
]

fig, ax = blank_ax(figsize=(8.5, 7.4), xlim=(0, 10), ylim=(0, 10.4))

ROW_H = 1.55
y_top = 9.3
CHAR_W = 0.52
x0 = 0.9

for i, (tokens, merge_label, new_tok) in enumerate(rows):
    y = y_top - i * ROW_H
    x = x0
    for tok in tokens:
        w = len(tok) * CHAR_W + 0.3
        is_new = (tok == new_tok)
        box(ax, (x + w / 2, y), w, 0.85, tok,
            fc="#fdeee0" if is_new else "#eaf2fb",
            ec=C_ORANGE if is_new else C_BLUE,
            fontsize=13)
        x += w + 0.18
    # 步骤编号
    ax.text(0.35, y, f"{i}", ha="center", va="center", fontsize=11,
            color="#999999")
    # 到下一行的箭头 + 合并说明
    if i < len(rows) - 1:
        next_merge = rows[i + 1][1]
        arrow(ax, (4.0, y - 0.5), (4.0, y - ROW_H + 0.5), color="#777777",
              lw=1.6)
        ax.text(4.35, y - ROW_H / 2, next_merge, ha="left", va="center",
                fontsize=11, color=C_ORANGE,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none",
                          alpha=0.9))

# 说明
ax.text(5.0, 0.4, "每一步把词表里选中的一对相邻 token 合并成一个新 token（橙框）",
        ha="center", fontsize=11, color="#555555")

fig.suptitle("BPE 合并过程：单词 “lowest” 的编码", fontsize=14)
save(fig, "w03d2_bpe_merges.png")
