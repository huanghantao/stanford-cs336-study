import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE, C_GREEN, C_PURPLE, C_RED

fig, ax = blank_ax(figsize=(9, 10), xlim=(0, 12), ylim=(0, 15))
ax.text(6, 14.6, "GRPO 全流程：组内比较代替价值网络", fontsize=15,
        ha="center", weight="bold")

# ① 一个问题
box(ax, (6, 13.4), 5.2, 0.95, "一个问题 q：「1 + 1 = ？」", fc="#eaf2fb",
    ec=C_BLUE, fontsize=12)

# ② 采样 G=4 个回答
ans = ["回答 1：2  ✓", "回答 2：3  ✗", "回答 3：2  ✓", "回答 4：2  ✓"]
XS = [2.2, 4.9, 7.6, 10.3]
BW = 2.35
for x, t in zip(XS, ans):
    box(ax, (x, 11.3), BW, 0.85, t, fc="#fff4e6", ec=C_ORANGE, fontsize=10.5)
    arrow(ax, (6 + (x - 6) * 0.25, 12.88), (x, 11.78), color="#999999", lw=1.3)
ax.text(0.42, 11.3, "采样\nG=4", fontsize=10.5, ha="center", va="center",
        color=C_ORANGE, weight="bold")

# ③ 奖励打分
rew = ["r = 1", "r = 0", "r = 1", "r = 1"]
for x, t in zip(XS, rew):
    box(ax, (x, 9.5), BW, 0.75, t, fc="#e6f4ea", ec=C_GREEN, fontsize=11)
    arrow(ax, (x, 10.83), (x, 9.93), color="#999999", lw=1.3)
ax.text(0.42, 9.5, "奖励\n打分", fontsize=10.5, ha="center", va="center",
        color=C_GREEN, weight="bold")

# ④ 组内归一化得优势
adv = ["A = +0.58", "A = −1.73", "A = +0.58", "A = +0.58"]
for x, t in zip(XS, adv):
    box(ax, (x, 7.6), BW, 0.75, t, fc="#f3eafb", ec=C_PURPLE, fontsize=10.5)
    arrow(ax, (x, 9.08), (x, 8.03), color="#999999", lw=1.3)
ax.text(0.42, 7.6, "得优\n势 A", fontsize=10.5, ha="center", va="center",
        color=C_PURPLE, weight="bold")

# ④b 归一化公式节点（汇聚到这里）
box(ax, (6, 6.35), 9.2, 0.85,
    "组内归一化：A_i = (r_i − 组内均值) / 组内标准差（本组均值 0.75，std ≈ 0.43）",
    fc="white", ec=C_PURPLE, fontsize=11)
for x in XS:
    arrow(ax, (x, 7.18), (6 + (x - 6) * 0.55, 6.86), color="#999999", lw=1.3)
arrow(ax, (6, 5.86), (6, 5.5), color="#999999", lw=1.6)

ax.text(6, 5.12, "好回答（A>0）提高概率，坏回答（A<0）压低概率",
        fontsize=10, ha="center", color="#555555",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
        zorder=6)

# ⑤ 裁剪目标 + KL 约束
box(ax, (6, 4.3), 8.2, 1.35,
    "裁剪目标：PPO clip，步子限制在 0.8 ~ 1.2 倍\n+ KL 约束：不许跑偏离参考模型太远",
    fc="#fdecea", ec=C_RED, fontsize=11.5)

arrow(ax, (6, 3.56), (6, 2.36), color="#555555", lw=2.0)

# ⑥ 更新模型
box(ax, (6, 1.8), 4.6, 1.0, "更新模型参数", fc="#eaf2fb", ec=C_BLUE, fontsize=13)
ax.text(6, 0.85, "关键省法：不需要单独训练价值网络（critic），组内平均分就是基线",
        fontsize=10.5, ha="center", color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fffbe6", ec="#cccc88", alpha=0.95),
        zorder=6)

save(fig, "w18d1_grpo_flow.png")
