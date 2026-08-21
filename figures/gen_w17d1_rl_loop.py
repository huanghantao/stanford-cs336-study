import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_ORANGE, C_GREEN, C_PURPLE

fig, ax = blank_ax(figsize=(8, 6.5), xlim=(0, 12), ylim=(0, 9))
ax.text(6, 8.6, "强化学习训练循环：没有标准答案，只有分数", fontsize=15,
        ha="center", weight="bold")

BW, BH = 3.2, 1.15
b_model = (6, 7.0)
b_gen = (9.6, 4.5)
b_reward = (6, 2.0)
b_update = (2.4, 4.5)

box(ax, b_model, BW, BH, "模型（策略 π）", fc="#eaf2fb", ec=C_BLUE, fontsize=12)
box(ax, b_gen, BW, BH, "生成回答\n（采样）", fc="#fff4e6", ec=C_ORANGE, fontsize=12)
box(ax, b_reward, BW, BH, "奖励函数打分\n好 +1 / 差 0", fc="#e6f4ea", ec=C_GREEN, fontsize=12)
box(ax, b_update, BW, BH, "用分数更新模型\n（梯度上升奖励）", fc="#f3eafb", ec=C_PURPLE,
    fontsize=11)

arrow(ax, (b_model[0] + BW / 2 + 0.1, b_model[1]), (b_gen[0], b_gen[1] + BH / 2 + 0.1),
      label="提示词", label_offset=(0.9, 0.4), color="#555555")
arrow(ax, (b_gen[0], b_gen[1] - BH / 2 - 0.1), (b_reward[0] + BW / 2 + 0.1, b_reward[1]),
      label="回答", label_offset=(0.9, -0.4), color="#555555")
arrow(ax, (b_reward[0] - BW / 2 - 0.1, b_reward[1]), (b_update[0], b_update[1] - BH / 2 - 0.1),
      label="分数", label_offset=(-0.9, -0.45), color="#555555")
arrow(ax, (b_update[0], b_update[1] + BH / 2 + 0.1), (b_model[0] - BW / 2 - 0.1, b_model[1]),
      label="新参数", label_offset=(-0.9, 0.4), color="#555555")

ax.text(6, 4.5, "没有标准答案，\n只有分数", fontsize=13, ha="center", va="center",
        color="#333333", weight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fffbe6", ec="#cccc88", alpha=0.95),
        zorder=6)
ax.text(6, 0.7, "SFT 学“标准答案”；RL 直接优化“得分”——答法可以千奇百怪",
        fontsize=10.5, ha="center", color="#555555")

save(fig, "w17d1_rl_loop.png")
