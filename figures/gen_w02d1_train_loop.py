"""w02d1 训练五部曲循环：zero_grad → forward → loss → backward → step → 循环。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from figures._common import save, blank_ax, box, arrow, C_BLUE, C_GREEN

fig, ax = blank_ax(figsize=(8, 7.5), xlim=(0, 10), ylim=(0, 10))

steps = [
    ("zero_grad()", "清掉上一步的旧梯度"),
    ("forward", "前向算出预测值"),
    ("loss", "对比目标算损失"),
    ("backward()", "反向传播求梯度"),
    ("step()", "按梯度更新参数"),
]

cx, cy, R = 5.0, 5.0, 3.1
angles = [90 - i * 72 for i in range(5)]  # 从顶部开始，顺时针
centers = [(cx + R * np.cos(np.deg2rad(a)), cy + R * np.sin(np.deg2rad(a)))
           for a in angles]

W, H = 2.7, 1.25
for (name, note), (x, y) in zip(steps, centers):
    box(ax, (x, y), W, H, f"{name}\n{note}", fc="#eaf2fb", ec=C_BLUE, fontsize=11)

# 环形箭头：相邻两框之间留空隙，沿圆弧走
r_arrow = R
half = np.deg2rad(26)  # 框占的半角，箭头两端各让出这么多
for i in range(5):
    a0 = np.deg2rad(angles[i]) - half
    a1 = np.deg2rad(angles[(i + 1) % 5]) + half
    p0 = (cx + r_arrow * np.cos(a0), cy + r_arrow * np.sin(a0))
    p1 = (cx + r_arrow * np.cos(a1), cy + r_arrow * np.sin(a1))
    arrow(ax, p0, p1, color=C_GREEN, lw=2.0,
          connectionstyle="arc3,rad=0.32")

ax.text(cx, cy, "训练循环\n每一步都按\n这个顺序走", ha="center", va="center",
        fontsize=12, color="#444444",
        bbox=dict(boxstyle="round,pad=0.4", fc="#f7f7f7", ec="#cccccc"))

fig.suptitle("训练五部曲：一个 step 的完整流程", fontsize=14)
save(fig, "w02d1_train_loop.png")
