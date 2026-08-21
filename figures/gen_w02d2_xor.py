"""w02d2 XOR：四个数据点 + 真实训练后的决策边界。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib.pyplot as plt

from figures._common import save, C_BLUE, C_ORANGE
from reference.first_net import TwoLayerNet, train, make_xor, predict, accuracy

torch.manual_seed(2)
X, y = make_xor()
net = TwoLayerNet(2, 8, 1)
train(net, X, y, lr=0.5, steps=3000)
acc = accuracy(net, X, y)

# 决策边界：在网格上预测
pad = 0.35
gx, gy = np.meshgrid(np.linspace(-pad, 1 + pad, 240),
                     np.linspace(-pad, 1 + pad, 240))
G = torch.tensor(np.stack([gx.ravel(), gy.ravel()], axis=1), dtype=torch.float32)
Z = predict(net, G).reshape(gx.shape).numpy()

fig, ax = plt.subplots(figsize=(7, 6))
ax.contourf(gx, gy, Z, levels=np.linspace(0, 1, 21), cmap="RdBu", alpha=0.35)
ax.contour(gx, gy, Z, levels=[0.5], colors="#555555", linewidths=1.5)

# 数据点：类别 0 蓝圆，类别 1 橙方
cls0 = [(0, 0), (1, 1)]
cls1 = [(0, 1), (1, 0)]
for p in cls0:
    ax.scatter(*p, s=220, color=C_BLUE, edgecolor="white", linewidth=1.5, zorder=5)
for p in cls1:
    ax.scatter(*p, s=220, marker="s", color=C_ORANGE, edgecolor="white",
               linewidth=1.5, zorder=5)

# 点标签放在点的外侧，避开边界线和其它点
label_pos = {(0, 0): (-0.16, -0.13), (1, 1): (1.10, 1.10),
             (0, 1): (-0.16, 1.10), (1, 0): (1.10, -0.13)}
for (px, py), t in [((0, 0), "(0,0)→0"), ((1, 1), "(1,1)→0"),
                    ((0, 1), "(0,1)→1"), ((1, 0), "(1,0)→1")]:
    lx, ly = label_pos[(px, py)]
    ax.text(lx, ly, t, fontsize=11, color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9),
            zorder=6)

ax.set_xlim(-pad, 1 + pad)
ax.set_ylim(-pad, 1 + pad)
ax.set_xlabel("x₁")
ax.set_ylabel("x₂")
ax.set_title(f"XOR：两层网络学到的决策边界（训练 3000 步，准确率 {acc:.0%}）",
             fontsize=13)

# 图例
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BLUE,
                  markersize=12, label="类别 0"),
           Line2D([0], [0], marker="s", color="none", markerfacecolor=C_ORANGE,
                  markersize=12, label="类别 1")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.10),
          ncol=2, frameon=False, fontsize=11)

save(fig, "w02d2_xor.png")
