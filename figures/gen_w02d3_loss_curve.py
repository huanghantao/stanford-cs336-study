"""w02d3 同一次 XOR 训练的真实 loss 曲线（对数 y 轴）。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import matplotlib.pyplot as plt

from figures._common import save, C_BLUE, C_RED, C_GREEN
from reference.first_net import TwoLayerNet, train, make_xor

torch.manual_seed(2)
X, y = make_xor()
net = TwoLayerNet(2, 8, 1)
losses = train(net, X, y, lr=0.5, steps=3000)

fig, ax = plt.subplots(figsize=(8, 5))
steps = np.arange(1, len(losses) + 1)
ax.plot(steps, losses, color=C_BLUE, lw=1.5)
ax.set_yscale("log")
ax.set_xlabel("训练步数")
ax.set_ylabel("loss（对数轴）")
ax.grid(True, which="both", color="#e5e5e5", lw=0.6)
ax.set_axisbelow(True)

first, last = losses[0], float(np.mean(losses[-50:]))
ax.annotate(f"起点 loss ≈ {first:.3f}", xy=(1, first),
            xytext=(420, first * 1.6), fontsize=11, color=C_RED,
            arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.4),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
ax.annotate(f"终点 loss ≈ {last:.2e}", xy=(len(losses), last),
            xytext=(len(losses) * 0.62, last * 8), fontsize=11, color=C_GREEN,
            arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.4),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))

ax.set_title("XOR 训练 loss 曲线（TwoLayerNet(2,8,1)，SGD lr=0.5）", fontsize=13)
save(fig, "w02d3_loss_curve.png")
