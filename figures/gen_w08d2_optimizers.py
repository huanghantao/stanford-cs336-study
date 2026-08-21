"""w08d2 优化器轨迹对比：f(x,y)=x²+10y² 上 SGD / SGD+动量 / Adam 的真实 50 步。"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib.pyplot as plt
from figures._common import save, C_BLUE, C_ORANGE, C_GREEN

f = lambda w: w[0] ** 2 + 10 * w[1] ** 2
grad = lambda w: np.array([2 * w[0], 20 * w[1]])

STEPS = 50
w0 = np.array([-3.5, 2.6])

# ---- SGD ----
w = w0.copy()
sgd = [w.copy()]
lr = 0.09
for _ in range(STEPS):
    w = w - lr * grad(w)
    sgd.append(w.copy())

# ---- SGD + 动量 ----
w = w0.copy()
v = np.zeros(2)
mom = [w.copy()]
lr, beta = 0.03, 0.9
for _ in range(STEPS):
    v = beta * v - lr * grad(w)
    w = w + v
    mom.append(w.copy())

# ---- Adam ----
w = w0.copy()
m = np.zeros(2)
v2 = np.zeros(2)
adam = [w.copy()]
lr, b1, b2, eps = 0.35, 0.9, 0.999, 1e-8
for t in range(1, STEPS + 1):
    g = grad(w)
    m = b1 * m + (1 - b1) * g
    v2 = b2 * v2 + (1 - b2) * g ** 2
    m_hat = m / (1 - b1 ** t)
    v_hat = v2 / (1 - b2 ** t)
    w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
    adam.append(w.copy())

sgd, mom, adam = map(np.array, (sgd, mom, adam))

# ---- 等高线 ----
gx, gy = np.meshgrid(np.linspace(-4.2, 4.2, 300), np.linspace(-3.2, 3.2, 300))
Z = gx ** 2 + 10 * gy ** 2

fig, ax = plt.subplots(figsize=(8, 6))
levels = np.geomspace(0.05, Z.max(), 18)
ax.contour(gx, gy, Z, levels=levels, colors="#999999", linewidths=0.7, alpha=0.7)
ax.plot(0, 0, marker="*", ms=16, color="#333333", zorder=6)

for traj, color, name in [(sgd, C_BLUE, "SGD（zigzag）"),
                          (mom, C_ORANGE, "SGD + 动量"),
                          (adam, C_GREEN, "Adam")]:
    ax.plot(traj[:, 0], traj[:, 1], color=color, lw=1.8, alpha=0.9,
            marker=".", ms=5, label=name, zorder=5)
ax.plot(*w0, marker="o", ms=10, color="#333333", zorder=6)
ax.annotate("共同起点", xy=w0, xytext=(-3.9, 1.4), fontsize=11, color="#333333",
            arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dddddd"))

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("优化器轨迹对比：f(x, y) = x² + 10y²（同一出发点，各 50 步）", fontsize=13)
ax.legend(loc="upper right", fontsize=11, framealpha=0.95)
save(fig, "w08d2_optimizers.png")
