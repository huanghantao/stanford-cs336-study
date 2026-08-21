import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from figures._common import save, C_BLUE, C_RED, C_GRAY
import numpy as np
import matplotlib.pyplot as plt

EPS = 0.2
r = np.linspace(0.0, 2.0, 400)

fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))

for ax, A, title in [(axs[0], 1.0, "优势 A > 0（好动作：鼓励，但有上限）"),
                     (axs[1], -1.0, "优势 A < 0（坏动作：抑制，但有上限）")]:
    obj = np.minimum(r * A, (1 + EPS) * A) if A > 0 else np.maximum(r * A, (1 - EPS) * A)
    noclip = r * A
    ax.plot(r, noclip, color=C_GRAY, lw=1.6, ls="--", label="未裁剪 r·A")
    ax.plot(r, obj, color=C_BLUE if A > 0 else C_RED, lw=2.4, label="clip 后的目标")
    # 平台区阴影
    if A > 0:
        ax.axvspan(1 + EPS, 2.0, color="#ffe0e0", alpha=0.6, zorder=0)
        plat_x = 1.6
    else:
        ax.axvspan(0.0, 1 - EPS, color="#ffe0e0", alpha=0.6, zorder=0)
        plat_x = 0.42
    ax.text(plat_x, (0.15 if A > 0 else -0.75), "被裁掉的\n平台区", fontsize=10,
            ha="center", va="center", color="#a03030",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#a03030", alpha=0.9),
            zorder=6)
    for rr, name in [(1 - EPS, "0.8"), (1.0, "1"), (1 + EPS, "1.2")]:
        ax.axvline(rr, color="#bbbbbb", lw=1.0, ls=":")
        ax.text(rr, ax.get_ylim()[0] if False else (-1.95 if A < 0 else -0.18), name,
                fontsize=9, ha="center", va="top", color=C_GRAY)
    ax.axhline(0, color="#333333", lw=1.0)
    ax.set_xlim(0, 2)
    ax.set_ylim(-2.1, 2.4)
    ax.set_xlabel("比率 r = π_new / π_old", fontsize=11)
    ax.set_ylabel("目标函数值", fontsize=11)
    ax.set_title(title, fontsize=11.5)
    ax.grid(True, color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right" if A > 0 else "upper right", fontsize=9)

fig.suptitle("PPO 的 clip 目标：更新步子被 0.8 ~ 1.2 的夹子限制住", fontsize=14,
             weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.93))
save(fig, "w17d2_clip.png")
