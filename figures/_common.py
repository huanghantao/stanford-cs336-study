"""生图脚本公共设施：中文字体、输出目录、画坐标轴/向量/流程框的通用函数。

每个 gen_*.py 脚本开头：

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from figures._common import OUT, save, axes, vec, ...

脚本可以独立运行（python3 figures/gen_xxx.py），也可以被 gen_all.py 统一运行。
所有图在 Mac 本地生成（只需要 matplotlib + numpy），不需要 GPU。
"""

import pathlib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "out"

plt.rcParams["font.sans-serif"] = [
    "Arial Unicode MS",
    "PingFang SC",
    "Hiragino Sans GB",
    "STHeiti",
    "Songti SC",
]
plt.rcParams["axes.unicode_minus"] = False

# 统一的配色
C_BLUE = "#1f77b4"
C_ORANGE = "#ff7f0e"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_GRAY = "#7f7f7f"
C_PURPLE = "#9467bd"
C_BROWN = "#8c564b"


def save(fig, name: str, dpi: int = 150):
    """保存图片到 figures/out/，并关闭画布。"""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  saved {path}")


def axes(ax, xlim=(-6, 6), ylim=(-6, 6), grid=True, equal=True):
    """画一幅标准直角坐标系：原点相交的两根轴线 + 网格。"""
    ax.axhline(0, color="#333333", lw=1.0)
    ax.axvline(0, color="#333333", lw=1.0)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if equal:
        ax.set_aspect("equal", adjustable="box")
    if grid:
        ax.grid(True, color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)


def vec(ax, start, v, color=C_BLUE, lw=2.5, label=None, label_offset=(0.15, 0.15),
        label_at_tip=False, dashed=False):
    """在 ax 上从 start 出发画一支箭头。标签带白色衬底，避免与线条糊在一起。"""
    ax.annotate(
        "",
        xy=(start[0] + v[0], start[1] + v[1]),
        xytext=(start[0], start[1]),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            linestyle="--" if dashed else "-",
            shrinkA=0,
            shrinkB=0,
            mutation_scale=18,
        ),
    )
    if label is not None:
        if label_at_tip:
            tx = start[0] + v[0] + label_offset[0]
            ty = start[1] + v[1] + label_offset[1]
            ha = "left"
            va = "center"
        else:
            tx = start[0] + v[0] / 2 + label_offset[0]
            ty = start[1] + v[1] / 2 + label_offset[1]
            ha = "center"
            va = "center"
        ax.text(
            tx, ty, label, color=color, fontsize=12, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
            zorder=6,
        )


def point(ax, p, color=C_RED, label=None, label_offset=(0.2, 0.2), s=40):
    """在 ax 上画一个点，可选标注（标签带白色衬底）。"""
    ax.scatter([p[0]], [p[1]], color=color, s=s, zorder=5)
    if label is not None:
        ax.text(p[0] + label_offset[0], p[1] + label_offset[1], label,
                color=color, fontsize=12,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
                zorder=6)


def dashed_line(ax, p, color=C_GRAY):
    """从点 p 到两根坐标轴的虚线辅助线。"""
    ax.plot([p[0], p[0]], [0, p[1]], color=color, lw=1, ls="--", alpha=0.7)
    ax.plot([0, p[0]], [p[1], p[1]], color=color, lw=1, ls="--", alpha=0.7)


# ---------- 流程图/架构图助手（无坐标系） ----------

def blank_ax(figsize=(8, 5), xlim=(0, 10), ylim=(0, 10)):
    """一块没有坐标轴的画布，用来画流程图/架构图。"""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def box(ax, center, w, h, text, fc="#eaf2fb", ec=C_BLUE, fontsize=11, text_color="#1a1a1a",
        lw=1.5, zorder=3):
    """在 center 处画一个圆角矩形 + 居中文字。返回矩形（便于取边缘坐标）。"""
    from matplotlib.patches import FancyBboxPatch
    x, y = center[0] - w / 2, center[1] - h / 2
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                          fc=fc, ec=ec, lw=lw, zorder=zorder)
    ax.add_patch(rect)
    ax.text(center[0], center[1], text, ha="center", va="center",
            fontsize=fontsize, color=text_color, zorder=zorder + 1)
    return rect


def arrow(ax, start, end, color="#555555", lw=1.8, label=None, label_offset=(0.0, 0.25),
          fontsize=10, connectionstyle="arc3,rad=0.0"):
    """两点之间的箭头（画流程图用）；标签同样带白衬底。"""
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                shrinkA=2, shrinkB=2, mutation_scale=15,
                                connectionstyle=connectionstyle),
                zorder=2)
    if label is not None:
        mx, my = (start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, fontsize=fontsize, color=color, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9),
                zorder=4)
