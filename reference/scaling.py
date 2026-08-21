"""Week 14 · Scaling Laws：用曲线预测大模型的表现（参考答案）。

对应 learning-guide/week14。核心数学工具：log-log 空间里的线性回归（幂律拟合）。
"""

import numpy as np


def compute_budget_flops(num_params: int, num_tokens: int) -> int:
    """训练总算力的经典近似：C ≈ 6 · N · D（N 参数、D token）。

    6 = 前向 2·N + 反向 4·N（每个参数每个 token）。
    """
    return 6 * num_params * num_tokens


def fit_power_law(xs, ys) -> tuple[float, float]:
    """拟合幂律 y = a · x^b：两边取 log 变成直线，用最小二乘（接 matrix-intuition Week 7）。

    返回 (a, b)。
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    log_x, log_y = np.log(xs), np.log(ys)
    # log_y = b·log_x + log_a
    b, log_a = np.polyfit(log_x, log_y, 1)
    return float(np.exp(log_a)), float(b)


def predict_power_law(x, a: float, b: float):
    """用拟合好的幂律做预测：y = a · x^b。"""
    x = np.asarray(x, dtype=float)
    return a * x ** b


def fit_isoflop_min(params, losses) -> float:
    """IsoFLOP 分析：同一算力下，"参数数 vs loss"是一条 U 形曲线，
    在 log 空间用抛物线拟合并返回谷底对应的参数数。
    """
    log_p = np.log(np.asarray(params, dtype=float))
    losses = np.asarray(losses, dtype=float)
    # 抛物线 loss = c2·(log p)² + c1·log p + c0，谷底在 -c1/(2·c2)
    c2, c1, _ = np.polyfit(log_p, losses, 2)
    return float(np.exp(-c1 / (2 * c2)))
