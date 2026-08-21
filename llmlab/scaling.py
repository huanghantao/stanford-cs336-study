"""Week 14 · Scaling Laws：用曲线预测大模型的表现（战场版）。

对应 learning-guide/week14。核心数学工具：log-log 空间里的线性回归（幂律拟合）。
"""

import numpy as np


def compute_budget_flops(num_params: int, num_tokens: int) -> int:
    """训练总算力的经典近似：C ≈ 6 · N · D。提示：6 = 前向 2N + 反向 4N。"""
    raise NotImplementedError("TODO: Week 14 —— 算力公式")


def fit_power_law(xs, ys) -> tuple[float, float]:
    """拟合幂律 y = a · x^b，返回 (a, b)。

    提示：两边取 log → log_y = b·log_x + log_a；
    np.polyfit(log_x, log_y, 1) 返回 (斜率, 截距)，a = exp(截距)。
    """
    raise NotImplementedError("TODO: Week 14 —— 幂律拟合")


def predict_power_law(x, a: float, b: float):
    """用拟合好的幂律做预测：y = a · x^b。"""
    raise NotImplementedError("TODO: Week 14 —— 幂律预测")


def fit_isoflop_min(params, losses) -> float:
    """IsoFLOP 分析：log 空间用抛物线拟合"参数数 vs loss"，返回谷底对应的参数数。

    提示：np.polyfit(log_p, losses, 2) 得 (c2, c1, c0)，谷底在 log p = -c1/(2·c2)。
    """
    raise NotImplementedError("TODO: Week 14 —— IsoFLOP 谷底")
