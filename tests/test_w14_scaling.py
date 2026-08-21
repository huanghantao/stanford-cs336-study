"""Week 14 测试：scaling law 拟合工具。"""

import numpy as np


def test_compute_budget_flops(mod):
    sc = mod("scaling")
    assert sc.compute_budget_flops(1000, 500) == 6 * 1000 * 500


def test_fit_power_law_exact(mod):
    sc = mod("scaling")
    xs = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])
    ys = 3.0 * xs ** (-0.5)
    a, b = sc.fit_power_law(xs, ys)
    assert abs(a - 3.0) < 1e-6
    assert abs(b - (-0.5)) < 1e-6


def test_fit_power_law_noisy(mod):
    sc = mod("scaling")
    rng = np.random.default_rng(0)
    xs = np.linspace(1, 1000, 50)
    ys = 2.5 * xs ** 0.3 * np.exp(rng.normal(0, 0.01, size=xs.shape))
    a, b = sc.fit_power_law(xs, ys)
    assert abs(a - 2.5) < 0.1
    assert abs(b - 0.3) < 0.01


def test_predict_power_law(mod):
    sc = mod("scaling")
    assert abs(sc.predict_power_law(100.0, 3.0, -0.5) - 0.3) < 1e-9


def test_fit_isoflop_min(mod):
    sc = mod("scaling")
    # 构造一条谷底在 1e7 的 U 形曲线（log 空间的抛物线）
    params = np.array([1e5, 3e5, 1e6, 3e6, 1e7, 3e7, 1e8, 3e8])
    losses = (np.log10(params) - 7.0) ** 2 + 2.0
    best = sc.fit_isoflop_min(params, losses)
    assert abs(np.log10(best) - 7.0) < 0.1
