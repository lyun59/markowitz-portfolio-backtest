import numpy as np
import pandas as pd
import pytest

from mvport import backtest as bt
from mvport import risk


def test_kupiec():
    assert risk.kupiec(10, 1000, 0.01)["p_value"] == pytest.approx(1.0)
    assert risk.kupiec(25, 1000, 0.01)["p_value"] < 0.01
    assert risk.kupiec(0, 1000, 0.01)["p_value"] < 0.05  # too few exceptions is rejected too


def test_christoffersen_flags_clustered_exceptions():
    clustered = np.zeros(1000, bool)
    clustered[[100, 101, 102, 400, 401, 402, 700, 701, 702, 703]] = True
    spread = np.zeros(1000, bool)
    spread[np.arange(50, 1000, 100)] = True
    assert risk.christoffersen(clustered)["p_value"] < 0.001
    assert risk.christoffersen(spread)["p_value"] > 0.5


def test_t_quantile_has_unit_variance():
    rng = np.random.default_rng(0)
    x = rng.standard_t(5, 2_000_000) * np.sqrt(3 / 5)
    assert x.std() == pytest.approx(1, abs=0.01)
    assert np.quantile(x, 0.01) == pytest.approx(risk.t_quantile(0.01), abs=0.02)


def _simulate_garch(n, omega, alpha, beta, seed):
    rng = np.random.default_rng(seed)
    s2, out = omega / (1 - alpha - beta), np.empty(n)
    for t in range(n):
        out[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + alpha * out[t] ** 2 + beta * s2
    return pd.Series(out / 100, index=pd.bdate_range("2010-01-01", periods=n))


def test_garch_fit_recovers_persistence_and_falls_back_to_ewma():
    x = _simulate_garch(3000, 0.05, 0.08, 0.90, seed=1)
    f = risk.fit_garch(x)
    assert f.kind == "garch" and f.persistence == pytest.approx(0.98, abs=0.03)
    assert risk.fit_garch(x.iloc[:100]).kind == "ewma"


def test_one_step_variance_is_the_garch_recursion():
    x = _simulate_garch(800, 0.05, 0.08, 0.90, seed=2)
    f = risk.fit_garch(x)
    e = x.iloc[-1] * 100 - f.mu
    s2_last = (e / f.z.iloc[-1]) ** 2
    assert f.sigma2_next == pytest.approx(f.omega + f.alpha * e**2 + f.beta * s2_last, rel=1e-9)


def test_normal_var_is_calibrated_on_normal_returns():
    rng = np.random.default_rng(6)
    idx = pd.bdate_range("2015-01-01", periods=1500)
    R = pd.DataFrame(rng.standard_normal((1500, 3)) * [0.01, 0.012, 0.015], index=idx, columns=list("ABC"))
    res = bt.run(R, bt.Config(cap=0.5, first_test="2016-01-01", cost_bps=0.0))
    fc, _ = risk.rolling_var(R, res, strategies=("Equal weight",), garch_window=500)
    tab = risk.backtest_table(fc, models=("Normal", "Historical"))
    assert (tab["kupiec_p"] > 0.01).all()


def test_projection_shapes_and_zero_drift():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2018-01-01", periods=600)
    R = pd.DataFrame(rng.normal(0.001, 0.01, (600, 2)), index=idx, columns=["A", "B"])
    w = pd.Series({"A": 0.5, "B": 0.5})
    paths, _ = risk.project(R, w, idx[-1], days=20, sims=4000, drift=False)
    for p in paths.values():
        assert p.shape == (4000, 21) and np.all(p[:, 0] == 100)
        assert p[:, -1].mean() == pytest.approx(100, abs=0.5)
