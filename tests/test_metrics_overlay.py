import numpy as np
import pandas as pd
import pytest

from mvport import backtest as bt
from mvport import metrics as M
from mvport import overlay


def test_sharpe_cagr_and_drawdown_on_known_series():
    r = pd.Series([0.10, -0.50, 0.20, 0.0])
    assert M.max_drawdown(r) == pytest.approx(1.1 * 0.5 / 1.1 - 1)
    assert M.max_drawdown(pd.Series([-0.1, 0.05])) == pytest.approx(-0.1)  # a loss on day one counts
    x = np.array([0.01, -0.01, 0.02, 0.0])
    assert M.sharpe(x) == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252))
    assert M.cagr(np.full(252, 0.001)) == pytest.approx(1.001**252 - 1)


def test_stationary_bootstrap_indices():
    rng = np.random.default_rng(3)
    idx = M.stationary_bootstrap_idx(500, 200, 20, rng)
    assert idx.shape == (200, 500) and idx.min() >= 0 and idx.max() < 500
    steps = np.diff(idx, axis=1)
    continued = (steps == 1) | (steps == -499)  # wrap-around continues a block
    assert 1 / (1 - continued.mean()) == pytest.approx(20, rel=0.15)  # mean block length


def test_sharpe_difference_of_a_series_with_itself():
    x = np.random.default_rng(4).normal(0.0005, 0.01, 750)
    d = M.sharpe_difference(x, x, n_boot=200)
    assert d["diff"] == 0 and d["ci95"] == [0.0, 0.0] and d["p_value"] == 1.0


def test_probabilistic_sharpe_is_a_probability_and_increases_with_the_mean():
    rng = np.random.default_rng(5)
    z = rng.standard_normal(1000) * 0.01
    p0, p1 = M.probabilistic_sharpe(z - z.mean()), M.probabilistic_sharpe(z - z.mean() + 0.001)
    assert p0 == pytest.approx(0.5, abs=1e-9) and p1 > 0.99


def test_trend_signal_uses_the_previous_close():
    r = pd.Series([0.0] * 5 + [0.10] + [0.0] * 3, index=pd.bdate_range("2021-01-04", periods=9))
    s = overlay.trend_signal(r, 3)
    assert not s.iloc[5]  # the jump day itself cannot be known in advance
    assert s.iloc[6]


def test_switch_costs_only_on_switch_days(prices):
    res = bt.run(bt.asset_returns(prices), bt.Config(cap=0.5, first_test="2020-01-01", cost_bps=0.0))
    free, info = overlay.switch(res, 20, cost_bps=0.0)
    paid, _ = overlay.switch(res, 20, cost_bps=50.0)
    bull = overlay.trend_signal(res.returns["Equal weight"], 20)
    switched = bull.ne(bull.shift(1, fill_value=bull.iloc[0]))
    assert info["switches"] == int(switched.sum()) > 0
    assert np.allclose(paid[~switched], free[~switched])
    assert (paid[switched] < free[switched]).all()
    assert np.allclose(free, res.returns["Markowitz++"].where(bull, res.returns["MinVar"]))
