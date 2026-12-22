import numpy as np
import pandas as pd
import pytest

from mvport import backtest as bt


def test_schedule_quarters_and_training_windows():
    idx = pd.bdate_range("2020-01-01", "2020-12-15")
    wins = bt.schedule(idx, "2020-04-01", 6)
    assert [w.test_start.strftime("%m-%d") for w in wins] == ["04-01", "07-01", "10-01"]
    assert wins[0].train_end == pd.Timestamp("2020-03-31")
    assert wins[0].train_start == pd.Timestamp("2019-09-30")
    assert wins[-1].test_end == idx[-1]  # last quarter is partial


def test_stock_enters_only_with_a_full_training_window(prices):
    res = bt.run(bt.asset_returns(prices), bt.Config(cap=0.5, first_test="2019-10-01", cost_bps=0.0))
    entry = next(d for d, u in res.universe.items() if "D" in u)
    assert entry == pd.Timestamp("2020-04-01")  # D trades from July 2019; first full 6-month window ends 2020-03-31
    assert (res.holdings["Equal weight"].loc[: entry - pd.Timedelta(days=1), "D"] == 0).all()


def test_quarterly_mode_is_buy_and_hold_within_the_quarter(prices):
    R = bt.asset_returns(prices)
    res = bt.run(R, bt.Config(cap=0.5, first_test="2020-01-01", cost_bps=0.0))
    q0 = res.windows[0]
    w = res.targets["Markowitz++"].loc[q0.test_start]
    names = res.universe[q0.test_start]
    growth = (1 + R.loc[q0.test_start : q0.test_end, names]).prod()
    value = float((w[names] * growth).sum())
    got = float((1 + res.returns["Markowitz++"].loc[q0.test_start : q0.test_end]).prod())
    assert got == pytest.approx(value, rel=1e-12)
    h = res.holdings["Markowitz++"].loc[q0.test_start : q0.test_end, names]
    assert np.allclose(h.sum(axis=1), 1.0)


def test_daily_mode_is_fixed_weights(prices):
    R = bt.asset_returns(prices)
    res = bt.run(R, bt.Config(cap=0.5, first_test="2020-01-01", rebalance="daily", cost_bps=0.0))
    q0 = res.windows[0]
    names = res.universe[q0.test_start]
    w = res.targets["MinVar"].loc[q0.test_start, names]
    expect = R.loc[q0.test_start : q0.test_end, names] @ w
    assert np.allclose(res.returns["MinVar"].loc[q0.test_start : q0.test_end], expect)


def test_costs_are_charged_on_dollars_traded(prices):
    R = bt.asset_returns(prices)
    free = bt.run(R, bt.Config(cap=0.5, first_test="2020-01-01", cost_bps=0.0))
    paid = bt.run(R, bt.Config(cap=0.5, first_test="2020-01-01", cost_bps=25.0))
    for s in bt.STRATEGIES:
        d0 = free.windows[0].test_start
        assert paid.turnover.loc[d0, s] == pytest.approx(1.0)  # first purchase, from cash
        days = [w.test_start for w in free.windows]
        expect = (1 - 25e-4 * free.turnover.loc[days, s]) * (1 + free.gross.loc[days, s]) - 1
        assert np.allclose(paid.returns.loc[days, s], expect)
        other = paid.returns.index.difference(days)
        assert np.allclose(paid.returns.loc[other, s], free.returns.loc[other, s])


def test_weights_use_no_future_data(prices):
    R = bt.asset_returns(prices)
    base = bt.run(R, bt.Config(cap=0.5, first_test="2020-01-01"))
    shocked = R.copy()
    shocked.loc["2020-07-01":] *= -3.0  # rewrite everything after a rebalance date
    alt = bt.run(shocked, bt.Config(cap=0.5, first_test="2020-01-01"))
    for s in bt.STRATEGIES:
        pd.testing.assert_series_equal(base.targets[s].loc["2020-07-01"], alt.targets[s].loc["2020-07-01"])
        pd.testing.assert_series_equal(base.returns[s].loc[:"2020-06-30"], alt.returns[s].loc[:"2020-06-30"])


def test_excluded_tickers_are_never_held(prices):
    res = bt.run(bt.asset_returns(prices), bt.Config(cap=0.5, first_test="2020-01-01", exclude=("A",)))
    assert "A" not in res.returns.columns.tolist() + list(res.holdings["Equal weight"].columns)
