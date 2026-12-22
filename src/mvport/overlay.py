"""The notebook's "Hybrid": hold Markowitz++ in up-trends and MinVar otherwise.

The trend signal is the equal-weight portfolio's value against its n-day moving average, observed at the previous
close, so the switch uses no same-day information. Each switch sells one sleeve's holdings and buys the other's, at
the backtest's cost per dollar traded. Until the average has n days of history the overlay holds MinVar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mvport.backtest import Result


def trend_signal(index_returns: pd.Series, window: int) -> pd.Series:
    """True on day t if the index closed above its ``window``-day moving average on day t-1."""
    level = (1 + index_returns).cumprod()
    return (level > level.rolling(window).mean()).shift(1, fill_value=False).astype(bool)


def switch(
    res: Result,
    window: int,
    cost_bps: float | None = None,
    aggressive: str = "Markowitz++",
    defensive: str = "MinVar",
    signal_on: str = "Equal weight",
) -> tuple[pd.Series, dict]:
    c = (res.config.cost_bps if cost_bps is None else cost_bps) / 1e4
    bull = trend_signal(res.returns[signal_on], window)
    r = res.returns[aggressive].where(bull, res.returns[defensive])
    switched = bull.ne(bull.shift(1, fill_value=bull.iloc[0]))
    trade = (res.holdings[aggressive] - res.holdings[defensive]).abs().sum(axis=1).where(switched, 0.0)
    net = (1 - c * trade) * (1 + r) - 1
    years = len(r) / 252
    return net.rename(f"Hybrid (MA{window})"), {
        "window": window,
        "switches": int(switched.sum()),
        "switches_per_year": float(switched.sum() / years),
        "share_days_aggressive": float(bull.mean()),
        "switch_turnover_per_year": float(trade.sum() / years),
        "switch_cost_per_year": float(c * trade.sum() / years),
    }


def grid(res: Result, windows, **kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Overlay returns for every window (columns) and their switching statistics."""
    out, info = {}, []
    for n in windows:
        r, s = switch(res, int(n), **kw)
        out[int(n)] = r
        info.append(s)
    return pd.DataFrame(out), pd.DataFrame(info).set_index("window")


def first_signal_day(res: Result, window: int, signal_on: str = "Equal weight") -> pd.Timestamp:
    level = (1 + res.returns[signal_on]).cumprod()
    ma = level.rolling(window).mean()
    return ma.index[int(np.argmax(ma.notna().to_numpy()))]
