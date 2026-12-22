"""Walk-forward backtest: fit on the previous six months at each quarter end, then hold for one quarter.

Differences from the course notebook (each can be switched back, to measure it):

* **Universe per window.** A stock is eligible in a window if it has a return on every day of the training window.
  The notebook applied ``dropna`` to the whole return table first, which deleted every day before PLTR's first trade
  and with it the first three quarters of the backtest.
* **Quarterly rebalancing.** Between rebalances the weights drift with prices (``rebalance="quarterly"``). The
  notebook multiplied each day's returns by the target weights, an implicit daily rebalance (``rebalance="daily"``).
* **Trading costs.** ``cost_bps`` is charged per dollar traded: at every rebalance, cost = c * sum |w_new - w_held|.
  The first purchase, from cash, counts as a trade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mvport import optimize

STRATEGIES = ("MinVar", "Markowitz++", "Equal weight")


@dataclass(frozen=True)
class Config:
    gamma: float = 2.0  # risk aversion of the mean-variance ("Markowitz++") portfolio
    cap: float = 0.30  # maximum weight per stock in Markowitz++
    train_months: int = 6
    cost_bps: float = 10.0  # cost per dollar traded, in basis points
    rebalance: str = "quarterly"  # "quarterly": weights drift between rebalances; "daily": the notebook's fixed weights
    first_test: str = "2020-04-01"
    exclude: tuple[str, ...] = ()
    min_train_days: int = 60  # fewer rows in a training window: skip the quarter (allow_skip) or raise


@dataclass(frozen=True)
class Window:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


@dataclass
class Result:
    config: Config
    returns: pd.DataFrame  # net daily returns, one column per strategy
    gross: pd.DataFrame  # before trading costs
    holdings: dict[str, pd.DataFrame]  # start-of-day weights after trading, dates x tickers
    targets: dict[str, pd.DataFrame]  # target weights, rebalance date x tickers
    turnover: pd.DataFrame  # dollars traded per dollar of portfolio, rebalance date x strategy
    universe: dict[pd.Timestamp, list[str]]
    windows: list[Window]


def asset_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Close-to-close returns, NaN before a stock's first trade (no table-wide ``dropna``)."""
    return (close / close.shift(1) - 1).iloc[1:]


def schedule(index: pd.DatetimeIndex, first_test: str, train_months: int = 6) -> list[Window]:
    """Quarter-end rebalances: train on [q - train_months, q], test on the trading days in (q, next q]."""
    first = pd.Timestamp(first_test)
    q = pd.date_range(first - pd.Timedelta(days=1), index[-1] + pd.offsets.QuarterEnd(0), freq="QE")
    out = []
    for a, b in zip(q[:-1], q[1:]):
        test = index[(index > a) & (index <= b)]
        if len(test):
            out.append(Window(a - pd.DateOffset(months=train_months), a, test[0], test[-1]))
    return out


def target_weights(train: pd.DataFrame, cfg: Config) -> dict[str, np.ndarray]:
    mu, S = train.mean().to_numpy(), train.cov().to_numpy()
    n = len(mu)
    return {
        "MinVar": optimize.min_variance(S),
        "Markowitz++": optimize.mean_variance(mu, S, cfg.gamma, cfg.cap),
        "Equal weight": np.full(n, 1.0 / n),
    }


def _hold(T: np.ndarray, w: np.ndarray, rebalance: str):
    """Daily gross returns, start-of-day weights, end-of-day weights and same-day trades after day 1."""
    if rebalance == "quarterly":
        G = np.cumprod(1 + T, axis=0)
        V = G @ w
        Vprev = np.concatenate([[1.0], V[:-1]])
        Gprev = np.vstack([np.ones(len(w)), G[:-1]])
        H = Gprev * w / Vprev[:, None]
        return V / Vprev - 1, H, G[-1] * w / V[-1], np.zeros(len(T) - 1)
    if rebalance == "daily":
        H = np.tile(w, (len(T), 1))
        gross = T @ w
        post = H * (1 + T) / (1 + gross)[:, None]
        return gross, H, post[-1], np.abs(w[None, :] - post[:-1]).sum(axis=1)
    raise ValueError(f"unknown rebalance mode {rebalance!r}")


def run(returns: pd.DataFrame, cfg: Config = Config(), allow_skip: bool = False) -> Result:
    tickers = [c for c in returns.columns if c not in cfg.exclude]
    R = returns[tickers]
    c = cfg.cost_bps / 1e4
    net = {s: [] for s in STRATEGIES}
    gross_parts = {s: [] for s in STRATEGIES}
    hold = {s: [] for s in STRATEGIES}
    tgt = {s: {} for s in STRATEGIES}
    turn = {s: {} for s in STRATEGIES}
    prev = {s: pd.Series(0.0, index=tickers) for s in STRATEGIES}  # start in cash
    universe, used = {}, []

    for win in schedule(R.index, cfg.first_test, cfg.train_months):
        train = R.loc[win.train_start : win.train_end].dropna(axis=1, how="any")
        if len(train) < cfg.min_train_days or train.shape[1] == 0:
            if allow_skip:
                continue
            raise ValueError(f"training window {win.train_start.date()}..{win.train_end.date()} has {len(train)} rows")
        names = list(train.columns)
        test = R.loc[win.test_start : win.test_end, names]
        if test.isna().any().any():
            raise ValueError(f"missing returns for held stocks in {win.test_start.date()}..{win.test_end.date()}")
        universe[win.test_start] = names
        used.append(win)
        T = test.to_numpy()
        for s, w in target_weights(train, cfg).items():
            w_full = pd.Series(0.0, index=tickers)
            w_full[names] = w
            gross, H, end, later_trades = _hold(T, w, cfg.rebalance)
            trades = np.concatenate([[np.abs(w_full - prev[s]).sum()], later_trades])
            net[s].append(pd.Series((1 - c * trades) * (1 + gross) - 1, index=test.index))
            gross_parts[s].append(pd.Series(gross, index=test.index))
            hold[s].append(pd.DataFrame(H, index=test.index, columns=names).reindex(columns=tickers, fill_value=0.0))
            tgt[s][win.test_start] = w_full
            turn[s][win.test_start] = float(trades.sum())
            prev[s] = pd.Series(0.0, index=tickers)
            prev[s][names] = end

    return Result(
        config=cfg,
        returns=pd.DataFrame({s: pd.concat(v) for s, v in net.items()}),
        gross=pd.DataFrame({s: pd.concat(v) for s, v in gross_parts.items()}),
        holdings={s: pd.concat(v) for s, v in hold.items()},
        targets={s: pd.DataFrame(v).T for s, v in tgt.items()},
        turnover=pd.DataFrame(turn),
        universe=universe,
        windows=used,
    )
