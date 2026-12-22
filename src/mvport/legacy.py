"""A faithful port of the course notebook, to reproduce its numbers before changing anything.

The notebook (fall 2025), cell by cell:

* returns: ``df_close.pct_change().dropna()``. The global ``dropna`` removes every day before PLTR's first trade
  (30 Sep 2020), so the first three quarterly windows are empty and get skipped.
* walk-forward: at each quarter end, fit on the previous 6 months and hold for the next quarter:
  - "Basic Markowitz (MinVar)": minimum variance, long-only;
  - "Markowitz (Constrained)", also called Markowitz++: max  w'mu - 2 w'Sigma w, long-only, at most 30% per stock;
  - "Equal Weight".
  Out of sample, each quarter's daily return is ``returns @ w`` with fixed weights: an implicit daily rebalance,
  with no trading costs.
* metrics: arithmetic annualisation, population standard deviation, Sharpe ratio against a fixed 2% rate.
* a trend switch ("Hybrid"): hold Markowitz++ while the equal-weight index is above its n-day moving average,
  otherwise MinVar; n in {60, 120, 200}.
* Monte Carlo over the next 126 days with the last quarter's Markowitz++ weights: GBM, bootstrap, Student-t and
  GARCH(1,1), all estimated on the last quarter's returns (``np.random.seed(42)``).

Every function here keeps the notebook's choices, including the ones :mod:`mvport.backtest` and :mod:`mvport.risk` fix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GAMMA = 2.0
CAP = 0.30
RF = 0.02
TRAIN_MONTHS = 6
WEIGHT_FLOOR = 1e-4
STRATEGIES = ("Basic Markowitz (MinVar)", "Markowitz (Constrained)", "Equal Weight")
REGIMES = {
    "2020-2021: Pandemic Bull Run": ("2020-04-01", "2021-12-31"),
    "2022: Fed Rate Hike Bear": ("2022-01-01", "2022-12-31"),
    "2023-2024: AI Boom Recovery": ("2023-01-01", "2024-12-31"),
}
MA_WINDOWS = (60, 120, 200)
MC_DAYS = 126
MC_SIMS = 5000
MC_SEED = 42
T_DF = 5


# ----------------------------------------------------------------------------------------------- data and schedule
def notebook_returns(close: pd.DataFrame) -> pd.DataFrame:
    """``df_close.pct_change().dropna()`` with pandas 2.2's default (forward-fill, then divide)."""
    p = close.ffill()
    return (p / p.shift(1) - 1).dropna()


def quarter_ends() -> pd.DatetimeIndex:
    """``pd.date_range(start='2020-01-01', end='2026-01-12', freq='Q')``."""
    return pd.date_range(start="2020-01-01", end="2026-01-12", freq="QE")


def windows(periods: pd.DatetimeIndex | None = None) -> list[tuple[str, str, str, str]]:
    """(train start, train end, test start, test end) as the notebook formatted them."""
    periods = quarter_ends() if periods is None else periods
    out = []
    for i in range(len(periods) - 1):
        train_end = periods[i]
        train_start = train_end - pd.DateOffset(months=TRAIN_MONTHS)
        eval_start = train_end + pd.DateOffset(days=1)
        eval_end = periods[i + 1]
        out.append(tuple(d.strftime("%Y-%m-%d") for d in (train_start, train_end, eval_start, eval_end)))
    return out


# ----------------------------------------------------------------------------------------------- backtest (cell 3)
def _clean(w: np.ndarray) -> np.ndarray:
    w[w < WEIGHT_FLOOR] = 0
    return w / np.sum(w)


def quarter(returns_df: pd.DataFrame, t0: str, t1: str, e0: str, e1: str, gamma: float = GAMMA, cap: float = CAP):
    """``run_quarterly_backtest``: returns (daily returns per strategy, Markowitz++ weights)."""
    import cvxpy as cp

    train_df = returns_df.loc[t0:t1].dropna(axis=1, how="any")
    tickers = train_df.columns
    r = train_df.mean().values
    S = train_df.cov().values
    n = len(r)
    w = cp.Variable(n)  # one variable shared by both problems, as in the notebook

    prob = cp.Problem(cp.Minimize(cp.quad_form(w, S)), [cp.sum(w) == 1, w >= 0])
    try:
        prob.solve()
        w_basic = w.value
    except Exception:
        w_basic = np.ones(n) / n
    w_basic = _clean(w_basic)

    prob = cp.Problem(cp.Maximize(w @ r - gamma * cp.quad_form(w, S)), [cp.sum(w) == 1, w >= 0, w <= cap])
    try:
        prob.solve()
        w_pp = w.value
    except Exception:
        w_pp = np.ones(n) / n
    if w_pp is None:
        w_pp = np.ones(n) / n
    w_pp = _clean(w_pp)

    eval_df = returns_df.loc[e0:e1][tickers].dropna()
    rets = {
        STRATEGIES[0]: eval_df.dot(w_basic),
        STRATEGIES[1]: eval_df.dot(w_pp),
        STRATEGIES[2]: eval_df.dot(np.full(n, 1.0 / n)),
    }
    return rets, pd.Series(w_pp, index=tickers, name=pd.Timestamp(e0)), pd.Series(w_basic, index=tickers, name=pd.Timestamp(e0))


def backtest(returns_df: pd.DataFrame, gamma: float = GAMMA, cap: float = CAP) -> dict:
    """The notebook's loop over quarters (cells 3-4). Quarters whose fit raises are skipped, as there."""
    curves = {k: [] for k in STRATEGIES}
    w_pp_hist, w_min_hist, skipped = [], [], []
    for t0, t1, e0, e1 in windows():
        try:
            rets, w_pp, w_min = quarter(returns_df, t0, t1, e0, e1, gamma, cap)
        except Exception as exc:  # the notebook printed "Skip: ..." and moved on
            skipped.append({"test_start": e0, "error": str(exc).splitlines()[0]})
            continue
        for k, v in rets.items():
            curves[k].append(v)
        w_pp_hist.append(w_pp)
        w_min_hist.append(w_min)
    return {
        "curves": {k: pd.concat(v) for k, v in curves.items()},
        "weights": pd.DataFrame(w_pp_hist).fillna(0.0),
        "weights_minvar": pd.DataFrame(w_min_hist).fillna(0.0),
        "weights_history": w_pp_hist,
        "skipped": skipped,
    }


# ----------------------------------------------------------------------------------------------- metrics (cells 3, 5)
def metrics(series: pd.Series, rf: float = RF) -> dict:
    """``calculate_metrics``: arithmetic annualisation, ``np.std`` (ddof = 0), fixed risk-free rate."""
    x = np.asarray(series, float)
    avg = np.mean(x) * 252
    vol = np.std(x) * np.sqrt(252)
    equity = np.cumprod(1 + x)
    dd = (equity - np.maximum.accumulate(equity)) / np.maximum.accumulate(equity)
    return {
        "Average Annual Return": float(avg),
        "Annualized Volatility": float(vol),
        "Annualized Sharpe Ratio": float((avg - rf) / vol) if vol != 0 else 0.0,
        "Cumulative Return": float(np.prod(1 + x) - 1),
        "Max Drawdown": float(dd.min()),
    }


def regimes(curves: dict[str, pd.Series], periods: dict = REGIMES) -> dict:
    """Cell 5: total return, max drawdown and (ddof = 1) volatility per hand-picked regime."""
    out = {}
    for name, (a, b) in periods.items():
        out[name] = {}
        for k, r in curves.items():
            sub = r.loc[a:b]
            if sub.empty:
                continue
            eq = (1 + sub).cumprod()
            out[name][k] = {
                "first_day": str(sub.index[0].date()),
                "total_return": float((1 + sub).prod() - 1),
                "max_drawdown": float(((eq - eq.cummax()) / eq.cummax()).min()),
                "volatility": float(sub.std() * np.sqrt(252)),
            }
    return out


# ----------------------------------------------------------------------------------------------- trend switch (cell 6)
def hybrid(curves: dict[str, pd.Series], window: int) -> tuple[pd.Series, pd.Series]:
    """Markowitz++ while the equal-weight index closed above its ``window``-day average the day before, else MinVar."""
    ew, defensive, aggressive = curves[STRATEGIES[2]], curves[STRATEGIES[0]], curves[STRATEGIES[1]]
    index = (1 + ew).cumprod() * 100
    bull = (index > index.rolling(window=window).mean()).shift(1, fill_value=False).astype(bool)
    return bull * aggressive + (~bull) * defensive, bull


# ----------------------------------------------------------------------------------------------- Monte Carlo (cells 8-13)
def mc_inputs(returns_df: pd.DataFrame, weights_history: list[pd.Series]):
    """Last quarter's returns (``periods[-2]:periods[-1]``) and the last Markowitz++ weights in its column order."""
    q = quarter_ends()
    last = returns_df.loc[q[-2] : q[-1]]
    w = np.array([weights_history[-1].to_dict().get(t, 0) for t in last.columns])
    return last, w


def _paths(daily: np.ndarray, last_value: float = 100.0) -> np.ndarray:
    cum = (1 + daily).cumprod(axis=1)
    return last_value * np.concatenate([np.ones((daily.shape[0], 1)), cum], axis=1)


def _chol(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        return np.linalg.cholesky(cov), cov
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(cov)
        cov = vecs @ np.diag(np.maximum(vals, 1e-8)) @ vecs.T
        return np.linalg.cholesky(cov), cov


def mc_gbm(w, mu, cov, days=MC_DAYS, sims=MC_SIMS):
    dt = 1 / 252
    L, cov = _chol(cov)
    z = np.einsum("ij, sdj -> sdi", L, np.random.normal(0, 1, (sims, days, len(w))))
    log_r = ((mu - 0.5 * np.diag(cov)) * dt)[None, None, :] + z * np.sqrt(dt)
    return _paths(np.dot(np.exp(log_r) - 1, w))


def mc_bootstrap(hist: pd.DataFrame, w, days=MC_DAYS, sims=MC_SIMS):
    idx = np.random.randint(0, len(hist), (sims, days))
    r = hist.iloc[idx.flatten()].values.reshape(sims, days, -1)
    return _paths(np.dot(r, w))


def mc_student_t(w, mu, cov, days=MC_DAYS, sims=MC_SIMS, df=T_DF):
    dt = 1 / 252
    L, cov = _chol(cov)
    u = np.random.standard_t(df, (sims, days, len(w))) * np.sqrt((df - 2) / df)
    z = np.einsum("ij, sdj -> sdi", L, u)
    log_r = ((mu - 0.5 * np.diag(cov)) * dt)[None, None, :] + z * np.sqrt(dt)
    return _paths(np.dot(np.exp(log_r) - 1, w))


def garch_fit(hist: pd.DataFrame) -> list[dict]:
    """Cell 13's per-asset GARCH(1,1) fits (returns in percent, constant mean, normal errors)."""
    from arch import arch_model

    out = []
    for c in hist.columns:
        x = hist[c].dropna() * 100
        res = arch_model(x, vol="Garch", p=1, q=1, dist="normal").fit(disp="off", show_warning=False)
        p = res.params
        out.append(
            {
                "ticker": c,
                "omega": float(p["omega"]),
                "alpha": float(p["alpha[1]"]),
                "beta": float(p["beta[1]"]),
                "last_vol": float(res.conditional_volatility.iloc[-1]),
                "mean": float(x.mean()),
                "n_obs": len(x),
            }
        )
    return out


def mc_garch(hist: pd.DataFrame, w, days=MC_DAYS, sims=MC_SIMS) -> tuple[np.ndarray, list[dict]]:
    """Cell 13's "fixed" GARCH: correlated normal shocks (raw-return correlation), the notebook's recursion.

    Vectorised over paths. The random draws come in the same order as the notebook's nested loops
    (one ``np.random.normal(0, 1, n_assets)`` per path and day), so the paths are the same.
    """
    params = garch_fit(hist)
    L, _ = _chol(hist.corr().values)
    om, al, be, mean = (np.array([p[k] for p in params]) for k in ("omega", "alpha", "beta", "mean"))
    z = np.random.normal(0, 1, (sims, days, len(w)))
    vol = np.tile([p["last_vol"] for p in params], (sims, 1))
    r = np.empty((sims, days, len(w)))
    for t in range(days):
        eps = vol * (z[:, t, :] @ L.T)
        r[:, t, :] = (mean + eps) / 100
        vol = np.sqrt(om + al * eps**2 + be * vol**2)
    return _paths(r @ w), params


def mc_garch_first_attempt(hist: pd.DataFrame, w, days=MC_DAYS, sims=MC_SIMS) -> tuple[np.ndarray, list[str]]:
    """Cell 11's first GARCH attempt, kept to show what it actually simulated.

    It read ``forecast(...).simulations`` from an analytic forecast, which has no simulations, so every asset raised
    and fell back to independent normal draws: no GARCH dynamics and no correlation.
    """
    from arch import arch_model

    sims_by_asset, errors = [], []
    for i in range(hist.shape[1]):
        try:
            x = hist.iloc[:, i].dropna() * 100
            fitted = arch_model(x, vol="Garch", p=1, q=1, dist="normal").fit(disp="off", show_warning=False)
            fc = fitted.forecast(horizon=days, simulations=sims)
            sims_by_asset.append(fc.simulations.values[-1, :, :].T / 100)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            m, s = hist.iloc[:, i].mean(), hist.iloc[:, i].std()
            sims_by_asset.append(np.random.normal(m, s, (days, sims)))
    r = np.transpose(np.array(sims_by_asset), (2, 1, 0))
    return _paths(np.dot(r, w)), errors


def mc_summary(paths: np.ndarray) -> dict:
    """The notebook's risk table: levels of the 6-month portfolio value (start = 100)."""
    from scipy import stats

    v = paths[:, -1]
    v5 = np.percentile(v, 5)
    return {
        "expected": float(np.mean(v)),
        "std": float(np.std(v)),
        "q05": float(v5),
        "q01": float(np.percentile(v, 1)),
        "cvar05": float(np.mean(v[v <= v5])),
        "prob_loss": float(np.sum(v < 100) / len(v) * 100),
        "skew": float(stats.skew(v)),
        "excess_kurtosis": float(stats.kurtosis(v)),
    }


def monte_carlo(returns_df: pd.DataFrame, weights_history: list[pd.Series]) -> dict:
    """Cells 9, 11, 12 and 13, each from ``np.random.seed(42)`` as the notebook ran them."""
    hist, w = mc_inputs(returns_df, weights_history)
    mu, cov = hist.mean().values * 252, hist.cov().values * 252
    out = {"window": [str(hist.index[0].date()), str(hist.index[-1].date())], "n_days": len(hist), "weights": dict(zip(hist.columns, w.tolist()))}

    np.random.seed(MC_SEED)  # cell 13 (cell 9 is its first three models)
    paths = {"GBM": mc_gbm(w, mu, cov), "Bootstrap": mc_bootstrap(hist, w), "t-dist": mc_student_t(w, mu, cov)}
    paths["GARCH"], params = mc_garch(hist, w)
    out["final"] = {k: mc_summary(v) for k, v in paths.items()}
    out["garch_params"] = params

    np.random.seed(MC_SEED)  # cell 11: the first GARCH attempt, after the same three models
    mc_gbm(w, mu, cov), mc_bootstrap(hist, w), mc_student_t(w, mu, cov)
    p11, errors = mc_garch_first_attempt(hist, w)
    out["first_garch_attempt"] = {**mc_summary(p11), "errors": sorted(set(errors)), "n_assets_failed": len(errors)}

    np.random.seed(MC_SEED)  # cell 12: the fixed GARCH on its own
    out["garch_alone"] = mc_summary(mc_garch(hist, w)[0])
    out["paths"] = paths
    return out
