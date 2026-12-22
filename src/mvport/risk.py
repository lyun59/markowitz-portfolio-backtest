"""Value-at-Risk for the backtest's portfolios: rolling one-day forecasts, coverage tests, and a 6-month projection.

The four models of the course notebook, each estimated only on data before the forecast day:

* **Normal**: the portfolio's mean and standard deviation over the last 252 days (the notebook's GBM, one day ahead);
* **Student-t**: the same moments with a unit-variance t(5) quantile (the notebook's t model);
* **Historical**: the empirical quantile of the last 252 days, revalued at today's weights (its bootstrap);
* **GARCH**: GARCH(1,1) per stock, constant conditional correlation (CCC, Bollerslev 1990) from standardised
  residuals, normal quantile. Re-estimated every quarter on up to 504 days and filtered forward daily. A stock
  with fewer than 250 days of history uses RiskMetrics EWMA (lambda = 0.94) instead.

plus **GARCH-t**, the GARCH variance with the t(5) quantile, which combines the notebook's two refinements.
A one-day exception is a portfolio return below minus the VaR. The tests are Kupiec's (1995) unconditional coverage,
Christoffersen's (1998) independence and conditional coverage, and the Basel traffic light at 99%.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

LEVELS = (0.95, 0.99)
MODELS = ("Normal", "Student-t", "Historical", "GARCH", "GARCH-t")
T_DF = 5
WINDOW = 252  # one year, the Basel minimum observation period
GARCH_WINDOW = 504
GARCH_MIN_OBS = 250
EWMA_LAMBDA = 0.94


# ------------------------------------------------------------------------------------------------ coverage tests
def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else float(x * np.log(y))


def kupiec(x: int, n: int, p: float) -> dict:
    """Unconditional coverage: are there ``p * n`` exceptions, as a level-(1 - p) VaR promises?"""
    ph = x / n
    lr = -2 * ((_xlogy(n - x, 1 - p) + _xlogy(x, p)) - (_xlogy(n - x, 1 - ph) + _xlogy(x, ph)))
    return {"lr": lr, "p_value": float(stats.chi2.sf(lr, 1))}


def christoffersen(exceptions) -> dict:
    """Independence: is an exception more likely the day after an exception?"""
    e = np.asarray(exceptions, bool)
    a, b = e[:-1], e[1:]
    n00, n01, n10, n11 = (int(np.sum(m)) for m in (~a & ~b, ~a & b, a & ~b, a & b))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll1 = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11)
    lr = -2 * (ll0 - ll1)
    return {"lr": lr, "p_value": float(stats.chi2.sf(lr, 1)), "back_to_back": n11}


def coverage(realized: pd.Series, var: pd.Series, level: float) -> dict:
    exc = (realized < -var).astype(bool)
    n, x, p = len(exc), int(exc.sum()), 1 - level
    k, c = kupiec(x, n, p), christoffersen(exc)
    out = {
        "level": level,
        "days": n,
        "exceptions": x,
        "expected": n * p,
        "rate": x / n,
        "kupiec_p": k["p_value"],
        "independence_p": c["p_value"],
        "cc_p": float(stats.chi2.sf(k["lr"] + c["lr"], 2)),
        "back_to_back": c["back_to_back"],
        "avg_var": float(var.mean()),
    }
    if level == 0.99:  # Basel traffic light: exceptions in the trailing 250 days
        roll = exc.astype(int).rolling(250).sum().dropna()
        out["red_zone_share"] = float((roll >= 10).mean())
        out["max_exceptions_250d"] = int(roll.max())
    return out


# ------------------------------------------------------------------------------------------------ GARCH(1,1)
@dataclass(frozen=True)
class Garch:
    """GARCH(1,1) in percent returns: r = mu + e, s2' = omega + alpha e^2 + beta s2."""

    mu: float
    omega: float
    alpha: float
    beta: float
    sigma2_next: float  # variance forecast for the first day after the sample
    z: pd.Series  # standardised residuals in sample
    kind: str  # "garch", or "ewma" when there is too little history or the fit fails
    n_obs: int

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta


def _ewma(y: pd.Series, kind: str, lam: float = EWMA_LAMBDA) -> Garch:
    mu = float(y.mean())
    e = y.to_numpy() - mu
    s2 = np.empty(len(e))
    s2[0] = e.var()
    for t in range(1, len(e)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * e[t - 1] ** 2
    return Garch(mu, 0.0, 1 - lam, lam, lam * s2[-1] + (1 - lam) * e[-1] ** 2, pd.Series(e / np.sqrt(s2), index=y.index), kind, len(y))


def fit_garch(x: pd.Series, min_obs: int = GARCH_MIN_OBS) -> Garch:
    """Fit on decimal returns ``x`` (constant mean, normal QML); EWMA when history is short or the fit fails."""
    from arch import arch_model

    y = x.dropna() * 100
    if len(y) < min_obs:
        return _ewma(y, "ewma")
    try:
        res = arch_model(y, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off", show_warning=False)
    except Exception:
        return _ewma(y, "ewma")
    if res.convergence_flag != 0:
        return _ewma(y, "ewma")
    p = res.params
    mu, om, al, be = (float(p[k]) for k in ("mu", "omega", "alpha[1]", "beta[1]"))
    s2 = res.conditional_volatility.to_numpy() ** 2
    e = y.to_numpy() - mu
    return Garch(mu, om, al, be, om + al * e[-1] ** 2 + be * s2[-1], pd.Series(e / np.sqrt(s2), index=y.index), "garch", len(y))


def ccc_correlation(fits: dict[str, Garch]) -> np.ndarray:
    z = pd.DataFrame({k: f.z for k, f in fits.items()}).dropna()
    return z.corr().to_numpy()


def _chol(S: np.ndarray) -> np.ndarray:
    S = 0.5 * (S + S.T)
    try:
        return np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(S)
        return vecs @ np.diag(np.sqrt(np.maximum(vals, 1e-12)))


def t_quantile(p: float, df: int = T_DF) -> float:
    """Quantile of a t(df) variable rescaled to unit variance."""
    return float(stats.t.ppf(p, df) * np.sqrt((df - 2) / df))


# ------------------------------------------------------------------------------------------------ rolling one-day VaR
def rolling_var(
    asset_r: pd.DataFrame,
    res,
    strategies=("Markowitz++", "MinVar", "Equal weight"),
    levels=LEVELS,
    window: int = WINDOW,
    garch_window: int = GARCH_WINDOW,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """One-day VaR forecasts (positive numbers, fraction of portfolio value) for every day of the backtest.

    ``res`` is a :class:`mvport.backtest.Result`; each day uses that day's start-of-day holdings. Returns
    ``{strategy: DataFrame}`` with the realised gross return and one column per model and level.
    """
    A = asset_r
    An = A.to_numpy()
    pos = {d: i for i, d in enumerate(A.index)}
    col = {c: j for j, c in enumerate(A.columns)}
    hold = {s: res.holdings[s].reindex(columns=A.columns, fill_value=0.0) for s in strategies}
    hpos = {d: k for k, d in enumerate(hold[strategies[0]].index)}
    Hn = {s: h.to_numpy() for s, h in hold.items()}
    zq = {lv: float(stats.norm.ppf(1 - lv)) for lv in levels}
    tq = {lv: t_quantile(1 - lv) for lv in levels}
    rows = {s: [] for s in strategies}
    kinds, fits_log = Counter(), []
    for win in res.windows:
        names = res.universe[win.test_start]
        idx = np.array([col[k] for k in names])
        fits = {k: fit_garch(A.loc[: win.train_end, k].dropna().iloc[-garch_window:]) for k in names}
        for k, f in fits.items():
            kinds[f.kind] += 1
            fits_log.append({"quarter": str(win.test_start.date()), "ticker": k, "kind": f.kind, "alpha": f.alpha, "beta": f.beta, "n_obs": f.n_obs})
        R = ccc_correlation(fits)
        om, al, be, mu = (np.array([getattr(fits[k], a) for k in names]) for a in ("omega", "alpha", "beta", "mu"))
        s2 = np.array([fits[k].sigma2_next for k in names])
        for d in A.loc[win.test_start : win.test_end].index:
            i = pos[d]
            r_today = An[i, idx]
            past = An[max(0, i - window) : i][:, idx]
            sd_g = np.sqrt(s2) / 100
            cov_g = R * np.outer(sd_g, sd_g)
            for s in strategies:
                h = Hn[s][hpos[d], idx]
                held = h > 0
                ph_rows = past[:, held]
                ph = ph_rows[~np.isnan(ph_rows).any(axis=1)] @ h[held]
                m, sd = ph.mean(), ph.std(ddof=1)
                mg, sg = h @ mu / 100, float(np.sqrt(h @ cov_g @ h))
                row = {"date": d, "realized": float(r_today @ h), "window_days": len(ph)}
                for lv in levels:
                    tag = f"{round(lv * 100)}"
                    row[f"Normal_{tag}"] = -(m + sd * zq[lv])
                    row[f"Student-t_{tag}"] = -(m + sd * tq[lv])
                    row[f"Historical_{tag}"] = -float(np.quantile(ph, 1 - lv))
                    row[f"GARCH_{tag}"] = -(mg + sg * zq[lv])
                    row[f"GARCH-t_{tag}"] = -(mg + sg * tq[lv])
                rows[s].append(row)
            s2 = om + al * (r_today * 100 - mu) ** 2 + be * s2  # filter forward with today's returns
    out = {s: pd.DataFrame(v).set_index("date") for s, v in rows.items()}
    fl = pd.DataFrame(fits_log)
    g = fl[fl["kind"] == "garch"]
    info = {
        "fits": dict(kinds),
        "garch_persistence_median": float((g["alpha"] + g["beta"]).median()),
        "garch_fits_with_persistence_above_0.999": int(((g["alpha"] + g["beta"]) > 0.999).sum()),
    }
    return out, info


def backtest_table(forecasts: dict[str, pd.DataFrame], levels=LEVELS, models=MODELS, start=None, end=None) -> pd.DataFrame:
    rows = []
    for s, f in forecasts.items():
        f = f.loc[start:end]
        for lv in levels:
            tag = f"{round(lv * 100)}"
            for m in models:
                rows.append({"portfolio": s, "model": m, **coverage(f["realized"], f[f"{m}_{tag}"], lv)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ 6-month projection
def _value(daily: np.ndarray, start: float = 100.0) -> np.ndarray:
    return start * np.concatenate([np.ones((daily.shape[0], 1)), np.cumprod(1 + daily, axis=1)], axis=1)


def project(
    asset_r: pd.DataFrame,
    weights: pd.Series,
    asof,
    days: int = 126,
    sims: int = 10_000,
    drift: bool = True,
    seed: int = 42,
    window: int = WINDOW,
    garch_window: int = GARCH_WINDOW,
    t_df: int = T_DF,
) -> tuple[dict[str, np.ndarray], dict]:
    """Paths of a fixed-weight portfolio (start = 100) under the notebook's four models, rebuilt.

    Estimated on data up to ``asof``: 252 days for GBM, Student-t and bootstrap, up to 504 days for the GARCH
    variance. All four share one drift, the 252-day sample mean (``drift=True``) or zero, so they differ only in the
    shape of the risk. The GARCH paths start from the one-step-ahead variance, not the last in-sample one.
    """
    w_all = weights[weights > 0]
    names = list(w_all.index)
    w = w_all.to_numpy()
    hist = asset_r.loc[:asof, names].dropna().iloc[-window:]
    H = hist.to_numpy()
    mu = H.mean(axis=0) if drift else np.zeros(len(names))
    S = np.cov(H, rowvar=False)
    L = _chol(S)
    rng = np.random.default_rng(seed)
    n = len(names)
    paths = {}

    z = rng.standard_normal((sims, days, n)) @ L.T
    paths["GBM"] = _value((np.exp(mu - 0.5 * np.diag(S) + z) - 1) @ w)

    Hb = H if drift else H - H.mean(axis=0)
    paths["Bootstrap"] = _value(Hb[rng.integers(0, len(Hb), (sims, days))] @ w)

    u = rng.standard_t(t_df, (sims, days, n)) * np.sqrt((t_df - 2) / t_df) @ L.T
    paths["Student-t"] = _value((np.exp(mu - 0.5 * np.diag(S) + u) - 1) @ w)

    fits = {k: fit_garch(asset_r.loc[:asof, k].dropna().iloc[-garch_window:]) for k in names}
    Lr = _chol(ccc_correlation(fits))
    om, al, be = (np.array([getattr(fits[k], a) for k in names]) for a in ("omega", "alpha", "beta"))
    mg = 100 * mu  # same drift as the other models, in percent
    s2 = np.tile([fits[k].sigma2_next for k in names], (sims, 1))
    daily = np.empty((sims, days))
    for t in range(days):
        e = np.sqrt(s2) * (rng.standard_normal((sims, n)) @ Lr.T)
        daily[:, t] = ((mg + e) / 100) @ w
        s2 = om + al * e**2 + be * s2
    paths["GARCH"] = _value(daily)

    info = {
        "asof": str(pd.Timestamp(asof).date()),
        "estimation_window": [str(hist.index[0].date()), str(hist.index[-1].date())],
        "weights": dict(zip(names, w.tolist())),
        "drift": drift,
        "annual_drift_by_stock": dict(zip(names, (H.mean(axis=0) * 252).tolist())),
        "garch": {k: {"alpha": f.alpha, "beta": f.beta, "kind": f.kind, "n_obs": f.n_obs} for k, f in fits.items()},
    }
    return paths, info


def realized_value(asset_r: pd.DataFrame, weights: pd.Series, asof, days: int = 126) -> tuple[float, pd.Timestamp]:
    """The same fixed-weight portfolio (start = 100) after the ``days`` trading days that followed ``asof``."""
    w = weights[weights > 0]
    r = asset_r.loc[asof:, w.index].iloc[1 : days + 1]
    if len(r) < days:
        raise ValueError(f"only {len(r)} trading days after {asof}")
    return float(100 * np.prod(1 + r.to_numpy() @ w.to_numpy())), r.index[-1]


def distribution_summary(paths: np.ndarray, realized: float | None = None) -> dict:
    v = paths[:, -1]
    q05 = np.percentile(v, 5)
    out = {
        "expected": float(v.mean()),
        "median": float(np.median(v)),
        "q05": float(q05),
        "q01": float(np.percentile(v, 1)),
        "cvar05": float(v[v <= q05].mean()),
        "prob_loss": float((v < 100).mean()),
    }
    if realized is not None:
        out["realized_percentile"] = float((v < realized).mean())
    return out
