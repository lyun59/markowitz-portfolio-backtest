"""Performance metrics on daily returns, with sampling uncertainty.

* Sharpe ratio: mean / sd of daily returns in excess of the T-bill rate, times sqrt(252).
* 95% intervals and paired differences from a stationary bootstrap (Politis and Romano, 1994; mean block 20 days),
  which keeps the volatility clustering that an i.i.d. bootstrap would destroy.
* Probabilistic and Deflated Sharpe ratios (Bailey and Lopez de Prado, 2012, 2014): the probability that the true
  Sharpe ratio is above zero, or above the best Sharpe ratio that N zero-skill trials would show.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329


def cagr(r) -> float:
    x = np.asarray(r, float)
    return float(np.prod(1 + x) ** (TRADING_DAYS / len(x)) - 1)


def ann_vol(r) -> float:
    return float(np.std(np.asarray(r, float), ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(excess) -> float:
    x = np.asarray(excess, float)
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd * np.sqrt(TRADING_DAYS)) if len(x) > 1 and sd > 0 else float("nan")


def drawdown(r) -> pd.Series:
    eq = (1 + pd.Series(r, dtype=float)).cumprod()
    peak = np.maximum(eq.cummax(), 1.0)  # the starting value counts as a peak
    return eq / peak - 1


def max_drawdown(r) -> float:
    return float(drawdown(r).min())


def stationary_bootstrap_idx(n: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Indices of ``n_boot`` stationary-bootstrap resamples of length ``n`` (geometric block lengths, wrap-around)."""
    starts = rng.integers(0, n, size=(n_boot, n))
    new_block = rng.random((n_boot, n)) < 1.0 / mean_block
    new_block[:, 0] = True
    cols = np.arange(n)[None, :]
    last = np.maximum.accumulate(np.where(new_block, cols, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + (cols - last)) % n


def _boot_sharpes(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    s = x[idx]
    return s.mean(axis=1) / s.std(axis=1, ddof=1) * np.sqrt(TRADING_DAYS)


def bootstrap_sharpe(excess, n_boot: int = 5000, mean_block: float = 20, seed: int = 7, chunk: int = 1000) -> np.ndarray:
    x = np.asarray(excess, float)
    rng = np.random.default_rng(seed)
    out = [_boot_sharpes(x, stationary_bootstrap_idx(len(x), min(chunk, n_boot - k), mean_block, rng)) for k in range(0, n_boot, chunk)]
    return np.concatenate(out)


def sharpe_ci(excess, alpha: float = 0.05, **kw) -> tuple[float, float]:
    lo, hi = np.quantile(bootstrap_sharpe(excess, **kw), [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def sharpe_difference(excess_a, excess_b, n_boot: int = 5000, mean_block: float = 20, seed: int = 7, chunk: int = 1000) -> dict:
    """SR(a) - SR(b) on the same days, a paired stationary bootstrap 95% interval and a two-sided p-value."""
    a, b = np.asarray(excess_a, float), np.asarray(excess_b, float)
    if len(a) != len(b):
        raise ValueError("series must be aligned")
    d_hat = sharpe(a) - sharpe(b)
    rng = np.random.default_rng(seed)
    diffs = []
    for k in range(0, n_boot, chunk):
        idx = stationary_bootstrap_idx(len(a), min(chunk, n_boot - k), mean_block, rng)
        diffs.append(_boot_sharpes(a, idx) - _boot_sharpes(b, idx))
    d = np.concatenate(diffs)
    lo, hi = np.quantile(d, [0.025, 0.975])
    p = float(np.mean(np.abs(d - d_hat) >= abs(d_hat)))
    return {"diff": float(d_hat), "ci95": [float(lo), float(hi)], "p_value": p}


def probabilistic_sharpe(excess, sr_benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe > ``sr_benchmark``), allowing for skewness and fat tails."""
    x = np.asarray(excess, float)
    n = len(x)
    if n < 3 or np.std(x, ddof=1) == 0:
        return float("nan")
    sr = np.mean(x) / np.std(x, ddof=1)
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    denom = np.sqrt(max(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_trials: float) -> float:
    """Expected maximum per-period Sharpe ratio among ``n_trials`` zero-skill strategies."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1.0 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(var_trials) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(excess, trial_sharpes_annual) -> float:
    sr = np.asarray(trial_sharpes_annual, float) / np.sqrt(TRADING_DAYS)
    sr = sr[np.isfinite(sr)]
    if len(sr) < 2:
        return probabilistic_sharpe(excess)
    return probabilistic_sharpe(excess, expected_max_sharpe(len(sr), float(np.var(sr, ddof=1))))


def summary(r: pd.Series, rf: pd.Series, ci: bool = True) -> dict:
    r = pd.Series(r, dtype=float).dropna()
    ex = r - rf.reindex(r.index).fillna(0.0)
    out = {
        "start": str(r.index[0].date()),
        "end": str(r.index[-1].date()),
        "n_days": int(len(r)),
        "total_return": float(np.prod(1 + r.to_numpy()) - 1),
        "cagr": cagr(r),
        "vol": ann_vol(r),
        "sharpe": sharpe(ex),
        "max_drawdown": max_drawdown(r),
        "psr": probabilistic_sharpe(ex),
    }
    if ci:
        out["sharpe_ci95"] = list(sharpe_ci(ex))
    return out
