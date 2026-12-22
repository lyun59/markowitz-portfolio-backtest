"""Long-only minimum-variance and mean-variance weights.

Same problems as the course notebook, solved with cvxpy and Clarabel:

* minimum variance:  min w'Sigma w                    s.t. sum(w) = 1, w >= 0
* mean-variance:     max w'mu - gamma w'Sigma w       s.t. sum(w) = 1, 0 <= w <= cap

``mu`` and ``Sigma`` are daily sample moments of the training window. Scaling both by 252 leaves the solution
unchanged, so ``gamma`` reads the same in daily or annual units; for the same reason both are rescaled internally so
that the average variance is 1, which keeps the solver accurate. The problems are compiled once per number of assets
(cvxpy parameters, Sigma passed as its Cholesky factor) and re-solved for every window.
"""

from __future__ import annotations

from functools import cache

import numpy as np

WEIGHT_FLOOR = 1e-4  # weights below this are set to zero and the rest renormalised, as in the notebook


@cache
def _problems(n: int):
    import cvxpy as cp

    w = cp.Variable(n)
    F = cp.Parameter((n, n))  # Cholesky factor: Sigma = F F'
    G = cp.Parameter((n, n))  # sqrt(gamma) F
    mu = cp.Parameter(n)
    cap = cp.Parameter(nonneg=True)
    minvar = cp.Problem(cp.Minimize(cp.sum_squares(F.T @ w)), [cp.sum(w) == 1, w >= 0])
    meanvar = cp.Problem(cp.Maximize(mu @ w - cp.sum_squares(G.T @ w)), [cp.sum(w) == 1, w >= 0, w <= cap])
    return w, F, G, mu, cap, minvar, meanvar


def _factor(S: np.ndarray) -> np.ndarray:
    S = 0.5 * (S + S.T)
    try:
        return np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(S)
        return vecs @ np.diag(np.sqrt(np.maximum(vals, 1e-12)))


def clean(w: np.ndarray, floor: float = WEIGHT_FLOOR) -> np.ndarray:
    w = np.where(np.asarray(w, float) < floor, 0.0, w)
    return w / w.sum()


def _solve(prob, w, n: int) -> np.ndarray:
    import cvxpy as cp

    prob.solve(solver=cp.CLARABEL)
    if w.value is None or prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"solver status {prob.status}")
    return clean(w.value)


def _scale(S: np.ndarray) -> float:
    return 1.0 / float(np.mean(np.diag(S)))


def min_variance(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, float)
    n = len(S)
    w, F, _, _, _, minvar, _ = _problems(n)
    F.value = _factor(S * _scale(S))
    return _solve(minvar, w, n)


def mean_variance(mu: np.ndarray, S: np.ndarray, gamma: float, cap: float) -> np.ndarray:
    S = np.asarray(S, float)
    n = len(S)
    if cap * n < 1 - 1e-12:
        raise ValueError(f"cap {cap} infeasible with {n} assets")
    w, _, G, m, c, _, meanvar = _problems(n)
    k = _scale(S)
    G.value = np.sqrt(gamma) * _factor(S * k)
    m.value = np.asarray(mu, float) * k
    c.value = float(cap)
    return _solve(meanvar, w, n)
