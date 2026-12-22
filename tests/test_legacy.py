import numpy as np
import pandas as pd

from mvport import legacy


def test_notebook_returns_drop_every_row_before_the_latest_listing(prices):
    r = legacy.notebook_returns(prices)
    assert r.index[0] > prices["D"].first_valid_index()  # the table-wide dropna also removes A, B and C's history
    assert not r.isna().any().any()


def test_hybrid_signal_is_lagged():
    idx = pd.bdate_range("2021-01-04", periods=6)
    ew = pd.Series([0.0, 0.0, 0.0, 0.05, 0.0, 0.0], index=idx)
    curves = {legacy.STRATEGIES[0]: pd.Series(0.001, index=idx), legacy.STRATEGIES[1]: pd.Series(0.002, index=idx), legacy.STRATEGIES[2]: ew}
    h, bull = legacy.hybrid(curves, 2)
    assert not bull.iloc[3] and bull.iloc[4]
    assert h.iloc[3] == 0.001 and h.iloc[4] == 0.002


def _garch_loop(hist, w, params, days, sims):
    """The notebook's nested loops (cell 13), for comparison with the vectorised port."""
    L = np.linalg.cholesky(hist.corr().values)
    paths = []
    for _ in range(sims):
        r = np.zeros((days, len(w)))
        vol = np.array([p["last_vol"] for p in params])
        for t in range(days):
            z = L @ np.random.normal(0, 1, len(w))
            for i, p in enumerate(params):
                eps = vol[i] * z[i]
                r[t, i] = (p["mean"] + eps) / 100
                vol[i] = np.sqrt(p["omega"] + p["alpha"] * eps**2 + p["beta"] * vol[i] ** 2)
        paths.append(100 * np.concatenate([[1], np.cumprod(1 + r @ w)]))
    return np.array(paths)


def test_vectorised_garch_draws_the_same_paths_as_the_notebook_loops():
    rng = np.random.default_rng(8)
    hist = pd.DataFrame(rng.normal(0.0005, 0.015, (300, 3)), columns=list("XYZ"))
    w = np.array([0.5, 0.3, 0.2])
    np.random.seed(42)
    fast, params = legacy.mc_garch(hist, w, days=15, sims=40)
    np.random.seed(42)
    slow = _garch_loop(hist, w, params, days=15, sims=40)
    assert np.allclose(fast, slow, rtol=1e-12, atol=1e-12)
