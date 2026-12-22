"""Which risk model fits? Rolling one-day VaR backtests, and the notebook's 6-month projection against what happened.

Writes reports/results/var_backtest.csv, var_fits.json, mc_projection.json and three figures.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from mvport import backtest as bt
from mvport import data, legacy, plots, risk

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"
HORIZON = 126


def kupiec_band(n: int, level: float, alpha: float = 0.05) -> tuple[float, float]:
    """Exception rates that Kupiec's test does not reject at ``alpha``."""
    ok = [x for x in range(n + 1) if risk.kupiec(x, n, 1 - level)["p_value"] >= alpha]
    return min(ok) / n, max(ok) / n


def notebook_paths(prices: pd.DataFrame) -> dict[str, np.ndarray]:
    """The four distributions of the notebook's last cell (seed 42), as reproduced."""
    r_nb = legacy.notebook_returns(data.stock_prices(prices, data.LAST_NOTEBOOK_DAY))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        leg = legacy.backtest(r_nb)
    hist, w = legacy.mc_inputs(r_nb, leg["weights_history"])
    mu, cov = hist.mean().values * 252, hist.cov().values * 252
    np.random.seed(legacy.MC_SEED)
    out = {"GBM": legacy.mc_gbm(w, mu, cov), "Bootstrap": legacy.mc_bootstrap(hist, w), "Student-t": legacy.mc_student_t(w, mu, cov)}
    out["GARCH"] = legacy.mc_garch(hist, w)[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    prices = data.load_prices(refresh=args.refresh)
    R = bt.asset_returns(data.stock_prices(prices))
    res = bt.run(R, bt.Config())

    # ---- rolling one-day VaR, 1 Apr 2020 - 18 Dec 2026
    fc, info = risk.rolling_var(R, res)
    tab = risk.backtest_table(fc)
    tab.to_csv(RES / "var_backtest.csv", index=False, float_format="%.6g")
    hold = risk.backtest_table(fc, start="2025-12-12")
    hold.to_csv(RES / "var_backtest_holdout.csv", index=False, float_format="%.6g")
    n = len(next(iter(fc.values())))
    bands = {lv: kupiec_band(n, lv) for lv in risk.LEVELS}
    passes = tab.assign(ok=(tab["kupiec_p"] >= 0.05) & (tab["cc_p"] >= 0.05)).pivot_table(index="model", columns="level", values="ok", aggfunc="sum")
    out = {
        "days": n,
        "first_day": str(next(iter(fc.values())).index[0].date()),
        "kupiec_acceptance_rates": {str(k): v for k, v in bands.items()},
        "fits": info,
        "portfolios_passing_kupiec_and_cc": passes.astype(int).to_dict(),
    }
    (RES / "var_fits.json").write_text(json.dumps(out, indent=2, default=float))
    cols = ["portfolio", "model", "level", "exceptions", "expected", "kupiec_p", "independence_p", "cc_p", "avg_var", "red_zone_share"]
    print(tab[cols].round(3).to_string(index=False))
    print(passes)

    plots.save(plots.var_calibration(tab, bands, f"One-day VaR exceptions, {n:,} days (Apr 2020 – Dec 2026)"), FIG / "var_calibration.png")
    plots.save(
        plots.var_timeseries(fc["Markowitz++"], ("Normal", "GARCH-t"), 99, "Markowitz++ daily returns and 99% VaR: constant vs. GARCH volatility"),
        FIG / "var_timeseries.png",
    )

    # ---- the 6-month projection made on 11 Dec 2025, against the next 126 trading days
    asof = data.LAST_NOTEBOOK_DAY
    w = res.targets["Markowitz++"].loc[res.targets["Markowitz++"].index <= asof].iloc[-1]
    realized, end = risk.realized_value(R, w, asof, HORIZON)
    nb = notebook_paths(prices)
    rebuilt, info_d = risk.project(R, w, asof, days=HORIZON, drift=True)
    zero, _ = risk.project(R, w, asof, days=HORIZON, drift=False)
    proj = {
        "asof": str(asof.date()),
        "horizon_end": str(end.date()),
        "weights": {k: float(v) for k, v in w[w > 0].items()},
        "realized_value": realized,
        "buy_and_hold_value": float(100 * (w[w > 0] * (1 + R.loc[asof:, w[w > 0].index].iloc[1 : HORIZON + 1]).prod()).sum()),
        "estimation": info_d,
        "notebook": {k: risk.distribution_summary(v, realized) for k, v in nb.items()},
        "rebuilt_historical_drift": {k: risk.distribution_summary(v, realized) for k, v in rebuilt.items()},
        "rebuilt_zero_drift": {k: risk.distribution_summary(v, realized) for k, v in zero.items()},
    }
    q05 = {k: [d[m]["q05"] for m in d] for k, d in proj.items() if k.startswith(("notebook", "rebuilt"))}
    proj["spread_of_5pct_quantile_across_models"] = {k: float(max(v) - min(v)) for k, v in q05.items()}
    proj["shift_of_5pct_quantile_from_drift"] = float(np.mean(q05["rebuilt_historical_drift"]) - np.mean(q05["rebuilt_zero_drift"]))
    (RES / "mc_projection.json").write_text(json.dumps(proj, indent=2, default=float))
    print(json.dumps({k: v for k, v in proj.items() if k not in ("estimation",)}, indent=1, default=float))

    panels = {
        "Notebook (52 days of data)": nb,
        "Rebuilt, historical drift": rebuilt,
        "Rebuilt, zero drift": zero,
    }
    title = f"Six-month projection made on {asof.date():%d %b %Y} vs. the realised value on {end.date():%d %b %Y}"
    plots.save(plots.projection(panels, realized, title), FIG / "mc_projection.png")


if __name__ == "__main__":
    main()
