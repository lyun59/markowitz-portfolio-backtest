"""The rebuilt walk-forward backtest: development sample, 2026 holdout, trend overlay and robustness checks.

Development sample: 1 Apr 2020 - 11 Dec 2025 (the data the course notebook had).
Holdout: 12 Dec 2025 - 18 Dec 2026, run once with every choice the notebook made (universe, gamma, cap, MA120).

Writes reports/results/backtest_*.csv|json, regimes.csv, trend_overlay_grid.csv, robustness_*.csv,
weights_markowitz.csv and four figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mvport import backtest as bt
from mvport import data, overlay, plots
from mvport import metrics as M

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"
PERIODS = {
    "Development (Apr 2020 – Dec 2025)": ("2020-04-01", "2025-12-11"),
    "Holdout (Dec 2025 – Dec 2026)": ("2025-12-12", "2026-12-18"),
}
DEV, HOLD = PERIODS.values()
REGIMES = {
    "Apr 2020 – Dec 2021: pandemic rebound": ("2020-04-01", "2021-12-31"),
    "2022: rate hikes": ("2022-01-01", "2022-12-31"),
    "2023 – 2024: AI rally": ("2023-01-01", "2024-12-31"),
    "2025 (to 11 Dec)": ("2025-01-01", "2025-12-11"),
    "Holdout (12 Dec 2025 – 18 Dec 2026)": HOLD,
}
NOTEBOOK_WINDOWS = (60, 120, 200)
MA_GRID = tuple(range(20, 251, 10))
GAMMAS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
CAPS = (0.2, 0.3, 0.5, 1.0)
COSTS = (0.0, 10.0, 25.0, 50.0)


def table(curves: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    rows = []
    for per, (a, b) in PERIODS.items():
        for c in curves.columns:
            s = M.summary(curves[c].loc[a:b], rf)
            rows.append(
                {
                    "period": per,
                    "portfolio": c,
                    **{k: v for k, v in s.items() if k != "sharpe_ci95"},
                    "sharpe_lo": s["sharpe_ci95"][0],
                    "sharpe_hi": s["sharpe_ci95"][1],
                }
            )
    return pd.DataFrame(rows)


def regimes(curves: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (a, b) in REGIMES.items():
        for c in curves.columns:
            r = curves[c].loc[a:b]
            rows.append({"regime": name, "portfolio": c, "total_return": float(np.prod(1 + r) - 1), "max_drawdown": M.max_drawdown(r), "vol": M.ann_vol(r)})
    return pd.DataFrame(rows)


def excess(r: pd.Series, rf: pd.Series, a: str, b: str) -> pd.Series:
    r = r.loc[a:b]
    return r - rf.reindex(r.index)


def sharpe_in(r: pd.Series, rf: pd.Series, period) -> float:
    return M.sharpe(excess(r, rf, *period))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    prices, tbill = data.load_prices(refresh=args.refresh), data.load_tbill(refresh=args.refresh)
    R = bt.asset_returns(data.stock_prices(prices))
    spy = bt.asset_returns(prices[[data.BENCHMARK]])[data.BENCHMARK]

    res = bt.run(R, bt.Config())
    rf = data.daily_rf(tbill, res.returns.index)
    hybrid, hybrid_info = overlay.switch(res, 120)
    curves = res.returns.copy()
    curves["Hybrid (MA120)"] = hybrid
    curves["SPY"] = spy.reindex(curves.index)
    out = {"config": res.config.__dict__, "first_day": str(curves.index[0].date()), "last_day": str(curves.index[-1].date()), "hybrid_ma120": hybrid_info}

    # ---- headline table, Sharpe differences, regimes
    summ = table(curves, rf)
    summ.to_csv(RES / "backtest_summary.csv", index=False, float_format="%.6g")
    print(summ[["period", "portfolio", "cagr", "vol", "sharpe", "sharpe_lo", "sharpe_hi", "max_drawdown", "psr"]].round(3).to_string(index=False))
    diffs = {}
    for per, (a, b) in PERIODS.items():
        diffs[per] = {
            "Markowitz++ minus Equal weight": M.sharpe_difference(excess(curves["Markowitz++"], rf, a, b), excess(curves["Equal weight"], rf, a, b)),
            "Hybrid (MA120) minus Markowitz++": M.sharpe_difference(excess(curves["Hybrid (MA120)"], rf, a, b), excess(curves["Markowitz++"], rf, a, b)),
            "Markowitz++ minus SPY": M.sharpe_difference(excess(curves["Markowitz++"], rf, a, b), excess(curves["SPY"], rf, a, b)),
        }
    out["sharpe_differences"] = diffs
    print(json.dumps(diffs, indent=1))
    reg = regimes(curves)
    reg.to_csv(RES / "regimes.csv", index=False, float_format="%.6g")

    # ---- weights and turnover
    w = res.targets["Markowitz++"].copy()
    w.index = w.index.date
    w.to_csv(RES / "weights_markowitz.csv", float_format="%.4f")
    years = len(res.returns) / 252
    out["turnover_per_year"] = {s: float(res.turnover[s].sum() / years) for s in bt.STRATEGIES}
    out["holdout_weights"] = {
        str(d): {k: round(float(v), 4) for k, v in row.items() if v > 0} for d, row in res.targets["Markowitz++"].loc[HOLD[0] :].iterrows()
    }
    out["universe_entry"] = {t: str(next(d.date() for d, u in res.universe.items() if t in u)) for t in data.TICKERS}
    hold_stock = (1 + R.loc[HOLD[0] : HOLD[1]]).prod() - 1
    out["holdout_stock_returns"] = {k: float(v) for k, v in hold_stock.sort_values().items()}

    # ---- trend overlay: every window, notebook choice, chronological selection
    g_ret, g_info = overlay.grid(res, MA_GRID)
    first_half, second_half = ("2020-04-01", "2022-12-31"), ("2023-01-01", "2025-12-11")
    rows = []
    for n in MA_GRID:
        r = g_ret[n]
        rows.append(
            {
                "window": n,
                "sharpe_dev": sharpe_in(r, rf, DEV),
                "sharpe_holdout": sharpe_in(r, rf, HOLD),
                "sharpe_dev_first_half": sharpe_in(r, rf, first_half),
                "sharpe_dev_second_half": sharpe_in(r, rf, second_half),
                "max_drawdown_dev": M.max_drawdown(r.loc[DEV[0] : DEV[1]]),
                **g_info.loc[n].to_dict(),
            }
        )
    grid = pd.DataFrame(rows).set_index("window")
    grid.to_csv(RES / "trend_overlay_grid.csv", float_format="%.6g")
    refs = {per: {s: sharpe_in(curves[s], rf, p) for s in bt.STRATEGIES} for per, p in PERIODS.items()}
    pick = int(grid["sharpe_dev_first_half"].idxmax())
    out["trend_overlay"] = {
        "windows": len(MA_GRID),
        "beats_markowitz_dev": int((grid["sharpe_dev"] > refs[next(iter(PERIODS))]["Markowitz++"]).sum()),
        "beats_markowitz_holdout": int((grid["sharpe_holdout"] > refs[list(PERIODS)[1]]["Markowitz++"]).sum()),
        "best_dev_window": int(grid["sharpe_dev"].idxmax()),
        "best_dev_sharpe": float(grid["sharpe_dev"].max()),
        "chronological_pick": pick,
        "chronological_pick_second_half": float(grid.loc[pick, "sharpe_dev_second_half"]),
        "markowitz_second_half": sharpe_in(curves["Markowitz++"], rf, second_half),
        "minvar_second_half": sharpe_in(curves["MinVar"], rf, second_half),
        "ma120_dev": float(grid.loc[120, "sharpe_dev"]),
        "ma120_holdout": float(grid.loc[120, "sharpe_holdout"]),
        "deflated_sharpe_best_window": M.deflated_sharpe(excess(g_ret[int(grid["sharpe_dev"].idxmax())], rf, *DEV), grid["sharpe_dev"].to_numpy()),
        "reference_sharpes": refs,
    }
    print(json.dumps(out["trend_overlay"], indent=1))

    # ---- robustness: costs, without the two biggest winners, gamma x cap
    rows = []
    for cbp in COSTS:
        rc = bt.run(R, bt.Config(cost_bps=cbp))
        hr = overlay.switch(rc, 120)[0]
        for name, r in [*((s, rc.returns[s]) for s in bt.STRATEGIES), ("Hybrid (MA120)", hr)]:
            rows.append(
                {
                    "cost_bps": cbp,
                    "portfolio": name,
                    "sharpe_dev": sharpe_in(r, rf, DEV),
                    "sharpe_holdout": sharpe_in(r, rf, HOLD),
                    "cagr_dev": M.cagr(r.loc[DEV[0] : DEV[1]]),
                }
            )
    costs = pd.DataFrame(rows)
    costs.to_csv(RES / "robustness_costs.csv", index=False, float_format="%.6g")

    rows = []
    for label, excl in (("all nine stocks", ()), ("without NVDA and PLTR", ("NVDA", "PLTR"))):
        rx = bt.run(R, bt.Config(exclude=excl))
        for s in bt.STRATEGIES:
            r = rx.returns[s]
            rows.append(
                {
                    "universe": label,
                    "portfolio": s,
                    "sharpe_dev": sharpe_in(r, rf, DEV),
                    "cagr_dev": M.cagr(r.loc[DEV[0] : DEV[1]]),
                    "sharpe_holdout": sharpe_in(r, rf, HOLD),
                    "cagr_holdout": M.cagr(r.loc[HOLD[0] : HOLD[1]]),
                }
            )
    winners = pd.DataFrame(rows)
    winners.to_csv(RES / "robustness_universe.csv", index=False, float_format="%.6g")
    print(winners.round(3).to_string(index=False))

    rows = []
    for gm in GAMMAS:
        for cap in CAPS:
            r = bt.run(R, bt.Config(gamma=gm, cap=cap)).returns["Markowitz++"]
            rows.append({"gamma": gm, "cap": cap, "sharpe_dev": sharpe_in(r, rf, DEV), "sharpe_holdout": sharpe_in(r, rf, HOLD)})
    gc = pd.DataFrame(rows)
    gc.to_csv(RES / "robustness_gamma_cap.csv", index=False, float_format="%.6g")
    piv = {per: gc.pivot(index="gamma", columns="cap", values=col) for per, col in zip(PERIODS, ("sharpe_dev", "sharpe_holdout"))}
    for v in piv.values():
        v.index.name, v.columns.name = "risk aversion (gamma)", "maximum weight per stock"
    out["gamma_cap"] = {
        "dev_rank_of_notebook_choice": int((gc["sharpe_dev"] > gc.set_index(["gamma", "cap"]).loc[(2.0, 0.3), "sharpe_dev"]).sum() + 1),
        "configs": len(gc),
        "dev_range": [float(gc["sharpe_dev"].min()), float(gc["sharpe_dev"].max())],
        "holdout_range": [float(gc["sharpe_holdout"].min()), float(gc["sharpe_holdout"].max())],
        "holdout_positive": int((gc["sharpe_holdout"] > 0).sum()),
        "equal_weight_dev": refs[next(iter(PERIODS))]["Equal weight"],
        "dev_configs_beating_equal_weight": int((gc["sharpe_dev"] > refs[next(iter(PERIODS))]["Equal weight"]).sum()),
        "holdout_configs_beating_equal_weight": int((gc["sharpe_holdout"] > refs[list(PERIODS)[1]]["Equal weight"]).sum()),
    }
    print(json.dumps(out["gamma_cap"], indent=1))
    (RES / "backtest.json").write_text(json.dumps(out, indent=2, default=float))

    # ---- figures
    hold0 = pd.Timestamp(HOLD[0])
    plots.save(plots.equity(curves, hold0, "Growth of $1, walk-forward backtest (net of 10 bp costs)"), FIG / "equity.png")
    plots.save(plots.allocation(res.targets["Markowitz++"], hold0, "Markowitz++ target weights at each quarterly rebalance"), FIG / "allocation.png")
    ov = pd.DataFrame({per: grid[col] for per, col in zip(PERIODS, ("sharpe_dev", "sharpe_holdout"))})
    plots.save(
        plots.overlay_grid(ov, refs, NOTEBOOK_WINDOWS, "Trend overlay (Hybrid) by moving-average window, net of switching costs"), FIG / "trend_overlay.png"
    )
    plots.save(
        plots.heatmaps(piv, "Markowitz++ Sharpe ratio by risk aversion and position cap", highlight=(2.0, 0.3), cbar_label="Sharpe ratio"),
        FIG / "gamma_cap.png",
    )


if __name__ == "__main__":
    main()
