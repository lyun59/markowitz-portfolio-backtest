"""Reproduce every number the course notebook printed, then fix its issues one at a time.

Writes reports/results/notebook_reproduction.json, reports/results/notebook_steps.csv and
reports/figures/notebook_fixes.png.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from mvport import backtest as bt
from mvport import data, legacy, overlay, plots
from mvport import metrics as M

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "reports" / "results"
FIG = ROOT / "reports" / "figures"
DEV = ("2020-04-01", "2025-12-11")

# what the submitted notebook printed
MIN, MVO, EW = legacy.STRATEGIES
METRIC_KEYS = ("Average Annual Return", "Annualized Volatility", "Annualized Sharpe Ratio", "Cumulative Return", "Max Drawdown")
REPORTED = {
    "backtest": {
        MIN: dict(zip(METRIC_KEYS, (0.106511, 0.128834, 0.671493, 0.622428, -0.160797))),
        MVO: dict(zip(METRIC_KEYS, (0.374679, 0.282502, 1.255491, 4.205182, -0.264884))),
        EW: dict(zip(METRIC_KEYS, (0.251120, 0.215900, 1.070494, 2.072677, -0.286910))),
    },
    "regimes": {  # total return, max drawdown, volatility (rounded to 0.01%)
        "2020-2021: Pandemic Bull Run": {MIN: (0.1728, -0.0923, 0.1202), MVO: (0.5725, -0.2008, 0.2865), EW: (0.2840, -0.0972, 0.1843)},
        "2022: Fed Rate Hike Bear": {MIN: (0.0348, -0.1433, 0.1655), MVO: (-0.0526, -0.2649, 0.2644), EW: (-0.2180, -0.2821, 0.3012)},
        "2023-2024: AI Boom Recovery": {MIN: (0.0805, -0.1380, 0.1028), MVO: (1.7149, -0.1904, 0.2868), EW: (1.3145, -0.1369, 0.1717)},
    },
    "hybrid": {
        60: dict(zip(METRIC_KEYS, (0.256510, 0.233363, 1.013486, 2.095726, -0.258216))),
        120: dict(zip(METRIC_KEYS, (0.305706, 0.243248, 1.174546, 2.898717, -0.283452))),
        200: dict(zip(METRIC_KEYS, (0.294736, 0.247136, 1.111676, 2.676806, -0.266327))),
    },
    "monte_carlo": {  # cell 13: expected, std, 5% and 1% quantiles, CVaR 5%, P(loss) in %
        "GBM": (121.24, 27.89, 81.74, 70.54, 75.28, 23.32),
        "Bootstrap": (120.87, 27.02, 81.74, 70.23, 74.37, 22.38),
        "t-dist": (121.03, 28.05, 80.65, 69.09, 73.67, 23.56),
        "GARCH": (121.01, 28.22, 81.47, 69.69, 73.61, 23.42),
    },
    "first_garch_attempt": (120.77, 19.10, 92.27, 83.18, 86.71, 13.58),  # cell 11
    "garch_alone": (121.38, 31.22, 82.28, 68.76, 74.63, 23.34),  # cell 12
    "garch_params": {  # omega, alpha, beta, last conditional vol (percent)
        "AAPL": (0.5652, 0.7986, 0.0325, 0.8835),
        "BRK-B": (0.0568, 0.0000, 0.9289, 0.8923),
        "COP": (2.5701, 0.0054, 0.0000, 1.6243),
        "JNJ": (0.0096, 0.0000, 1.0000, 1.0989),
        "KO": (0.1985, 0.0000, 0.8386, 1.1092),
        "NVDA": (1.0384, 0.4622, 0.4128, 1.5169),
        "PLTR": (1.6119, 0.0994, 0.7423, 2.8136),
        "PYPL": (0.0000, 0.0000, 0.9798, 1.6855),
        "TSM": (1.1012, 0.2948, 0.4785, 1.9004),
    },
}
MC_KEYS = ("expected", "std", "q05", "q01", "cvar05", "prob_loss")
STEP_LABELS = {
    "As submitted": "As\nsubmitted",
    "+ backtest starts in 2020 Q2": "+ starts in\n2020 Q2",
    "+ Sharpe against the T-bill rate": "+ T-bill rate\nin the Sharpe",
    "+ quarterly rebalancing": "+ quarterly\nrebalancing",
    "+ 10 bp trading costs": "+ 10 bp\ntrading costs",
}


def max_abs_diff(pairs) -> float:
    return float(max(abs(a - b) for a, b in pairs))


def reproduce(r_nb: pd.DataFrame) -> tuple[dict, dict]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the empty 2020 windows raise numpy warnings, as in the notebook
        leg = legacy.backtest(r_nb)
    out = {}
    bt_rep = {k: legacy.metrics(v) for k, v in leg["curves"].items()}
    out["backtest"] = {
        "reproduced": bt_rep,
        "max_abs_diff": max_abs_diff((bt_rep[s][m], REPORTED["backtest"][s][m]) for s in legacy.STRATEGIES for m in METRIC_KEYS),
    }
    reg = legacy.regimes(leg["curves"])
    pairs = []
    for name, rows in REPORTED["regimes"].items():
        for s, vals in rows.items():
            got = reg[name][s]
            pairs += list(zip((got["total_return"], got["max_drawdown"], got["volatility"]), vals))
    out["regimes"] = {"reproduced": reg, "max_abs_diff": max_abs_diff(pairs)}
    hyb = {}
    for w in legacy.MA_WINDOWS:
        h, bull = legacy.hybrid(leg["curves"], w)
        hyb[w] = {**legacy.metrics(h), "switches": int(bull.ne(bull.shift(1, fill_value=bull.iloc[0])).sum())}
    out["hybrid"] = {"reproduced": hyb, "max_abs_diff": max_abs_diff((hyb[w][m], REPORTED["hybrid"][w][m]) for w in legacy.MA_WINDOWS for m in METRIC_KEYS)}
    mc = legacy.monte_carlo(r_nb, leg["weights_history"])
    pairs = [(mc["final"][k][m], v) for k, vals in REPORTED["monte_carlo"].items() for m, v in zip(MC_KEYS, vals)]
    pairs += [(mc["first_garch_attempt"][m], v) for m, v in zip(MC_KEYS, REPORTED["first_garch_attempt"])]
    pairs += [(mc["garch_alone"][m], v) for m, v in zip(MC_KEYS, REPORTED["garch_alone"])]
    gp = {p["ticker"]: p for p in mc["garch_params"]}
    gpairs = [(gp[t][k], v) for t, vals in REPORTED["garch_params"].items() for k, v in zip(("omega", "alpha", "beta", "last_vol"), vals)]
    out["monte_carlo"] = {
        "window": mc["window"],
        "n_days": mc["n_days"],
        "weights": mc["weights"],
        "final": mc["final"],
        "first_garch_attempt": mc["first_garch_attempt"],
        "garch_alone": mc["garch_alone"],
        "garch_params": mc["garch_params"],
        "max_abs_diff_tables": max_abs_diff(pairs),
        "max_abs_diff_garch_params": max_abs_diff(gpairs),
    }
    return out, {"legacy": leg, "mc": mc}


def audit_facts(r_nb: pd.DataFrame, close_nb: pd.DataFrame, tbill: pd.Series, leg: dict, mc: dict) -> dict:
    full = bt.asset_returns(close_nb)
    rf = data.daily_rf(tbill, full.index)
    first_q = legacy.windows()[3]
    garch = {p["ticker"]: p for p in mc["garch_params"]}
    a = garch["AAPL"]
    paths_alone = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        np.random.seed(legacy.MC_SEED)
        hist, w = legacy.mc_inputs(r_nb, leg["weights_history"])
        paths_alone, _ = legacy.mc_garch(hist, w)
    hist_ann = (hist.mean() * 252).to_dict()
    held = {k: v for k, v in mc["weights"].items() if v > 0}
    return {
        "data": {
            "first_return_after_global_dropna": str(r_nb.index[0].date()),
            "trading_days_dropped": int(full.loc[: r_nb.index[0]].shape[0] - 1),
            "first_day_traded": str(leg["curves"][MVO].index[0].date()),
            "quarters_skipped": leg["skipped"],
            "rows_in_first_training_window": int(r_nb.loc[first_q[0] : first_q[1]].shape[0]),
            "first_training_window": [first_q[0], first_q[1]],
        },
        "risk_free": {
            "assumed": legacy.RF,
            "tbill_average_over_notebook_sample": float(rf.loc[leg["curves"][MVO].index].mean() * 252),
            "tbill_average_2023_2024": float(rf.loc["2023":"2024"].mean() * 252),
        },
        "monte_carlo_inputs": {
            "window": mc["window"],
            "n_days": mc["n_days"],
            "annualised_mean_of_held_stocks": {k: hist_ann[k] for k in held},
            "portfolio_annualised_mean": float(sum(held[k] * hist_ann[k] for k in held)),
        },
        "garch_on_52_days": {
            "aapl_alpha": a["alpha"],
            "aapl_fourth_moment_condition": float(3 * a["alpha"] ** 2 + 2 * a["alpha"] * a["beta"] + a["beta"] ** 2),
            "fits_with_alpha_plus_beta_ge_0.999": [t for t, p in garch.items() if p["alpha"] + p["beta"] >= 0.999],
            "fits_with_beta_below_0.01": [t for t, p in garch.items() if p["beta"] < 0.01],
            "fits_with_alpha_below_0.001": [t for t, p in garch.items() if p["alpha"] < 0.001],
            "cell12_max_final_value": float(paths_alone[:, -1].max()),
            "cell12_excess_kurtosis": mc["garch_alone"]["excess_kurtosis"],
        },
    }


def steps(close_nb: pd.DataFrame, tbill: pd.Series, leg: dict) -> pd.DataFrame:
    R = bt.asset_returns(close_nb)
    rows = []

    def add(name, rets: dict[str, pd.Series], rf: pd.Series | None):
        row = {"step": name, "start": str(next(iter(rets.values())).index[0].date())}
        for k, r in rets.items():
            row[k] = legacy.metrics(r)["Annualized Sharpe Ratio"] if rf is None else M.sharpe(r - rf.reindex(r.index))
            row[f"{k} CAGR"] = M.cagr(r)
            row[f"{k} max drawdown"] = M.max_drawdown(r)
        rows.append(row)

    names = dict(zip(legacy.STRATEGIES, bt.STRATEGIES))
    sub = {names[k]: v for k, v in leg["curves"].items()}
    sub["Hybrid (MA120)"] = legacy.hybrid(leg["curves"], 120)[0]
    add("As submitted", sub, None)

    rf = data.daily_rf(tbill, R.index)
    for label, cfg, use_rf in (
        ("+ backtest starts in 2020 Q2", bt.Config(rebalance="daily", cost_bps=0.0), False),
        ("+ Sharpe against the T-bill rate", bt.Config(rebalance="daily", cost_bps=0.0), True),
        ("+ quarterly rebalancing", bt.Config(rebalance="quarterly", cost_bps=0.0), True),
        ("+ 10 bp trading costs", bt.Config(), True),
    ):
        res = bt.run(R, cfg)
        rets = {k: res.returns[k] for k in bt.STRATEGIES}
        rets["Hybrid (MA120)"] = overlay.switch(res, 120)[0]
        add(label, rets, rf if use_rf else None)
    return pd.DataFrame(rows)


def rebalancing_turnover(close_nb: pd.DataFrame) -> dict:
    """Dollars traded per dollar per year: the notebook's implicit daily rebalancing vs. quarterly."""
    R = bt.asset_returns(close_nb)
    out = {}
    for mode in ("daily", "quarterly"):
        res = bt.run(R, bt.Config(rebalance=mode, cost_bps=0.0))
        years = len(res.returns) / 252
        out[mode] = {s: float(res.turnover[s].sum() / years) for s in bt.STRATEGIES}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="download the Yahoo Finance data again")
    args = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    prices, tbill = data.load_prices(refresh=args.refresh), data.load_tbill(refresh=args.refresh)
    close_nb = data.stock_prices(prices, data.LAST_NOTEBOOK_DAY)
    r_nb = legacy.notebook_returns(close_nb)

    out, keep = reproduce(r_nb)
    leg, mc = keep["legacy"], keep["mc"]
    out["reported_by_notebook"] = {k: (v if k != "hybrid" else {str(w): m for w, m in v.items()}) for k, v in REPORTED.items()}
    out["audit"] = audit_facts(r_nb, close_nb, tbill, leg, mc)
    out["turnover_per_year"] = rebalancing_turnover(close_nb)
    for k in ("backtest", "regimes", "hybrid"):
        print(f"{k:12s} max |reproduced - printed| = {out[k]['max_abs_diff']:.2e}")
    print(
        f"monte carlo  max |reproduced - printed| = {out['monte_carlo']['max_abs_diff_tables']:.2e} (tables), {out['monte_carlo']['max_abs_diff_garch_params']:.2e} (GARCH parameters)"
    )

    st = steps(close_nb, tbill, leg)
    st.to_csv(RES / "notebook_steps.csv", index=False, float_format="%.6g")
    out["steps"] = st.to_dict(orient="records")
    print(st[["step", "start", "MinVar", "Markowitz++", "Equal weight", "Hybrid (MA120)"]].round(3).to_string(index=False))
    (RES / "notebook_reproduction.json").write_text(json.dumps(out, indent=2, default=float))

    fig_df = st[["step", "MinVar", "Markowitz++", "Equal weight", "Hybrid (MA120)"]].copy()
    fig_df["step"] = fig_df["step"].map(STEP_LABELS)
    plots.save(plots.fix_steps(fig_df, "Sharpe ratio as the notebook's issues are fixed one at a time (data to 11 Dec 2025)"), FIG / "notebook_fixes.png")


if __name__ == "__main__":
    main()
