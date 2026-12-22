"""Matplotlib figures for the README (one quiet style, one colour per strategy in every figure)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK = "#1f2933"
MUTED = "#7b8794"
GRID = "#e4e7eb"
SHADE = "#f2f4f7"
BREACH = "#c0392b"
# validated categorical palette (adjacent and all-pairs CVD checks, >= 3:1 on white); fixed per strategy
COLORS = {"Markowitz++": "#2f6fb0", "MinVar": "#e0702a", "Equal weight": "#009e80", "Hybrid": "#6a4ce2", "SPY": "#9aa5b1"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#c6dbef", "#6baed6", "#2f6fb0", "#08306b"])

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "font.family": "DejaVu Sans",
        "lines.linewidth": 2.0,
    }
)


def save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _color(name: str) -> str:
    return COLORS["Hybrid"] if name.startswith("Hybrid") else COLORS.get(name, INK)


def _end_labels(ax, ys: dict[str, float], x, min_gap: float, fmt=str, log: bool = False) -> None:
    """Direct labels at the right end of lines, nudged apart vertically (gap in log units if ``log``)."""
    f, finv = (np.log, np.exp) if log else ((lambda v: v), (lambda v: v))
    placed = []
    for k in sorted(ys, key=ys.get):
        y = f(ys[k])
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.text(x, finv(y), fmt(k), color=INK, fontsize=8.5, va="center", ha="left")


# ---------------------------------------------------------------------------------------------- audit
def fix_steps(steps: pd.DataFrame, title: str):
    """Sharpe ratio of each strategy as the notebook's issues are fixed one at a time."""
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    x = np.arange(len(steps))
    cols = [c for c in ("Markowitz++", "Equal weight", "Hybrid (MA120)", "MinVar") if c in steps.columns]
    for c in cols:
        ax.plot(x, steps[c], marker="o", ms=6, color=_color(c), label=c, zorder=3)
    last = {c: float(steps[c].iloc[-1]) for c in cols}
    _end_labels(ax, last, x[-1] + 0.12, min_gap=0.055, fmt=lambda k: f"{k}  {last[k]:.2f}")
    for c in ("Markowitz++", "Equal weight"):
        ax.annotate(
            f"{steps[c].iloc[0]:.2f}", (0, steps[c].iloc[0]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK
        )
    ax.set_xticks(x, steps["step"], fontsize=8.5)
    ax.set_xlim(-0.6, len(steps) - 1 + 1.35)
    ax.set_ylabel("Sharpe ratio, annualised")
    ax.set_title(title, loc="left")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    ax.grid(axis="x", visible=False)
    return fig


# ---------------------------------------------------------------------------------------------- backtest
def equity(curves: pd.DataFrame, holdout_start: pd.Timestamp, title: str):
    """Growth of $1 (log scale) and drawdowns; the holdout is shaded."""
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
    eq = (1 + curves).cumprod()
    for a in (ax, bx):
        a.axvspan(holdout_start, curves.index[-1], color=SHADE, zorder=0, lw=0)
    for c in curves.columns:
        style = {"ls": "--", "lw": 1.4} if c == "SPY" else {}
        ax.plot(eq.index, eq[c], color=_color(c), label=c, **style)
    ax.set_yscale("log")
    ticks = [0.8, 1, 1.5, 2, 3, 4, 6, 8]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    last = {c: float(eq[c].iloc[-1]) for c in curves.columns}
    _end_labels(ax, last, curves.index[-1] + pd.Timedelta(days=12), min_gap=0.11, fmt=lambda k: f"{k} {last[k]:.2f}", log=True)
    ax.set_ylabel("growth of $1 (log scale)")
    ax.set_title(title, loc="left")
    ax.text(
        holdout_start + pd.Timedelta(days=8),
        0.03,
        "holdout:\nafter the\nnotebook's\nlast day",
        transform=ax.get_xaxis_transform(),
        va="bottom",
        fontsize=8,
        color=MUTED,
    )
    ax.legend(loc="upper left", ncol=3)
    for c in ("Markowitz++", "Equal weight", "MinVar"):
        if c in curves:
            eqc = eq[c]
            bx.plot(eqc.index, (eqc / np.maximum(eqc.cummax(), 1) - 1) * 100, color=_color(c), lw=1.4, label=c)
    bx.set_ylabel("drawdown (%)")
    bx.set_xlim(curves.index[0], curves.index[-1] + pd.Timedelta(days=150))
    return fig


def allocation(targets: pd.DataFrame, holdout_start: pd.Timestamp, title: str):
    """Markowitz++ target weights per quarter as a heat map (one row per stock)."""
    t = targets.loc[:, targets.sum() > 0]
    t = t[t.mean().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8.8, 3.6))
    im = ax.imshow(t.T.to_numpy() * 100, aspect="auto", cmap=BLUES, vmin=0, vmax=30, interpolation="nearest")
    labels = [f"{d.year} Q{(d.month - 1) // 3 + 1}" if (d.month - 1) // 3 == 0 or i == 0 else f"Q{(d.month - 1) // 3 + 1}" for i, d in enumerate(t.index)]
    ax.set_xticks(np.arange(len(t)), labels, rotation=90, fontsize=7.5)
    ax.set_yticks(np.arange(t.shape[1]), t.columns, fontsize=8.5)
    ax.grid(False)
    k = int(np.searchsorted(t.index, holdout_start))
    if k < len(t):
        ax.axvline(k - 0.5, color=INK, lw=1.2)
        ax.text(k - 0.4, -0.75, "holdout", fontsize=8, color=MUTED, va="bottom")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("weight (%)", fontsize=8.5)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left")
    return fig


def overlay_grid(grid: pd.DataFrame, refs: dict[str, dict[str, float]], notebook_windows, title: str):
    """Sharpe ratio of the trend overlay against its moving-average window, in each period."""
    periods = list(refs)
    fig, axes = plt.subplots(1, len(periods), figsize=(8.8, 3.7), sharey=False)
    for ax, per in zip(np.atleast_1d(axes), periods):
        g = grid[per]
        ax.plot(g.index, g.values, color=COLORS["Hybrid"], lw=1.8, label="Hybrid (trend overlay)")
        nb = [w for w in notebook_windows if w in g.index]
        ax.plot(nb, g.loc[nb].values, "o", ms=6, color=COLORS["Hybrid"], mec="white", mew=1.2, zorder=4)
        for w in nb:
            ax.annotate(f"MA{w}", (w, g.loc[w]), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
        for name, ls in (("Markowitz++", "-"), ("MinVar", "--"), ("Equal weight", ":")):
            v = refs[per][name]
            ax.axhline(v, color=_color(name), lw=1.3, ls=ls, label=name)
        ax.set_title(per, loc="left", fontsize=10)
        ax.set_xlabel("moving-average window (trading days)")
    np.atleast_1d(axes)[0].set_ylabel("Sharpe ratio, annualised")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.07), fontsize=8)
    return fig


# ---------------------------------------------------------------------------------------------- risk
def var_calibration(table: pd.DataFrame, band: dict[float, tuple[float, float]], title: str):
    """Observed exception rate per model and portfolio; shaded: where Kupiec's test accepts at 5%.

    Filled markers pass the conditional-coverage test at 5%, hollow ones fail it.
    """
    levels = sorted(table["level"].unique())
    models = list(dict.fromkeys(table["model"]))
    ports = list(dict.fromkeys(table["portfolio"]))
    fig, axes = plt.subplots(1, len(levels), figsize=(8.8, 3.6), sharey=True)
    for ax, lv in zip(np.atleast_1d(axes), levels):
        lo, hi = band[lv]
        ax.axvspan(lo * 100, hi * 100, color=SHADE, lw=0, zorder=0)
        ax.axvline((1 - lv) * 100, color=MUTED, lw=1, ls=":")
        for j, p in enumerate(ports):
            sub = table[(table["level"] == lv) & (table["portfolio"] == p)].set_index("model").loc[models]
            y = np.arange(len(models)) + (j - 1) * 0.22
            ok = sub["cc_p"].to_numpy() >= 0.05
            c = _color(p)
            ax.scatter(sub["rate"][ok] * 100, y[ok], s=42, color=c, zorder=3, label=p)
            ax.scatter(sub["rate"][~ok] * 100, y[~ok], s=42, facecolor="white", edgecolor=c, lw=1.6, zorder=3)
        ax.set_yticks(np.arange(len(models)), models)
        ax.invert_yaxis()
        ax.set_xlabel("exception rate (%)")
        ax.set_title(f"{lv:.0%} VaR (expected {1 - lv:.0%})", loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
    handles = [Line2D([], [], marker="o", ls="", color=_color(p), label=p) for p in ports]
    handles += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="fails conditional coverage (5%)")]
    handles += [plt.Rectangle((0, 0), 1, 1, color=SHADE, label="Kupiec test accepts (5%)")]
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.07), fontsize=8)
    return fig


def var_timeseries(f: pd.DataFrame, models: tuple[str, str], level: int, title: str):
    """Daily returns of one portfolio with two models' VaR; exceptions marked."""
    fig, axes = plt.subplots(len(models), 1, figsize=(8.8, 4.8), sharex=True, sharey=True)
    for ax, m in zip(axes, models):
        v = f[f"{m}_{level}"]
        exc = f["realized"] < -v
        ax.bar(f.index, f["realized"] * 100, width=1.6, color="#b8c0ca", lw=0)
        ax.plot(f.index, -v * 100, color=INK, lw=1.1)
        ax.scatter(f.index[exc], f["realized"][exc] * 100, s=14, color=BREACH, zorder=3)
        ax.set_title(f"{m}: {int(exc.sum())} exceptions (expected {len(f) * (1 - level / 100):.0f})", loc="left", fontsize=9.5)
        ax.set_ylabel("daily return (%)")
    axes[0].legend(
        handles=[Line2D([], [], color=INK, lw=1.1, label=f"-{level}% VaR"), Line2D([], [], marker="o", ls="", color=BREACH, ms=4, label="exception")],
        loc="lower left",
        fontsize=7.5,
        ncol=2,
    )
    axes[0].set_ylim(bottom=max(axes[0].get_ylim()[0], -16))
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def projection(panels: dict[str, dict[str, np.ndarray]], realized: float, title: str):
    """6-month value distributions: 1st-99th (thin) and 5th-95th (thick) percentiles, median; realised value."""
    fig, axes = plt.subplots(1, len(panels), figsize=(8.8, 3.3), sharey=True, sharex=True)
    for ax, (name, paths) in zip(np.atleast_1d(axes), panels.items()):
        models = list(paths)
        for i, m in enumerate(models):
            v = paths[m][:, -1] if paths[m].ndim == 2 else paths[m]
            p1, p5, p50, p95, p99 = np.percentile(v, [1, 5, 50, 95, 99])
            ax.plot([p1, p99], [i, i], color=MUTED, lw=1.2, solid_capstyle="butt")
            ax.plot([p5, p95], [i, i], color=COLORS["Markowitz++"], lw=6, solid_capstyle="butt")
            ax.plot([p50], [i], "o", color="white", mec=INK, ms=5, zorder=3)
        ax.axvline(100, color=MUTED, lw=1, ls=":")
        ax.axvline(realized, color=BREACH, lw=1.6)
        ax.set_yticks(np.arange(len(models)), models)
        ax.set_title(name, loc="left", fontsize=9.5)
        ax.grid(axis="y", visible=False)
    ax0 = np.atleast_1d(axes)[0]
    ax0.invert_yaxis()
    fig.supxlabel("portfolio value after 126 trading days (start = 100)", fontsize=9.5, color=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    handles = [
        Line2D([], [], color=COLORS["Markowitz++"], lw=6, label="5th–95th percentile"),
        Line2D([], [], color=MUTED, lw=1.2, label="1st–99th percentile"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="median"),
        Line2D([], [], color=BREACH, lw=1.6, label=f"realised: {realized:.1f}"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.09), fontsize=8)
    return fig


def heatmaps(frames: dict[str, pd.DataFrame], title: str, fmt: str = "{:.2f}", highlight=None, cbar_label: str = ""):
    """Annotated grids side by side on one diverging scale centred at zero (red below, blue above)."""
    fig, axes = plt.subplots(1, len(frames), figsize=(8.8, 3.4))
    span = max(float(np.nanmax(np.abs(f.to_numpy(float)))) for f in frames.values())
    div = LinearSegmentedColormap.from_list("div", ["#b2182b", "#f6f7f9", "#2f6fb0"])
    for ax, (name, values) in zip(np.atleast_1d(axes), frames.items()):
        v = values.to_numpy(float)
        im = ax.imshow(v, cmap=div, vmin=-span, vmax=span, aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=8, color=INK)
        if highlight is not None:
            i, j = values.index.get_loc(highlight[0]), values.columns.get_loc(highlight[1])
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=2))
        ax.set_xticks(np.arange(v.shape[1]), [f"{c:g}" for c in values.columns])
        ax.set_yticks(np.arange(v.shape[0]), [f"{r:g}" for r in values.index])
        ax.set_xlabel(values.columns.name or "")
        ax.set_ylabel(values.index.name or "")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(name, loc="left", fontsize=9.5)
    fig.subplots_adjust(top=0.84)  # before the colorbar: adjusting afterwards would slide the axes back under it
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label(cbar_label, fontsize=8.5)
    fig.suptitle(title, x=0.01, y=0.99, ha="left", fontsize=11, fontweight="bold", color=INK)
    return fig
