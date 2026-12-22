"""Daily prices from Yahoo Finance, downloaded once and cached under ``data/raw/``.

* Stocks and SPY: split- and dividend-adjusted closes (``auto_adjust=True``), so close-to-close changes are total returns.
* ``^IRX``: the 13-week T-bill rate, in percent per year.

The course notebook used data up to 11 December 2025. This repository downloads one more year, to 18 December 2026,
and keeps it apart as a holdout that nothing in the notebook could have seen.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TICKERS = ("NVDA", "PLTR", "TSM", "AAPL", "PYPL", "KO", "JNJ", "BRK-B", "COP")
BENCHMARK = "SPY"
TBILL = "^IRX"
START = "2019-01-01"
NOTEBOOK_END = "2025-12-12"  # exclusive, as in the notebook: its last day is 2025-12-11
HOLDOUT_END = "2026-12-19"  # exclusive: the last day used is Friday 2026-12-18
LAST_NOTEBOOK_DAY = pd.Timestamp("2025-12-11")

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


def _download_close(tickers, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False, threads=False)
    if df is None or df.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {tickers}")
    close = df["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close.index.name = "date"
    close.columns = [str(c) for c in close.columns]
    return close.sort_index()


def _cached(path: Path, tickers, start: str, end: str, refresh: bool) -> pd.DataFrame:
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="date", parse_dates=["date"])
    close = _download_close(tickers, start, end)
    path.parent.mkdir(parents=True, exist_ok=True)
    close.to_csv(path, float_format="%.10g")
    return pd.read_csv(path, index_col="date", parse_dates=["date"])


def load_prices(refresh: bool = False, raw_dir: Path = RAW) -> pd.DataFrame:
    """Adjusted closes of the nine stocks (notebook column order: alphabetical) and SPY, 2019-01-02 to 2026-12-18."""
    close = _cached(Path(raw_dir) / "prices.csv", (*TICKERS, BENCHMARK), START, HOLDOUT_END, refresh)
    close = close.dropna(how="all")
    return close[sorted(TICKERS) + [BENCHMARK]]


def load_tbill(refresh: bool = False, raw_dir: Path = RAW) -> pd.Series:
    """13-week T-bill rate (``^IRX``), percent per year."""
    s = _cached(Path(raw_dir) / "tbill.csv", (TBILL,), START, HOLDOUT_END, refresh)[TBILL].dropna()
    s.name = "tbill_pct"
    return s


def stock_prices(prices: pd.DataFrame, end: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """The nine stocks only, optionally truncated at ``end`` (inclusive)."""
    out = prices[sorted(TICKERS)]
    if end is not None:
        out = out.loc[: pd.Timestamp(end)]
    return out.dropna(how="all")


def daily_rf(tbill_pct: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Daily risk-free return on each date of ``index``: the previous close's T-bill yield / 252.

    The rate known at the start of day t is the one quoted at the close of t-1; bond-market holidays are forward-filled.
    """
    y = tbill_pct.sort_index()
    known = y.reindex(y.index.union(index)).ffill().shift(1).reindex(index)
    return (known.bfill() / 100.0 / 252.0).rename("rf")
