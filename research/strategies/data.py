"""Prices for the strategy search: ETFs (downloaded once, cached) and the 143-stock panel.

Every loader takes an `end` date and drops later rows before anything else sees them.
The search scripts pass the end of the period they are allowed to look at, so a
strategy written during discovery cannot read validation or holdout prices.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from research.universe import END, START

ETF_CACHE = Path("data/raw/etf_prices.csv.gz")
FIELDS = ["Open", "High", "Low", "Close", "Volume"]

ETFS = [
    "SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "GLD", "DBC",
    "TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "BIL", "AGG",
    "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY",
]
INDEXES = ["^VIX", "^IRX"]  # volatility index; 13-week T-bill yield in percent

# The three periods. Discovery may be looked at freely; validation once, for
# strategies frozen after discovery; the holdout once, for at most three finalists.
EVAL_START = "2008-07-01"  # first month every ETF has a year of history
DISCOVERY_END = "2018-12-31"
VALIDATION_END = "2023-12-31"
HOLDOUT_END = END


def download_etfs():
    import yfinance as yf

    symbols = ETFS + INDEXES
    raw = yf.download(symbols, start=START, end=END, auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise ValueError("ETF download returned nothing")
    long = raw[FIELDS].stack(level=1, future_stack=True).rename_axis(["Date", "Ticker"]).reset_index()
    long = long.dropna(subset=["Close"])
    missing = sorted(set(symbols) - set(long["Ticker"]))
    if missing:
        raise ValueError(f"no data for {missing}")
    ETF_CACHE.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(ETF_CACHE, index=False)
    return long


def load_etfs(end, refresh=False):
    """{field: Date x Ticker} for the ETFs and indexes, on SPY's trading days, rows <= end."""
    if end is None:
        raise ValueError("an end date is required")
    long = download_etfs() if refresh or not ETF_CACHE.exists() else pd.read_csv(ETF_CACHE)
    long["Date"] = pd.to_datetime(long["Date"])
    long = long[long["Date"] <= pd.Timestamp(end)]
    wide = {f: long.pivot(index="Date", columns="Ticker", values=f).sort_index() for f in FIELDS}
    days = wide["Close"]["SPY"].dropna().index
    return {f: frame.reindex(days) for f, frame in wide.items()}


def load_stocks(end):
    """The 143-stock panel plus SPY, ^VIX and TLT, rows <= end."""
    if end is None:
        raise ValueError("an end date is required")
    from research.data import load_panel

    return load_panel(end=end)


def cash_returns(irx):
    """Daily T-bill return from the 13-week yield. Day t earns the yield known at the
    close of day t-1 (yields are quoted in percent per year)."""
    y = irx.ffill().shift(1) / 100.0
    return ((1 + y.clip(lower=0)) ** (1 / 252) - 1).fillna(0.0)


def daily_returns(close):
    """Close-to-close returns; NaN until an asset has traded twice."""
    return close.pct_change(fill_method=None)


def month_ends(index):
    """Last trading day of each calendar month in `index`."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).max().to_numpy())


def week_ends(index):
    s = pd.Series(index, index=index)
    iso = index.isocalendar()
    return pd.DatetimeIndex(s.groupby([iso.year.to_numpy(), iso.week.to_numpy()]).max().to_numpy())


def history_ok(close, day, days_needed):
    """Assets with a price on `day` and at least `days_needed` earlier prices."""
    window = close.loc[:day].tail(days_needed + 1)
    ok = window.notna().sum() >= days_needed + 1
    return ok[ok].index.tolist()


__all__ = [
    "DISCOVERY_END",
    "ETFS",
    "EVAL_START",
    "HOLDOUT_END",
    "INDEXES",
    "VALIDATION_END",
    "cash_returns",
    "daily_returns",
    "history_ok",
    "load_etfs",
    "load_stocks",
    "month_ends",
    "np",
    "week_ends",
]
