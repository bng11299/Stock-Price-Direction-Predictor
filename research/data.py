"""Download the research panel once and cache it as one compressed CSV."""

from pathlib import Path

import pandas as pd

from research.universe import CONTEXT, END, START, STOCKS

CACHE = Path("data/raw/research_panel.csv.gz")
FIELDS = ["Open", "High", "Low", "Close", "Volume"]


def download_panel():
    import yfinance as yf

    symbols = STOCKS + CONTEXT
    raw = yf.download(symbols, start=START, end=END, auto_adjust=True, progress=False, threads=True)
    if raw is None or raw.empty:
        raise ValueError("panel download returned nothing")

    long = raw[FIELDS].stack(level=1, future_stack=True).rename_axis(["Date", "Ticker"]).reset_index()
    long = long.dropna(subset=["Close"])

    got = set(long["Ticker"])
    missing = sorted(set(symbols) - got)
    if missing:
        print(f"no data for {len(missing)} symbols: {missing}")
    if not set(CONTEXT) <= got:
        raise ValueError(f"missing market context series: {sorted(set(CONTEXT) - got)}")
    if len(got) < 0.8 * len(symbols):
        raise ValueError(f"only {len(got)} of {len(symbols)} symbols downloaded")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    long.to_csv(CACHE, index=False)
    return long


def load_panel(end=None, refresh=False):
    """Return {field: Date x Ticker frame}. Rows after `end` are discarded
    before anything else sees them."""
    long = download_panel() if refresh or not CACHE.exists() else pd.read_csv(CACHE)
    long["Date"] = pd.to_datetime(long["Date"])
    if end is not None:
        long = long[long["Date"] <= pd.Timestamp(end)]

    wide = {f: long.pivot(index="Date", columns="Ticker", values=f).sort_index() for f in FIELDS}

    # Use the days SPY traded as the calendar.
    days = wide["Close"]["SPY"].dropna().index
    return {f: frame.reindex(days) for f, frame in wide.items()}
