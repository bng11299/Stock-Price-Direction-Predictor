"""Download and cache daily price data.

The ticker and dates are the only untrusted inputs in this project: they come
from the command line and end up in a network request and a file name, so they
are validated here before either happens.
"""

import os
import re
from datetime import date
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]

# Upper-case letters/digits, optionally one "." or "-" class suffix (BRK-B, BF.B).
_TICKER_RE = re.compile(r"[A-Z][A-Z0-9]{0,5}([.-][A-Z]{1,2})?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def cache_path(ticker, start, end):
    # The "prices_" prefix keeps a ticker such as CON or NUL from producing a
    # Windows reserved device name.
    return RAW_DIR / f"prices_{ticker}_{start}_{end}.csv"


def validate_ticker(ticker):
    """Return the ticker upper-cased, or raise ValueError if it is not one."""
    if not isinstance(ticker, str):
        # ValueError on purpose: callers handle every kind of bad input the same way.
        raise ValueError(f"ticker must be a string, got {type(ticker).__name__}")  # noqa: TRY004
    # ASCII only: "ß".upper() is "SS", which would quietly become another symbol.
    cleaned = ticker.strip().upper()
    if not ticker.isascii() or not _TICKER_RE.fullmatch(cleaned):
        raise ValueError(f"not a valid ticker symbol: {ticker!r}")
    return cleaned


def validate_date(value):
    """Return an ISO date string, or raise ValueError."""
    text = str(value)
    try:
        if not _DATE_RE.fullmatch(text):
            raise ValueError
        return date.fromisoformat(text).isoformat()
    except ValueError:
        raise ValueError(f"not a valid YYYY-MM-DD date: {value!r}") from None


def clean_prices(df):
    """Normalise a raw price frame to Date/Open/High/Low/Close/Volume.

    Raises ValueError when the frame cannot be a usable price history, so a
    failed or empty download stops the run instead of producing empty metrics.
    """
    df = df.copy()

    # yfinance returns (field, ticker) column pairs even for a single ticker.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns.name = None

    # Dates may arrive as the index (a download) or as a column (the cache).
    # Anything else has no dates, and inventing them would be worse than failing.
    if "Date" not in df.columns and isinstance(df.index, pd.DatetimeIndex):
        df = df.rename_axis("Date").reset_index()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"price data is missing columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("price data contains rows without a valid date")
    for col in REQUIRED_COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Close", "Volume"])
    df = df.drop_duplicates(subset="Date").sort_values("Date").reset_index(drop=True)

    if df.empty:
        raise ValueError("price data is empty")
    if (df["Close"] <= 0).any():
        raise ValueError("price data contains non-positive closing prices")
    if (df["Volume"] < 0).any():
        raise ValueError("price data contains negative volume")

    return df


def load_prices(ticker, start="2010-01-01", end="2023-12-31", refresh=False):
    """Return cleaned daily prices for one ticker, downloading if not cached.

    Downloads are cached under data/raw/ so that re-running the experiment
    scores the models on the same data and works offline.
    """
    ticker = validate_ticker(ticker)
    start = validate_date(start)
    end = validate_date(end)
    if start >= end:
        raise ValueError(f"start ({start}) must be before end ({end})")
    if end > date.today().isoformat():
        # A cached file for a period that is not over yet would stay incomplete forever.
        raise ValueError(f"end ({end}) is in the future")

    cache = cache_path(ticker, start, end)
    if cache.exists() and not refresh:
        return clean_prices(pd.read_csv(cache))

    import yfinance as yf

    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError(f"no price data returned for {ticker} ({start} to {end})")

    df = clean_prices(raw)
    # Write to a temporary name first so an interrupted run cannot leave a
    # half-written file that later runs would trust.
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    partial = cache.with_suffix(".partial")
    df.to_csv(partial, index=False)
    os.replace(partial, cache)
    return df
