"""News headlines for the research stocks, taken from the FNSPID dataset.

FNSPID (Dong, Fan & Peng 2024) is a public collection of financial news
records, 1999 to 2023, each tagged with a stock symbol. Its Nasdaq news file
(23 GB) is downloaded with research/download_news.ps1 into data/raw/news/;
this module pulls out the headlines for the research stocks and caches them.

Only articles published on nasdaq.com are used. The file also carries a
second publisher's headlines, but those stop in June 2020: they could feed
the years a model is chosen on but not the years it is tested on, and the two
would not be comparable.

The file is treated as untrusted: only four text columns are read, every
timestamp and symbol is checked, and headlines are cut to a fixed length with
control and invisible characters removed. What is dropped is counted.
"""

import os
import re
import warnings
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/news")
RAW_FILE = "nasdaq_exteral_data.csv"
CACHE = Path("data/raw/news_headlines.csv.gz")
COLUMNS = ["Ticker", "stamp", "title"]

STAMP = re.compile(r"(?:19|20)[0-9]{2}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}")
STAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
SYMBOL = re.compile(r"[A-Z]{1,5}(-[A-Z])?")
# Control characters, plus zero-width and text-direction marks that would make equal-looking titles differ.
INVISIBLE = re.compile("[\\x00-\\x1f\\x7f-\\x9f\\u200b-\\u200f\\u202a-\\u202e\\u2060-\\u2064\\ufeff]+")
SPACES = re.compile(r"\s+")
MAX_TITLE = 300
LATE_HOUR = 19
# The last days of the collection carry dates earlier than the articles they
# describe (the scraper read "x hours ago" wrongly), so they are left out.
LAST_GOOD_DAY = "2023-11-30"
# Only articles published on this site are kept. The file also holds another
# publisher's headlines, but those stop in June 2020, before the test years.
PUBLISHER_URL = "https://www.nasdaq.com/"
# Symbols the file uses for a research stock that has since been renamed.
ALIASES = {"FB": "META"}


def clean_title(text):
    """One line of plain text, or None if nothing usable is left."""
    if not isinstance(text, str):
        return None
    text = SPACES.sub(" ", INVISIBLE.sub(" ", text)).strip()
    return text[:MAX_TITLE] or None


def extract_headlines(path, tickers, chunksize=200_000):
    """Read the FNSPID news file and keep the headlines of the given stocks.

    Returns (headlines, counts). Rows with a missing or impossible timestamp,
    an empty title, or a title that contains another row's timestamp (a sign
    that a stray quote merged several rows) are dropped and counted, as are
    lines the CSV reader cannot parse.
    """
    wanted = set(tickers)
    if not all(isinstance(t, str) and SYMBOL.fullmatch(t) for t in wanted):
        raise ValueError("tickers must be plain upper-case symbols")

    counts = {"rows_read": 0, "rows_for_these_stocks": 0, "other_publisher": 0, "bad_timestamp": 0,
              "empty_title": 0, "merged_rows": 0, "unparsable_lines": 0, "kept": 0}
    parts = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", pd.errors.ParserWarning)
        reader = pd.read_csv(
            path, usecols=["Date", "Article_title", "Stock_symbol", "Url"], dtype=str, chunksize=chunksize,
            on_bad_lines="warn", encoding="utf-8", encoding_errors="replace",
        )
        for chunk in reader:
            counts["rows_read"] += len(chunk)
            raw = chunk["Stock_symbol"].fillna("").str.strip()
            symbol = raw.str.upper().str.replace(".", "-", regex=False).replace(ALIASES)
            mine = raw.map(str.isascii) & symbol.isin(wanted)
            chunk, symbol = chunk[mine], symbol[mine]
            counts["rows_for_these_stocks"] += len(chunk)
            from_publisher = chunk["Url"].fillna("").str.startswith(PUBLISHER_URL)
            counts["other_publisher"] += int((~from_publisher).sum())
            chunk, symbol = chunk[from_publisher], symbol[from_publisher]
            if chunk.empty:
                continue

            recorded = chunk["Date"].fillna("").str.strip()
            stamp = recorded.str.removesuffix(" UTC")
            real = (recorded.str.endswith(" UTC") & stamp.str.fullmatch(STAMP.pattern)
                    & pd.to_datetime(stamp, format=STAMP_FORMAT, errors="coerce").notna())
            title = chunk["Article_title"].map(clean_title)
            merged = title.fillna("").str.contains(STAMP.pattern + " UTC")
            good = real & title.notna() & ~merged
            counts["bad_timestamp"] += int((~real).sum())
            counts["empty_title"] += int((real & title.isna()).sum())
            counts["merged_rows"] += int((real & merged).sum())
            parts.append(pd.DataFrame({"Ticker": symbol[good], "stamp": stamp[good], "title": title[good]}))
    counts["unparsable_lines"] = sum(str(w.message).count("Skipping line") for w in caught)

    headlines = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    counts["kept"] = len(headlines)
    return headlines, counts


def load_headlines(tickers, end=None, refresh=False):
    """Return the cached headlines with a `day` column: the calendar day each one is dated.

    Almost every timestamp in FNSPID is midnight, so only the date is used. A
    clock time of 19:00 or later is moved to the next day, which is the safe
    choice whichever time zone that clock was in. Headlines dated after `end`,
    or after LAST_GOOD_DAY, are discarded before anything else sees them.
    """
    cached = build_cache(tickers) if refresh or not CACHE.exists() else pd.read_csv(CACHE, dtype=str, keep_default_na=False)
    if list(cached.columns) != COLUMNS:
        raise ValueError(f"{CACHE} does not have the expected columns {COLUMNS}")
    stamp = pd.to_datetime(cached["stamp"], format=STAMP_FORMAT, errors="coerce")
    if stamp.isna().any() or not cached["stamp"].str.fullmatch(STAMP.pattern).all():
        raise ValueError(f"{CACHE} holds a timestamp that is not a real YYYY-MM-DD HH:MM:SS")

    day = stamp.dt.normalize() + pd.to_timedelta((stamp.dt.hour >= LATE_HOUR).astype(int), unit="D")
    limit = pd.Timestamp(LAST_GOOD_DAY)
    if end is not None:
        limit = min(limit, pd.Timestamp(end).normalize())
    out = cached.assign(day=day)[day <= limit]
    return out[out["Ticker"].isin(set(tickers)) & (out["title"] != "")].reset_index(drop=True)


def assign_news_days(headlines, days):
    """Add `Date`: the first trading day strictly after the day a headline is dated.

    A headline dated D may have come out at any hour of D, including after the
    close, so the first moment it is safely known is before the open of the
    next trading day. Headlines outside the calendar are dropped.
    """
    days = pd.DatetimeIndex(days)
    if headlines.empty or len(days) == 0:
        return headlines.assign(Date=pd.Series(dtype="datetime64[ns]")).iloc[0:0]
    position = days.searchsorted(headlines["day"], side="right")
    inside = (position < len(days)) & (headlines["day"] >= days[0]).to_numpy()
    out = headlines[inside]
    return out.assign(Date=days[position[inside]]).reset_index(drop=True)


def build_cache(tickers):
    """Extract the research stocks' headlines from the raw file into one compressed CSV."""
    path = RAW_DIR / RAW_FILE
    if not path.exists():
        raise ValueError(f"{path} is missing; download it first with research/download_news.ps1")
    found, counts = extract_headlines(path, tickers)
    print(f"{RAW_FILE}: " + ", ".join(f"{name} {value}" for name, value in counts.items()), flush=True)
    absent = sorted(set(tickers) - set(found["Ticker"]))
    print(f"{found['Ticker'].nunique()} stocks have headlines; none for: {absent}", flush=True)

    headlines = found.drop_duplicates(COLUMNS).sort_values(COLUMNS).reset_index(drop=True)
    if headlines.empty:
        raise ValueError("no headlines were found for the research stocks")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    partial = CACHE.with_name(CACHE.name + ".partial")
    headlines.to_csv(partial, index=False, compression="gzip")
    os.replace(partial, CACHE)
    return headlines
