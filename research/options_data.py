"""Option quotes for the research stocks, from the public DoltHub options database.

The database (post-no-preference/options) records bids, asks, implied
volatilities and deltas for US equity options: once a week in 2019, three
times a week from 2020, daily from 2024. Its public API needs no account but
is slow and returns at most 1,000 rows a request, so only what the experiment
needs is fetched: on the first recorded day of each month, the near-the-money
contracts expiring about a month later.

Everything read from the network or from the files it left on disk is treated
as untrusted. Queries are built only from dates and symbols that match strict
patterns; redirects are refused; every row is checked field by field, with
bad rows dropped and counted; and months or stocks that could not be had are
named, never passed over in silence.

    python -m research.options_data          # download whatever is missing
"""

import concurrent.futures
import http.client
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from research.universe import END, STOCKS

API = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"
DAY_DIR = Path("data/raw/options")
SPOT_CACHE = Path("data/raw/option_spot.csv.gz")
COLUMNS = ["date", "Ticker", "expiration", "strike", "call_put", "bid", "ask", "vol", "delta"]

DATE = re.compile(r"(?:19|20)[0-9]{2}-[0-9]{2}-[0-9]{2}")
SYMBOL = re.compile(r"[A-Z]{1,5}(-[A-Z])?")
FIRST_DAY = "2019-02-01"
SPOT_START = "2010-01-01"    # years of prices before the first quote, to fit the volatility forecast on
MAX_BYTES = 8 * 1024 * 1024
ROW_LIMIT = 1000             # the API's cap; a reply this long is treated as cut off whatever it says
ATTEMPTS = 6
RETRY_CODES = {408, 429, 500, 502, 503, 504}
CHUNK = 20                   # symbols per request; halved automatically when a reply hits the row limit
MIN_DELTA, MAX_DELTA = 0.30, 0.70
MIN_DAYS, MAX_DAYS = 18, 50  # calendar days from the quote to expiration
REFERENCE_SYMBOL = "AAPL"    # its record dates stand for the database's record dates
USER_AGENT = "stock-direction-research/1.0"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect, so a reply cannot send the request to another address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("the options database answered with a redirect, which is never followed")


def _open(request):
    return urllib.request.build_opener(NoRedirect).open(request, timeout=90)


def _valid_day(text):
    if not isinstance(text, str) or not DATE.fullmatch(text):
        return False
    return not pd.isna(pd.to_datetime(text, format="%Y-%m-%d", errors="coerce"))


def run_query(sql):
    """Send one read-only query. Returns (rows, cut_off). Every failure is a ValueError."""
    url = API + "?" + urllib.parse.urlencode({"q": sql})
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
    problem = "no attempt made"
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(min(2 ** attempt, 20))
        try:
            with _open(request) as response:
                if response.url != url:
                    raise ValueError("the options database answered from another address")
                body = response.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise ValueError("the options database sent an oversized reply")
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("the options database sent a reply in an unexpected form")  # noqa: TRY004
            status = data.get("query_execution_status")
            if status in ("Success", "RowLimit"):
                rows = data.get("rows")
                if not isinstance(rows, list):
                    raise ValueError("the options database sent a reply without its rows")
                return rows, status == "RowLimit" or len(rows) >= ROW_LIMIT
            problem = f"query status {status!r}"  # usually a time-out on their side: worth another try
        except urllib.error.HTTPError as error:
            problem = f"HTTP {error.code}"
            if error.code not in RETRY_CODES:
                break
        except (OSError, http.client.HTTPException) as error:
            problem = type(error).__name__
        except RecursionError:
            raise ValueError("the options database sent a reply nested too deeply to read") from None
    raise ValueError(f"the options database could not be read: {problem}")


def months(first=FIRST_DAY, last=END):
    """Every calendar month from `first` to `last`, as 'YYYY-MM'."""
    return [str(period) for period in pd.period_range(first[:7], last[:7], freq="M")]


def first_record_day(month):
    """The first day of a month the database has a record for (judged by one heavily
    traded stock), or None if it has none that month. The month is searched ten days
    at a time, because the API times out on longer stretches."""
    if not isinstance(month, str) or not _valid_day(month + "-01"):
        raise ValueError(f"not a month: {month!r}")
    for first, last in (("01", "10"), ("11", "20"), ("21", "31")):
        rows, _ = run_query(f"SELECT date FROM volatility_history WHERE date BETWEEN '{month}-{first}' AND "
                            f"'{month}-{last}' AND act_symbol = '{REFERENCE_SYMBOL}'")
        found = [row.get("date") if isinstance(row, dict) else None for row in rows]
        if not all(_valid_day(day) and day[:7] == month for day in found):
            raise ValueError("the options database sent a record date in an unexpected form")
        if found:
            return min(found)
    return None


def quotes_sql(day, symbols):
    """The query for one day's near-the-money, about-a-month contracts of the given stocks."""
    if not _valid_day(day):
        raise ValueError(f"not a date: {day!r}")
    if not symbols or not all(isinstance(s, str) and SYMBOL.fullmatch(s) for s in symbols):
        raise ValueError("symbols must be plain upper-case tickers")
    names = ", ".join(f"'{s.replace('-', '.')}'" for s in symbols)
    return (f"SELECT act_symbol, expiration, strike, call_put, bid, ask, vol, delta FROM option_chain "
            f"WHERE date = '{day}' AND act_symbol IN ({names}) "
            f"AND ABS(delta) BETWEEN {MIN_DELTA} AND {MAX_DELTA} "
            f"AND DATEDIFF(expiration, date) BETWEEN {MIN_DAYS} AND {MAX_DAYS}")


def _number(value):
    """A finite float, or NaN for anything else (text, nothing at all, a number too large to hold)."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def _sensible(days_out, strike, bid, ask, vol, delta, side):
    """Whether one quote's numbers are possible for a near-the-money option about a month out."""
    sign_ok = (delta > 0) if side == "Call" else (delta < 0)
    return bool(MIN_DAYS <= days_out <= MAX_DAYS and 0 < strike < 1e6 and 0 <= bid <= ask < 1e6
                and 0 < vol < 10 and MIN_DELTA <= abs(delta) <= MAX_DELTA and sign_ok)


def parse_quotes(rows, day, symbols):
    """Check each returned row and keep the good ones. Returns (frame, number dropped)."""
    wanted = set(symbols)
    start = pd.Timestamp(day)
    good = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        ticker = str(row.get("act_symbol", "")).replace(".", "-")
        expiration, side = row.get("expiration"), row.get("call_put")
        strike, bid, ask = _number(row.get("strike")), _number(row.get("bid")), _number(row.get("ask"))
        vol, delta = _number(row.get("vol")), _number(row.get("delta"))
        if ticker not in wanted or side not in ("Call", "Put") or not _valid_day(expiration):
            continue
        if not _sensible((pd.Timestamp(expiration) - start).days, strike, bid, ask, vol, delta, side):
            continue
        good.append((day, ticker, expiration, strike, side, bid, ask, vol, delta))
    frame = pd.DataFrame(good, columns=COLUMNS).drop_duplicates(["Ticker", "expiration", "strike", "call_put"])
    return frame, len(rows) - len(frame)


def fetch_day(day, symbols):
    """All wanted quotes for one day, splitting the stock list whenever a reply is cut off."""
    parts, dropped = [], 0
    queue = [list(symbols[i : i + CHUNK]) for i in range(0, len(symbols), CHUNK)]
    while queue:
        chunk = queue.pop()
        rows, limited = run_query(quotes_sql(day, chunk))
        if limited and len(chunk) > 1:
            half = len(chunk) // 2
            queue += [chunk[:half], chunk[half:]]
            continue
        if limited:
            raise ValueError(f"the reply for {chunk[0]} on {day} was cut off at the row limit")
        frame, bad = parse_quotes(rows, day, chunk)
        parts.append(frame)
        dropped += bad
    quotes = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    if quotes.empty:
        raise ValueError(f"no usable quotes came back for {day}")
    return quotes.sort_values(["Ticker", "expiration", "strike", "call_put"]).reset_index(drop=True), dropped


def day_file(day):
    if not _valid_day(day):
        raise ValueError(f"not a date: {day!r}")
    return DAY_DIR / f"quotes_{day}.csv"


def months_on_disk():
    return {path.name[7:14] for path in DAY_DIR.glob("quotes_*.csv")}


def download(symbols=STOCKS, workers=3):
    """Fetch the first recorded day of every month that is not on disk yet. Safe to stop and run again.

    Returns the months for which the database has no record at all. Raises if
    any month could not be fetched for another reason.
    """
    DAY_DIR.mkdir(parents=True, exist_ok=True)
    missing = [month for month in months() if month not in months_on_disk()]
    print(f"{len(months())} months from {months()[0]} to {months()[-1]}; {len(missing)} still to fetch", flush=True)

    def one(month):
        day = first_record_day(month)
        if day is None:
            return month, None, 0, 0, 0
        quotes, dropped = fetch_day(day, list(symbols))
        partial = day_file(day).with_suffix(".partial")
        quotes.to_csv(partial, index=False)
        os.replace(partial, day_file(day))
        return month, day, len(quotes), quotes["Ticker"].nunique(), dropped

    failed, absent = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, month): month for month in missing}
        for done in concurrent.futures.as_completed(futures):
            try:
                month, day, rows, stocks, dropped = done.result()
            except ValueError as error:
                failed.append(futures[done])
                print(f"{futures[done]}  failed ({error})", flush=True)
                continue
            if day is None:
                absent.append(month)
                print(f"{month}  the database has no record this month", flush=True)
            else:
                print(f"{month}  {day}: {rows} quotes for {stocks} stocks ({dropped} rows dropped)", flush=True)
    if failed:
        raise ValueError(f"{len(failed)} months could not be fetched; run this again: {sorted(failed)}")
    print(f"{len(months_on_disk())} of {len(months())} months are on disk; no record exists for: {sorted(absent)}", flush=True)
    return sorted(absent)


def load_quotes(end=None):
    """Every downloaded quote, re-checked as strictly as when it was fetched.

    Quotes whose expiration falls after `end` are discarded before anything
    else sees them (a quote is always dated before its expiration).
    """
    files = sorted(DAY_DIR.glob("quotes_*.csv"))
    if not files:
        raise ValueError(f"no option quotes in {DAY_DIR}; run python -m research.options_data first")
    parts = []
    for path in files:
        part = pd.read_csv(path, dtype={"date": str, "expiration": str, "Ticker": str, "call_put": str})
        if list(part.columns) != COLUMNS:
            raise ValueError(f"{path.name} does not have the expected columns {COLUMNS}")
        if not (part["date"] == path.name[7:17]).all():
            raise ValueError(f"{path.name} holds quotes dated another day")
        parts.append(part)
    quotes = pd.concat(parts, ignore_index=True)

    for column in ("date", "expiration"):
        parsed = pd.to_datetime(quotes[column], format="%Y-%m-%d", errors="coerce")
        if parsed.isna().any():
            raise ValueError(f"the files in {DAY_DIR} hold a {column} that is not a real date")
        quotes[column] = parsed
    numbers = quotes[["strike", "bid", "ask", "vol", "delta"]].apply(pd.to_numeric, errors="coerce")
    quotes[numbers.columns] = numbers
    days_out = (quotes["expiration"] - quotes["date"]).dt.days
    sensible = [_sensible(*row) for row in zip(days_out, quotes["strike"], quotes["bid"], quotes["ask"],
                                               quotes["vol"], quotes["delta"], quotes["call_put"])]
    known = quotes["Ticker"].map(lambda t: isinstance(t, str) and bool(SYMBOL.fullmatch(t)))
    if not (np.array(sensible, dtype=bool) & quotes["call_put"].isin(["Call", "Put"]) & known).all():
        raise ValueError(f"the files in {DAY_DIR} hold a quote that is not in the expected form")
    if end is not None:
        quotes = quotes[quotes["expiration"] <= pd.Timestamp(end)]
    return quotes.reset_index(drop=True)


def download_spot(symbols=STOCKS):
    """Closing prices adjusted for splits but not for dividends: what an option's payoff is settled on."""
    import yfinance as yf

    raw = yf.download(list(symbols), start=SPOT_START, end=END, auto_adjust=False, progress=False, threads=True)
    if raw is None or raw.empty:
        raise ValueError("price download returned nothing")
    long = raw["Close"].stack(future_stack=True).rename("Close").rename_axis(["Date", "Ticker"]).reset_index()
    long = long.dropna(subset=["Close"])
    absent = sorted(set(symbols) - set(long["Ticker"]))
    print(f"prices for {long['Ticker'].nunique()} of {len(symbols)} stocks; none for: {absent}", flush=True)
    if long["Ticker"].nunique() < 0.8 * len(symbols):
        raise ValueError(f"only {long['Ticker'].nunique()} of {len(symbols)} symbols downloaded")
    SPOT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    partial = SPOT_CACHE.with_name(SPOT_CACHE.name + ".partial")
    long.to_csv(partial, index=False, compression="gzip")
    os.replace(partial, SPOT_CACHE)
    return long


def load_spot(end=None):
    """Date x Ticker frame of closes (split-adjusted, dividends not added back), cut off at `end`."""
    long = download_spot() if not SPOT_CACHE.exists() else pd.read_csv(SPOT_CACHE)
    if list(long.columns) != ["Date", "Ticker", "Close"]:
        raise ValueError(f"{SPOT_CACHE} does not have the expected columns")
    long = long.assign(Date=pd.to_datetime(long["Date"], errors="coerce"),
                       Close=pd.to_numeric(long["Close"], errors="coerce"))
    if long["Date"].isna().any() or not np.isfinite(long["Close"]).all() or (long["Close"] <= 0).any():
        raise ValueError(f"{SPOT_CACHE} holds a date or a price that is not usable")
    if end is not None:
        long = long[long["Date"] <= pd.Timestamp(end)]
    return long.pivot(index="Date", columns="Ticker", values="Close").sort_index()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        raise SystemExit("usage: python -m research.options_data")
    download()
    if not SPOT_CACHE.exists():
        download_spot()
