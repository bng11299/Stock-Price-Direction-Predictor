"""Earnings announcement times, taken from SEC filings.

A company that publishes quarterly results sends them to the SEC on a form
8-K under item 2.02 ("Results of Operations and Financial Condition"). SEC's
public filing index records the second each filing was accepted, which is what
lets an announcement be placed before or after the market close.

Everything read from the network is treated as untrusted: file names, sizes,
structure, timestamps and filing numbers are all checked before use.
Redirects are refused, a response must come from exactly the address asked
for, and a company's record can only point at that company's own files.
"""

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from research.sec_ids import CIKS

CACHE = Path("data/raw/earnings_events.csv")
BASE_URL = "https://data.sec.gov/submissions/"
FILE_NAME = re.compile(r"CIK\d{10}(-submissions-\d{3})?\.json")
ACCEPTED = re.compile(r"(19|20)\d{2}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z")
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}")
MAX_BYTES = 16 * 1024 * 1024
MAX_EXTRA_FILES = 500  # the busiest filers have a few hundred index files
ATTEMPTS = 4
RETRY_CODES = {429, 500, 502, 503, 504}
PAUSE_SECONDS = 0.15  # SEC asks for no more than ten requests a second

# SEC asks automated clients to identify themselves. Set SEC_USER_AGENT to
# your own name and contact address; nothing personal is stored in this file.
DEFAULT_AGENT = "stock-direction-research/1.0"

EARNINGS_ITEM = "2.02"
MARKET_TZ = "America/New_York"
MARKET_CLOSE_HOUR = 16
MIN_GAP_DAYS = 5  # filings this close to an earlier one are treated as the same announcement
COLUMNS = ["Ticker", "accepted", "accession"]


def user_agent():
    value = os.environ.get("SEC_USER_AGENT", DEFAULT_AGENT)
    if not value or len(value) > 200 or not value.isascii() or not value.isprintable():
        raise ValueError("SEC_USER_AGENT must be 1 to 200 printable ASCII characters")
    return value


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect, so a response cannot send the request (and the
    client name it carries) to another address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("SEC answered with a redirect, which is never followed")


def _open(request):
    return urllib.request.build_opener(_NoRedirect).open(request, timeout=30)


def fetch_json(name):
    """Fetch one file of SEC's filing index and return it as a dict.

    Every failure is reported as a ValueError.
    """
    if not isinstance(name, str) or not FILE_NAME.fullmatch(name):
        raise ValueError(f"unexpected SEC file name: {name!r}")
    url = BASE_URL + name
    request = urllib.request.Request(url, headers={"User-Agent": user_agent(), "Accept-Encoding": "identity"})

    body = None
    for attempt in range(ATTEMPTS):
        last = attempt == ATTEMPTS - 1
        try:
            with _open(request) as response:
                if response.url != url:
                    raise ValueError(f"SEC answered {name} from another address")
                body = response.read(MAX_BYTES + 1)
            break
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_CODES or last:
                raise ValueError(f"SEC returned HTTP {error.code} for {name}") from None
        except (OSError, http.client.HTTPException) as error:
            if last:
                raise ValueError(f"could not reach SEC for {name}: {type(error).__name__}") from None
        time.sleep(2 ** attempt)
    time.sleep(PAUSE_SECONDS)

    if len(body) > MAX_BYTES:
        raise ValueError(f"SEC file {name} is larger than {MAX_BYTES} bytes")
    try:
        data = json.loads(body.decode("utf-8"))
    except RecursionError:
        raise ValueError(f"SEC file {name} is nested too deeply to read") from None
    if not isinstance(data, dict):
        raise ValueError(f"SEC file {name} is not a JSON object")  # noqa: TRY004 - bad input, not a bug
    return data


def parse_filings(block):
    """Pick the earnings filings out of one block of SEC's filing index.

    Returns a list of (acceptance time in UTC, filing number). Amended filings
    (8-K/A) are left out: they repeat an announcement already made.
    """
    if not isinstance(block, dict):
        raise ValueError("SEC filing index is malformed: expected an object")  # noqa: TRY004
    columns = [block.get(key) for key in ("form", "acceptanceDateTime", "items", "accessionNumber")]
    if not all(isinstance(c, list) for c in columns) or len({len(c) for c in columns}) != 1:
        raise ValueError("SEC filing index is malformed: columns missing or of unequal length")

    rows = []
    for form, accepted, items, accession in zip(*columns):
        if form != "8-K" or not isinstance(items, str) or EARNINGS_ITEM not in items.split(","):
            continue
        if not isinstance(accepted, str) or not ACCEPTED.fullmatch(accepted):
            raise ValueError(f"unexpected acceptance time in SEC filing index: {accepted!r}")
        if not isinstance(accession, str) or not ACCESSION.fullmatch(accession):
            raise ValueError(f"unexpected filing number in SEC filing index: {accession!r}")
        rows.append((pd.Timestamp(accepted).tz_convert("UTC"), accession))
    return rows


def fetch_ticker_events(ticker):
    """All earnings filings for one stock, across each of its registration numbers."""
    rows = []
    for cik in CIKS[ticker]:
        prefix = f"CIK{cik:010d}"
        record = fetch_json(f"{prefix}.json")
        filings = record.get("filings")
        if not isinstance(filings, dict):
            raise ValueError(f"SEC record for {ticker} has no filing index")  # noqa: TRY004
        rows += parse_filings(filings.get("recent"))

        extras = filings.get("files", [])
        if not isinstance(extras, list) or len(extras) > MAX_EXTRA_FILES:
            raise ValueError(f"SEC record for {ticker} lists its older filings in an unexpected form")
        asked = set()
        for extra in extras:
            name = extra.get("name") if isinstance(extra, dict) else None
            if not isinstance(name, str) or not name.startswith(prefix + "-"):
                raise ValueError(f"SEC record for {ticker} points at an unexpected file: {name!r}")
            if name not in asked:
                asked.add(name)
                rows += parse_filings(fetch_json(name))
    return rows


def download_events(tickers=None):
    """Fetch earnings filings for every stock and cache them as one CSV."""
    tickers = sorted(CIKS) if tickers is None else list(tickers)
    rows, failed = [], []
    for i, ticker in enumerate(tickers, 1):
        try:
            found = fetch_ticker_events(ticker)
            rows += [(ticker, accepted.strftime("%Y-%m-%dT%H:%M:%SZ"), accession) for accepted, accession in found]
        except ValueError as error:
            failed.append(ticker)
            print(f"{ticker}: skipped ({error})", flush=True)
            continue
        if i % 25 == 0:
            print(f"{i} of {len(tickers)} stocks fetched", flush=True)

    if len(failed) > 0.2 * len(tickers):
        raise ValueError(f"earnings filings could not be fetched for {len(failed)} of {len(tickers)} stocks")
    events = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates(["Ticker", "accession"])
    events = events.sort_values(["Ticker", "accepted"]).reset_index(drop=True)
    if events.empty:
        raise ValueError("no earnings filings were found")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    partial = CACHE.with_suffix(".partial")
    events.to_csv(partial, index=False)
    os.replace(partial, CACHE)
    return events


def load_events(end=None, refresh=False):
    """Return the cached earnings filings with `accepted` as a UTC timestamp.

    Filings accepted after `end` (a New York calendar date) are discarded
    before anything else sees them.
    """
    events = download_events() if refresh or not CACHE.exists() else pd.read_csv(CACHE)
    if list(events.columns) != COLUMNS:
        raise ValueError(f"{CACHE} does not have the expected columns {COLUMNS}")
    events = events.copy()
    events["accepted"] = pd.to_datetime(events["accepted"], utc=True, format="%Y-%m-%dT%H:%M:%SZ")
    if end is not None:
        cutoff = (pd.Timestamp(end).normalize() + pd.Timedelta(days=1)).tz_localize(MARKET_TZ)
        events = events[events["accepted"] < cutoff]
    return events.reset_index(drop=True)


def assign_reaction_days(events, days):
    """Add `Date`: the first trading day whose close comes after the announcement.

    An announcement accepted before 16:00 New York time on a trading day
    belongs to that day; anything later belongs to the next trading day.
    Announcements outside the calendar are dropped, and so is any filing
    within MIN_GAP_DAYS trading days of an earlier one for the same stock.
    """
    days = pd.DatetimeIndex(days)
    if events.empty or len(days) == 0:
        return events.assign(Date=pd.Series(dtype="datetime64[ns]")).iloc[0:0]
    local = events["accepted"].dt.tz_convert(MARKET_TZ)
    date = local.dt.tz_localize(None).dt.normalize()
    after_close = (local.dt.hour >= MARKET_CLOSE_HOUR).to_numpy()

    position = np.where(after_close, days.searchsorted(date, side="right"), days.searchsorted(date, side="left"))
    inside = (position < len(days)) & (date >= days[0]).to_numpy()
    out = events[inside].assign(position=position[inside]).sort_values(["Ticker", "accepted"])

    keep, last = [], {}
    for ticker, pos in zip(out["Ticker"], out["position"]):
        fresh = ticker not in last or pos - last[ticker] > MIN_GAP_DAYS
        keep.append(fresh)
        if fresh:
            last[ticker] = pos
    out = out[np.array(keep, dtype=bool)]
    return out.assign(Date=days[out["position"].to_numpy()]).drop(columns="position").reset_index(drop=True)
