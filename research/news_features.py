"""Daily news features and outcomes for the headline experiments.

Row (day t, stock s) describes the headlines dated before day t that had not
been counted yet: for a Tuesday, Monday's; for a Monday, Friday's, Saturday's
and Sunday's (see research.news.assign_news_days). They are known before day
t opens. No news feature is computed from a price; the only use of prices is
to ignore news for a stock on days it has no price at all.
"""

import numpy as np
import pandas as pd

from research.events import label_col, outcome_frames, return_col
from research.universe import CONTEXT

NEWS_HORIZONS = [1, 5]
NEWS = ["news_n", "news_tone", "news_tone_x", "news_tone_surprise", "news_surge", "news_tone_5", "news_n_5"]
MIN_STOCKS = 10      # a day needs this many stocks with news before stocks are compared with each other
STRONG_SHARE = 0.2   # "strong tone": the most positive and most negative fifth of a day's stocks


def daily_tone(headlines):
    """One row per (Date, Ticker): how many headlines, and their average tone."""
    grouped = headlines.groupby(["Date", "Ticker"])["tone"]
    return pd.DataFrame({"n": grouped.size(), "tone": grouped.mean()}).reset_index()


def news_frames(wide, daily):
    """Build {name: Date x Ticker frame} of news features and outcomes.

    Rows of `daily` for tickers or days that are not in the price data are ignored.
    """
    stocks = [c for c in wide["Close"].columns if c not in CONTEXT]
    C = wide["Close"][stocks]
    days = C.index

    known = daily[daily["Ticker"].isin(stocks) & daily["Date"].isin(days)]
    n = known.pivot(index="Date", columns="Ticker", values="n").reindex(index=days, columns=stocks).fillna(0.0)
    tone = known.pivot(index="Date", columns="Ticker", values="tone").reindex(index=days, columns=stocks)
    has_price = C.notna()
    n, tone = n.where(has_price, 0.0), tone.where(has_price)

    covered = tone.notna().sum(axis=1) >= MIN_STOCKS  # enough stocks with news to compare
    rank = tone.rank(axis=1, pct=True).where(covered, axis=0)
    from_top = (-tone).rank(axis=1, pct=True).where(covered, axis=0)  # counted from the most positive down

    f = {"has_news": tone.notna()}
    f["news_n"] = n
    f["news_tone"] = tone
    f["news_tone_x"] = tone.sub(tone.median(axis=1), axis=0).where(covered, axis=0)
    f["news_tone_rank"] = rank
    f["news_strong"] = ((from_top <= STRONG_SHARE) | (rank <= STRONG_SHARE)).astype(float).where(rank.notna())
    # A stock's own usual tone and usual amount of news, from the 60 days before today.
    f["news_tone_surprise"] = tone - tone.rolling(60, min_periods=10).mean().shift(1)
    f["news_surge"] = n / n.rolling(60).mean().shift(1)
    f["news_tone_5"] = tone.rolling(5, min_periods=1).mean()
    f["news_n_5"] = n.rolling(5).sum()

    # --- outcomes. "session" is decided at today's open: does the stock beat the
    # median stock from open to close. The others are decided at today's close.
    intra = C / wide["Open"][stocks] - 1
    x = intra.sub(intra.median(axis=1), axis=0)
    f["x_session"] = x
    f["y_session"] = (x > 0).astype(float).where(intra.notna())
    f.update(outcome_frames(C, NEWS_HORIZONS))

    # With an odd number of stocks one of them IS the median and can never
    # "beat" it, which would make "lags" the slightly safer guess every day.
    # That stock is left out, so the two outcomes are exactly equally common.
    for label, ret in [("y_session", "x_session")] + [(label_col(k), return_col(k)) for k in NEWS_HORIZONS]:
        f[label] = f[label].where(f[ret] != 0)
    return f


def session_view(table):
    """The same rows with the open-to-close outcome standing in for the one-day outcome,
    so that the scoring code written for "k days after the close" can be reused."""
    return table.drop(columns=["y_x1", "x_fwd1"]).rename(columns={"y_session": "y_x1", "x_session": "x_fwd1"})


def news_table(frames):
    """One row per stock-day that has news."""
    names = [name for name in frames if name != "has_news"]
    first = frames["has_news"]
    index = pd.MultiIndex.from_product([first.index, first.columns], names=["Date", "Ticker"])
    data = {name: frames[name].to_numpy(dtype="float32").ravel() for name in names}
    long = pd.DataFrame(data, index=index).reset_index().replace([np.inf, -np.inf], np.nan)
    return long[first.to_numpy().ravel()].reset_index(drop=True)
