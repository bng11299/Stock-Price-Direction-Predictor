"""Search 6: news as a credibility filter on search 1's price model.

A price prediction is made at the close of day t for the return to the next close.
This module marks, for each (day, stock), what news was known at that moment, and
builds the six pre-registered candidates (research/NEWS_FILTER.md) from the model's
walk-forward predictions.

Markers, all Date x Ticker boolean frames on the price calendar:
  news_known   a headline assigned to day t: dated on the previous trading day or on the
               calendar days after it, before day t (research.news.assign_news_days), so
               known before day t opened; nothing dated day t is used
  earn_known   an earnings reaction on day t or t+1 (t+1: release dates are scheduled)
  news_window  DIAGNOSTIC, USES THE FUTURE: a headline dated day t or t+1 (assigned to
               day t+1 or t+2) or an earnings reaction on day t+1
  covered      the stock had headlines on >= MIN_NEWS_DAYS days in the previous calendar year
"""

import numpy as np
import pandas as pd

from research.evaluate import newey_west_t, score

MIN_NEWS_DAYS = 20
TAIL_DAYS = 2  # the last days of a loaded period, whose window runs past the data, are dropped


def earnings_frame(events, days, stocks):
    """True on each stock's earnings reaction day (events need a `Date` column)."""
    out = pd.DataFrame(False, index=days, columns=stocks)
    ev = events[events["Ticker"].isin(stocks) & events["Date"].isin(days)]
    for t, d in zip(ev["Ticker"], ev["Date"], strict=True):
        out.loc[d, t] = True
    return out


def coverage(has_news):
    """Covered in year Y if the stock had headlines on MIN_NEWS_DAYS days in year Y-1."""
    counts = has_news.groupby(has_news.index.year).sum()
    prev = counts.shift(1)  # row Y holds year Y-1's count
    covered_by_year = prev >= MIN_NEWS_DAYS
    years = has_news.index.year
    out = covered_by_year.reindex(years)
    out.index = has_news.index
    return out.fillna(False).astype(bool)


def markers(has_news, earnings):
    has_news = has_news.fillna(False).astype(bool)
    earnings = earnings.reindex_like(has_news).fillna(False).astype(bool)
    nxt = earnings.shift(-1, fill_value=False)
    return {
        "news_known": has_news,
        "earn_known": earnings | nxt,
        "news_window": has_news.shift(-1, fill_value=False) | has_news.shift(-2, fill_value=False) | nxt,
        "covered": coverage(has_news),
    }


def lookup(frame, pred):
    """Values of a Date x Ticker frame at each prediction's (Date, Ticker)."""
    rows = frame.index.get_indexer(pred["Date"])
    cols = frame.columns.get_indexer(pred["Ticker"])
    ok = (rows >= 0) & (cols >= 0)
    out = np.full(len(pred), np.nan)
    out[ok] = frame.to_numpy(dtype=float)[rows[ok], cols[ok]]
    return out


def attach(pred, marks, tone_x, last_day):
    """Add marker columns and the headline tone to predictions; drop the tail days."""
    pred = pred[pred["Date"] <= last_day].copy()
    for name, frame in marks.items():
        pred[name] = lookup(frame, pred) == 1.0
    pred["tone_x"] = lookup(tone_x, pred)
    return pred


def daily_edge(pred):
    correct = ((pred["p"] > 0.5).astype(int) == pred["y"]).astype(float)
    base = (pred["base"] == pred["y"]).astype(float)
    return (correct - base).groupby(pred["Date"]).mean()


def lift(kept, reference):
    """Daily edge of the kept rows minus the daily edge of the reference rows, on days
    both have, with its Newey-West t."""
    a, b = daily_edge(kept), daily_edge(reference)
    d = (a - b).dropna()
    return float(d.mean()), newey_west_t(d, 5)


def candidates(pred_xs, pred_up):
    """{name: (kept rows, reference rows)} for C2-C6. Both prediction tables must come
    from `attach`. Reference = the unfiltered model on the same stocks."""
    cov = pred_xs[pred_xs["covered"]]
    quiet = ~cov["news_known"] & ~cov["earn_known"]
    out = {"C2": (cov[quiet], cov)}
    out["C3"] = (pred_xs[~pred_xs["earn_known"]], pred_xs)

    switch = cov.copy()
    use_tone = switch["news_known"] & switch["tone_x"].notna() & (switch["tone_x"] != 0)
    switch.loc[use_tone, "p"] = (switch.loc[use_tone, "tone_x"] > 0).astype(float)
    out["C4"] = (switch, cov)

    tone = cov["tone_x"]
    disagree = cov["news_known"] & tone.notna() & (tone != 0) & (cov["p"] != 0.5) & (
        (tone > 0) != (cov["p"] > 0.5))
    out["C5"] = (cov[~disagree], cov)

    cov_up = pred_up[pred_up["covered"]]
    out["C6"] = (cov_up[~cov_up["news_known"] & ~cov_up["earn_known"]], cov_up)
    return out


def lift_within(kept, reference):
    """Lift after removing each stock's own average edge (measured on the reference
    rows), so that a filter cannot gain just by keeping more predictable stocks."""
    def row_edge(pred):
        return ((pred["p"] > 0.5).astype(int) == pred["y"]).astype(float) - (pred["base"] == pred["y"]).astype(float)
    stock_mean = row_edge(reference).groupby(reference["Ticker"]).mean()
    def daily(pred):
        e = row_edge(pred) - pred["Ticker"].map(stock_mean).fillna(0.0)
        return e.groupby(pred["Date"]).mean()
    d = (daily(kept) - daily(reference)).dropna()
    return float(d.mean()), newey_west_t(d, 5)


def score_candidate(kept, reference):
    s = score(kept, 1)
    lift_mean, lift_t = lift(kept, reference)
    within, within_t = lift_within(kept, reference)
    return {**s, "kept_share": len(kept) / max(len(reference), 1), "lift": lift_mean, "lift_t": lift_t,
            "lift_within": within, "lift_within_t": within_t, "y_share": float(kept["y"].mean())}


def diagnostic(pred_xs):
    """C1: edge on covered rows without window news minus edge on rows with it."""
    cov = pred_xs[pred_xs["covered"]]
    quiet, busy = cov[~cov["news_window"]], cov[cov["news_window"]]
    d_mean, d_t = lift(quiet, busy)
    return {"quiet_edge": score(quiet, 1)["edge"], "news_edge": score(busy, 1)["edge"],
            "quiet_share": len(quiet) / max(len(cov), 1), "difference": d_mean, "difference_t": d_t,
            "n": len(cov)}


def shuffle_outcomes(pred, seed=0):
    """Fake market: outcomes shuffled among the stocks of each day."""
    rng = np.random.default_rng(seed)
    out = pred.copy()
    out["y"] = out.groupby("Date")["y"].transform(lambda s: rng.permutation(s.to_numpy()))
    return out
