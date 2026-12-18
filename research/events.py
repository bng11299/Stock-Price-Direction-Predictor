"""Features, targets and scoring for the earnings-announcement experiments.

An "event" is one stock on its reaction day: the first trading day whose
close comes after an earnings announcement. Every feature on an event row is
known at that close. The question asked is what the stock does afterwards.

Returns here are measured against the median stock of the same day, so that a
day when everything rises does not count as a correct "up" call.
"""

import numpy as np
import pandas as pd

from research.evaluate import MODELS
from research.universe import CONTEXT

HORIZONS = [1, 5, 20, 60]

# Known at the close of the reaction day.
EVENT = ["ear", "ear_z", "ear_gap", "ear_intra", "ear_volume", "runup_20", "prev_ear"]
# Known at the close of any day; used to give the every-day model earnings context.
EVENT_CONTEXT = ["event_today", "days_since_event", "last_ear", "last_ear_z"]

BIG_SURPRISE_Z = 2.0
MAX_DAYS_SINCE = 80


def label_col(horizon):
    return f"y_x{horizon}"


def return_col(horizon):
    return f"x_fwd{horizon}"


def event_frames(wide, events):
    """Build {name: Date x Ticker frame} of event features and targets.

    `events` needs columns Ticker and Date (the reaction day). Rows for
    tickers or days that are not in the price data are ignored.
    """
    stocks = [c for c in wide["Close"].columns if c not in CONTEXT]
    O, C, V = (wide[f][stocks] for f in ["Open", "Close", "Volume"])
    V = V.where(V > 0)
    days = C.index

    known = events[events["Ticker"].isin(stocks) & events["Date"].isin(days)]
    marks = np.zeros((len(days), len(stocks)), dtype=bool)
    marks[days.get_indexer(known["Date"]), pd.Index(stocks).get_indexer(known["Ticker"])] = True
    flag = pd.DataFrame(marks, index=days, columns=stocks) & C.notna()

    def excess(frame):
        return frame.sub(frame.median(axis=1), axis=0)

    ret = C.pct_change(fill_method=None)
    ex = excess(ret)

    f = {"is_event": flag}
    ear = ex.where(flag)
    typical = ex.rolling(60).std().shift(1)  # from the 60 days before the reaction day
    f["ear"] = ear
    f["ear_z"] = ear / typical
    f["ear_gap"] = excess(O / C.shift(1) - 1).where(flag)
    f["ear_intra"] = excess(C / O - 1).where(flag)
    f["ear_volume"] = (V / V.rolling(20).mean().shift(1)).where(flag)
    f["runup_20"] = ex.rolling(20).sum().shift(1).where(flag)
    f["prev_ear"] = ear.ffill().shift(1).where(flag)

    # --- context for every day: how long since the last announcement, and how it went
    position = pd.DataFrame(np.arange(len(days))[:, None].repeat(len(stocks), axis=1), index=days, columns=stocks)
    since = position - position.where(flag).ffill()
    f["event_today"] = flag.astype(float)
    f["days_since_event"] = since.clip(upper=MAX_DAYS_SINCE)
    f["last_ear"] = ear.ffill()
    f["last_ear_z"] = f["ear_z"].ffill()

    f.update(outcome_frames(C))
    return f


def outcome_frames(close, horizons=HORIZONS):
    """{name: Date x Ticker frame}: does each stock beat the median stock over the next k days."""
    f = {}
    for k in horizons:
        fwd = close.shift(-k) / close - 1
        x = fwd.sub(fwd.median(axis=1), axis=0)
        f[return_col(k)] = x
        f[label_col(k)] = (x > 0).astype(float).where(fwd.notna())
    return f


def _long(frames, names):
    first = frames[names[0]]
    index = pd.MultiIndex.from_product([first.index, first.columns], names=["Date", "Ticker"])
    data = {name: frames[name].to_numpy(dtype="float32").ravel() for name in names}
    return pd.DataFrame(data, index=index).reset_index().replace([np.inf, -np.inf], np.nan)


def event_table(panel, frames):
    """One row per event: its event features and outcomes plus the panel's features for that day."""
    names = EVENT + EVENT_CONTEXT + [c for k in HORIZONS for c in (label_col(k), return_col(k))]
    long = _long(frames, names)
    long = long[frames["is_event"].to_numpy().ravel()]
    return long.merge(panel, on=["Date", "Ticker"], how="inner").sort_values(["Date", "Ticker"]).reset_index(drop=True)


def with_event_context(panel, frames):
    """The every-day panel with the earnings context columns added."""
    return panel.merge(_long(frames, EVENT_CONTEXT), on=["Date", "Ticker"], how="left")


def _training_cutoff(days, first_test_day, horizon):
    """Last index (exclusive) of days whose `horizon`-day outcome is known before `first_test_day`."""
    before = days[days < first_test_day]
    return before[-horizon] if len(before) > horizon else None


def rule_predictions(table, horizon, years, days, min_z=None, signal="ear"):
    """Predict "beats the median stock" whenever the `signal` column is positive.

    With the default signal that means: a stock keeps going the way it went
    on its reaction day. Nothing is fitted. `base` is the more common outcome
    among earlier rows, found the same walk-forward way as for the fitted
    models.
    """
    label = label_col(horizon)
    data = table.dropna(subset=[label, signal])
    if min_z is not None:
        data = data[data["ear_z"].abs() >= min_z]
    days = pd.DatetimeIndex(days)

    parts = []
    for year in years:
        test = data[data["Date"].dt.year == year]
        if test.empty:
            continue
        cutoff = _training_cutoff(days, test["Date"].min(), horizon)
        earlier = data[data["Date"] < cutoff] if cutoff is not None else data.iloc[0:0]
        base = int(earlier[label].mean() >= 0.5) if len(earlier) else 1
        parts.append(pd.DataFrame({
            "Date": test["Date"].to_numpy(), "Ticker": test["Ticker"].to_numpy(),
            "y": test[label].to_numpy(dtype=int), "p": (test[signal] > 0).to_numpy(dtype=float),
            "base": base, "x": test[return_col(horizon)].to_numpy(),
        }))
    return pd.concat(parts, ignore_index=True)


def event_walk_forward(table, horizon, features, model, years, days, signal="ear"):
    """Fit on earlier events, predict each test year's events.

    Training stops `horizon` trading days before the first announcement of
    the test year (counted on the full trading calendar `days`, not on event
    days), so every training outcome is known before the first prediction.
    Rows without a value in the `signal` column are left out.
    """
    label = label_col(horizon)
    data = table.dropna(subset=[label, signal])
    days = pd.DatetimeIndex(days)
    fit_predict = MODELS[model]

    parts = []
    for year in years:
        test = data[data["Date"].dt.year == year]
        if test.empty:
            continue
        cutoff = _training_cutoff(days, test["Date"].min(), horizon)
        if cutoff is None:
            continue
        train = data[data["Date"] < cutoff]
        if train[label].nunique() < 2:
            continue
        p = fit_predict(
            train[features].to_numpy(dtype=np.float32), train[label].to_numpy(dtype=int),
            test[features].to_numpy(dtype=np.float32),
        )
        parts.append(pd.DataFrame({
            "Date": test["Date"].to_numpy(), "Ticker": test["Ticker"].to_numpy(),
            "y": test[label].to_numpy(dtype=int), "p": p,
            "base": int(train[label].mean() >= 0.5), "x": test[return_col(horizon)].to_numpy(),
        }))
    return pd.concat(parts, ignore_index=True)


def event_t(values, dates, days, lags):
    """t-statistic of the mean of one value per event.

    Events on the same day are added together, and days up to `lags` apart
    are allowed to be related (their outcome windows overlap), so that a busy
    earnings week does not count as hundreds of independent observations.
    """
    values = np.asarray(values, dtype=float)
    ok = ~np.isnan(values)
    values, dates = values[ok], pd.DatetimeIndex(np.asarray(dates)[ok])
    n = len(values)
    if n < 30:
        return float("nan")
    mean = values.mean()

    days = pd.DatetimeIndex(days)
    span = days[(days >= dates.min()) & (days <= dates.max())]
    resid = pd.Series(values - mean).groupby(dates.to_numpy()).sum().reindex(span, fill_value=0.0).to_numpy()
    var = resid @ resid
    for k in range(1, min(lags, len(resid) - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (resid[k:] @ resid[:-k])
    if var <= 0:
        return float("nan")
    return float(mean / (np.sqrt(var) / n))


def event_score(pred, horizon, days):
    """Summarise event predictions.

    edge    accuracy minus the accuracy of always guessing the outcome that
            was more common among earlier events
    ret     average return over the holding period, measured against the
            median stock, from following the prediction (buy when it says
            "beats", sell when it says "lags"), in basis points, before costs
    """
    # Outcome windows of announcements up to `horizon` days apart overlap. The
    # weights used inside event_t fade with distance, so allowing twice the
    # horizon is what it takes to count most of that overlap.
    lags = max(2 * horizon, 5)
    call = pred["p"] > 0.5
    correct = call.astype(int) == pred["y"]
    base_correct = pred["base"] == pred["y"]
    signed = np.where(call, 1.0, -1.0) * pred["x"].to_numpy()
    return {
        "n": len(pred),
        "days": pred["Date"].nunique(),
        "accuracy": float(correct.mean()),
        "baseline": float(base_correct.mean()),
        "edge": float(correct.mean() - base_correct.mean()),
        "edge_t": event_t(correct.astype(float) - base_correct.astype(float), pred["Date"], days, lags),
        "ret_bps": float(np.nanmean(signed) * 1e4),
        "ret_t": event_t(signed, pred["Date"], days, lags),
    }
