"""Straddle trades built from option quotes: what is traded, what it pays, and what predicts it.

A straddle is a call and a put on the same stock with the same strike and
expiry. Its buyer gains if the stock moves far in either direction and loses
if it stays put, so it is a direct bet on how much a stock will move: the one
thing the earlier searches found to be predictable. Its price is the option
market's own forecast of that move.

Each trade here is entered at the quoted prices on the day of the quote and
held until the options expire. A buyer pays the asking price and a seller
receives the bid, so the cost of trading is in every number, measured from the
quotes and not assumed.
"""

import numpy as np
import pandas as pd

TARGET_DAYS = 30        # calendar days to expiry aimed for
MAX_LEG_SPREAD = 0.5    # a leg quoted wider than half its own price is not a tradable quote
MAX_DELTA_GAP = 0.25    # how far from "equally likely to finish either side" the chosen strike may be
MAX_IV_RATIO = 1.5      # a second volatility reading this far from the first is a bad quote, not information
FORECAST_DAYS = 21      # trading days of movement the forecast looks ahead: about one month
MIN_TRADES = 20         # a month needs this many straddles before stocks are compared
SHARE = 0.2             # the fifth of stocks at each end of the ranking
YEAR = 252
SAME_SCALE = 0.02       # implied price within 2% of the close: the stock has not split since
# A record day was not taken at the close if its quotes both sit loosely around the closes and
# lag the day's moves. Scatter alone also flags merely volatile days; the lag is the tell.
MAX_DAY_SCATTER = 0.004
MIN_DAY_SLOPE = -0.15
TIMING_BAND = 0.10      # wide enough to keep a mistimed day's big movers, narrow enough to leave splits out
MIN_TIMING_STOCKS = 10
VOL_FEATURES = ["rv5", "rv21", "rv63", "rv252", "market_rv21"]


def _tradable(bid, ask):
    """A quote someone could really trade on: there is a bid, and the gap is not most of the price."""
    return (bid > 0) & ((ask - bid) <= MAX_LEG_SPREAD * (bid + ask) / 2)


def pick_straddles(quotes):
    """One straddle per (quote day, stock): the expiry closest to 30 days out and the strike
    at which the call and put are closest to balancing each other.

    Returns one row per straddle with what it costs to buy (`ask`), what is
    received for selling it (`bid`), their midpoint, the implied volatility
    (`iv`), a second reading of it from the same expiry's other strikes
    (`iv_other`), and `parity`: the strike plus the call minus the put, which
    is close to the stock's price that day in the dollars of that day.
    """
    quotes = quotes[_tradable(quotes["bid"], quotes["ask"])]
    calls = quotes[quotes["call_put"] == "Call"]
    puts = quotes[quotes["call_put"] == "Put"]
    keys = ["date", "Ticker", "expiration", "strike"]
    both = calls.merge(puts, on=keys, suffixes=("_call", "_put"))
    both = both.assign(
        days_out=(both["expiration"] - both["date"]).dt.days,
        delta_gap=(both["delta_call"] + both["delta_put"]).abs(),
    )
    both = both[both["delta_gap"] <= MAX_DELTA_GAP]
    both = both.assign(off_target=(both["days_out"] - TARGET_DAYS).abs())
    best = both.sort_values(["date", "Ticker", "off_target", "delta_gap", "strike"]).groupby(["date", "Ticker"]).head(1)
    iv = (best["vol_call"] + best["vol_put"]) / 2

    # A second reading of the same stock's implied volatility: the middle one of the other
    # tradable quotes at the same expiry. Dropped if it disagrees wildly with the first.
    chosen = best[keys].assign(chosen=True)
    others = quotes.merge(chosen, on=keys, how="left")
    others = others[others["chosen"].isna()].groupby(["date", "Ticker", "expiration"])["vol"].median().rename("iv_other")
    best = best.merge(others.reset_index(), on=["date", "Ticker", "expiration"], how="left")
    iv = iv.to_numpy()
    ratio = best["iv_other"].to_numpy() / iv
    iv_other = np.where((ratio <= MAX_IV_RATIO) & (ratio >= 1 / MAX_IV_RATIO), best["iv_other"].to_numpy(), np.nan)

    bid, ask = best["bid_call"] + best["bid_put"], best["ask_call"] + best["ask_put"]
    mid = (bid + ask) / 2
    call_mid = (best["bid_call"] + best["ask_call"]) / 2
    put_mid = (best["bid_put"] + best["ask_put"]) / 2
    return pd.DataFrame({
        "date": best["date"], "Ticker": best["Ticker"], "expiration": best["expiration"], "strike": best["strike"],
        "days_out": best["days_out"], "bid": bid, "ask": ask, "mid": mid, "spread": (ask - bid) / mid,
        "iv": iv, "iv_other": iv_other,
        "parity": best["strike"] + call_mid - put_mid,
    }).reset_index(drop=True)


def _last_day_on_or_before(days, dates):
    """Position in `days` of the last trading day on or before each date; -1 if there is none."""
    return days.searchsorted(pd.DatetimeIndex(dates), side="right") - 1


def add_outcomes(straddles, close):
    """Add each straddle's entry day, its payoff at expiry and the return to its buyer and seller.

    `close` is a Date x Ticker frame of closing prices adjusted for splits
    only. The quotes of a record day are taken to be those of the last close
    on or before it (the database records Friday's prices on a Saturday in its
    first year, and sometimes records on a market holiday). A straddle whose
    expiry is after the last price, or whose stock has no price, is dropped.

    The payoff needs the stock's price in the dollars of the entry day, to
    set against the strike. Where the stock has not split since, that is
    simply the close. Where it has, the close is in today's smaller dollars,
    so the price implied by the options is used instead, with the day's
    typical gap between implied price and close (interest, mostly) taken out.
    """
    days = close.index
    entry = _last_day_on_or_before(days, straddles["date"])
    # An expiry after the last known day has no outcome yet, even if earlier days are known.
    expiry_known = (straddles["expiration"] <= days[-1]).to_numpy()
    settle = _last_day_on_or_before(days, straddles["expiration"])
    ok = (entry >= 0) & expiry_known & (settle > entry) & straddles["Ticker"].isin(close.columns).to_numpy()
    out = straddles[ok].copy()
    entry, settle = entry[ok], settle[ok]

    column = close.columns.get_indexer(out["Ticker"])
    values = close.to_numpy()
    start, end = values[entry, column], values[settle, column]
    move = end / start - 1

    out["entry"] = days[entry]
    out["settle"] = days[settle]
    out["close_at_entry"] = start
    out["close_day_before"] = values[np.maximum(entry - 1, 0), column]  # only for checking the dates line up
    out["scale"] = out["parity"] / start
    same = (out["scale"] - 1).abs() < SAME_SCALE
    carry = out["scale"].where(same).groupby(out["date"]).transform("median").fillna(1.0)
    out["base"] = np.where(same, start, out["parity"] / carry)

    payoff = np.abs(out["base"].to_numpy() * (1 + move) - out["strike"].to_numpy())
    out["move"] = move
    out["payoff"] = payoff
    out["long_ret"] = payoff / out["ask"] - 1       # buy at the ask, collect the payoff
    out["short_ret"] = 1 - payoff / out["bid"]      # sell at the bid, pay the payoff
    out["mid_ret"] = payoff / out["mid"] - 1        # a buyer who could trade at the midpoint: no cost

    # How much the stock moved over the option's own life, as a variance per year counted the
    # way option prices count it: by calendar days to expiry. A fairly priced option's implied
    # variance then matches this on average, whatever its life.
    squared = np.log(close).diff() ** 2
    total = squared.fillna(0.0).cumsum().to_numpy()
    counted = squared.notna().cumsum().to_numpy()
    complete = (counted[settle, column] - counted[entry, column]) == (settle - entry)
    summed = total[settle, column] - total[entry, column]
    out["life_var"] = np.where(complete, summed * 365 / out["days_out"].to_numpy(), np.nan)
    return out.dropna(subset=["move"]).reset_index(drop=True)


def day_timing(trades):
    """For each record day: how loosely the prices implied by its quotes sit around that day's
    closes (`scatter`), and how much they lag that day's moves (`slope`).

    Quotes taken at the close imply prices a steady hair above or below the
    closes (interest and dividends). Quotes taken earlier in the day miss
    whatever each stock did afterwards, so their implied prices fall short of
    the close for stocks that rose and overshoot it for stocks that fell: a
    negative slope against the day's move. Stocks that have split since are
    left out. Uses the entry close and the close before it, no outcome.
    """
    near = np.log(trades["scale"]).abs() < TIMING_BAND
    gap = np.log(trades["scale"]).where(near)
    gap = gap - gap.groupby(trades["date"]).transform("median")
    day_ret = np.log(trades["close_at_entry"] / trades["close_day_before"]).where(near)
    rows = {}
    for date, part in pd.DataFrame({"date": trades["date"], "gap": gap, "ret": day_ret}).dropna().groupby("date"):
        x = part["ret"] - part["ret"].mean()
        enough = len(part) >= MIN_TIMING_STOCKS and (x * x).sum() > 0
        slope = float((x * part["gap"]).sum() / (x * x).sum()) if enough else float("nan")
        rows[date] = {"scatter": float(part["gap"].abs().median() * 1.4826), "slope": slope}
    return pd.DataFrame.from_dict(rows, orient="index", columns=["scatter", "slope"]).sort_index()


def off_close_days(trades):
    """Record days whose quotes were evidently not taken at the close, or cannot be checked."""
    timing = day_timing(trades)
    checked = set(timing.index)
    unchecked = [day for day in trades["date"].unique() if day not in checked]
    loose = timing.index[((timing["scatter"] > MAX_DAY_SCATTER) & (timing["slope"] < MIN_DAY_SLOPE))
                         | timing["slope"].isna()]
    return pd.DatetimeIndex(sorted(set(loose) | set(unchecked)))


def realized_vol(close, window):
    """Annualised volatility of daily returns over the last `window` trading days, known at each close."""
    returns = np.log(close).diff()
    return returns.rolling(window).std() * np.sqrt(YEAR)


def vol_features(close):
    """{name: Date x Ticker frame} of what is known at each close about how much a stock has been moving."""
    f = {f"rv{w}": realized_vol(close, w) for w in (5, 21, 63, 252)}
    market = f["rv21"].median(axis=1)
    f["market_rv21"] = pd.DataFrame(np.repeat(market.to_numpy()[:, None], close.shape[1], axis=1),
                                    index=close.index, columns=close.columns)
    return f


def future_vol(close, horizon=FORECAST_DAYS):
    """Annualised volatility over the NEXT `horizon` trading days. Row t looks at days t+1 .. t+horizon."""
    return realized_vol(close, horizon).shift(-horizon)


def _design(frames, rows, columns):
    """Log features for the given (row, column) positions, with a constant; and which rows are complete."""
    X = np.column_stack([np.log(frames[name].to_numpy()[rows, columns]) for name in VOL_FEATURES])
    good = np.isfinite(X).all(axis=1)
    return np.column_stack([np.ones(len(X)), X]), good


def forecast_vol(close, entries, step=5):
    """Forecast each entry's volatility over the next month from past price moves alone.

    `entries` has columns `entry` (a trading day) and `Ticker`. For the
    entries of each calendar year a straight-line model of log volatility is
    fitted on every stock, on every fifth day, using only days whose
    following month had fully ended before that year began.
    """
    frames = vol_features(close)
    target = np.log(future_vol(close).to_numpy())
    days = close.index
    row = days.get_indexer(entries["entry"])
    column = close.columns.get_indexer(entries["Ticker"])
    forecast = np.full(len(entries), np.nan)

    for year in sorted(set(entries["entry"].dt.year)):
        mine = (entries["entry"].dt.year == year).to_numpy() & (row >= 0) & (column >= 0)
        first = days.searchsorted(pd.Timestamp(year=year, month=1, day=1))
        last_train = first - FORECAST_DAYS - 1  # its following month ends on the last day before the year
        if last_train < YEAR or not mine.any():
            continue
        train_rows = np.arange(0, last_train + 1, step)
        r, c = np.meshgrid(train_rows, np.arange(close.shape[1]), indexing="ij")
        r, c = r.ravel(), c.ravel()
        X, good = _design(frames, r, c)
        y = target[r, c]
        good &= np.isfinite(y)
        if good.sum() < 1000:
            continue
        beta, *_ = np.linalg.lstsq(X[good], y[good], rcond=None)

        Xe, ok = _design(frames, row[mine], column[mine])
        values = np.full(mine.sum(), np.nan)
        values[ok] = np.exp(Xe[ok] @ beta)
        forecast[mine] = values
    return forecast


def add_signals(trades, close):
    """Add what was known at each entry: recent volatility, the forecast, and each minus the implied one.

    A positive gap says the stock is expected to move more than its options
    are priced for, which argues for buying the straddle; a negative gap, for
    selling it.
    """
    out = trades.copy()
    days = close.index
    row = days.get_indexer(out["entry"])
    column = close.columns.get_indexer(out["Ticker"])
    out["hv21"] = realized_vol(close, 21).to_numpy()[row, column]
    out["forecast"] = forecast_vol(close, out[["entry", "Ticker"]])
    out["hv_iv"] = out["hv21"] - out["iv"]
    out["model_iv"] = out["forecast"] - out["iv"]

    # Outcomes, not signals. `var_gap` asks how much more the stock moved over the option's
    # own life than the option implied. Three choices keep it from flattering a signal:
    #  - it is in variance, which is what an option fairly priced on average matches; in
    #    volatility a stock with one big scheduled day (earnings) looks overpriced when it is not;
    #  - it runs over the option's own life, not a fixed month, for the same reason;
    #  - the implied figure comes from other strikes than the one the signals used. With the
    #    same reading on both sides, any error in it would raise "forecast minus implied" and
    #    "moved minus implied" together and so look like foresight.
    out["var_gap"] = out["life_var"] - out["iv_other"] ** 2
    out["future_rv"] = future_vol(close).to_numpy()[row, column]  # only for checking the data
    return out


def monthly_returns(trades, signal=None):
    """Return of each strategy for each entry month, at the quoted prices.

    With no signal: sell every straddle (`sell_all`), and for comparison the
    same trade from the buyer's side at the midpoint (`mid_all`). With a
    signal: buy the fifth of straddles with the highest value (`long_leg`),
    sell the fifth with the lowest (`short_leg`), and both together
    (`long_short`); `long_short_mid` is the same pair traded at midpoints,
    which shows what the bid-ask gap costs. `info` involves no trade: it is
    how much more the top fifth went on to move than its options implied,
    compared with the bottom fifth, in variance. Months with fewer than
    MIN_TRADES straddles are left out.
    """
    rows = {}
    for date, day in trades.groupby("date"):
        if signal is None:
            if len(day) >= MIN_TRADES:
                rows[date] = {"sell_all": day["short_ret"].mean(), "mid_all": day["mid_ret"].mean(), "n": len(day)}
            continue
        day = day.dropna(subset=[signal])
        if len(day) < MIN_TRADES:
            continue
        rank = day[signal].rank(pct=True)
        from_top = (-day[signal]).rank(pct=True)
        top, bottom = day[from_top <= SHARE], day[rank <= SHARE]
        rows[date] = {
            "long_leg": top["long_ret"].mean(), "short_leg": bottom["short_ret"].mean(),
            "long_short": top["long_ret"].mean() + bottom["short_ret"].mean(),
            "long_short_mid": top["mid_ret"].mean() - bottom["mid_ret"].mean(),
            "info": top["var_gap"].mean() - bottom["var_gap"].mean(),
            "n": len(day),
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def _studentised(x, lags):
    """Mean over its standard error, allowing neighbouring months to be related."""
    n = len(x)
    d = x - x.mean()
    var = d @ d / (n - 1)
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / (n - 1)
    return x.mean() / np.sqrt(var / n) if var > 0 else np.nan


def monthly_t(series, lags=1):
    """(mean, t-statistic, number of months) of a monthly series. One lag covers trades that
    last a little over a month."""
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 12:
        return float("nan"), float("nan"), n
    return float(x.mean()), float(_studentised(x, lags)), n


def bootstrap_p(series, lags=1, block=3, draws=4000, seed=0):
    """How often chance alone gives a t-statistic at least as far from zero as the one seen.

    Option returns are lopsided: a seller collects small gains for months and
    then loses several months' worth at once. A t-statistic read off the
    usual bell curve is too easily impressed by such a series. This redraws
    the months in blocks of three, around a true average of zero, and counts.
    """
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 12:
        return float("nan")
    seen = _studentised(x, lags)
    if np.isnan(seen):
        return float("nan")
    centred = x - x.mean()
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, -(-n // block)))
    index = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    samples = centred[index.reshape(draws, -1)[:, :n]]
    stats = np.array([_studentised(sample, lags) for sample in samples])
    stats = stats[~np.isnan(stats)]
    return float((np.abs(stats) >= abs(seen)).mean()) if len(stats) else float("nan")
