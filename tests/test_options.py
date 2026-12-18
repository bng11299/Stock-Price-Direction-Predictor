import functools
import http.client
import http.server
import io
import json
import math
import threading
import urllib.error

import numpy as np
import pandas as pd
import pytest

from research import options, options_data, run_options
from research.options import (
    FORECAST_DAYS,
    MAX_DAY_SCATTER,
    MIN_DAY_SLOPE,
    MIN_TRADES,
    add_outcomes,
    add_signals,
    bootstrap_p,
    day_timing,
    forecast_vol,
    future_vol,
    monthly_returns,
    monthly_t,
    off_close_days,
    pick_straddles,
    realized_vol,
)
from research.options_data import (
    download,
    download_spot,
    fetch_day,
    first_record_day,
    load_quotes,
    load_spot,
    months,
    parse_quotes,
    quotes_sql,
    run_query,
)
from research.run_options import (
    CANDIDATES,
    REFERENCE,
    check_options_look_real,
    is_confirmed,
    select,
)

STOCKS = [f"S{i:02d}" for i in range(40)]
HALF_SPREAD = 0.02
FIXTURE_MONTHS = [str(p) for p in pd.period_range("2016-01", "2021-11", freq="M")]


def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def option_price(spot, strike, vol, years, call):
    """Black-Scholes with no interest or dividends: enough to make quotes that hang together."""
    d1 = (math.log(spot / strike) + 0.5 * vol * vol * years) / (vol * math.sqrt(years))
    d2 = d1 - vol * math.sqrt(years)
    if call:
        return spot * norm_cdf(d1) - strike * norm_cdf(d2), norm_cdf(d1)
    return strike * norm_cdf(-d2) - spot * norm_cdf(-d1), norm_cdf(d1) - 1


@functools.cache
def make_market(seed=0, underreaction=0.0, iv_noise=0.03, announce=1.0, mixed_lives=False, off_close=(),
                flip_after=None):
    """Made-up stocks whose volatility wanders, and month-start option quotes on them.

    Each option is priced on the variance its stock really goes on to have over the
    option's own life, times an error of its own (`iv_noise`): fairly. With
    `underreaction` prices lean toward the stock's long-run volatility instead, so
    options on stocks that have just become jumpy are too cheap. After `flip_after`
    prices lean half way toward the stock's last month of movement, which a signal
    built on that movement reads the wrong way round. `announce` makes one day a quarter per stock that much
    jumpier (a scheduled announcement, priced in). `mixed_lives` offers each stock one
    expiry a month, of 19, 30 or 45 days. Months listed in `off_close` (by position)
    are quoted half way through the day instead of at the close.
    Shared between tests: do not change the result in place.
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-01-01", "2021-12-31")
    n, m = len(days), len(STOCKS)
    base = rng.uniform(0.15, 0.45, m)
    regime = np.repeat(np.exp(rng.normal(0, 0.35, (n // 42 + 1, m))), 42, axis=0)[:n]
    jump = np.ones((n, m))
    if announce != 1.0:
        for s in range(m):
            jump[(s * 7) % 63 :: 63, s] = announce
    daily_sd = base * regime * jump / math.sqrt(252)
    returns = daily_sd * rng.normal(0, 1, (n, m))
    close = pd.DataFrame(100 * np.exp(np.cumsum(returns, axis=0)), index=days, columns=STOCKS)
    cum_var = np.cumsum(daily_sd ** 2, axis=0)

    rows = []
    for k, month in enumerate(FIXTURE_MONTHS):
        day = days[days >= pd.Period(month).start_time][0]
        t = days.get_loc(day)
        flipped = flip_after is not None and day > pd.Timestamp(flip_after)
        for s, stock in enumerate(STOCKS):
            spot = close.iloc[t, s]
            if k in off_close:
                spot = close.iloc[t - 1, s] * math.exp(0.5 * returns[t, s])
            step = max(round(spot * 0.02, 2), 0.5)
            atm = round(spot / step) * step
            lives = [int(rng.choice([19, 30, 45]))] if mixed_lives else [30, 44]
            for life in lives:
                expiry = day + pd.Timedelta(days=life)
                settle = min(days.searchsorted(expiry, side="right") - 1, n - 1)
                fair = math.sqrt((cum_var[settle, s] - cum_var[t, s]) * 365 / life)
                if flipped:   # half way toward last month's movement: overpriced exactly where it was high
                    lean = math.sqrt(fair * returns[t - 20 : t + 1, s].std(ddof=1) * math.sqrt(252))
                else:
                    lean = fair ** (1 - underreaction) * base[s] ** underreaction
                for strike in (atm - step, atm, atm + step):
                    for call in (True, False):
                        iv = float(lean * math.exp(rng.normal(0, iv_noise)))
                        price, delta = option_price(spot, strike, iv, life / 365, call)
                        rows.append((day, stock, expiry, strike, "Call" if call else "Put",
                                     price * (1 - HALF_SPREAD), price * (1 + HALF_SPREAD), iv, delta))
    quotes = pd.DataFrame(rows, columns=options_data.COLUMNS)
    return close, quotes


def trades_from(close, quotes):
    return add_signals(add_outcomes(pick_straddles(quotes), close), close)


@pytest.fixture(scope="module")
def fair():
    close, quotes = make_market()
    return close, quotes, trades_from(close, quotes)


# --- choosing the straddle


def quote(day, stock, expiry, strike, side, bid, ask, vol=0.3, delta=None):
    delta = (0.5 if side == "Call" else -0.5) if delta is None else delta
    return (pd.Timestamp(day), stock, pd.Timestamp(expiry), strike, side, bid, ask, vol, delta)


def frame(rows):
    return pd.DataFrame(rows, columns=options_data.COLUMNS)


def test_the_expiry_nearest_a_month_and_the_most_balanced_strike_are_chosen():
    quotes = frame([
        quote("2023-03-01", "AAA", "2023-03-20", 100, "Call", 3.0, 3.2), quote("2023-03-01", "AAA", "2023-03-20", 100, "Put", 2.9, 3.1),
        quote("2023-03-01", "AAA", "2023-03-31", 95, "Call", 7.0, 7.2, delta=0.70), quote("2023-03-01", "AAA", "2023-03-31", 95, "Put", 1.9, 2.1, delta=-0.30),
        quote("2023-03-01", "AAA", "2023-03-31", 100, "Call", 4.0, 4.2, 0.30, 0.52), quote("2023-03-01", "AAA", "2023-03-31", 100, "Put", 3.6, 3.8, 0.32, -0.48),
        quote("2023-03-01", "AAA", "2023-03-31", 105, "Call", 2.0, 2.2, delta=0.32), quote("2023-03-01", "AAA", "2023-03-31", 105, "Put", 6.5, 6.7, delta=-0.68),
    ])

    picked = pick_straddles(quotes)

    assert len(picked) == 1
    row = picked.iloc[0]
    assert row["expiration"] == pd.Timestamp("2023-03-31") and row["strike"] == 100 and row["days_out"] == 30
    assert row["bid"] == pytest.approx(7.6) and row["ask"] == pytest.approx(8.0) and row["mid"] == pytest.approx(7.8)
    assert row["spread"] == pytest.approx(0.4 / 7.8) and row["iv"] == pytest.approx(0.31)
    assert row["iv_other"] == pytest.approx(0.30)        # the four quotes at the other two strikes of that expiry
    assert row["parity"] == pytest.approx(100 + 4.1 - 3.7)


@pytest.mark.parametrize("legs", [
    [("Call", 4.0, 4.2, 0.5)],                                       # no put at all
    [("Call", 0.0, 4.2, 0.5), ("Put", 3.6, 3.8, -0.5)],              # nobody bidding for the call
    [("Call", 2.0, 6.0, 0.5), ("Put", 3.6, 3.8, -0.5)],              # the call quoted far too wide to trade
    [("Call", 4.0, 4.2, 0.5), ("Put", 2.0, 6.0, -0.5)],              # the put quoted far too wide to trade
    [("Call", 4.0, 4.2, 0.69), ("Put", 3.6, 3.8, -0.31)],            # nowhere near the money
])
def test_a_stock_without_a_tradable_balanced_pair_gets_no_straddle(legs):
    quotes = frame([quote("2023-03-01", "AAA", "2023-03-31", 100, side, bid, ask, delta=delta) for side, bid, ask, delta in legs])

    assert len(pick_straddles(quotes)) == 0


def test_the_second_reading_ignores_untradable_quotes_and_wild_values():
    pair = [quote("2023-03-01", "AAA", "2023-03-31", 100, "Call", 4.0, 4.2, 0.30, 0.52),
            quote("2023-03-01", "AAA", "2023-03-31", 100, "Put", 3.6, 3.8, 0.30, -0.48)]
    sound = quote("2023-03-01", "AAA", "2023-03-31", 105, "Call", 2.0, 2.2, 0.32, 0.35)
    no_bid = quote("2023-03-01", "AAA", "2023-03-31", 110, "Call", 0.0, 0.49, 1.79, 0.31)
    other_expiry = quote("2023-03-01", "AAA", "2023-04-14", 105, "Call", 3.0, 3.2, 0.90, 0.45)

    assert pick_straddles(frame([*pair, sound, no_bid, other_expiry])).iloc[0]["iv_other"] == pytest.approx(0.32)

    wild = quote("2023-03-01", "AAA", "2023-03-31", 105, "Put", 6.0, 6.4, 0.60, -0.65)
    within = quote("2023-03-01", "AAA", "2023-03-31", 95, "Put", 1.9, 2.1, 0.44, -0.33)
    assert np.isnan(pick_straddles(frame([*pair, wild])).iloc[0]["iv_other"])           # twice the first reading
    assert pick_straddles(frame([*pair, within])).iloc[0]["iv_other"] == pytest.approx(0.44)   # under 1.5 times it
    assert np.isnan(pick_straddles(frame(pair)).iloc[0]["iv_other"])                    # no other strike at all


def test_every_stock_gets_exactly_one_straddle_a_month(fair):
    _, quotes, _ = fair
    picked = pick_straddles(quotes)

    assert len(picked) == quotes["date"].nunique() * len(STOCKS)
    assert not picked.duplicated(["date", "Ticker"]).any()
    assert (picked["days_out"] == 30).all() and picked["spread"].between(0.039, 0.041).all()
    assert picked["iv_other"].notna().all() and not np.allclose(picked["iv"], picked["iv_other"])


# --- what a straddle pays


@pytest.fixture
def small_market():
    days = pd.bdate_range("2023-02-01", "2023-04-28").drop(pd.Timestamp("2023-04-07"))   # 7 April 2023: a holiday
    close = pd.DataFrame({"AAA": np.linspace(50, 62, len(days)), "BBB": 20.0, "CCC": 30.0}, index=days)
    common = {"bid": 14.0, "ask": 16.0, "mid": 15.0, "spread": 0.13, "iv": 0.3, "iv_other": 0.3}
    straddles = pd.DataFrame([
        # AAA has split four for one since: the closes are in today's dollars, the strike in then-dollars.
        {**common, "date": "2023-03-01", "Ticker": "AAA", "expiration": "2023-03-31", "strike": 200.0, "parity": 208.0, "days_out": 30},
        {**common, "date": "2023-03-01", "Ticker": "BBB", "expiration": "2023-03-31", "strike": 20.0, "parity": 20.1, "days_out": 30},
        {**common, "date": "2023-03-01", "Ticker": "CCC", "expiration": "2023-03-31", "strike": 30.0, "parity": 30.15, "days_out": 30},
        # A Saturday record, expiring on a holiday.
        {**common, "date": "2023-03-04", "Ticker": "AAA", "expiration": "2023-04-07", "strike": 210.0, "parity": 212.0, "days_out": 34},
    ]).astype({"date": "datetime64[ns]", "expiration": "datetime64[ns]"})
    return close, straddles


def test_a_straddle_pays_the_distance_between_the_final_price_and_the_strike(small_market):
    close, straddles = small_market
    out = add_outcomes(straddles, close).set_index(["date", "Ticker"])

    first = out.loc[(pd.Timestamp("2023-03-01"), "AAA")]
    move = close.loc["2023-03-31", "AAA"] / close.loc["2023-03-01", "AAA"] - 1
    assert first["entry"] == pd.Timestamp("2023-03-01") and first["settle"] == pd.Timestamp("2023-03-31")
    assert first["move"] == pytest.approx(move)
    # The price base is the options' own price, less the day's usual gap between that and the close (0.5% here).
    assert first["base"] == pytest.approx(208.0 / 1.005)
    assert first["payoff"] == pytest.approx(abs(208.0 / 1.005 * (1 + move) - 200.0))
    assert first["long_ret"] == pytest.approx(first["payoff"] / 16.0 - 1)
    assert first["short_ret"] == pytest.approx(1 - first["payoff"] / 14.0)
    assert first["mid_ret"] == pytest.approx(first["payoff"] / 15.0 - 1)
    assert first["close_day_before"] == close.loc["2023-02-28", "AAA"]

    flat = out.loc[(pd.Timestamp("2023-03-01"), "BBB")]
    assert flat["base"] == 20.0 and flat["payoff"] == 0.0 and flat["short_ret"] == 1.0   # unsplit: the close itself

    # A Saturday record carries Friday's prices; an expiry on a holiday settles on the last trading day before it.
    saturday = out.loc[(pd.Timestamp("2023-03-04"), "AAA")]
    assert saturday["entry"] == pd.Timestamp("2023-03-03") and saturday["settle"] == pd.Timestamp("2023-04-06")
    assert saturday["base"] == pytest.approx(212.0)   # no unsplit stock that day to measure the gap on


def test_how_much_a_stock_moved_over_the_options_life(small_market):
    close, straddles = small_market
    out = add_outcomes(straddles, close).set_index(["date", "Ticker"])

    steps = np.log(close["AAA"]).diff().loc["2023-03-02":"2023-03-31"]
    assert out.loc[(pd.Timestamp("2023-03-01"), "AAA"), "life_var"] == pytest.approx((steps ** 2).sum() * 365 / 30)
    assert out.loc[(pd.Timestamp("2023-03-01"), "BBB"), "life_var"] == 0.0

    gappy = close.copy()
    gappy.loc["2023-03-15", "AAA"] = np.nan
    again = add_outcomes(straddles, gappy).set_index(["date", "Ticker"])
    assert np.isnan(again.loc[(pd.Timestamp("2023-03-01"), "AAA"), "life_var"])     # a missing day: not measured
    assert again.loc[(pd.Timestamp("2023-03-01"), "AAA"), "payoff"] == pytest.approx(out.loc[(pd.Timestamp("2023-03-01"), "AAA"), "payoff"])


def test_a_straddle_whose_outcome_is_not_known_yet_is_dropped():
    days = pd.bdate_range("2023-02-01", "2023-03-31")
    close = pd.DataFrame({"AAA": 50.0}, index=days)
    base = {"Ticker": "AAA", "strike": 50.0, "bid": 1.0, "ask": 1.2, "mid": 1.1, "spread": 0.18, "iv": 0.3,
            "iv_other": 0.3, "parity": 50.0, "days_out": 29}
    straddles = pd.DataFrame([
        {**base, "date": pd.Timestamp("2023-03-01"), "expiration": pd.Timestamp("2023-03-30")},   # known
        {**base, "date": pd.Timestamp("2023-03-01"), "expiration": pd.Timestamp("2023-03-31")},   # expires on the last known day: known
        {**base, "date": pd.Timestamp("2023-03-15"), "expiration": pd.Timestamp("2023-04-14")},   # expires after it
        {**base, "date": pd.Timestamp("2023-01-15"), "expiration": pd.Timestamp("2023-02-14")},   # entered before the prices start
        {**base, "date": pd.Timestamp("2023-03-01"), "expiration": pd.Timestamp("2023-03-30"), "Ticker": "ZZZ"},
        {**base, "date": pd.Timestamp("2023-03-01"), "expiration": pd.Timestamp("2023-03-01")},   # expires the day it is bought
        {**base, "date": pd.Timestamp("2023-03-04"), "expiration": pd.Timestamp("2023-03-05")},   # Saturday to Sunday: no trading day between
    ])

    out = add_outcomes(straddles, close)

    assert list(out["expiration"]) == [pd.Timestamp("2023-03-30"), pd.Timestamp("2023-03-31")]

    gappy = close.copy()
    gappy.loc["2023-03-30", "AAA"] = np.nan                                                     # no price on the day it settles
    assert list(add_outcomes(straddles, gappy)["expiration"]) == [pd.Timestamp("2023-03-31")]


# --- telling quotes taken at the close from quotes taken earlier


def test_quotes_taken_at_the_close_are_kept_and_earlier_snapshots_found():
    close, quotes = make_market(off_close=(10, 40))
    trades = add_outcomes(pick_straddles(quotes), close)
    timing = day_timing(trades)
    late = [pd.Timestamp(pd.Period(FIXTURE_MONTHS[k]).start_time) for k in (10, 40)]
    flagged = list(off_close_days(trades))

    assert len(flagged) == 2 and all(abs((f - d).days) < 4 for f, d in zip(sorted(flagged), late))
    # At the close each leg's own small pricing error is all that separates the two prices.
    assert (timing.drop(flagged)["scatter"] < MAX_DAY_SCATTER).all() and (timing.drop(flagged)["slope"].abs() < 0.1).all()
    assert (timing.loc[flagged, "scatter"] > MAX_DAY_SCATTER).all()
    assert (timing.loc[flagged, "slope"] < MIN_DAY_SLOPE).all() and timing.loc[flagged, "slope"].between(-0.6, -0.4).all()


def test_a_volatile_day_is_not_mistaken_for_an_early_snapshot():
    """Quotes at the close scatter around the closes by a noise of their own; on a volatile day
    they scatter more, but they do not lag the day's move."""
    close, quotes = make_market()
    trades = add_outcomes(pick_straddles(quotes), close)
    noise = pd.Series(np.random.default_rng(4).normal(0, 0.012, len(trades)), index=trades.index)
    day_ret = np.log(trades["close_at_entry"] / trades["close_day_before"])
    # Take out whatever part of the noise happens to line up with the day's move: what is left is
    # scatter with no lag in it, as on a volatile day quoted at the close.
    for rows in trades.groupby("date").groups.values():
        x = day_ret[rows] - day_ret[rows].mean()
        noise[rows] -= x * (x * noise[rows]).sum() / (x * x).sum()
    noisy = trades.assign(scale=trades["scale"] * np.exp(noise))

    timing = day_timing(noisy)
    assert (timing["scatter"] > MAX_DAY_SCATTER).all()
    assert len(off_close_days(noisy)) == 0


def test_months_dated_a_day_late_are_all_found():
    close, quotes = make_market()
    late_months = quotes["date"].drop_duplicates().sample(frac=0.45, random_state=1)
    late = quotes["date"].isin(late_months)
    shifted = quotes.assign(date=quotes["date"].where(~late, quotes["date"] + pd.offsets.BDay(1)),
                            expiration=quotes["expiration"].where(~late, quotes["expiration"] + pd.offsets.BDay(1)))
    trades = add_outcomes(pick_straddles(shifted), close)

    assert set(off_close_days(trades)) == set(late_months + pd.offsets.BDay(1))


# --- what is known at entry


def test_signals_use_nothing_after_the_entry_day(fair):
    close, quotes, trades = fair
    cut = close.index.get_loc(pd.Timestamp("2019-06-03"))
    changed = close.copy()
    changed.iloc[cut + 1 :] *= np.random.default_rng(1).uniform(0.7, 1.4, changed.iloc[cut + 1 :].shape)
    again = trades_from(changed, quotes)

    known = ["hv21", "forecast", "hv_iv", "model_iv", "iv", "iv_other", "parity", "base", "bid", "ask"]
    before = trades[trades["entry"] <= close.index[cut]].reset_index(drop=True)
    pd.testing.assert_frame_equal(before[known], again[again["entry"] <= close.index[cut]].reset_index(drop=True)[known])
    assert len(before) > 1000 and before["forecast"].notna().all()
    # Sanity: outcomes and later signals did change, so the comparison above means something.
    later = trades["entry"] > close.index[cut + 30]
    assert not np.allclose(trades.loc[later, "hv21"], again.loc[later, "hv21"])
    month_before = (trades["entry"] <= close.index[cut]) & (trades["settle"] > close.index[cut])
    assert not np.allclose(trades.loc[month_before, "payoff"], again.loc[month_before, "payoff"])
    assert not np.allclose(trades.loc[month_before, "life_var"], again.loc[month_before, "life_var"])


def test_recent_and_future_volatility_match_their_definitions(fair):
    close, _, trades = fair
    row = trades.iloc[len(trades) // 2]
    t = close.index.get_loc(row["entry"])
    returns = np.log(close[row["Ticker"]]).diff()

    assert row["hv21"] == pytest.approx(returns.iloc[t - 20 : t + 1].std() * math.sqrt(252))
    assert row["future_rv"] == pytest.approx(returns.iloc[t + 1 : t + 1 + FORECAST_DAYS].std() * math.sqrt(252))
    assert row["hv_iv"] == pytest.approx(row["hv21"] - row["iv"])
    assert row["model_iv"] == pytest.approx(row["forecast"] - row["iv"])
    assert row["var_gap"] == pytest.approx(row["life_var"] - row["iv_other"] ** 2)
    assert future_vol(close).iloc[-FORECAST_DAYS:].isna().all().all()
    assert realized_vol(close, 21).iloc[:21].isna().all().all()


def test_the_forecast_is_fitted_only_on_months_that_had_ended(fair, monkeypatch):
    close, _, trades = fair
    entries = trades[trades["entry"].dt.year == 2019][["entry", "Ticker"]]
    fitted = {}
    real = np.linalg.lstsq

    def spy(X, y, rcond=None):
        fitted["rows"] = len(y)
        return real(X, y, rcond=rcond)

    monkeypatch.setattr(np.linalg, "lstsq", spy)
    forecast_vol(close, entries)

    first_2019 = close.index.searchsorted(pd.Timestamp("2019-01-01"))
    complete = [t for t in range(0, len(close), 5) if t + FORECAST_DAYS < first_2019 and t >= 252]
    assert fitted["rows"] == len(complete) * len(STOCKS)


def test_the_forecast_beats_last_months_volatility_at_predicting_the_next(fair):
    _, _, trades = fair
    known = trades.dropna(subset=["forecast", "future_rv"])

    naive = (np.log(known["hv21"]) - np.log(known["future_rv"])).abs().mean()
    fitted = (np.log(known["forecast"]) - np.log(known["future_rv"])).abs().mean()
    assert fitted < naive


# --- monthly returns and their statistics


def test_monthly_returns_follow_the_ranking():
    day = pd.DataFrame({
        "date": pd.Timestamp("2023-03-01"), "signal": np.arange(20.0),
        "long_ret": np.arange(20.0) / 100, "short_ret": -np.arange(20.0) / 100, "mid_ret": np.arange(20.0) / 50,
        "var_gap": np.arange(20.0) / 1000,
    })
    thin = day.head(MIN_TRADES - 1).assign(date=pd.Timestamp("2023-04-03"))
    trades = pd.concat([day, thin], ignore_index=True)

    ranked = monthly_returns(trades, "signal")
    plain = monthly_returns(trades)

    assert list(ranked.index) == list(plain.index) == [pd.Timestamp("2023-03-01")]   # the thin month is left out
    row = ranked.iloc[0]
    assert row["long_leg"] == pytest.approx(np.mean([0.16, 0.17, 0.18, 0.19]))       # buy the four highest
    assert row["short_leg"] == pytest.approx(-np.mean([0.00, 0.01, 0.02, 0.03]))     # sell the four lowest
    assert row["long_short"] == pytest.approx(row["long_leg"] + row["short_leg"])
    assert row["long_short_mid"] == pytest.approx(np.mean([0.32, 0.34, 0.36, 0.38]) - np.mean([0.0, 0.02, 0.04, 0.06]))
    assert row["info"] == pytest.approx(0.016)                                        # 0.0175 - 0.0015
    assert plain.iloc[0]["sell_all"] == pytest.approx(-0.095) and plain.iloc[0]["mid_all"] == pytest.approx(0.19)

    missing = day.assign(signal=[np.nan] * 5 + list(range(15)))
    assert len(monthly_returns(missing, "signal")) == 0                               # only 15 with a signal


def test_monthly_t_statistic():
    rng = np.random.default_rng(0)
    x = rng.normal(0.02, 0.1, 60)

    mean, t, n = monthly_t(x, lags=0)
    assert n == 60 and mean == pytest.approx(x.mean())
    assert t == pytest.approx(x.mean() / (x.std(ddof=1) / math.sqrt(60)))
    assert monthly_t(np.append(x, np.nan), lags=0)[1] == pytest.approx(t)
    assert np.isnan(monthly_t(x[:11])[1]) and monthly_t(x[:11])[2] == 11

    smooth = pd.Series(rng.normal(0.05, 0.1, 80)).rolling(4, min_periods=1).mean().to_numpy()
    assert monthly_t(smooth)[1] == pytest.approx(monthly_t(smooth, lags=1)[1])     # one lag unless told otherwise
    assert monthly_t(smooth, lags=1)[1] < 0.9 * monthly_t(smooth, lags=0)[1]


def test_the_bootstrap_check_is_small_for_a_real_mean_and_honest_for_noise():
    rng = np.random.default_rng(0)
    assert bootstrap_p(rng.normal(0.05, 0.05, 40)) < 0.01
    assert np.isnan(bootstrap_p(rng.normal(0, 1, 11)))

    p_values = [bootstrap_p(rng.normal(0, 0.1, 40), draws=400, seed=i) for i in range(120)]
    assert 0.0 <= np.mean(np.array(p_values) <= 0.05) <= 0.12                # about one in twenty, as it should be
    assert 0.35 < np.median(p_values) < 0.65


# --- does the scoring find what is there, and nothing when nothing is there


def test_fairly_priced_options_only_lose_the_trading_cost(fair):
    _, _, trades = fair
    table = run_options.monthly(trades)

    assert abs(monthly_t(table["mid_all"])[1]) < 3                      # no reward for buying or selling as such
    for signal in ("hv_iv", "model_iv"):
        assert abs(monthly_t(table[f"{signal}/long_short_mid"])[1]) < 3     # none for ranking them
        assert abs(monthly_t(table[f"{signal}/info"])[1]) < 3               # and the ranking knows nothing extra
        # At the real quotes each side gives up half the bid-ask gap, so the pair does worse than at the midpoint.
        assert monthly_t(table[f"{signal}/long_short"])[0] < monthly_t(table[f"{signal}/long_short_mid"])[0] - 0.03
    # Buying at the ask and selling at the bid can never both come out ahead on the same straddle.
    assert (trades["long_ret"] + trades["short_ret"] <= 1e-12).all()
    assert ((trades["mid_ret"] > trades["long_ret"]) & (-trades["mid_ret"] > trades["short_ret"])).all()


def test_options_that_underreact_to_volatility_are_found():
    close, quotes = make_market(seed=0, underreaction=1.0)
    table = run_options.monthly(trades_from(close, quotes))

    for signal in ("hv_iv", "model_iv"):
        assert monthly_t(table[f"{signal}/info"])[1] > 5                    # the sensitive measure sees it clearly
        assert monthly_t(table[f"{signal}/long_short"])[0] > 0.03           # and it shows up as money, noisily


@pytest.mark.parametrize("seed", [2, 3])
def test_scheduled_announcements_and_mixed_lives_do_not_pass_for_information(seed):
    """Fairly priced options on stocks with one big scheduled day a quarter, and lives of 19
    to 45 days. Ranked by recent movement, stocks about to report sit at the bottom. In
    volatility over a fixed month this looked like foresight; in variance over each
    option's own life it must not."""
    close, quotes = make_market(seed=seed, announce=4.0, mixed_lives=True)
    trades = trades_from(close, quotes)

    for signal in ("hv_iv", "model_iv"):
        assert abs(monthly_t(monthly_returns(trades, signal)["info"])[1]) < 3
    fooled = trades.assign(var_gap=trades["future_rv"] - trades["iv_other"])
    assert monthly_t(monthly_returns(fooled, "hv_iv")["info"])[1] > 3


def test_an_error_in_the_implied_volatility_does_not_pass_for_information():
    """Prices are fair here, but every quote's volatility carries a large error of its own.
    Measured against the same reading the signal used, the signal would look informed;
    measured against the other strikes' reading, it must not."""
    close, quotes = make_market(seed=1, iv_noise=0.15)
    trades = trades_from(close, quotes)

    assert abs(monthly_t(monthly_returns(trades, "model_iv")["info"])[1]) < 3
    fooled = trades.assign(var_gap=trades["life_var"] - trades["iv"] ** 2)
    assert monthly_t(monthly_returns(fooled, "model_iv")["info"])[1] > 5


# --- the check that the data is real


@pytest.fixture
def periods(monkeypatch):
    monkeypatch.setattr(run_options, "EXPLORATION_END", "2021-12-31")
    monkeypatch.setattr(run_options, "MIN_MONTHS", {"validation": 40, "holdout": 12})


def test_consistent_quotes_pass_the_check(fair, periods, capsys):
    check_options_look_real(fair[2], "validation")

    assert "straddles in" in capsys.readouterr().out


def test_quotes_dated_a_day_off_do_not_pass(fair, periods):
    close, quotes, _ = fair
    shifted = quotes.assign(date=quotes["date"] + pd.offsets.BDay(1), expiration=quotes["expiration"] + pd.offsets.BDay(1))

    with pytest.raises(ValueError, match="do not line up|off by one|not left out"):
        check_options_look_real(trades_from(close, shifted), "validation")


def test_an_early_snapshot_left_in_does_not_pass(periods):
    close, quotes = make_market(off_close=(10,))

    with pytest.raises(ValueError, match="not left out"):
        check_options_look_real(trades_from(close, quotes), "validation")


def test_implied_volatility_that_says_nothing_does_not_pass(fair, periods):
    _, _, trades = fair
    scrambled = trades.assign(iv=np.random.default_rng(2).permutation(trades["iv"].to_numpy()))

    with pytest.raises(ValueError, match="does not rank|not plausible"):
        check_options_look_real(scrambled, "validation")


@pytest.mark.parametrize("change", [
    {"iv": 1.4}, {"mid": 2.0},          # every volatility overstated; every price doubled
])
def test_prices_that_do_not_match_their_volatility_do_not_pass(fair, periods, change):
    _, _, trades = fair
    changed = trades.assign(**{column: trades[column] * factor for column, factor in change.items()})

    with pytest.raises(ValueError, match="not plausible"):
        check_options_look_real(changed, "validation")


def test_too_few_months_or_absurd_spreads_do_not_pass(fair, periods):
    _, _, trades = fair

    with pytest.raises(ValueError, match="months have enough"):
        check_options_look_real(trades[trades["date"] < "2018-01-01"], "validation")
    with pytest.raises(ValueError, match="not plausible"):
        check_options_look_real(trades.assign(spread=0.9), "validation")
    with pytest.raises(ValueError, match="not plausible"):
        check_options_look_real(trades.assign(spread=0.001), "validation")


@pytest.mark.parametrize("period", ["validation", "holdout"])
def test_the_check_looks_at_exactly_the_straddles_to_be_scored(fair, monkeypatch, period):
    _, _, trades = fair
    monkeypatch.setattr(run_options, "EXPLORATION_END", "2019-12-31")
    monkeypatch.setattr(run_options, "MIN_MONTHS", {"validation": 12, "holdout": 12})
    later = trades["date"] > "2019-12-31"
    scored = later if period == "holdout" else ~later

    check_options_look_real(trades.assign(spread=np.where(scored, trades["spread"], 0.9)), period)
    with pytest.raises(ValueError, match="not plausible"):
        check_options_look_real(trades.assign(spread=np.where(scored, 0.9, trades["spread"])), period)


def test_whether_options_price_movement_is_judged_on_the_exploration_years_only(fair, monkeypatch):
    _, _, trades = fair
    monkeypatch.setattr(run_options, "EXPLORATION_END", "2019-12-31")
    monkeypatch.setattr(run_options, "MIN_MONTHS", {"validation": 12, "holdout": 12})
    early = (trades["settle"] <= "2019-12-31").to_numpy()
    shuffled = np.random.default_rng(5).permutation(trades["life_var"].to_numpy())

    check_options_look_real(trades.assign(life_var=np.where(early, trades["life_var"], shuffled)), "holdout")
    with pytest.raises(ValueError, match="does not rank"):
        check_options_look_real(trades.assign(life_var=np.where(early, shuffled, trades["life_var"])), "holdout")


# --- the run: what was fixed in advance


def test_the_candidate_list_and_the_bar_are_the_ones_described():
    assert list(CANDIDATES) == ["sell_all", "hv_iv/long_short", "model_iv/long_short", "hv_iv/info", "model_iv/info"]
    assert REFERENCE in CANDIDATES and run_options.CONFIRM_T == 2.58 and run_options.MAX_P == 0.01
    assert run_options.SELECTION == {"min_t": 3.0, "max_picks": 4}


def table_of(scores):
    return pd.DataFrame([{"id": name, "mean": scores.get(name, (0.0, 0.0, 1.0))[0], "t": scores.get(name, (0.0, 0.0, 1.0))[1],
                          "p": scores.get(name, (0.0, 0.0, 1.0))[2]} for name in CANDIDATES])


def test_selection_follows_the_rule():
    assert select(table_of({})) == [{"role": "reference", "id": REFERENCE}]
    assert select(table_of({"hv_iv/long_short": (0.02, 2.99, 0.001), "model_iv/info": (-0.05, -6.0, 0.0),
                            "hv_iv/info": (0.02, 4.0, 0.02)})) == [{"role": "reference", "id": REFERENCE}]
    picks = select(table_of({"hv_iv/long_short": (0.02, 3.1, 0.004), "model_iv/long_short": (0.03, 5.0, 0.0),
                             "sell_all": (0.01, 4.0, 0.001)}))
    assert picks == [{"role": "passed", "id": "model_iv/long_short"}, {"role": "passed", "id": "sell_all"},
                     {"role": "passed", "id": "hv_iv/long_short"}]


@pytest.mark.parametrize(("holdout_t", "holdout_p", "validation_t", "expected"), [
    (2.6, 0.005, 4.0, True), (2.57, 0.005, 4.0, False), (-3.5, 0.0, 4.0, False), (-3.5, 0.0, -4.0, True),
    (3.5, 0.02, 4.0, False), (float("nan"), 0.0, 4.0, False), (3.0, float("nan"), 4.0, False),
])
def test_a_holdout_result_needs_the_bar_the_same_sign_and_the_bootstrap(holdout_t, holdout_p, validation_t, expected):
    assert is_confirmed(holdout_t, holdout_p, validation_t) is expected


def set_up_run(monkeypatch, tmp_path, close, quotes):
    def cut(frame, end):
        return frame[frame.index <= pd.Timestamp(end)] if end else frame

    monkeypatch.setattr(run_options, "load_panel", lambda end=None: {"Close": cut(close, end)})
    monkeypatch.setattr(run_options, "load_spot", lambda end=None: cut(close, end))
    monkeypatch.setattr(run_options, "load_quotes", lambda end=None: quotes[quotes["expiration"] <= pd.Timestamp(end)] if end else quotes)
    monkeypatch.setattr(run_options, "months", lambda last=None: [m for m in FIXTURE_MONTHS if last is None or m <= last[:7]])
    monkeypatch.setattr(run_options, "months_on_disk", lambda: set(FIXTURE_MONTHS))
    monkeypatch.setattr(run_options, "EXPLORATION_END", "2020-06-30")
    monkeypatch.setattr(run_options, "END", "2021-12-31")
    monkeypatch.setattr(run_options, "MIN_MONTHS", {"validation": 30, "holdout": 12})
    monkeypatch.setattr(run_options, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run_options, "VALIDATION_FILE", tmp_path / "options_validation.csv")
    monkeypatch.setattr(run_options, "HOLDOUT_FILE", tmp_path / "options_holdout.csv")
    monkeypatch.setattr(run_options, "MONTHLY_FILE", tmp_path / "options_validation_monthly.csv")


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    close, quotes = make_market(seed=0, underreaction=1.0)
    set_up_run(monkeypatch, tmp_path, close, quotes)
    return close, quotes


def test_nothing_after_the_cut_off_is_loaded(fake_run):
    trades = run_options.load("2019-12-31")

    assert trades["settle"].max() <= pd.Timestamp("2019-12-31") and trades["expiration"].max() <= pd.Timestamp("2019-12-31")
    assert trades["date"].max() < pd.Timestamp("2019-12-15")     # December's straddles expire in January: not known yet


def test_the_run_stops_if_a_loader_hands_back_later_data(fake_run, monkeypatch):
    close, quotes = fake_run

    monkeypatch.setattr(run_options, "load_quotes", lambda end=None: quotes)
    with pytest.raises(ValueError, match="after 2019-12-31"):
        run_options.load("2019-12-31")

    monkeypatch.setattr(run_options, "load_quotes", lambda end=None: quotes[quotes["expiration"] <= pd.Timestamp(end)])
    monkeypatch.setattr(run_options, "load_spot", lambda end=None: close)
    with pytest.raises(ValueError, match="after 2019-12-31"):
        run_options.load("2019-12-31")


def test_missing_months_unpriced_stocks_and_early_snapshots_are_named(tmp_path, monkeypatch, capsys):
    close, quotes = make_market(seed=0, underreaction=1.0, off_close=(30,))
    stray = quotes[quotes["Ticker"] == "S00"].assign(Ticker="ZZZ")
    set_up_run(monkeypatch, tmp_path, close, pd.concat([quotes, stray], ignore_index=True))
    monkeypatch.setattr(run_options, "months_on_disk", lambda: set(FIXTURE_MONTHS) - {"2017-03"})

    trades = run_options.load("2021-12-31")

    out = capsys.readouterr().out
    snapshot = trades["date"].min() + pd.offsets.MonthBegin(0)   # any date will do: the dropped one is checked below
    assert "months with no quotes on disk: ['2017-03']" in out and "stocks with quotes but no prices: ['ZZZ']" in out
    dropped = [d for d in pd.to_datetime(quotes["date"].unique()) if pd.Period(d, "M") == pd.Period(FIXTURE_MONTHS[30])]
    assert f"{dropped[0].date()}" in out.split("not taken at the close:")[1]
    assert not trades["date"].isin(dropped).any() and "ZZZ" not in set(trades["Ticker"]) and snapshot is not None


def test_validation_then_holdout_scores_the_selected_candidates_once(fake_run, tmp_path, capsys):
    with pytest.raises(ValueError, match="run the validation first"):
        run_options.run_holdout()

    validation = run_options.run_validation()
    assert list(validation["id"]) == list(CANDIDATES)
    best = validation.set_index("id").loc["model_iv/info"]
    assert best["t"] > 3 and best["p"] <= 0.01
    monthly = pd.read_csv(tmp_path / "options_validation_monthly.csv")
    assert pd.to_datetime(monthly["date"]).max() < pd.Timestamp("2020-06-30")
    assert "going to the holdout" in capsys.readouterr().out

    picks = select(validation)
    result = run_options.run_holdout()
    assert list(result["id"]) == [p["id"] for p in picks]
    saved = pd.read_csv(tmp_path / "options_holdout.csv")
    assert list(saved["id"]) == [p["id"] for p in picks] and "confirmed" in saved.columns
    by_id = result.set_index("id")
    assert by_id.loc["model_iv/info", "confirmed"] is True
    assert by_id.loc[REFERENCE, "confirmed"] == "reference"           # the reference is reported, never confirmed
    # Only straddles entered after the exploration years count toward the holdout.
    assert result["months"].max() <= 17

    with pytest.raises(ValueError, match="already been scored"):
        run_options.run_holdout()


def test_a_result_that_reverses_in_the_holdout_is_not_confirmed(tmp_path, monkeypatch):
    close, quotes = make_market(seed=0, underreaction=1.0, flip_after="2020-06-30")
    set_up_run(monkeypatch, tmp_path, close, quotes)

    run_options.run_validation()
    result = run_options.run_holdout().set_index("id")

    assert result.loc["hv_iv/info", "role"] == "passed"
    assert result.loc["hv_iv/info", "t"] < -3 and result.loc["hv_iv/info", "validation_t"] > 3
    assert result.loc["hv_iv/info", "confirmed"] is False


def test_bad_holdout_data_stops_the_run_before_the_look_is_spent(fake_run, tmp_path, monkeypatch):
    run_options.run_validation()
    real_load = run_options.load

    def spoiled(end):
        trades = real_load(end)
        late = trades["date"] > pd.Timestamp("2020-06-30")
        return trades.assign(spread=np.where(late, 0.9, trades["spread"]))

    monkeypatch.setattr(run_options, "load", spoiled)
    with pytest.raises(ValueError, match="not plausible"):
        run_options.run_holdout()
    assert not (tmp_path / "options_holdout.csv").exists()


def test_a_validation_file_from_another_run_stops_the_holdout_before_the_look(fake_run, tmp_path):
    run_options.run_validation()
    stale = pd.read_csv(tmp_path / "options_validation.csv")
    stale[stale["id"] != "hv_iv/info"].to_csv(tmp_path / "options_validation.csv", index=False)

    with pytest.raises(ValueError, match="does not hold this run's candidates"):
        run_options.run_holdout()
    assert not (tmp_path / "options_holdout.csv").exists()


def test_a_holdout_run_that_dies_half_way_cannot_be_repeated(fake_run, tmp_path, monkeypatch):
    run_options.run_validation()
    real = run_options.summarise
    calls = []

    def dies(table):
        calls.append(1)
        raise RuntimeError("power cut")

    monkeypatch.setattr(run_options, "summarise", dies)
    with pytest.raises(RuntimeError, match="power cut"):
        run_options.run_holdout()
    assert (tmp_path / "options_holdout.csv").exists() and calls

    monkeypatch.setattr(run_options, "summarise", real)
    with pytest.raises(ValueError, match="already been scored"):
        run_options.run_holdout()


def test_the_run_stops_before_scoring_if_the_data_does_not_look_real(fake_run, tmp_path, monkeypatch):
    _, quotes = fake_run
    scrambled = quotes.assign(vol=np.random.default_rng(3).permutation(quotes["vol"].to_numpy()))
    monkeypatch.setattr(run_options, "load_quotes", lambda end=None: scrambled[scrambled["expiration"] <= pd.Timestamp(end)])

    with pytest.raises(ValueError, match="does not rank|not plausible"):
        run_options.run_validation()
    assert not (tmp_path / "options_validation.csv").exists()


# --- reading the option database (the network boundary)


class FakeResponse:
    def __init__(self, body, url):
        self.body, self.url = body, url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, limit=-1):
        self.limit = limit
        return self.body if limit < 0 else self.body[:limit]


def serve(monkeypatch, replies, url=None):
    """Answer successive requests with `replies` (dicts become JSON; exceptions are raised)."""
    asked, sleeps, responses = [], [], []

    def fake_open(request):
        asked.append(request.full_url)
        reply = replies[min(len(asked), len(replies)) - 1]
        if isinstance(reply, BaseException):
            raise reply
        body = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
        responses.append(FakeResponse(body, url or request.full_url))
        return responses[-1]

    monkeypatch.setattr(options_data, "_open", fake_open)
    monkeypatch.setattr(options_data.time, "sleep", sleeps.append)
    return asked, sleeps, responses


OK = {"query_execution_status": "Success", "rows": [{"a": "1"}]}
SLOW = {"query_execution_status": "Error", "query_execution_message": "context deadline exceeded", "rows": []}


def test_a_query_goes_to_the_one_database_and_returns_its_rows(monkeypatch):
    asked, _, responses = serve(monkeypatch, [OK])

    assert run_query("SELECT 1") == ([{"a": "1"}], False)
    assert asked[0].startswith(options_data.API + "?q=SELECT")
    assert responses[0].limit == options_data.MAX_BYTES + 1          # never more than the cap is read


@pytest.mark.parametrize("reply", [
    {"query_execution_status": "RowLimit", "rows": [{"a": "1"}] * 3},
    {"query_execution_status": "Success", "rows": [{"a": "1"}] * 1000},
])
def test_a_cut_off_reply_is_flagged(reply, monkeypatch):
    serve(monkeypatch, [reply])

    assert run_query("SELECT 1")[1] is True


@pytest.mark.parametrize("trouble", [
    SLOW, urllib.error.URLError("down"), ConnectionResetError(), TimeoutError(), http.client.RemoteDisconnected("x"),
    http.client.IncompleteRead(b"half"), http.client.BadStatusLine("x"),
    urllib.error.HTTPError("u", 503, "busy", {}, io.BytesIO(b"")), {"rows": []},
])
def test_trouble_on_their_side_is_tried_again(trouble, monkeypatch):
    asked, sleeps, _ = serve(monkeypatch, [trouble, OK])
    assert run_query("SELECT 1") == ([{"a": "1"}], False) and len(asked) == 2 and len(sleeps) == 1

    asked, sleeps, _ = serve(monkeypatch, [trouble])
    with pytest.raises(ValueError, match="could not be read"):
        run_query("SELECT 1")
    assert len(asked) == options_data.ATTEMPTS and len(sleeps) == options_data.ATTEMPTS - 1   # no wait after the last


@pytest.mark.parametrize("code", [400, 403, 404])
def test_a_refusal_is_reported_at_once(code, monkeypatch):
    asked, _, _ = serve(monkeypatch, [urllib.error.HTTPError("u", code, "no", {}, io.BytesIO(b""))])

    with pytest.raises(ValueError, match=f"HTTP {code}"):
        run_query("SELECT 1")
    assert len(asked) == 1


@pytest.mark.parametrize("reply", [
    b"[1, 2]", b"not json", b'{"rows":' + b"[" * 200_000, {"query_execution_status": "Success"},
    {"query_execution_status": "Success", "rows": "many"},
])
def test_a_malformed_reply_is_rejected(reply, monkeypatch):
    serve(monkeypatch, [reply])

    with pytest.raises(ValueError):
        run_query("SELECT 1")


def test_a_reply_from_another_address_or_an_oversized_one_is_rejected(monkeypatch):
    serve(monkeypatch, [OK], url="https://evil.example/api")
    with pytest.raises(ValueError, match="another address"):
        run_query("SELECT 1")

    monkeypatch.setattr(options_data, "MAX_BYTES", 50)
    serve(monkeypatch, [{"query_execution_status": "Success", "rows": [{"a": "x" * 200}]}])
    with pytest.raises(ValueError, match="oversized"):
        run_query("SELECT 1")


def test_a_redirect_is_refused_before_anything_is_sent_to_the_new_address(monkeypatch):
    """Two real servers on this machine: the first redirects to the second, which must never hear from us."""
    hits = []

    class Target(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(OK).encode())

        def log_message(self, *args):
            pass

    target = http.server.HTTPServer(("127.0.0.1", 0), Target)

    class Redirector(Target):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target.server_port}/collect")
            self.end_headers()

    redirector = http.server.HTTPServer(("127.0.0.1", 0), Redirector)
    for server in (target, redirector):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(options_data, "API", f"http://127.0.0.1:{redirector.server_port}/api")
    try:
        with pytest.raises(ValueError, match="redirect"):
            run_query("SELECT 1")
    finally:
        for server in (target, redirector):
            server.shutdown()
            server.server_close()

    assert hits == []


@pytest.mark.parametrize(("day", "symbols"), [
    ("2023-03-01'; DROP TABLE option_chain; --", ["AAPL"]), ("2023-02-30", ["AAPL"]), ("1 March 2023", ["AAPL"]),
    ("2023-03-01", ["AAPL' OR '1'='1"]), ("2023-03-01", ["aapl"]), ("2023-03-01", []), ("2023-03-01", [5]),
    (None, ["AAPL"]),
])
def test_a_query_is_only_built_from_real_dates_and_plain_symbols(day, symbols):
    with pytest.raises(ValueError):
        quotes_sql(day, symbols)


def test_the_query_asks_for_one_day_and_the_given_stocks():
    sql = quotes_sql("2023-03-01", ["AAPL", "BRK-B"])

    assert "date = '2023-03-01'" in sql and "IN ('AAPL', 'BRK.B')" in sql and sql.count("'") == 6


def row(**changes):
    base = {"act_symbol": "AAPL", "expiration": "2023-03-31", "strike": "145.00", "call_put": "Call",
            "bid": "5.15", "ask": "5.95", "vol": "0.3083", "delta": "0.5447"}
    return {**base, **changes}


def test_good_rows_are_kept_with_their_numbers():
    quotes, dropped = parse_quotes([row(), row(call_put="Put", delta="-0.46"), row(act_symbol="BRK.B")], "2023-03-01", ["AAPL", "BRK-B"])

    assert dropped == 0 and list(quotes.columns) == options_data.COLUMNS
    assert list(quotes["Ticker"]) == ["AAPL", "AAPL", "BRK-B"]
    assert quotes.iloc[0].to_dict() == {"date": "2023-03-01", "Ticker": "AAPL", "expiration": "2023-03-31", "strike": 145.0,
                                        "call_put": "Call", "bid": 5.15, "ask": 5.95, "vol": 0.3083, "delta": 0.5447}


@pytest.mark.parametrize("bad", [
    row(act_symbol="MSFT"), row(call_put="Both"), row(expiration="2023-02-30"), row(expiration="2023-03-05"),
    row(expiration="2023-06-30"), row(strike="-1"), row(strike="abc"), row(bid="6.5"), row(bid="-1"), row(ask=None),
    row(vol="0"), row(vol="55"), row(delta="0.95"), row(delta="0.2"), row(delta="-0.5"), row(call_put="Put"),
    "not a row", None, row(strike="1e9"), row(bid="nan"), row(ask="2e6"), row(vol="inf"), row(strike=10 ** 400),
])
def test_a_row_that_does_not_make_sense_is_dropped(bad):
    quotes, dropped = parse_quotes([bad, row(strike="150.00")], "2023-03-01", ["AAPL"])   # a different contract, so no repeat

    assert list(quotes["strike"]) == [150.0] and dropped == 1


def test_a_repeated_contract_is_kept_once():
    quotes, dropped = parse_quotes([row(), row(bid="5.00")], "2023-03-01", ["AAPL"])

    assert len(quotes) == 1 and dropped == 1


def test_a_cut_off_reply_makes_the_stock_list_split(monkeypatch):
    asked = []

    def fake_query(sql):
        names = sql.split("IN (")[1].split(")")[0].replace("'", "").split(", ")
        asked.append(names)
        if len(names) > 2:
            return [], True
        return [row(act_symbol=name) for name in names], False

    monkeypatch.setattr(options_data, "run_query", fake_query)
    monkeypatch.setattr(options_data, "CHUNK", 5)
    symbols = [f"S{c}" for c in "ABCDEFG"]

    quotes, dropped = fetch_day("2023-03-01", symbols)

    assert sorted(quotes["Ticker"]) == symbols and dropped == 0
    assert max(len(names) for names in asked if len(names) <= 2) == 2 and any(len(names) == 5 for names in asked)


def test_a_single_stock_that_still_overflows_or_a_day_with_nothing_usable_is_reported(monkeypatch):
    monkeypatch.setattr(options_data, "run_query", lambda sql: ([], True))
    with pytest.raises(ValueError, match="cut off at the row limit"):
        fetch_day("2023-03-01", ["AAPL"])

    monkeypatch.setattr(options_data, "run_query", lambda sql: ([row(bid="9")], False))
    with pytest.raises(ValueError, match="no usable quotes"):
        fetch_day("2023-03-01", ["AAPL"])


def test_months_and_the_first_record_day(monkeypatch):
    assert months("2019-02-01", "2019-05-31") == ["2019-02", "2019-03", "2019-04", "2019-05"]
    asked = []

    def answers(by_window):
        def fake(sql):
            asked.append(sql)
            window = sql.split("BETWEEN '")[1][8:10]
            return [{"date": d} for d in by_window.get(window, [])], False
        return fake

    monkeypatch.setattr(options_data, "run_query", answers({"01": ["2019-03-09", "2019-03-02"]}))
    assert first_record_day("2019-03") == "2019-03-02" and len(asked) == 1
    asked.clear()
    monkeypatch.setattr(options_data, "run_query", answers({"11": ["2024-08-12", "2024-08-14"]}))
    assert first_record_day("2024-08") == "2024-08-12" and len(asked) == 2
    asked.clear()
    monkeypatch.setattr(options_data, "run_query", answers({}))
    assert first_record_day("2019-03") is None and len(asked) == 3
    monkeypatch.setattr(options_data, "run_query", answers({"01": ["2019-04-01"]}))
    with pytest.raises(ValueError, match="unexpected form"):
        first_record_day("2019-03")
    with pytest.raises(ValueError, match="not a month"):
        first_record_day("2019-13")


@pytest.fixture
def day_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(options_data, "DAY_DIR", tmp_path / "options")
    return tmp_path / "options"


def save_day(folder, day, rows):
    folder.mkdir(exist_ok=True)
    quotes, _ = parse_quotes(rows, day, ["AAPL"])
    quotes.to_csv(folder / f"quotes_{day}.csv", index=False)


def test_download_fetches_what_is_missing_and_names_what_cannot_be_had(day_dir, monkeypatch, capsys):
    save_day(day_dir, "2023-01-03", [row(expiration="2023-02-03")])
    monkeypatch.setattr(options_data, "months", lambda: ["2023-01", "2023-02", "2023-03", "2023-04"])
    record = {"2023-02": "2023-02-01", "2023-03": None, "2023-04": "2023-04-03"}
    monkeypatch.setattr(options_data, "first_record_day", lambda month: record[month])

    def fake_fetch(day, symbols):
        if day == "2023-04-03":
            raise ValueError("the options database could not be read: HTTP 503")
        return parse_quotes([row(expiration="2023-03-03")], day, ["AAPL"])

    monkeypatch.setattr(options_data, "fetch_day", fake_fetch)
    with pytest.raises(ValueError, match=r"1 months could not be fetched; run this again: \['2023-04'\]"):
        download(["AAPL"])

    out = capsys.readouterr().out
    assert "4 months from 2023-01 to 2023-04; 3 still to fetch" in out and "2023-03  the database has no record" in out
    assert sorted(p.name for p in day_dir.iterdir()) == ["quotes_2023-01-03.csv", "quotes_2023-02-01.csv"]

    record["2023-04"] = None
    assert download(["AAPL"]) == ["2023-03", "2023-04"]
    assert "no record exists for: ['2023-03', '2023-04']" in capsys.readouterr().out


def test_quotes_expiring_after_the_cut_off_are_never_loaded(day_dir):
    save_day(day_dir, "2023-11-01", [row(expiration="2023-12-01")])
    save_day(day_dir, "2023-12-01", [row(expiration="2023-12-29"), row(expiration="2024-01-05", strike="150")])

    assert len(load_quotes()) == 3
    cut = load_quotes(end="2023-12-31")
    assert list(cut["expiration"].dt.strftime("%Y-%m-%d")) == ["2023-12-01", "2023-12-29"]
    assert cut["date"].dtype.kind == "M" and cut["strike"].dtype.kind == "f"


@pytest.mark.parametrize(("column", "value", "message"), [
    ("bid", "cheap", "not in the expected form"), ("strike", "-5", "not in the expected form"),
    ("ask", "1.00", "not in the expected form"), ("vol", "inf", "not in the expected form"),
    ("delta", "7", "not in the expected form"), ("Ticker", "aapl", "not in the expected form"),
    ("call_put", "Both", "not in the expected form"), ("expiration", "2023-02-30", "not a real date"),
    ("date", "2023-11-02", "dated another day"),
])
def test_a_damaged_quote_file_is_reported(day_dir, column, value, message):
    save_day(day_dir, "2023-11-01", [row(expiration="2023-12-01")])
    path = day_dir / "quotes_2023-11-01.csv"
    damaged = pd.read_csv(path, dtype=str)
    damaged.loc[0, column] = value
    damaged.to_csv(path, index=False)

    with pytest.raises(ValueError, match=message):
        load_quotes()


def test_no_quote_files_is_reported(day_dir):
    with pytest.raises(ValueError, match="no option quotes"):
        load_quotes()


@pytest.fixture
def spot_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(options_data, "SPOT_CACHE", tmp_path / "option_spot.csv.gz")
    return tmp_path / "option_spot.csv.gz"


def fake_yahoo(monkeypatch, tickers):
    days = pd.bdate_range("2023-01-02", periods=5)
    closes = pd.DataFrame({t: np.linspace(10, 14, 5) for t in tickers}, index=days)
    raw = pd.concat({"Close": closes, "Open": closes}, axis=1)
    asked = {}

    def download_(symbols, **kwargs):
        asked.update(kwargs, symbols=symbols)
        return raw

    import yfinance

    monkeypatch.setattr(yfinance, "download", download_)
    return asked


def test_prices_are_downloaded_unadjusted_for_dividends_and_gaps_named(spot_cache, monkeypatch, capsys):
    asked = fake_yahoo(monkeypatch, ["AAA", "BBB", "CCC", "DDD"])

    download_spot(["AAA", "BBB", "CCC", "DDD", "EEE"])

    assert asked["auto_adjust"] is False and asked["start"] == options_data.SPOT_START
    assert "none for: ['EEE']" in capsys.readouterr().out
    wide = load_spot()
    assert list(wide.columns) == ["AAA", "BBB", "CCC", "DDD"] and len(wide) == 5
    assert len(load_spot(end="2023-01-04")) == 3


def test_too_few_prices_is_an_error(spot_cache, monkeypatch):
    fake_yahoo(monkeypatch, ["AAA", "BBB", "CCC"])

    with pytest.raises(ValueError, match="only 3 of 5"):
        download_spot(["AAA", "BBB", "CCC", "DDD", "EEE"])
    assert not spot_cache.exists()


@pytest.mark.parametrize("bad", ["inf", "", "abc", "-1", "0"])
def test_a_damaged_price_file_is_reported(spot_cache, bad):
    pd.DataFrame({"Date": ["2023-01-02", "2023-01-03"], "Ticker": ["AAA", "AAA"], "Close": ["10.0", bad]}).to_csv(
        spot_cache, index=False, compression="gzip")

    with pytest.raises(ValueError, match="not usable"):
        load_spot()


def test_every_query_the_downloader_builds_only_reads(monkeypatch):
    seen = []
    monkeypatch.setattr(options_data, "run_query", lambda sql: (seen.append(sql), ([], False))[1])
    first_record_day("2023-03")

    for sql in [quotes_sql("2023-03-01", ["AAPL", "BRK-B"]), *seen]:
        assert sql.startswith("SELECT ") and ";" not in sql
        assert not any(word in sql.upper() for word in ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE"))


def test_the_redirect_guard_is_this_modules_own(monkeypatch):
    handlers = []
    monkeypatch.setattr(options_data.urllib.request, "build_opener",
                        lambda *h: (handlers.extend(h), type("O", (), {"open": lambda self, r, timeout: r})())[1])
    options_data._open("request")

    assert handlers == [options_data.NoRedirect]
    with pytest.raises(ValueError, match="options database answered with a redirect"):
        options_data.NoRedirect().redirect_request(None, None, 302, "Found", {}, "https://evil.example/")


def test_options_module_constants_hang_together():
    assert options.MIN_DAY_SLOPE < 0 < options.MAX_DAY_SCATTER and options.MAX_IV_RATIO > 1


# --- further guards: each one pins a mistake that once went unnoticed


def one_day(date, returns, scale):
    returns = np.asarray(returns)
    return pd.DataFrame({"date": pd.Timestamp(date), "Ticker": [f"S{i:02d}" for i in range(len(returns))],
                         "close_day_before": 100.0, "close_at_entry": 100 * np.exp(returns), "scale": scale})


def test_a_slight_lag_on_a_calm_day_is_not_a_reason_to_drop_it():
    rng = np.random.default_rng(6)
    calm, busy = rng.normal(0, 0.005, 60), rng.normal(0, 0.03, 60)
    days = pd.concat([one_day("2023-03-01", calm, np.exp(-0.3 * calm)), one_day("2023-04-03", busy, np.exp(-0.3 * busy))])

    timing = day_timing(days)

    assert (timing["slope"] < MIN_DAY_SLOPE).all()
    assert list(off_close_days(days)) == [pd.Timestamp("2023-04-03")]      # the lag only matters when the day moved


def test_a_violent_mistimed_day_is_still_measured():
    big = np.random.default_rng(7).normal(0, 0.12, 30)
    assert (np.abs(big) < 0.02).sum() < 10 <= (np.abs(big) < 0.10).sum()    # a split-sized band would leave too few
    timing = day_timing(one_day("2023-03-01", big, np.exp(-big)))

    assert timing.loc["2023-03-01", "slope"] == pytest.approx(-1.0, abs=0.05)


def test_a_day_that_cannot_be_checked_is_left_out():
    rng = np.random.default_rng(8)
    good = rng.normal(0, 0.01, 40)
    few = rng.normal(0, 0.01, 8)
    days = pd.concat([one_day("2023-03-01", good, 1.0), one_day("2023-04-03", few, 1.0),
                      one_day("2023-05-01", good, 2.0)])          # every stock has split since: nothing to compare

    assert list(off_close_days(days)) == [pd.Timestamp("2023-04-03"), pd.Timestamp("2023-05-01")]


def test_a_day_file_is_written_whole_or_not_at_all(day_dir, monkeypatch):
    monkeypatch.setattr(options_data, "months", lambda: ["2023-02"])
    monkeypatch.setattr(options_data, "first_record_day", lambda month: "2023-02-01")
    monkeypatch.setattr(options_data, "fetch_day", lambda day, symbols: parse_quotes([row(expiration="2023-03-03")], day, ["AAPL"]))
    moves = []
    real = options_data.os.replace
    monkeypatch.setattr(options_data.os, "replace", lambda src, dst: (moves.append((str(src), str(dst))), real(src, dst))[1])

    download(["AAPL"])

    assert len(moves) == 1 and moves[0][0].endswith(".partial") and moves[0][1].endswith("quotes_2023-02-01.csv")


def test_a_quote_file_with_other_columns_is_reported(day_dir):
    save_day(day_dir, "2023-11-01", [row(expiration="2023-12-01")])
    path = day_dir / "quotes_2023-11-01.csv"
    pd.read_csv(path).assign(extra=1).to_csv(path, index=False)

    with pytest.raises(ValueError, match="expected columns"):
        load_quotes()


def test_no_more_than_four_candidates_go_forward():
    everything = table_of({name: (0.01, 9.0 - i, 0.0) for i, name in enumerate(CANDIDATES)})

    picks = select(everything)

    assert [p["id"] for p in picks] == list(CANDIDATES)[:4] and all(p["role"] == "passed" for p in picks)


def test_quotes_matching_the_day_before_better_do_not_pass(fair, periods):
    _, _, trades = fair

    with pytest.raises(ValueError, match="off by one"):
        check_options_look_real(trades.assign(close_day_before=trades["parity"]), "validation")


def test_quotes_that_sit_well_away_from_the_close_do_not_pass(fair, periods):
    _, _, trades = fair
    shifted = trades.assign(parity=trades["parity"] * 1.015, scale=trades["scale"] * 1.015)

    with pytest.raises(ValueError, match="do not line up"):
        check_options_look_real(shifted, "validation")


def test_implied_volatility_that_barely_ranks_movement_does_not_pass(fair, periods):
    _, _, trades = fair
    blurred = (trades["iv"] * np.exp(2.0 * np.random.default_rng(9).normal(0, 1, len(trades)))) ** 2

    with pytest.raises(ValueError, match="does not rank"):
        check_options_look_real(trades.assign(life_var=blurred), "validation")


def test_movement_pricing_is_judged_on_the_exploration_years_even_when_they_are_few(fair, monkeypatch):
    _, _, trades = fair
    monkeypatch.setattr(run_options, "EXPLORATION_END", "2017-12-31")
    monkeypatch.setattr(run_options, "MIN_MONTHS", {"validation": 12, "holdout": 12})
    early = (trades["settle"] <= "2017-12-31").to_numpy()
    shuffled = np.random.default_rng(10).permutation(trades["life_var"].to_numpy())

    check_options_look_real(trades.assign(life_var=np.where(early, trades["life_var"], shuffled)), "holdout")


def test_prices_are_put_on_the_trading_calendar(fake_run, monkeypatch):
    close, quotes = fake_run
    saturdays = pd.date_range(close.index[0], close.index[-1], freq="W-SAT")
    with_weekends = pd.concat([close, pd.DataFrame(close.reindex(saturdays, method="ffill").to_numpy() * 1.5,
                                                   index=saturdays, columns=close.columns)]).sort_index()
    monkeypatch.setattr(run_options, "load_spot", lambda end=None: with_weekends[with_weekends.index <= pd.Timestamp(end)] if end else with_weekends)

    loaded = run_options.load("2021-12-31").sort_values(["date", "Ticker"]).reset_index(drop=True)
    plain = trades_from(close, quotes).sort_values(["date", "Ticker"]).reset_index(drop=True)

    assert len(loaded) == len(plain) and np.allclose(loaded["payoff"], plain["payoff"])
