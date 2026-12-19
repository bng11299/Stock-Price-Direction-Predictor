"""Tests for the practitioner rule catalog. Synthetic prices only; nothing here reads real data."""

import numpy as np
import pandas as pd
import pytest

from research.strategies import data as sdata
from research.strategies import engine
from research.strategies.rules import SPECS

ASSETS = ("SPY", "QQQ", "IWM", "EFA")
FAMILIES = {"taa", "trend", "volatility", "calendar", "mean_reversion", "breakout", "anomaly"}


# ---------- synthetic data ----------

def _holiday_index(start="2012-01-02", end="2018-01-31"):
    """Business days with Jan 1, Jul 4 and Dec 25 removed when they fall on a weekday."""
    idx = pd.bdate_range(start, end)
    drop = [d for d in idx if (d.month, d.day) in {(1, 1), (7, 4), (12, 25)}]
    return idx.drop(drop)


def _ohlc(close, vix=None):
    """Full price dict from a Close frame: High >= max(Open, Close), Low <= min(Open, Close)."""
    rng = np.random.default_rng(5)
    opens = close.shift(1).fillna(close.iloc[0]) * np.exp(rng.normal(0, 0.003, close.shape))
    top = np.maximum(opens, close)
    bot = np.minimum(opens, close)
    high = top * (1 + np.abs(rng.normal(0, 0.004, close.shape)))
    low = bot * (1 - np.abs(rng.normal(0, 0.004, close.shape)))
    out = {"Open": opens, "High": high, "Low": low, "Close": close.copy(), "Volume": close * 0 + 1e6}
    if vix is not None:
        for k in ("Open", "High", "Low", "Close"):
            out[k] = out[k].assign(**{"^VIX": vix})
        out["Volume"] = out["Volume"].assign(**{"^VIX": 0.0})
    return out


def fake_market(seed=0, index=None):
    rng = np.random.default_rng(seed)
    idx = _holiday_index() if index is None else index
    n = len(idx)
    r = rng.normal(0.0003, 0.011, size=(n, len(ASSETS)))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=list(ASSETS))
    ou = np.zeros(n)
    for i in range(1, n):
        ou[i] = 0.97 * ou[i - 1] + rng.normal(0, 0.09)
    vix = pd.Series(np.exp(np.log(20) + ou), index=idx)
    return _ohlc(close, vix)


def decision_days(spec, idx):
    return sdata.month_ends(idx) if spec.schedule == "month" else idx


CASES = [(s.name, i, p) for s in SPECS for i, p in enumerate([s.defaults] + list(s.grid))]
BY_NAME = {s.name: s for s in SPECS}


def _run(name, prices, **override):
    spec = BY_NAME[name]
    days = decision_days(spec, prices["Close"].index)
    return spec.build(prices, days, {**spec.defaults, **override})


def _earned_days(name, prices, **override):
    """Days whose close-to-close asset return the rule earns, via the real engine (zero cash/cost)."""
    spec = BY_NAME[name]
    w = _run(name, prices, **override)
    cash = pd.Series(0.0, index=prices["Close"].index)
    out = engine.backtest(w, prices, cash, cost_bp=0, lag=1, at=spec.at)
    return out["ret"].ne(0.0)


# ---------- 1. every spec and grid entry runs and returns valid weights ----------

@pytest.fixture(scope="module")
def market():
    return fake_market()


@pytest.mark.parametrize("name,i,params", CASES, ids=[f"{n}-{i}" for n, i, _ in CASES])
def test_build_runs_and_weights_are_valid(market, name, i, params):
    spec = BY_NAME[name]
    days = decision_days(spec, market["Close"].index)
    w = spec.build(market, days, params)
    assert isinstance(w, pd.DataFrame)
    assert list(w.columns) == [params["asset"]]
    assert w.index.equals(pd.DatetimeIndex(days))
    v = w.to_numpy()
    assert np.isfinite(v).all()
    if name == "VolManaged":
        assert ((v >= 0) & (v <= 1)).all()
    else:
        assert np.isin(v, (0.0, 1.0)).all()


def test_rules_trade_on_random_prices(market):
    """A rule that never takes a position on 1500 random days is probably broken."""
    quiet = set()
    for spec in SPECS:
        w = spec.build(market, decision_days(spec, market["Close"].index), spec.defaults)
        if w.to_numpy().sum() == 0:
            quiet.add(spec.name)
    assert not quiet, quiet


# ---------- 2. no look-ahead ----------

@pytest.mark.parametrize("spec", SPECS, ids=[s.name for s in SPECS])
def test_positions_up_to_cut_do_not_depend_on_later_prices(spec):
    p = fake_market(seed=1)
    idx = p["Close"].index
    cut = idx[900]
    rng = np.random.default_rng(9)
    bumped = {}
    factor = pd.DataFrame(np.exp(rng.normal(0, 0.25, p["Close"].shape)), index=idx,
                          columns=p["Close"].columns)
    later = idx > cut
    for k, f in p.items():
        g = f.copy()
        g.loc[later] = g.loc[later] * factor.loc[later]  # same factor on a row keeps OHLC order
        bumped[k] = g
    days = decision_days(spec, idx)
    a = spec.build(p, days, spec.defaults)
    b = spec.build(bumped, days, spec.defaults)
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])
    assert a.index.equals(b.index)


# ---------- 3. hand-made spot checks ----------

def _path(steps):
    """Close levels from a list of (days, daily_return) pieces."""
    r = np.concatenate([np.full(n, x) for n, x in steps])
    return 100 * np.cumprod(1 + r)


def _prices_from(close_by_asset, vix=None):
    n = len(next(iter(close_by_asset.values())))
    idx = pd.bdate_range("2015-01-01", periods=n)
    close = pd.DataFrame(close_by_asset, index=idx)
    p = _ohlc(close, None if vix is None else pd.Series(vix, index=idx))
    return p


def test_rsi2_enters_on_sharp_drop_and_exits_above_sma5():
    # 300 quiet up days, a 3% drop, three small gains, then a +3% pop
    c = _path([(300, 0.001), (1, -0.03), (3, 0.001), (1, 0.03), (5, 0.001)])
    p = _prices_from({"SPY": c})
    w = _run("RSI2_Connors", p)["SPY"]
    drop = 300
    assert w.iloc[:drop].sum() == 0  # no entry in the quiet uptrend
    assert w.iloc[drop] == 1  # RSI(2) <= 5 above SMA200: in
    assert (w.iloc[drop: drop + 4] == 1).all()  # still below SMA5 while recovering
    sma5 = pd.Series(c).rolling(5).mean()
    assert c[drop + 4] > sma5.iloc[drop + 4]
    assert w.iloc[drop + 4] == 0  # exits the day the close clears SMA5
    assert w.iloc[drop + 5:].sum() == 0


def test_rsi2_requires_uptrend():
    c = _path([(300, -0.001), (1, -0.03), (4, 0.001)])  # below its SMA200 all along
    p = _prices_from({"SPY": c})
    assert _run("RSI2_Connors", p)["SPY"].sum() == 0


def test_double7s_enters_on_new_7day_low_exits_on_new_7day_high():
    c = _path([(300, 0.001), (1, -0.01), (3, -0.001), (1, 0.02), (5, 0.001)])
    p = _prices_from({"SPY": c})
    w = _run("Double7s", p)["SPY"]
    drop = 300
    assert w.iloc[:drop].sum() == 0  # a steady rise never sets a 7-day closing low
    assert (w.iloc[drop: drop + 4] == 1).all()
    assert c[drop + 4] >= pd.Series(c).rolling(7).max().iloc[drop + 4]
    assert w.iloc[drop + 4] == 0
    assert w.iloc[drop + 5:].sum() == 0


def test_turn_of_month_earns_exactly_the_intended_days_after_the_lag():
    p = fake_market(seed=2)
    idx = p["Close"].index
    earned = _earned_days("TOM_Quantpedia", p)
    ym = pd.Series(idx.year * 12 + idx.month, index=idx)
    rank = ym.groupby(ym).cumcount().to_numpy()
    is_last = (ym != ym.shift(-1)).to_numpy()
    expected = (is_last | (rank < 3)) & (np.arange(len(idx)) >= 2)
    expected[:3] = False  # the first month has no previous month-end to buy at
    assert (earned.to_numpy() == expected).all()
    # buy at the close of the 2nd-last day: the last day's return is earned, the 2nd-last's is not
    last_pos = np.flatnonzero(is_last)[5]
    assert earned.iloc[last_pos] and not earned.iloc[last_pos - 1]
    assert earned.iloc[last_pos + 3] and not earned.iloc[last_pos + 4]


def test_turn_of_month_last4_first3_window():
    p = fake_market(seed=2)
    idx = p["Close"].index
    earned = _earned_days("TOM_QS_Last4First3", p)
    ym = pd.Series(idx.year * 12 + idx.month, index=idx)
    rank = ym.groupby(ym).cumcount().to_numpy()
    from_end = ym.groupby(ym).cumcount(ascending=False).to_numpy()
    expected = ((from_end < 4) | (rank < 3)) & (np.arange(len(idx)) >= 2)
    expected[:3] = False  # the first month has no previous month-end to buy at
    assert (earned.to_numpy() == expected).all()


def test_sell_in_may_holds_november_through_april():
    p = fake_market(seed=3)
    idx = p["Close"].index
    earned = _earned_days("SellInMay", p)
    expected = np.isin(idx.month, [11, 12, 1, 2, 3, 4]) & (np.arange(len(idx)) >= 2)
    assert (earned.to_numpy() == expected).all()


def test_halloween_adds_last_five_october_days():
    p = fake_market(seed=3)
    idx = p["Close"].index
    earned = _earned_days("HalloweenLast5", p)
    ym = pd.Series(idx.year * 12 + idx.month, index=idx)
    from_end = ym.groupby(ym).cumcount(ascending=False).to_numpy()
    expected = (np.isin(idx.month, [11, 12, 1, 2, 3, 4]) | ((idx.month == 10) & (from_end < 5)))
    expected &= np.arange(len(idx)) >= 2
    assert (earned.to_numpy() == expected).all()


def test_pre_holiday_earns_only_days_before_a_market_closure():
    p = fake_market(seed=4)
    idx = p["Close"].index
    d = idx.to_numpy().astype("datetime64[D]")
    gap = np.zeros(len(idx), dtype=bool)
    gap[:-1] = np.busday_count(d[:-1], d[1:]) > 1
    assert gap.sum() >= 15  # the synthetic calendar really has holidays
    earned = _earned_days("PreHoliday", p)
    assert (earned.to_numpy() == (gap & (np.arange(len(idx)) >= 2))).all()


def test_opex_week_is_tuesday_to_third_friday():
    p = fake_market(seed=4)
    idx = p["Close"].index
    earned = _earned_days("OPEX_Week", p)
    for d, e in earned.items():
        third_fri = d + pd.Timedelta(days=(4 - d.weekday()) % 7)
        in_week = (15 <= third_fri.day <= 21) and d.weekday() >= 1
        if d in idx[:2] or d > idx[-1] - pd.Timedelta(days=7):
            continue
        # Jul 4 / Dec 25 / Jan 1 fall on other dates than the 3rd Friday window, so no holiday edge
        assert bool(e) == in_week, d


def test_sma200_daily_flips_when_close_crosses_the_average():
    c = _path([(300, 0.002), (100, -0.01)])
    p = _prices_from({"SPY": c})
    w = _run("SMA200_Daily", p)["SPY"]
    s = pd.Series(c, index=w.index)
    sma = s.rolling(200).mean()
    assert (w.iloc[:199] == 0).all()
    assert (w == (s > sma).astype(float)).all()
    flips = int((w.diff().abs() == 1).sum())
    assert flips == 2  # off to on once, then back off
    assert w.iloc[300] == 1 and w.iloc[-1] == 0


def test_vix_above_30_holds_exactly_n_days():
    n = 500
    c = _path([(n - 1, 0.0005)])
    c = np.append(c, c[-1])
    vix = np.full(n, 15.0)
    vix[400] = 35.0
    vix[403] = 40.0  # fresh spike inside the hold: ignored
    p = _prices_from({"SPY": c}, vix=vix)
    for hold in (10, 5, 20):
        w = _run("VIX30_Hold", p, hold=hold)["SPY"]
        on = np.flatnonzero(w.to_numpy() == 1)
        assert list(on) == list(range(400, 400 + hold))
    # engine: the position is held from the open after the signal to the open `hold` days later
    spec = BY_NAME["VIX30_Hold"]
    w = _run("VIX30_Hold", p)
    out = engine.backtest(w, p, pd.Series(0.0, index=p["Close"].index), cost_bp=0, lag=1, at=spec.at)
    growth = (1 + out["ret"]).prod()
    assert growth == pytest.approx(p["Open"]["SPY"].iloc[411] / p["Open"]["SPY"].iloc[401])


def test_faber_follows_the_ten_month_average():
    up = _path([(500, 0.001)])
    dn = _path([(500, -0.001)])
    for c, want in ((up, 1.0), (dn, 0.0)):
        p = _prices_from({"SPY": c})
        w = _run("Faber_10M", p)["SPY"]
        assert (w.iloc[:9] == 0).all()  # fewer than 10 months of history
        assert (w.iloc[12:] == want).all()


def test_tsmom_long_only_when_lookback_return_positive():
    c = _path([(300, 0.001), (300, -0.002)])
    p = _prices_from({"SPY": c})
    w = _run("TSMOM", p)["SPY"]
    s = pd.Series(c, index=p["Close"].index)
    ret = (s / s.shift(12 * 21) - 1).reindex(w.index)
    assert (w.to_numpy() == (ret > 0).astype(float).to_numpy()).all()
    assert w.iloc[-1] == 0 and w.sum() > 0


def test_vol_managed_cuts_weight_after_a_volatile_month():
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(0, 0.005, 300), rng.normal(0, 0.03, 21), rng.normal(0, 0.005, 100)])
    c = 100 * np.exp(np.cumsum(r))
    p = _prices_from({"SPY": c})
    idx = p["Close"].index
    days = pd.DatetimeIndex([idx[250], idx[320], idx[400]])
    w = BY_NAME["VolManaged"].build(p, days, BY_NAME["VolManaged"].defaults)["SPY"]
    assert w.iloc[0] == 1.0  # 8% vol: below the 15% target, fully invested
    assert 0 < w.iloc[1] < 0.2  # month of 48% vol
    assert w.iloc[2] == 1.0


def test_williams_r_and_ibs_enter_on_a_close_at_the_bottom_of_the_bar():
    c = _path([(300, 0.001), (1, -0.02), (2, 0.0005)])
    p = _prices_from({"SPY": c})
    # push the drop-day close to its low and the earlier bars to mid-range
    p["Low"].iloc[300, p["Low"].columns.get_loc("SPY")] = c[300] * 0.9999
    p["High"].iloc[300, p["High"].columns.get_loc("SPY")] = c[299]
    p["Low"].iloc[299, p["Low"].columns.get_loc("SPY")] = c[299] * 0.99
    assert _run("IBS_Alone", p)["SPY"].iloc[300] == 1
    assert _run("WilliamsR2", p)["SPY"].iloc[300] == 1


# ---------- 4. names unique; grids valid ----------

def test_names_are_unique():
    names = [s.name for s in SPECS]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("spec", SPECS, ids=[s.name for s in SPECS])
def test_grid_is_valid(spec):
    assert spec.family in FAMILIES
    assert spec.source.startswith("http")
    assert spec.schedule in ("month", "week", "day")
    assert spec.at in ("open", "close")
    assert spec.asset_class == "etf"
    assert spec.notes
    assert 3 <= len(spec.grid) <= 8
    assert "asset" in spec.defaults
    seen = [spec.defaults]
    for g in spec.grid:
        assert set(g) == set(spec.defaults)  # a full parameter dict
        assert g != spec.defaults
        assert g not in seen  # no duplicates
        assert g["asset"] in ASSETS
        seen.append(g)
    if spec.family == "calendar":
        assert (spec.schedule, spec.at) == ("day", "close")
