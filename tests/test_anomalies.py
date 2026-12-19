"""Synthetic-price tests for the stock anomalies and the ETF trend/sector specs."""

import numpy as np
import pandas as pd
import pytest

from research.strategies import anomalies as an
from research.strategies.data import month_ends

STOCKS = [f"S{i:02d}" for i in range(40)]


def panel(cols, n=1400, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2008-01-01", periods=n)
    mkt = rng.normal(0.0003, 0.01, size=(n, 1))
    r = mkt * rng.uniform(0.3, 1.7, size=(1, len(cols))) + rng.normal(0, 0.012, size=(n, len(cols)))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=days, columns=cols)
    opens = close.shift(1).fillna(close.iloc[0]) * np.exp(rng.normal(0, 0.004, size=close.shape))
    out = {"Close": close, "Open": opens, "High": np.maximum(close, opens) * 1.01,
           "Low": np.minimum(close, opens) * 0.99, "Volume": close * 0 + 1e6}
    if "^IRX" in cols:
        out["Close"]["^IRX"] = 2.0
    return out


def stock_panel(**kw):
    p = panel(STOCKS + ["SPY", "TLT", "^VIX"], **kw)
    days = p["Close"].index
    ev = [(s, d) for i, s in enumerate(STOCKS) for d in days[20 + i % 40::63]]
    p["events"] = pd.DataFrame(ev, columns=["Ticker", "Date"])
    return p


def etf_panel(**kw):
    return panel(sorted(set(an.SECTORS + an.TREND_ETFS)) + ["^IRX"], **kw)


def prices_for(spec, **kw):
    return stock_panel(**kw) if spec.asset_class == "stock" else etf_panel(**kw)


def days_for(spec, close):
    if spec.schedule == "day":
        return close.index[300:700]
    return month_ends(close.index)[14:40]


def perturb_after(p, cut, seed=5):
    rng = np.random.default_rng(seed)
    out = {}
    for k, v in p.items():
        if k == "events":
            out[k] = v
            continue
        v = v.copy()
        later = v.index > cut
        numeric = [c for c in v.columns if c != "^IRX"]
        v.loc[later, numeric] = v.loc[later, numeric] * np.exp(rng.normal(0, 0.3, size=v.loc[later, numeric].shape))
        out[k] = v
    return out


@pytest.mark.parametrize("spec", an.SPECS, ids=lambda s: s.name)
def test_builds_on_defaults_and_grid(spec):
    p = prices_for(spec)
    days = days_for(spec, p["Close"])
    for params in [spec.defaults, *spec.grid]:
        w = spec.build(p, days, params)
        assert list(w.index) == list(days)
        filled = w.dropna(how="all")
        assert len(filled) > 0
        assert np.isfinite(filled.to_numpy()).all()
        if spec.asset_class == "stock":
            if spec.name == "BAB":  # beta-neutral, not dollar-neutral: the low-beta leg is levered
                assert (filled.abs().sum(axis=1) <= params["max_gross"] + 1e-9).all()
            elif params.get("long_short") is False:
                assert (filled >= 0).all().all()
            else:
                assert (filled.sum(axis=1).abs() < 1e-9).all()
        else:
            assert (filled >= -1e-12).all().all()
            assert (filled.sum(axis=1) <= 1 + 1e-9).all()


@pytest.mark.parametrize("spec", an.SPECS, ids=lambda s: s.name)
def test_no_look_ahead(spec):
    p = prices_for(spec)
    days = days_for(spec, p["Close"])
    cut = days[len(days) // 2]
    upto = days[days <= cut]
    a = spec.build(p, upto, spec.defaults)
    b = spec.build(perturb_after(p, cut), upto, spec.defaults)
    pd.testing.assert_frame_equal(a, b)


def test_names_unique_and_grids_differ():
    names = [s.name for s in an.SPECS]
    assert len(names) == len(set(names))
    for s in an.SPECS:
        assert all(g != s.defaults for g in s.grid)


def test_momentum_buys_winners():
    p = stock_panel()
    c = p["Close"]
    c.loc[:, "S00"] = 100 * np.exp(np.linspace(0, 2, len(c)))  # steady winner
    c.loc[:, "S01"] = 100 * np.exp(np.linspace(0, -2, len(c)))  # steady loser
    days = month_ends(c.index)[20:22]
    w = an.momentum(p, days, an.MOM)
    assert (w["S00"] > 0).all() and (w["S01"] < 0).all()


def test_reversal_buys_losers():
    p = stock_panel()
    c = p["Close"]
    day = month_ends(c.index)[20]
    i = c.index.get_loc(day)
    c.iloc[i - 20:i + 1, c.columns.get_loc("S03")] *= np.linspace(1, 0.6, 21)
    w = an.short_term_reversal(p, pd.DatetimeIndex([day]), {"months": 1, "q": 0.2})
    assert w["S03"].iloc[0] > 0


def test_low_vol_long_only_holds_calm_stocks():
    p = stock_panel()
    c = p["Close"]
    c.loc[:, "S05"] = 100 * np.exp(np.cumsum(np.full(len(c), 0.0001)))
    day = month_ends(c.index)[20]
    w = an.low_vol(p, pd.DatetimeIndex([day]), {"days": 252, "q": 0.2, "long_short": False})
    assert w["S05"].iloc[0] > 0 and (w.to_numpy() >= 0).all()


def test_concentrated_momentum_trades_only_in_december():
    p = stock_panel()
    days = month_ends(p["Close"].index)[14:40]
    w = an.concentrated_momentum(p, days, {"months": 12, "n": 10, "every": 12})
    traded = w.dropna(how="all").index
    assert len(traded) > 0 and all(d.month == 12 for d in traded)


def test_sector_rotation_respects_trend_filter():
    p = etf_panel()
    c = p["Close"]
    for s in an.SECTORS:
        c[s] = 100 * np.exp(np.linspace(0, -1, len(c)))  # every sector falling
    day = month_ends(c.index)[30]
    w = an.sector_rotation(p, pd.DatetimeIndex([day]), {"months": 12, "top": 3, "trend": True})
    assert w.to_numpy().sum() == 0


def test_announcement_premium_uses_only_past_announcements():
    p = stock_panel()
    day = month_ends(p["Close"].index)[30]
    future = p["events"].copy()
    future["Date"] = future["Date"] + pd.Timedelta(days=4000)  # all far in the future
    p2 = {**p, "events": future}
    w = an.announcement_premium(p2, pd.DatetimeIndex([day]), {"long_short": True})
    assert w.to_numpy().sum() == 0 and np.abs(w.to_numpy()).sum() == 0


@pytest.mark.parametrize("fn,params", [
    (an.pead_ear, {"window": 3, "hold": 60, "q": 0.2}),
    (an.announcement_premium, {"long_short": True}),
])
def test_earnings_books_skip_stocks_without_a_price(fn, params):
    """A ticker whose earnings history predates its prices (old GM vs new GM) gets no weight."""
    p = stock_panel()
    c = p["Close"]
    c.loc[c.index[:900], "S07"] = np.nan
    days = c.index[400:800] if fn is an.pead_ear else month_ends(c.index)[20:38]
    w = fn(p, days, params)
    assert (w["S07"] == 0).all()
