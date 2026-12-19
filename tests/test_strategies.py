"""Tests for the strategy-search harness: no look-ahead, costs, cash, the trading delay,
the date cut, and the multiple-trials correction."""

import math

import numpy as np
import pandas as pd
import pytest

from research.strategies import blocks, engine, stats
from research.strategies import data as sdata


def fake_prices(n=900, assets=("A", "B", "C", "D"), seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-01", periods=n)
    r = rng.normal(drift, 0.01, size=(n, len(assets)))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=days, columns=list(assets))
    opens = close.shift(1).fillna(close.iloc[0]) * np.exp(rng.normal(0, 0.003, size=close.shape))
    return {"Open": opens, "Close": close}


def test_engine_rejects_same_day_trading():
    p = fake_prices()
    t = pd.DataFrame({"A": [1.0]}, index=[p["Close"].index[10]])
    with pytest.raises(ValueError):
        engine.backtest(t, p, pd.Series(0.0, index=p["Close"].index), 0, lag=0)


def test_engine_buy_and_hold_matches_price():
    p = fake_prices()
    c = p["Close"]
    t = pd.DataFrame({"A": [1.0]}, index=[c.index[0]])
    out = engine.backtest(t, p, pd.Series(0.0, index=c.index), cost_bp=0, lag=1)
    growth = (1 + out["ret"]).prod()
    assert growth == pytest.approx(c["A"].iloc[-1] / c["A"].iloc[1], rel=1e-9)


def test_engine_first_day_after_decision_is_not_earned():
    """Decided at close of day 0, traded at close of day 1: day 1's move must not count."""
    p = fake_prices()
    c = p["Close"]
    t = pd.DataFrame({"A": [1.0]}, index=[c.index[0]])
    out = engine.backtest(t, p, pd.Series(0.0, index=c.index), cost_bp=0, lag=1)
    assert out["ret"].iloc[1] == 0.0
    assert out["ret"].iloc[2] == pytest.approx(c["A"].iloc[2] / c["A"].iloc[1] - 1)


def test_engine_open_execution_splits_the_day():
    p = fake_prices()
    c, o = p["Close"], p["Open"]
    t = pd.DataFrame({"A": [1.0]}, index=[c.index[0]])
    out = engine.backtest(t, p, pd.Series(0.0, index=c.index), cost_bp=0, lag=1, at="open")
    assert out["ret"].iloc[1] == pytest.approx(c["A"].iloc[1] / o["A"].iloc[1] - 1)


def test_engine_cost_charged_on_turnover():
    p = fake_prices()
    c = p["Close"]
    zero = pd.Series(0.0, index=c.index)
    t = pd.DataFrame({"A": [1.0, 0.0]}, index=[c.index[0], c.index[5]])
    free = engine.backtest(t, p, zero, cost_bp=0)
    paid = engine.backtest(t, p, zero, cost_bp=10)
    assert paid["turnover"].sum() == pytest.approx(2.0)
    lost = (1 + free["ret"]).prod() / (1 + paid["ret"]).prod()
    assert lost == pytest.approx(1 / ((1 - 0.001) ** 2), rel=1e-3)


def test_engine_uninvested_money_earns_cash():
    p = fake_prices()
    c = p["Close"]
    cash = pd.Series(0.0001, index=c.index)
    t = pd.DataFrame({"A": [0.0]}, index=[c.index[0]])
    out = engine.backtest(t, p, cash, cost_bp=0)
    assert (1 + out["ret"].iloc[1:]).prod() == pytest.approx(1.0001 ** (len(c) - 1))


def test_engine_refuses_weight_without_price():
    p = fake_prices()
    p["Close"].iloc[:50, 1] = np.nan
    t = pd.DataFrame({"B": [1.0]}, index=[p["Close"].index[5]])
    with pytest.raises(ValueError):
        engine.backtest(t, p, pd.Series(0.0, index=p["Close"].index), 0)


def test_cash_return_uses_previous_days_yield():
    irx = pd.Series([5.0, 0.0, 0.0], index=pd.bdate_range("2020-01-01", periods=3))
    r = sdata.cash_returns(irx)
    assert r.iloc[0] == 0.0
    assert r.iloc[1] == pytest.approx(1.05 ** (1 / 252) - 1)
    assert r.iloc[2] == 0.0


def _changed_after(close, cut, seed=1):
    rng = np.random.default_rng(seed)
    out = close.copy()
    later = out.index > cut
    out.loc[later] = out.loc[later] * np.exp(rng.normal(0, 0.2, size=out.loc[later].shape))
    return out


@pytest.mark.parametrize("build", [
    lambda c, d: blocks.rotation(c, d, ["A", "B", "C"], ["D"], "13612w", top=2,
                                 canary=["A", "B"], canary_breadth=1),
    lambda c, d: blocks.rotation(c, d, ["A", "B", "C"], ["D"], "ret", {"months": 6}, top=1,
                                 weighting="inv_vol"),
    lambda c, d: blocks.trend_switch(c, d, {"A": 0.5, "B": 0.5}, rule="sma", rule_days=100),
    lambda c, d: blocks.vol_target(c, d, {"A": 0.6, "B": 0.4}),
    lambda c, d: blocks.xsec(c, d, lambda cc, dd: blocks.total_return(cc, dd, 6, 1), quantile=0.25),
])
def test_weights_do_not_depend_on_later_prices(build):
    p = fake_prices(assets=tuple("ABCDEFGHIJKLMNOPQRSTUVWX"))
    close = p["Close"]
    days = sdata.month_ends(close.index)[14:30]
    cut = days[8]
    before = build(close, days[:9])
    after = build(_changed_after(close, cut), days[:9])
    pd.testing.assert_frame_equal(before, after)


def test_timing_does_not_depend_on_later_prices():
    p = fake_prices()
    close = p["Close"]
    days = close.index[300:400]
    sig = lambda s: s.iloc[-1] < s.tail(5).mean()
    a = blocks.timing(close, days[:50], "A", sig)
    b = blocks.timing(_changed_after(close, days[49]), days[:50], "A", sig)
    pd.testing.assert_frame_equal(a, b)


def test_loaders_require_and_apply_end(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        sdata.load_etfs(None)
    days = pd.bdate_range("2018-12-27", periods=6)
    rows = [{"Date": d, "Ticker": t, "Open": 1, "High": 1, "Low": 1, "Close": 1, "Volume": 1}
            for d in days for t in ("SPY", "TLT")]
    f = tmp_path / "etf.csv.gz"
    pd.DataFrame(rows).to_csv(f, index=False)
    monkeypatch.setattr(sdata, "ETF_CACHE", f)
    wide = sdata.load_etfs("2018-12-31")
    assert wide["Close"].index.max() <= pd.Timestamp("2018-12-31")


def test_periods_are_in_order():
    order = [sdata.EVAL_START, sdata.DISCOVERY_END, sdata.VALIDATION_END, sdata.HOLDOUT_END]
    assert [pd.Timestamp(x) for x in order] == sorted(pd.Timestamp(x) for x in order)


def test_expected_max_sharpe_grows_with_trials():
    a = stats.expected_max_sr(10, 0.01)
    b = stats.expected_max_sr(1000, 0.01)
    assert 0 < a < b
    assert stats.expected_max_sr(1, 0.01) == 0.0


def test_psr_half_at_threshold():
    assert stats.psr(0.2, 0.2, 120, 0.0, 3.0) == pytest.approx(0.5)


def test_effective_trials_counts_duplicates_once():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(120, 3))
    copies = np.hstack([base, base + 1e-9 * rng.normal(size=base.shape)])
    assert stats.effective_trials(copies, 0.99) == 3


def test_score_on_spy_itself_has_no_alpha():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2010-01-01", periods=1500)
    spy = pd.Series(rng.normal(0.0004, 0.01, len(days)), index=days)
    cash = pd.Series(0.0, index=days)
    s = stats.score(spy, cash, spy)
    assert s["beta"] == pytest.approx(1.0)
    assert abs(s["alpha_ann"]) < 1e-9


def test_fake_market_best_of_many_rules_fails_the_deflated_bar():
    """On random-walk prices, the best of many rotation rules must not pass the
    deflated Sharpe bar (probability above 0.95)."""
    p = fake_prices(n=2600, assets=tuple("ABCDEF"), seed=11)
    c = p["Close"]
    cash = pd.Series(0.0, index=c.index)
    days = sdata.month_ends(c.index)[13:]
    spy = c["A"].pct_change().fillna(0)
    results = []
    for months in (1, 3, 6, 9, 12):
        for top in (1, 2, 3):
            t = blocks.rotation(c, days, ["B", "C", "D", "E", "F"], [], "ret", {"months": months}, top=top)
            out = engine.backtest(t, p, cash, cost_bp=5)
            sc = stats.score(out["ret"].loc[days[0]:], cash, spy)
            results.append(sc)
    srs = [r["appraisal_m"] for r in results]
    best = max(results, key=lambda r: r["appraisal_m"])
    dsr, _ = stats.deflated_sharpe(best["appraisal_m"], best["n_months"], best["skew"], best["kurt"], srs)
    assert not math.isnan(dsr)
    assert dsr < 0.95
