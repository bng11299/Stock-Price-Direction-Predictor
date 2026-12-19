"""Tests for the TAA catalog (research/strategies/taa.py), on synthetic prices only:
every spec builds valid weights, none looks ahead, and the rules do what the source
says on hand-made price paths."""

import numpy as np
import pandas as pd
import pytest

from research.strategies import data as sdata
from research.strategies import taa

SPECS = {s.name: s for s in taa.SPECS}
TICKERS = sorted(taa.ALLOWED)
LATE = {"BIL": 300, "HYG": 200, "DBC": 150, "VNQ": 100, "TIP": 50}  # first valid row


def fake_etfs(n=1100, seed=0):
    """Random-walk closes for the allowed ETFs; some start late."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-01", periods=n)
    r = rng.normal(0.0003, 0.01, size=(n, len(TICKERS)))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=days, columns=TICKERS)
    for t, k in LATE.items():
        close.loc[close.index[:k], t] = np.nan
    return {"Close": close}


def _changed_after(close, cut, seed=1):
    rng = np.random.default_rng(seed)
    out = close.copy()
    later = out.index > cut
    out.loc[later] = out.loc[later] * np.exp(rng.normal(0, 0.2, size=out.loc[later].shape))
    return out


def paths(drifts, n=400, default=0.0003, noise=0.002):
    """Hand-made closes: each ticker grows at its daily drift with the same small
    alternating wiggle (so volatilities are equal and never zero)."""
    t = np.arange(n)
    days = pd.bdate_range("2015-01-01", periods=n)
    data = {a: 100 * (1 + drifts.get(a, default)) ** t * (1 + noise * (-1.0) ** t)
            for a in TICKERS}
    return pd.DataFrame(data, index=days)


def last_weights(name, drifts, default=0.0003, n=400, **params):
    close = paths(drifts, n=n, default=default)
    spec = SPECS[name]
    w = spec.build({"Close": close}, close.index[[-1]], {**spec.defaults, **params})
    return w.iloc[0]


def held(w):
    return {a: round(float(x), 6) for a, x in w.items() if x > 1e-9}


# ---------- 1. every spec and parameter set builds valid weights ----------

CASES = [(s.name, i, p) for s in taa.SPECS for i, p in enumerate([s.defaults, *s.grid])]


@pytest.mark.parametrize("name,i,params", CASES, ids=[f"{n}-{i}" for n, i, _ in CASES])
def test_build_returns_valid_weights(name, i, params):
    prices = fake_etfs()
    days = sdata.month_ends(prices["Close"].index)[10:]
    w = SPECS[name].build(prices, days, params)
    pd.testing.assert_index_equal(w.index, pd.DatetimeIndex(days))
    assert not w.isna().any().any()
    assert (w.to_numpy() >= 0).all()
    assert (w.sum(axis=1) <= 1 + 1e-9).all()
    assert set(w.columns) <= taa.ALLOWED
    if i == 0:
        assert (w.sum(axis=1) > 0).any(), "strategy never invests on random data"


# ---------- 2. no look-ahead ----------

@pytest.mark.parametrize("name", list(SPECS))
def test_weights_do_not_depend_on_later_prices(name):
    prices = fake_etfs()
    close = prices["Close"]
    days = sdata.month_ends(close.index)[10:26]
    cut = days[8]
    spec = SPECS[name]
    before = spec.build({"Close": close}, days[:9], spec.defaults)
    after = spec.build({"Close": _changed_after(close, cut)}, days[:9], spec.defaults)
    pd.testing.assert_frame_equal(before, after)


# ---------- 3. rule logic on hand-made paths ----------

def test_gem_holds_agg_when_spy_trails_bil():
    w = last_weights("GEM", {"SPY": -0.0005, "EFA": 0.001, "BIL": 0.0001, "AGG": 0.0002})
    assert held(w) == {"AGG": 1.0}


def test_gem_picks_better_stock_market_when_spy_beats_bil():
    assert held(last_weights("GEM", {"SPY": 0.001, "EFA": 0.0005, "BIL": 0.0001})) == {"SPY": 1.0}
    assert held(last_weights("GEM", {"SPY": 0.0005, "EFA": 0.001, "BIL": 0.0001})) == {"EFA": 1.0}


def test_gem_hurdle_is_bil_unless_set_to_zero():
    d = {"SPY": 0.00005, "EFA": 0.00002, "BIL": 0.0003}
    assert held(last_weights("GEM", d)) == {"AGG": 1.0}
    assert held(last_weights("GEM", d, hurdle="zero")) == {"SPY": 1.0}


def test_gem_short_bil_history_means_zero_hurdle():
    close = paths({"SPY": 0.00005, "EFA": 0.00002, "BIL": 0.0003})
    close.loc[close.index[:-50], "BIL"] = np.nan  # only 50 days of BIL
    spec = SPECS["GEM"]
    w = spec.build({"Close": close}, close.index[[-1]], spec.defaults).iloc[0]
    assert held(w) == {"SPY": 1.0}


def test_haa_goes_defensive_when_tip_momentum_is_negative():
    d = {"TIP": -0.0005, "IEF": 0.0004, "BIL": 0.0001, "SPY": 0.001}
    assert held(last_weights("HAA", d)) == {"IEF": 1.0}


def test_haa_goes_to_cash_when_ief_trails_bil_too():
    d = {"TIP": -0.0005, "IEF": -0.0002, "BIL": 0.0001}
    assert last_weights("HAA", d).sum() == 0


def test_haa_holds_top_four_when_tip_is_positive():
    d = {"SPY": 0.0011, "IWM": 0.0009, "EFA": 0.0008, "EEM": 0.0007}
    w = last_weights("HAA", d, default=0.0001)
    assert held(w) == {"SPY": 0.25, "IWM": 0.25, "EFA": 0.25, "EEM": 0.25}


def test_haa_negative_slot_goes_to_cash_when_ief_trails_bil():
    d = {"SPY": 0.001, "IWM": 0.0009, "EFA": 0.0008, "IEF": -0.0001, "BIL": 0.0001, "TIP": 0.0003}
    w = last_weights("HAA", {**d, "EEM": -0.0005, "VNQ": -0.0005, "DBC": -0.0005, "TLT": -0.0005})
    assert held(w) == {"SPY": 0.25, "IWM": 0.25, "EFA": 0.25}


def test_vaa_t1_best_risk_off_when_any_risk_on_asset_is_not_positive():
    ok = {"SPY": 0.001, "EFA": 0.0005, "EEM": 0.0003, "AGG": 0.0002}
    assert held(last_weights("VAA-G4-T1", ok)) == {"SPY": 1.0}
    bad = {**ok, "EEM": -0.0005, "SHY": 0.0001, "IEF": 0.0002, "LQD": 0.0004}
    assert held(last_weights("VAA-G4-T1", bad)) == {"LQD": 1.0}


def test_vaa_t2_splits_two_ways_then_goes_fully_defensive():
    ok = {"SPY": 0.001, "EFA": 0.0005, "EEM": 0.0003, "AGG": 0.0002}
    assert held(last_weights("VAA-G4-T2", ok)) == {"SPY": 0.5, "EFA": 0.5}
    bad = {**ok, "EEM": -0.0005, "LQD": 0.0004}
    assert held(last_weights("VAA-G4-T2", bad)) == {"LQD": 1.0}


def test_vaa_with_breadth_two_replaces_only_the_weakest_slot():
    ok = {"SPY": 0.001, "EFA": 0.0005, "EEM": -0.0003, "AGG": 0.0002, "LQD": 0.0004}
    w = last_weights("VAA-G4-T2", ok, breadth=2)
    assert held(w) == {"SPY": 0.5, "LQD": 0.5}


def test_composite_dm_module_goes_to_cash_below_bil():
    d = {"GLD": 0.0001, "TLT": 0.00005, "BIL": 0.0003, "SPY": 0.0006, "EFA": 0.0004,
         "LQD": 0.0005, "HYG": 0.0004, "VNQ": 0.0005}
    assert held(last_weights("CompositeDM", d)) == {"SPY": 0.25, "LQD": 0.25, "VNQ": 0.25}


def test_faber_holds_only_assets_above_their_sma():
    d = {"SPY": 0.001, "EFA": 0.0005, "IEF": 0.0002, "DBC": -0.001, "VNQ": 0.0003}
    assert held(last_weights("FaberGTAA5", d)) == {"SPY": 0.2, "EFA": 0.2, "IEF": 0.2, "VNQ": 0.2}


def test_faber_does_not_hold_an_asset_without_ten_month_ends():
    close = paths({"SPY": 0.001, "EFA": 0.0005, "IEF": 0.0002, "DBC": 0.0003, "VNQ": 0.0003})
    close.loc[close.index[:200], "VNQ"] = np.nan
    spec = SPECS["FaberGTAA5"]
    w = spec.build({"Close": close}, close.index[[250]], spec.defaults).iloc[0]
    assert w["VNQ"] == 0 and w["SPY"] == 0.2


def test_defense_first_fails_a_slot_to_spy_and_keeps_the_cash_slot_in_cash():
    d = {"GLD": 0.0008, "TLT": 0.0004, "BIL": 0.0001, "DBC": -0.0005}
    assert held(last_weights("DefenseFirst", d)) == {"GLD": 0.4, "TLT": 0.3, "SPY": 0.1}


def test_adm_picks_best_risky_or_best_one_month_bond():
    assert held(last_weights("ADM", {"SPY": 0.001, "EFA": 0.0005})) == {"SPY": 1.0}
    bad = {"SPY": -0.001, "EFA": -0.0005, "TLT": 0.0002, "TIP": 0.0004}
    assert held(last_weights("ADM", bad)) == {"TIP": 1.0}


def test_parity_replaces_failing_slices_with_agg():
    d = {"SPY": 0.0005, "TLT": -0.0005, "VNQ": 0.0006, "LQD": 0.0004, "GLD": 0.0005,
         "BIL": 0.0001, "AGG": 0.0003}
    assert held(last_weights("ParityAbsMom", d)) == {
        "SPY": 0.2, "VNQ": 0.2, "LQD": 0.2, "GLD": 0.2, "AGG": 0.2}


def test_paa_is_all_safe_when_every_risky_asset_is_falling():
    d = {a: -0.0005 for a in taa.PAA_DEFAULTS["risky"]} | {"SHY": 0.0001, "IEF": 0.0003}
    assert held(last_weights("PAA2", d)) == {"IEF": 1.0}


def test_paa_holds_top_six_when_all_risky_assets_rise():
    d = {"SPY": 0.0011, "QQQ": 0.001, "IWM": 0.0009, "EFA": 0.0008, "EEM": 0.0007, "VNQ": 0.0006}
    w = held(last_weights("PAA2", d))
    assert set(w) == set(d) and all(v == pytest.approx(1 / 6, abs=1e-5) for v in w.values())


def test_aaa_holds_top_five_by_six_month_return_weighted_by_inverse_vol():
    d = {"SPY": 0.001, "EFA": 0.0009, "EEM": 0.0008, "VNQ": 0.0007, "IEF": 0.0006,
         "TLT": 0.0002, "DBC": 0.0001, "GLD": 0.0001}
    w = last_weights("AAA", d)
    assert set(held(w)) == {"SPY", "EFA", "EEM", "VNQ", "IEF"}
    assert w.sum() == pytest.approx(1.0)
    assert all(w[a] == pytest.approx(0.2, abs=0.03) for a in held(w))


def test_kda_protection_and_full_investment():
    bad = {"EEM": -0.0005, "AGG": -0.0005, "IEF": 0.0004, "SPY": 0.001}
    assert held(last_weights("KDA-DAA", bad)) == {"IEF": 1.0}
    both_bad_no_bonds = {"EEM": -0.0005, "AGG": -0.0005, "IEF": -0.0004}
    assert last_weights("KDA-DAA", both_bad_no_bonds).sum() == 0
    good = last_weights("KDA-DAA", {"AGG": 0.0005})
    assert good.sum() == pytest.approx(1.0)
    assert (good > 0).sum() == 5


def test_baa_aggressive_offense_and_defense():
    on = {"SPY": 0.0005, "EFA": 0.0005, "EEM": 0.0005, "AGG": 0.0005, "QQQ": 0.001}
    assert held(last_weights("BAA-Aggressive", on)) == {"QQQ": 1.0}
    off = {"AGG": -0.0005, "TIP": 0.0006, "IEF": 0.0005, "LQD": 0.0004, "BIL": 0.0001,
           "DBC": -0.0003, "TLT": -0.0003}
    w = held(last_weights("BAA-Aggressive", off))
    assert w == {a: pytest.approx(1 / 3, abs=1e-5) for a in ("TIP", "IEF", "LQD")}


def test_baa_defense_slot_below_bil_stays_cash():
    off = {"AGG": -0.0005, "TIP": 0.0006, "BIL": 0.0003, "IEF": -0.0001, "LQD": -0.0001,
           "DBC": -0.0003, "TLT": -0.0003}
    assert held(last_weights("BAA-Aggressive", off)) == {"TIP": pytest.approx(1 / 3, abs=1e-5)}


def test_daa_cash_fraction_follows_the_canaries():
    bonds = {"SHY": 0.0001, "IEF": 0.0002, "LQD": 0.0004}
    both = {"EEM": -0.0005, "AGG": -0.0005, **bonds}
    assert held(last_weights("DAA-G12", both)) == {"LQD": 1.0}
    one = last_weights("DAA-G12", {"AGG": -0.0005, **bonds})
    assert one.sum() == pytest.approx(1.0) and one["LQD"] >= 0.5 - 1e-9


def test_percentile_channels_long_only_the_rising_asset():
    d = {"SPY": 0.001, "VNQ": -0.0005, "LQD": -0.0005, "DBC": -0.0005}
    w = last_weights("PercentileChannels", d, n=450)
    assert held(w).keys() == {"SPY"}
    assert w["SPY"] == pytest.approx(0.25, abs=0.02)


def test_classical_aa_caps_and_target_vol():
    prices = fake_etfs(seed=3)
    days = sdata.month_ends(prices["Close"].index)[14:]
    spec = SPECS["ClassicalAA"]
    for params in (spec.defaults, spec.grid[0]):
        w = spec.build(prices, days, params)
        assert (w.drop(columns="IEF") <= params["cap"] + 1e-9).all().all()
        assert (w.sum(axis=1) <= 1 + 1e-9).all()


def test_cap_weights_spreads_excess_and_leaves_the_rest_in_cash():
    d = pd.Series([0.7, 0.2, 0.1], index=list("abc"))
    w = taa._cap_weights(d, pd.Series(0.25, index=d.index))
    assert (w <= 0.25 + 1e-12).all() and w.sum() == pytest.approx(0.75)
    free = taa._cap_weights(d, pd.Series([0.25, 1.0, 1.0], index=d.index))
    assert free["a"] == pytest.approx(0.25) and free.sum() == pytest.approx(1.0)


# ---------- 4. catalog hygiene ----------

def test_names_are_unique_and_specs_are_well_formed():
    names = [s.name for s in taa.SPECS]
    assert len(names) == len(set(names))
    for s in taa.SPECS:
        assert s.family == "taa" and s.schedule == "month" and s.at == "close"
        assert s.asset_class == "etf" and s.source.startswith("http") and s.notes


def test_grids_are_full_parameter_dicts_that_differ_from_defaults():
    for s in taa.SPECS:
        assert 3 <= len(s.grid) <= 8, s.name
        for g in s.grid:
            assert set(g) == set(s.defaults), s.name
            assert g != s.defaults, s.name
        assert len({repr(sorted(g.items())) for g in s.grid}) == len(s.grid), s.name


def test_grid_changes_the_weights_somewhere():
    """A parameter the build ignores would show up as a grid entry identical to the
    default on every day; check each grid entry moves at least one row."""
    prices = fake_etfs(seed=5)
    days = sdata.month_ends(prices["Close"].index)[10:]
    for s in taa.SPECS:
        base = s.build(prices, days, s.defaults)
        same = [i for i, g in enumerate(s.grid)
                if s.build(prices, days, g).reindex(columns=base.columns, fill_value=0.0).equals(base)]
        assert len(same) < len(s.grid), f"{s.name}: grid never changes weights"
        assert not same, f"{s.name}: grid entries {same} give the same weights as defaults"
