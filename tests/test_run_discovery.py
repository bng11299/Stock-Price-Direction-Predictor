"""The discovery runner end to end on synthetic prices: every trial is counted, combinations
are built from the published versions, the frozen list is capped, and recipes rebuild."""

import json

import numpy as np
import pandas as pd

from research.strategies import anomalies, run_discovery, trials
from research.strategies.data import ETFS
from tests.test_anomalies import STOCKS, panel


def make_runner(names):
    etfs = panel(ETFS + ["^VIX", "^IRX"], n=2600, seed=1)
    stocks = panel(STOCKS + ["SPY", "TLT", "^VIX"], n=2600, seed=2)
    stocks["Close"].index = etfs["Close"].index
    for k in stocks:
        stocks[k].index = etfs["Close"].index
    days = stocks["Close"].index
    events = pd.DataFrame([(s, d) for i, s in enumerate(STOCKS) for d in days[20 + i:: 63]],
                          columns=["Ticker", "Date"])
    r = trials.Runner(etfs, stocks, events, "2009-01-01")
    r.specs = {s.name: s for s in anomalies.SPECS if s.name in names}
    return r


def test_runner_counts_every_trial_and_freezes(tmp_path):
    names = ["STR_1M", "SECTOR_ROT", "TSMOM_ETF"]
    runner = make_runner(names)
    ledger, meta = run_discovery.run(runner, start="2010-01-01", end="2017-12-31",
                                     out_dir=tmp_path, max_frozen=4)
    specs = [runner.specs[n] for n in names]
    n_base = sum(1 + len(s.grid) for s in specs)
    n_pairs = 3
    n_triples = 1 * 2
    n_overlay = 3 * 2
    n_ens = 3
    assert meta["trials_raw"] == len(ledger) == n_base + n_pairs + n_triples + n_overlay + n_ens
    assert 1 <= meta["trials_effective"] <= meta["trials_raw"]
    assert "error" not in ledger or ledger["error"].isna().all(), ledger.get("error").dropna().tolist()
    assert ledger["appraisal_m"].notna().all()
    assert len(meta["frozen"]) <= 4
    saved = json.loads((tmp_path / "frozen.json").read_text())
    assert saved["trials_raw"] == meta["trials_raw"]
    # A frozen recipe rebuilds to the same returns from its JSON.
    rec = saved["frozen"][0]["recipe"]
    again = make_runner(names).returns(rec)
    pd.testing.assert_series_equal(runner.returns(rec), again)


def test_random_prices_do_not_pass_the_bar(tmp_path):
    runner = make_runner(["STR_1M", "SECTOR_ROT", "TSMOM_ETF", "MOM_12_1"])
    ledger, meta = run_discovery.run(runner, start="2010-01-01", end="2017-12-31", out_dir=tmp_path)
    assert not any(f["passed_bar"] for f in meta["frozen"])
    assert np.isfinite(ledger["dsr_eff"].dropna()).all()


def test_overlays_are_decided_before_they_apply():
    """Regime and vol-target exposures must use month-end values, applied from the next day."""
    idx = pd.bdate_range("2020-01-01", periods=60)
    x = pd.DataFrame({"a": np.arange(60, dtype=float)}, index=idx)
    held = trials._monthly_hold(x)
    jan_end = idx[idx.month == 1][-1]
    first_feb = idx[idx.month == 2][0]
    assert np.isnan(held.loc[jan_end, "a"])  # nothing known before the first month end
    assert held.loc[first_feb, "a"] == x.loc[jan_end, "a"]


def test_stock_trials_are_judged_against_the_survivor_portfolio():
    """Holding every stock equally earns the survivor premium; against the equal-weight
    benchmark that is no alpha at all. ETF trials keep SPY as the benchmark."""
    runner = make_runner(["LOW_VOL", "TSMOM_ETF"])
    hold_all = {"kind": "base", "spec": "LOW_VOL", "params": {"days": 21, "q": 1.0, "long_short": False}}
    s = runner.score(hold_all, "2010-01-01", "2017-12-31")
    assert s["benchmark"] == "EW143"
    assert abs(s["alpha_ann"]) < 0.01 and s["beta"] > 0.9
    assert "spy_alpha_ann" in s
    etf = {"kind": "base", "spec": "TSMOM_ETF", "params": runner.specs["TSMOM_ETF"].defaults}
    assert runner.score(etf, "2010-01-01", "2017-12-31")["benchmark"] == "SPY"
    mixed = {"kind": "blend", "weights": "equal", "parts": [hold_all, etf]}
    assert runner.score(mixed, "2010-01-01", "2017-12-31")["benchmark"] == "EW143"


def test_validation_helpers():
    from research.strategies import run_validation as rv
    from research.strategies import stats

    assert list(stats.holm([0.001, 0.04, 0.03])) == [True, False, False]
    assert list(stats.holm([0.001, 0.01, 0.02], alpha=0.05)) == [True, True, True]
    runner = make_runner(["TSMOM_ETF"])
    spy = runner.spy
    a, _ = stats.alpha_daily(spy.loc["2010":"2015"], runner.cash, spy)
    assert abs(a) < 1e-9
    bonds = rv.control_returns(runner, {"IEF": 1.0}, "month")
    ief = runner.etfs["Close"]["IEF"].pct_change(fill_method=None).fillna(0.0)
    a2, _ = stats.alpha_two_factor(bonds.loc["2010":"2015"], runner.cash, spy, ief)
    assert abs(a2) < 0.005  # holding the bond fund is not alpha once bonds are a factor
    half = rv.control_returns(runner, {"SPY": 0.5}, "day")
    row = rv.judge(runner, half, spy, "2010-01-01", "2015-12-31")
    assert abs(row["beta"] - 0.5) < 0.02
    row.update({"alpha_ann_2x": row["alpha_ann"], "cagr_2x": row["cagr"]})
    assert not rv.bars(row)
