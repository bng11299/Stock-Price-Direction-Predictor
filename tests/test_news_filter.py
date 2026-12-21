"""Search 6: news markers, coverage, the candidate filters and the run guards."""

import numpy as np
import pandas as pd
import pytest

from research import news_filter as nf
from research import run_news_filter as run

DAYS = pd.bdate_range("2017-01-02", "2019-12-31")
STOCKS = ["A", "B", "C"]


def frame(value=False):
    return pd.DataFrame(value, index=DAYS, columns=STOCKS)


def fake_preds(seed=0, n_days=200):
    rng = np.random.default_rng(seed)
    days = DAYS[-n_days:]
    rows = [(d, s) for d in days for s in STOCKS * 10]
    pred = pd.DataFrame(rows, columns=["Date", "Ticker"])
    pred["Ticker"] = [f"{t}{i % 10}" for i, t in enumerate(pred["Ticker"])]
    pred["y"] = rng.integers(0, 2, len(pred))
    pred["p"] = rng.uniform(0, 1, len(pred))
    pred["base"] = 1
    pred["ret"] = rng.normal(0, 0.01, len(pred))
    return pred


def test_coverage_uses_only_the_previous_year():
    has = frame()
    has.loc["2018-01-01":"2018-03-31", "A"] = True  # 64 days in 2018
    has.loc["2019-01-01":"2019-12-31", "B"] = True  # lots in 2019, none in 2018
    cov = nf.coverage(has)
    assert cov.loc["2019-06-03", "A"] and not cov.loc["2018-06-01", "A"]
    assert not cov.loc["2019-06-03", "B"]  # same-year news does not count


def test_markers_align_to_the_prediction_day():
    has, earn = frame(), frame()
    d = DAYS[100]
    has.loc[d, "A"] = True
    earn.loc[d, "B"] = True
    m = nf.markers(has, earn)
    assert m["news_known"].loc[d, "A"]
    assert m["earn_known"].loc[d, "B"] and m["earn_known"].loc[DAYS[99], "B"]  # scheduled, so known a day early
    assert not m["earn_known"].loc[DAYS[98], "B"]
    assert m["news_window"].loc[DAYS[99], "A"] and m["news_window"].loc[DAYS[98], "A"]
    assert not m["news_window"].loc[d, "A"]


def test_known_markers_ignore_later_news():
    rng = np.random.default_rng(0)
    has = pd.DataFrame(rng.random((len(DAYS), 3)) < 0.3, index=DAYS, columns=STOCKS)
    earn = pd.DataFrame(rng.random((len(DAYS), 3)) < 0.02, index=DAYS, columns=STOCKS)
    cut = DAYS[500]
    has2, earn2 = has.copy(), earn.copy()
    later = DAYS > cut
    has2.loc[later] = ~has2.loc[later]
    earn2.loc[DAYS > DAYS[501]] = ~earn2.loc[DAYS > DAYS[501]]  # earnings known one day ahead
    a, b = nf.markers(has, earn), nf.markers(has2, earn2)
    for name in ("news_known", "earn_known", "covered"):
        pd.testing.assert_frame_equal(a[name].loc[:cut], b[name].loc[:cut])


def test_lookup_reads_the_right_cells():
    f = frame(0.0)
    f.loc[DAYS[3], "B"] = 7.0
    pred = pd.DataFrame({"Date": [DAYS[3], DAYS[3], DAYS[4]], "Ticker": ["B", "A", "Z"]})
    out = nf.lookup(f, pred)
    assert out[0] == 7.0 and out[1] == 0.0 and np.isnan(out[2])


def make_attached(seed=0, n_days=200):
    pred = fake_preds(seed, n_days)
    rng = np.random.default_rng(seed + 1)
    for col in ("news_known", "earn_known", "news_window"):
        pred[col] = rng.random(len(pred)) < 0.3
    pred["covered"] = rng.random(len(pred)) < 0.8
    pred["tone_x"] = np.where(pred["news_known"], rng.normal(0, 1, len(pred)), np.nan)
    return pred


def test_candidates_filter_and_switch_as_registered():
    xs, up = make_attached(0), make_attached(5)
    c = nf.candidates(xs, up)
    kept, ref = c["C2"]
    assert ref["covered"].all() and not (kept["news_known"] | kept["earn_known"]).any()
    kept, ref = c["C3"]
    assert len(ref) == len(xs) and not kept["earn_known"].any()
    switched, _ = c["C4"]
    tone_rows = switched["news_known"] & switched["tone_x"].notna()
    assert set(switched.loc[tone_rows, "p"].unique()) <= {0.0, 1.0}
    assert ((switched.loc[tone_rows, "p"] == 1.0) == (switched.loc[tone_rows, "tone_x"] > 0)).all()
    kept, _ = c["C5"]
    k = kept[kept["news_known"] & kept["tone_x"].notna()]
    assert (np.sign(k["tone_x"]) == np.sign(k["p"] - 0.5)).all()
    kept, ref = c["C6"]
    assert not (kept["news_known"] | kept["earn_known"]).any()


def test_lift_of_unfiltered_model_is_zero():
    pred = make_attached()
    mean, _ = nf.lift(pred, pred)
    assert mean == 0.0


def test_fake_market_finds_nothing():
    xs, up = make_attached(0), make_attached(5)
    for name, (kept, ref) in nf.candidates(nf.shuffle_outcomes(xs), nf.shuffle_outcomes(up)).items():
        s = nf.score_candidate(kept, ref)
        assert abs(s["edge_t"]) < 3.5, name
    d = nf.diagnostic(nf.shuffle_outcomes(xs))
    assert abs(d["difference_t"]) < 3.5


def test_shuffle_keeps_each_days_outcomes():
    pred = fake_preds()
    out = nf.shuffle_outcomes(pred)
    assert (out.groupby("Date")["y"].sum() == pred.groupby("Date")["y"].sum()).all()


def test_a_real_quiet_day_signal_is_found():
    """If the model is right on quiet rows and random on news rows, C1 and C2 must show it."""
    pred = make_attached(2, n_days=600)
    quiet = ~pred["news_window"] & ~pred["news_known"] & ~pred["earn_known"]
    pred.loc[quiet, "y"] = (pred.loc[quiet, "p"] > 0.5).astype(int).where(
        np.random.default_rng(9).random(quiet.sum()) < 0.7, 1 - (pred.loc[quiet, "p"] > 0.5).astype(int))
    pred.loc[quiet, "base"] = 1
    d = nf.diagnostic(pred)
    assert d["difference"] > 0 and d["difference_t"] > 3
    kept, ref = nf.candidates(pred, pred)["C2"]
    assert nf.score_candidate(kept, ref)["lift"] > 0


def test_pick_always_takes_the_reference_and_caps_at_three():
    t = pd.DataFrame({"candidate": ["C2", "C3", "C4", "C5", "C6"], "lift_t": [0.1, 5, 4, 3.5, 3.2],
                      "edge_t": [9.0, 0, 0, 0, 0]})
    assert run.pick(t) == ["C2", "C3", "C4"]
    t["lift_t"] = 0.0  # a high edge alone (inherited from the unfiltered model) is not enough
    assert run.pick(t) == ["C2"]


def test_claim_refuses_a_second_run(tmp_path):
    path = tmp_path / "x.csv"
    run.claim(path)
    with pytest.raises(FileExistsError):
        run.claim(path)


def test_stage_ends_are_in_order_and_before_the_news_ends():
    from research.news import LAST_GOOD_DAY

    assert pd.Timestamp(run.STAGES["choose"]["end"]) < pd.Timestamp(run.STAGES["test"]["end"])
    assert pd.Timestamp(run.STAGES["test"]["end"]) <= pd.Timestamp(LAST_GOOD_DAY)


def test_c5_keeps_ties():
    """A tone exactly at the day's median, or a model exactly at 0.5, is not a disagreement."""
    xs = make_attached(0)
    xs["news_known"], xs["covered"] = True, True
    xs["tone_x"] = 0.0
    kept, ref = nf.candidates(xs, make_attached(5))["C5"]
    assert len(kept) == len(ref)
    xs["tone_x"], xs["p"] = 1.0, 0.5
    kept, ref = nf.candidates(xs, make_attached(5))["C5"]
    assert len(kept) == len(ref)


def test_lift_within_ignores_stock_mix():
    """Keeping only the stocks the model happens to be good at is not a quiet-day effect."""
    pred = make_attached(3, n_days=600)
    good = pred["Ticker"].str.startswith("A")
    hit = np.random.default_rng(4).random(good.sum()) < 0.7
    right = (pred.loc[good, "p"] > 0.5).astype(int)
    pred.loc[good, "y"] = right.where(hit, 1 - right)
    kept = pred[good]  # a "filter" that just keeps the predictable stocks
    s = nf.score_candidate(kept, pred)
    assert s["lift"] > 0 and abs(s["lift_within"]) < abs(s["lift"]) / 3
