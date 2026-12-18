import numpy as np
import pandas as pd
import pytest

from research import run_events
from research.evaluate import MODELS
from research.events import (
    EVENT,
    EVENT_CONTEXT,
    HORIZONS,
    event_frames,
    event_score,
    event_t,
    event_table,
    event_walk_forward,
    label_col,
    return_col,
    rule_predictions,
    with_event_context,
)
from research.panel import build_panel
from research.run_events import (
    REFERENCE,
    SELECTION,
    candidates,
    check_events_look_real,
    select,
)

STOCKS = [f"S{i:02d}" for i in range(40)]
SYMBOLS = STOCKS + ["SPY", "^VIX", "TLT"]
N_DAYS = 1500
EVERY = 63  # one announcement a quarter


def make_events(days):
    rows = [(stock, days[t]) for i, stock in enumerate(STOCKS) for t in range(70 + i, len(days), EVERY)]
    return pd.DataFrame(rows, columns=["Ticker", "Date"])


def make_wide(seed=0, jump=0.0, drift=0.0, jump_from=0):
    """Random prices. With `jump`, each stock moves that much (up or down) on
    its announcement days; with `drift`, it then moves `drift` a day the same
    way (negative: the opposite way) for the next 20 days. Announcements
    before day number `jump_from` are left as ordinary days."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", periods=N_DAYS)
    returns = rng.normal(0, 0.01, (N_DAYS, len(SYMBOLS)))
    events = make_events(days)
    for stock, day in zip(events["Ticker"], events["Date"]):
        t, s = days.get_loc(day), SYMBOLS.index(stock)
        sign = rng.choice([-1.0, 1.0])
        if t >= jump_from:
            returns[t, s] += sign * jump
            returns[t + 1 : t + 21, s] += sign * drift

    close = 100 * np.exp(np.cumsum(returns, axis=0))
    open_ = close * np.exp(rng.normal(0, 0.004, close.shape))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, close.shape))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, close.shape))
    volume = rng.integers(1_000_000, 5_000_000, close.shape).astype(float)

    def frame(values):
        return pd.DataFrame(values, index=days, columns=SYMBOLS)

    wide = {"Open": frame(open_), "High": frame(high), "Low": frame(low), "Close": frame(close), "Volume": frame(volume)}
    return wide, events


@pytest.fixture(scope="module")
def noise():
    wide, events = make_wide()
    frames = event_frames(wide, events)
    panel = build_panel(wide)
    return wide, events, frames, panel, event_table(panel, frames)


def planted_table(drift):
    wide, events = make_wide(seed=5, jump=0.05, drift=drift)
    frames = event_frames(wide, events)
    return wide["Close"].index, frames, event_table(build_panel(wide), frames)


# --- features


def test_event_features_do_not_use_future_prices(noise):
    wide, events, frames, _, _ = noise
    cut = 900
    changed = {name: frame.copy() for name, frame in wide.items()}
    rng = np.random.default_rng(1)
    for frame in changed.values():
        frame.iloc[cut + 1 :] *= rng.uniform(0.5, 2.0, frame.iloc[cut + 1 :].shape)
    altered = event_frames(changed, events)

    for name in EVENT + EVENT_CONTEXT:
        pd.testing.assert_frame_equal(frames[name].iloc[: cut + 1], altered[name].iloc[: cut + 1], obj=name)
    # Sanity: the future really was changed, so the comparison above means something.
    assert not np.allclose(frames["ear"].iloc[cut + 30 :].stack(), altered["ear"].iloc[cut + 30 :].stack())


def test_event_features_match_their_definitions(noise):
    wide, events, frames, _, table = noise
    close, open_, volume = wide["Close"][STOCKS], wide["Open"][STOCKS], wide["Volume"][STOCKS]
    days = close.index
    stock = "S07"
    mine = events[events["Ticker"] == stock]["Date"].tolist()
    first, second = days.get_loc(mine[0]), days.get_loc(mine[1])
    row = table[(table["Ticker"] == stock) & (table["Date"] == mine[1])].iloc[0]

    returns = close.pct_change()
    excess = returns.sub(returns.median(axis=1), axis=0)
    gap = open_ / close.shift(1) - 1
    intra = close / open_ - 1

    assert row["ear"] == pytest.approx(excess[stock].iloc[second], rel=1e-4, abs=1e-7)
    assert row["ear_z"] == pytest.approx(excess[stock].iloc[second] / excess[stock].iloc[second - 60 : second].std(), rel=1e-3)
    assert row["ear_gap"] == pytest.approx(gap[stock].iloc[second] - gap.iloc[second].median(), rel=1e-3, abs=1e-7)
    assert row["ear_intra"] == pytest.approx(intra[stock].iloc[second] - intra.iloc[second].median(), rel=1e-3, abs=1e-7)
    assert row["ear_volume"] == pytest.approx(volume[stock].iloc[second] / volume[stock].iloc[second - 20 : second].mean(), rel=1e-4)
    assert row["runup_20"] == pytest.approx(excess[stock].iloc[second - 20 : second].sum(), rel=1e-3, abs=1e-6)
    assert row["prev_ear"] == pytest.approx(excess[stock].iloc[first], rel=1e-4, abs=1e-7)

    # The first announcement has nothing before it; days that are not announcements have no reaction.
    assert np.isnan(frames["prev_ear"][stock].iloc[first])
    assert frames["ear"][stock].notna().sum() == len(mine)
    assert frames["ear"][stock].iloc[second + 1 : second + 60].isna().all()


def test_earnings_context_counts_days_since_the_last_announcement(noise):
    wide, events, frames, panel, _ = noise
    days = wide["Close"].index
    stock = "S07"
    mine = [days.get_loc(d) for d in events[events["Ticker"] == stock]["Date"]]
    since, last = frames["days_since_event"][stock], frames["last_ear"][stock]

    assert since.iloc[: mine[0]].isna().all()
    assert since.iloc[mine[0]] == 0 and since.iloc[mine[0] + 9] == 9 and since.iloc[mine[1] - 1] == EVERY - 1
    assert since.iloc[mine[1]] == 0
    assert last.iloc[mine[0] + 9] == frames["ear"][stock].iloc[mine[0]]
    assert frames["event_today"][stock].sum() == len(mine)

    joined = with_event_context(panel, frames)
    assert len(joined) == len(panel) and set(EVENT_CONTEXT) <= set(joined.columns)
    assert joined["event_today"].sum() == frames["is_event"].sum().sum()


def test_days_since_the_last_announcement_is_capped():
    wide, events = make_wide()
    frames = event_frames(wide, events[events["Date"] < wide["Close"].index[200]])

    assert frames["days_since_event"].max().max() == 80


def test_events_for_unknown_stocks_or_days_are_ignored(noise):
    wide, events, frames, _, _ = noise
    extra = pd.DataFrame({"Ticker": ["NOPE", "S01", "SPY"], "Date": pd.to_datetime(["2016-03-01", "1999-01-04", "2016-03-01"])})

    again = event_frames(wide, pd.concat([events, extra], ignore_index=True))

    pd.testing.assert_frame_equal(again["is_event"], frames["is_event"])
    assert "SPY" not in again["is_event"].columns


# --- outcomes


def test_outcomes_match_their_definitions(noise):
    wide, _, frames, _, table = noise
    close = wide["Close"][STOCKS]
    row = table.iloc[len(table) // 2]
    t = close.index.get_loc(row["Date"])

    for k in HORIZONS:
        forward = close.iloc[t + k] / close.iloc[t] - 1
        assert row[return_col(k)] == pytest.approx(forward[row["Ticker"]] - forward.median(), rel=1e-3, abs=1e-6)
        assert row[label_col(k)] == float(forward[row["Ticker"]] > forward.median())

    # The one-day outcome is the same thing as the first search's "beats the median" target.
    known = table.dropna(subset=["y_xs"])
    assert (known[label_col(1)] == known["y_xs"]).all()
    assert len(table) == frames["is_event"].sum().sum()


def test_outcomes_are_missing_when_the_future_is_not_known_yet(noise):
    _, _, frames, _, _ = noise

    for k in HORIZONS:
        assert frames[label_col(k)].iloc[-k:].isna().all().all()
        assert frames[label_col(k)].iloc[-k - 1].notna().all()
        assert frames[label_col(k)].stack().mean() == pytest.approx(0.5, abs=0.01)


# --- walking forward


@pytest.mark.parametrize("horizon", [5, 20, 60])
def test_training_outcomes_never_reach_into_the_test_year(noise, horizon, monkeypatch):
    wide, _, _, _, table = noise
    days = wide["Close"].index
    seen = {}

    def spy_model(X_train, y_train, X_test):
        seen["n_train"] = len(X_train)
        return np.full(len(X_test), 0.6)

    monkeypatch.setitem(MODELS, "spy", spy_model)
    pred = event_walk_forward(table, horizon, EVENT, "spy", [2018], days)

    position = {d: i for i, d in enumerate(days)}
    first_test_day = position[days[days.year == 2018][0]]
    data = table.dropna(subset=[label_col(horizon), "ear"])
    allowed = data[data["Date"].map(position) + horizon < first_test_day]
    too_late = data[(data["Date"].dt.year < 2018) & (data["Date"].map(position) + horizon >= first_test_day)]

    assert pred["Date"].dt.year.eq(2018).all()
    assert seen["n_train"] == len(allowed)
    assert len(too_late) > 0  # there really were announcements that had to be left out


def test_the_rule_baseline_comes_from_earlier_announcements_only(noise):
    wide, _, _, _, table = noise
    days = wide["Close"].index
    label = label_col(20)
    # Every announcement before 2017 "lags" and every one from 2017 on "beats". Most
    # of the table beats, but a 2017 prediction may only know about the ones that lag.
    staged = table.copy()
    staged[label] = (staged["Date"].dt.year >= 2017).astype(float).where(staged[label].notna())
    assert staged[label].mean() > 0.6

    pred = rule_predictions(staged, 20, [2017], days)

    assert len(pred) > 100 and (pred["base"] == 0).all()
    assert (pred["y"] == 1).all()


def test_the_big_surprise_rule_only_scores_big_surprises(noise):
    wide, _, _, _, table = noise
    days = wide["Close"].index

    everything = rule_predictions(table, 5, [2017, 2018], days)
    big = rule_predictions(table, 5, [2017, 2018], days, min_z=2.0)
    expected = table[table["Date"].dt.year.isin([2017, 2018]) & (table["ear_z"].abs() >= 2.0)]

    assert 0 < len(big) < 0.2 * len(everything)
    assert len(big) == len(expected.dropna(subset=[label_col(5), "ear"]))


# --- does the scoring find what is there, and nothing when nothing is there


def test_the_rule_finds_drift_that_was_planted():
    days, _, table = planted_table(drift=0.004)
    result = event_score(rule_predictions(table, 20, [2018, 2019], days), 20, days)

    assert result["accuracy"] > 0.8
    assert result["edge_t"] > 5 and result["ret_t"] > 5
    assert result["ret_bps"] > 300


def test_the_rule_is_wrong_when_the_planted_drift_reverses():
    days, _, table = planted_table(drift=-0.004)
    result = event_score(rule_predictions(table, 20, [2018, 2019], days), 20, days)

    assert result["accuracy"] < 0.2
    assert result["ret_t"] < -5


def test_fitted_models_find_planted_drift():
    days, _, table = planted_table(drift=0.004)
    result = event_score(event_walk_forward(table, 20, EVENT, "logit", [2018, 2019], days), 20, days)

    assert result["accuracy"] > 0.8 and result["edge_t"] > 5


@pytest.mark.parametrize("horizon", HORIZONS)
def test_the_rule_finds_nothing_in_random_prices(noise, horizon):
    wide, _, _, _, table = noise
    days = wide["Close"].index
    result = event_score(rule_predictions(table, horizon, [2017, 2018, 2019], days), horizon, days)

    assert 0.44 < result["accuracy"] < 0.56
    assert abs(result["edge_t"]) < 3 and abs(result["ret_t"]) < 3


@pytest.mark.parametrize("model", ["logit", "hgb"])
def test_fitted_models_find_nothing_in_random_prices(noise, model):
    wide, _, _, _, table = noise
    days = wide["Close"].index
    result = event_score(event_walk_forward(table, 5, EVENT, model, [2018, 2019], days), 5, days)

    assert 0.42 < result["accuracy"] < 0.58
    assert abs(result["edge_t"]) < 3 and abs(result["ret_t"]) < 3


# --- the t-statistic


DAYS = pd.bdate_range("2020-01-01", periods=1000)


def test_t_statistic_is_large_for_a_real_mean_and_small_for_noise():
    rng = np.random.default_rng(0)
    dates = DAYS[rng.integers(0, len(DAYS), 3000)]
    noise_values = rng.normal(0, 1, 3000)

    assert abs(event_t(noise_values, dates, DAYS, 5)) < 3
    assert event_t(noise_values + 0.3, dates, DAYS, 5) > 10
    assert np.isnan(event_t(noise_values[:10], dates[:10], DAYS, 5))


def test_t_statistic_matches_the_textbook_one_when_events_are_unrelated():
    rng = np.random.default_rng(1)
    values = rng.normal(0.1, 1, 1000)
    plain = values.mean() / (values.std() / np.sqrt(len(values)))

    assert event_t(values, DAYS, DAYS, 0) == pytest.approx(plain, rel=0.01)


def test_events_on_the_same_day_that_move_together_count_for_less():
    rng = np.random.default_rng(2)
    day_index = np.repeat(np.arange(0, 1000, 10), 30)  # 100 days with 30 announcements each
    shared = rng.normal(0.2, 1, 100)[day_index // 10]
    values = shared + rng.normal(0, 0.3, len(day_index))
    plain = values.mean() / (values.std() / np.sqrt(len(values)))

    clustered = event_t(values, DAYS[day_index], DAYS, 0)
    assert clustered < 0.4 * plain


def test_t_statistic_shrinks_when_outcome_windows_overlap():
    rng = np.random.default_rng(3)
    smooth = pd.Series(rng.normal(0.1, 1, 1000)).rolling(20, min_periods=1).mean().to_numpy()

    assert event_t(smooth, DAYS, DAYS, 19) < 0.5 * event_t(smooth, DAYS, DAYS, 0)


def test_missing_outcomes_are_left_out_of_the_t_statistic():
    rng = np.random.default_rng(4)
    values = rng.normal(0.3, 1, 1000)
    with_gaps = np.concatenate([values, [np.nan] * 50])
    dates = DAYS.append(DAYS[:50])

    assert event_t(with_gaps, dates, DAYS, 5) == pytest.approx(event_t(values, DAYS, DAYS, 5))


# --- the run: what was fixed in advance


def test_the_candidate_list_is_the_one_described():
    listed = candidates()
    ids = [c["id"] for c in listed]

    assert len(ids) == 18 and len(set(ids)) == 18
    assert REFERENCE in ids
    assert sum(c["group"] == "rule" for c in listed) == 8
    assert sum(c["group"] == "model" for c in listed) == 8
    assert sum(c["group"] == "daily" for c in listed) == 2


def validation_frame(scores):
    """scores: {candidate id: (edge_t, ret_t)}; everything else gets (0, 0)."""
    rows = []
    for c in candidates():
        edge_t, ret_t = scores.get(c["id"], (0.0, 0.0))
        rows.append({**c, "edge_t": edge_t, "ret_t": ret_t})
    return pd.DataFrame(rows)


def test_when_nothing_passes_only_the_reference_goes_to_the_holdout():
    picks = select(validation_frame({"rule/big/none/k5": (2.99, 2.5), "daily/full+context/hgb/k1": (-6.0, float("nan"))}))

    assert picks == [{"role": "reference", "id": REFERENCE, "chosen_on": "edge_t"}]


def test_the_best_passing_candidate_per_group_and_horizon_goes_forward():
    picks = select(validation_frame({
        "model/event/logit/k5": (3.1, 1.0),
        "model/event/hgb/k5": (1.0, 4.5),          # same group and horizon as the one above, and better
        "model/event+full/hgb/k20": (3.0, 0.0),
        "rule/big/none/k60": (0.5, 3.6),
        "rule/all/none/k1": (5.0, 2.0),
        "daily/full+context/logit/k1": (3.2, 3.3),
        "daily/full+context/hgb/k1": (9.0, 0.0),
    }))

    assert [(p["id"], p["chosen_on"]) for p in picks] == [
        ("daily/full+context/hgb/k1", "edge_t"),
        ("rule/all/none/k1", "edge_t"),
        ("model/event/hgb/k5", "ret_t"),
        ("rule/big/none/k60", "ret_t"),
        (REFERENCE, "edge_t"),
    ]
    assert [p["role"] for p in picks] == ["passed"] * 4 + ["reference"]
    assert len(picks) <= SELECTION["max_picks"] + 1


def test_the_reference_is_not_listed_twice_when_it_passes():
    picks = select(validation_frame({REFERENCE: (1.0, 3.5)}))

    assert picks == [{"role": "passed", "id": REFERENCE, "chosen_on": "ret_t"}]


def test_a_strongly_negative_result_does_not_pass():
    picks = select(validation_frame({"rule/all/none/k5": (-4.0, -5.0)}))

    assert [p["id"] for p in picks] == [REFERENCE]


# --- the check that the announcement dates are real


def test_random_dates_do_not_pass_for_announcement_days(noise):
    wide, _, frames, _, _ = noise

    with pytest.raises(ValueError, match="do not stand out"):
        check_events_look_real(frames, wide["Close"].index)


def test_days_with_big_moves_pass_for_announcement_days(capsys):
    days, frames, _ = planted_table(drift=0.0)

    check_events_look_real(frames, days)
    assert "per stock per year" in capsys.readouterr().out


def test_dates_that_are_one_day_late_do_not_pass():
    wide, events = make_wide(seed=5, jump=0.05)
    days = wide["Close"].index
    late = events.assign(Date=[days[days.get_loc(d) + 1] for d in events["Date"]])

    with pytest.raises(ValueError, match="do not stand out"):
        check_events_look_real(event_frames(wide, late), days)


def test_too_few_announcements_a_year_is_not_plausible():
    wide, events = make_wide(seed=5, jump=0.05)
    days = wide["Close"].index

    with pytest.raises(ValueError, match="not plausible"):
        check_events_look_real(event_frames(wide, events.iloc[::4]), days)


# --- the whole run on made-up data


def as_filings(events):
    """Announcements at 08:00 New York time on their own day, in the cache's layout."""
    accepted = pd.to_datetime(events["Date"]).dt.tz_localize("America/New_York") + pd.Timedelta(hours=8)
    return events.assign(accepted=accepted.dt.tz_convert("UTC"), accession="x")[["Ticker", "accepted", "accession"]]


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    """Point the run at made-up prices with planted drift, cut off the way the real loaders do."""
    wide, events = make_wide(seed=5, jump=0.05, drift=0.004)
    filings = as_filings(events)

    def load_panel(end=None):
        return {name: frame[frame.index <= pd.Timestamp(end)] if end else frame for name, frame in wide.items()}

    def load_events(end=None):
        if end is None:
            return filings
        return filings[filings["accepted"] < pd.Timestamp(end, tz="America/New_York") + pd.Timedelta(days=1)]

    monkeypatch.setattr(run_events, "load_panel", load_panel)
    monkeypatch.setattr(run_events, "load_events", load_events)
    monkeypatch.setattr(run_events, "EXPLORATION_END", "2019-12-31")
    monkeypatch.setattr(run_events, "VALIDATION_YEARS", [2018, 2019])
    monkeypatch.setattr(run_events, "HOLDOUT_YEARS", [2020])
    monkeypatch.setattr(run_events, "PERIODS", {"2017": [2017]})
    monkeypatch.setattr(run_events, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run_events, "VALIDATION_FILE", tmp_path / "events_validation.csv")
    monkeypatch.setattr(run_events, "PERIOD_FILE", tmp_path / "events_rule_by_period.csv")
    monkeypatch.setattr(run_events, "HOLDOUT_FILE", tmp_path / "events_holdout.csv")
    return wide, filings


def test_validation_run_writes_results_and_names_what_goes_forward(fake_run, tmp_path, capsys):
    validation = run_events.run_validation()

    assert len(validation) == 18
    saved = pd.read_csv(tmp_path / "events_validation.csv")
    assert list(saved["id"]) == [c["id"] for c in candidates()]
    planted = saved.set_index("id").loc[REFERENCE]
    assert planted["accuracy"] > 0.8 and planted["edge_t"] > 5
    assert len(pd.read_csv(tmp_path / "events_rule_by_period.csv")) == 8
    out = capsys.readouterr().out
    assert "going to the holdout" in out and REFERENCE in out


def test_nothing_after_the_cut_off_is_loaded(fake_run):
    wide, _ = fake_run
    days, frames, panel, table = run_events.load("2018-12-31")

    assert days.max() == pd.Timestamp("2018-12-31")
    assert panel["Date"].max() <= days.max() and table["Date"].max() <= days.max()
    assert frames["is_event"].index.max() == days.max()
    # The last announcements before the cut-off cannot know how the next 20 days went.
    assert table[table["Date"] > days[-20]][label_col(20)].isna().all()

    full_days, _, _, full_table = run_events.load(None)
    assert full_days.max() == wide["Close"].index.max() and len(full_table) > len(table)


def test_the_run_stops_if_a_loader_hands_back_later_data(fake_run, monkeypatch):
    wide, _ = fake_run

    monkeypatch.setattr(run_events, "load_panel", lambda end=None: wide)
    with pytest.raises(ValueError, match="after 2018-12-31"):
        run_events.load("2018-12-31")


def test_the_run_stops_if_filings_from_after_the_cut_off_are_handed_back(fake_run, monkeypatch):
    _, filings = fake_run

    monkeypatch.setattr(run_events, "load_events", lambda end=None: filings)
    with pytest.raises(ValueError, match="after 2018-12-31"):
        run_events.load("2018-12-31")


def test_the_run_stops_if_a_stock_has_no_announcements(fake_run, monkeypatch):
    _, filings = fake_run
    monkeypatch.setattr(run_events, "load_events", lambda end=None: filings[filings["Ticker"] != "S05"])

    with pytest.raises(ValueError, match="S05"):
        run_events.load(None)


def test_holdout_run_scores_the_selected_candidates_once(fake_run, tmp_path, capsys):
    with pytest.raises(ValueError, match="run the validation first"):
        run_events.run_holdout()

    validation = run_events.run_validation()
    picks = select(validation)
    result = run_events.run_holdout()

    overall = result[result["year"] == "all"].set_index("id")
    assert list(overall.index) == [p["id"] for p in picks]
    assert set(result["year"]) == {"all", "2020"}
    reference = overall.loc[REFERENCE]
    assert reference["accuracy"] > 0.8 and bool(reference["confirmed"])
    assert reference["validation_t"] == pytest.approx(validation.set_index("id").loc[REFERENCE, reference["chosen_on"]])
    assert (tmp_path / "events_holdout.csv").exists()

    with pytest.raises(ValueError, match="already been scored"):
        run_events.run_holdout()


@pytest.mark.parametrize(("holdout_t", "validation_t", "expected"), [
    (3.0, 4.0, True), (2.80, 4.0, False), (-3.5, 4.0, False), (-3.5, -4.0, True), (3.5, -1.0, False),
    (float("nan"), 4.0, False), (2.81, 0.03, True),
])
def test_a_holdout_result_needs_the_bar_and_the_same_sign(holdout_t, validation_t, expected):
    assert run_events.is_confirmed(holdout_t, validation_t) is expected


def test_the_every_day_model_is_given_nothing_from_the_next_morning(monkeypatch):
    from research.panel import FULL, GAP_FEATURES

    assert not set(GAP_FEATURES) & set(run_events.DAILY_FEATURES)
    assert set(run_events.DAILY_FEATURES) == set(FULL) | set(EVENT_CONTEXT)

    seen = {}

    def fake_walk_forward(panel, target, features, model, years):
        seen.update(target=target, features=features)
        return "predictions"

    monkeypatch.setattr(run_events, "walk_forward", fake_walk_forward)
    daily = next(c for c in candidates() if c["group"] == "daily")

    assert run_events.predict(daily, None, None, "panel", [2019]) == "predictions"
    assert seen == {"target": "beats_median", "features": run_events.DAILY_FEATURES}


def test_earnings_context_is_joined_on_the_same_day(noise):
    wide, events, frames, panel, _ = noise
    days = wide["Close"].index
    stock = "S07"
    first = days.get_loc(events[events["Ticker"] == stock]["Date"].iloc[0])
    joined = with_event_context(panel, frames).set_index(["Date", "Ticker"])

    assert joined.loc[(days[first - 1], stock), "event_today"] == 0
    assert joined.loc[(days[first], stock), "event_today"] == 1
    assert joined.loc[(days[first + 1], stock), "event_today"] == 0
    assert joined.loc[(days[first + 9], stock), "days_since_event"] == 9
    assert joined.loc[(days[first + 9], stock), "last_ear"] == pytest.approx(frames["ear"][stock].iloc[first], rel=1e-5)
    assert np.isnan(joined.loc[(days[first - 1], stock), "last_ear"])


def test_the_date_check_only_looks_at_the_exploration_years(monkeypatch):
    # Announcements stand out only from day 400 on; the check may look no further than day 399.
    wide, events = make_wide(seed=5, jump=0.05, jump_from=400)
    days = wide["Close"].index
    frames = event_frames(wide, events)
    monkeypatch.setattr(run_events, "EXPLORATION_END", str(days[399].date()))

    with pytest.raises(ValueError, match="do not stand out"):
        check_events_look_real(frames, days)


def test_the_rule_baseline_leaves_out_outcomes_still_running_into_the_test_year(noise):
    wide, _, _, _, table = noise
    days = wide["Close"].index
    horizon, label = 60, label_col(60)
    position = table["Date"].map({d: i for i, d in enumerate(days)})
    first_test = position[table["Date"].dt.year == 2018].min()

    # Keep the 90 days before the test year. Announcements whose 60-day outcome is known
    # in time "lag"; the later ones, twice as many, "beat" - and must not be counted.
    staged = table[(position >= first_test - 90) & (table["Date"].dt.year <= 2018)].copy()
    staged[label] = np.where(position[staged.index] + horizon < first_test, 0.0, 1.0)
    known_in_time = (position[staged.index] + horizon < first_test).sum()
    assert 0 < known_in_time < (staged["Date"].dt.year < 2018).sum() / 2

    pred = rule_predictions(staged, horizon, [2018], days)

    assert len(pred) > 50 and (pred["base"] == 0).all()


def test_the_fitted_baseline_comes_from_the_training_announcements(noise, monkeypatch):
    wide, _, _, _, table = noise
    days = wide["Close"].index
    label = label_col(20)
    staged = table.copy()
    year = staged["Date"].dt.year
    staged[label] = ((year >= 2017) | (year == 2015)).astype(float).where(staged[label].notna())
    monkeypatch.setitem(MODELS, "spy", lambda X_train, y_train, X_test: np.full(len(X_test), 0.6))

    pred = event_walk_forward(staged, 20, EVENT, "spy", [2017], days)

    assert len(pred) > 100 and (pred["y"] == 1).all()
    assert (pred["base"] == 0).all()  # most training announcements lag, although every test one beats


def test_t_statistic_matches_a_calculation_done_by_hand():
    rng = np.random.default_rng(7)
    span = DAYS[:12]
    day_index = rng.integers(0, 12, 40)
    values = rng.normal(0.2, 1, 40)

    mean = values.mean()
    daily = np.zeros(12)
    for i, v in zip(day_index, values):
        daily[i] += v - mean
    variance = daily @ daily
    for k in (1, 2):
        variance += 2 * (1 - k / 3) * sum(daily[t] * daily[t - k] for t in range(k, 12))
    expected = mean / (np.sqrt(variance) / 40)

    assert event_t(values, span[day_index], DAYS, 2) == pytest.approx(expected)


def test_days_without_announcements_keep_distant_announcements_apart():
    rng = np.random.default_rng(8)
    values = pd.Series(rng.normal(0.1, 1, 100)).rolling(5, min_periods=1).mean().to_numpy()  # related neighbours
    every_tenth_day = DAYS[::10]

    # Ten days apart is further than five lags reach, so the neighbours do not count as related...
    assert event_t(values, every_tenth_day, DAYS, 5) == pytest.approx(event_t(values, every_tenth_day, DAYS, 0))
    # ...whereas on consecutive days they do.
    assert event_t(values, DAYS[:100], DAYS, 5) < 0.8 * event_t(values, DAYS[:100], DAYS, 0)


def test_the_score_allows_for_overlapping_outcome_windows():
    rng = np.random.default_rng(9)
    days = DAYS[:800]
    x = pd.Series(rng.normal(0.1, 1, 800)).rolling(20, min_periods=1).mean().to_numpy()
    pred = pd.DataFrame({"Date": days, "Ticker": "S00", "y": (x > 0).astype(int), "p": 1.0, "base": 0, "x": x})

    result = event_score(pred, 20, DAYS)

    assert result["ret_t"] == pytest.approx(event_t(x, days, DAYS, 40))
    assert result["ret_t"] < 0.5 * event_t(x, days, DAYS, 0)
    assert result["edge_t"] < 0.6 * event_t(pred["y"] - 0.0, days, DAYS, 0)
