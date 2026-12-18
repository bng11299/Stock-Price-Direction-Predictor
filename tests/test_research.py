import numpy as np
import pandas as pd
import pytest

from research.evaluate import newey_west_t, score, walk_forward
from research.lstm import lstm_walk_forward
from research.panel import FULL, GAP_FEATURES, TARGETS, build_panel

STOCKS = [f"S{i:02d}" for i in range(12)]
SYMBOLS = STOCKS + ["SPY", "^VIX", "TLT"]


def make_wide(n=700, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, len(SYMBOLS))), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.004, close.shape))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, close.shape))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, close.shape))
    volume = rng.integers(1_000_000, 5_000_000, close.shape).astype(float)

    def frame(values):
        return pd.DataFrame(values, index=days, columns=SYMBOLS)

    return {"Open": frame(open_), "High": frame(high), "Low": frame(low), "Close": frame(close), "Volume": frame(volume)}


@pytest.fixture(scope="module")
def wide():
    return make_wide()


@pytest.fixture(scope="module")
def panel(wide):
    return build_panel(wide)


def test_panel_features_do_not_use_future_prices(wide, panel):
    cut = 500
    days = wide["Close"].index
    changed = {name: frame.copy() for name, frame in wide.items()}
    rng = np.random.default_rng(1)
    for frame in changed.values():
        frame.iloc[cut + 1 :] *= rng.uniform(0.5, 2.0, frame.iloc[cut + 1 :].shape)
    altered = build_panel(changed)

    a = panel[panel["Date"] <= days[cut]].reset_index(drop=True)
    b = altered[altered["Date"] <= days[cut]].reset_index(drop=True)
    assert len(a) == (cut + 1) * len(STOCKS)
    pd.testing.assert_frame_equal(a[FULL], b[FULL])

    # The gap features see the next morning, so they are safe one day earlier.
    a1, b1 = a[a["Date"] < days[cut]], b[b["Date"] < days[cut]]
    pd.testing.assert_frame_equal(a1[GAP_FEATURES], b1[GAP_FEATURES])

    # Sanity: the future really was changed, so the comparison above means something.
    later = panel["Date"] > days[cut + 30]
    assert not np.allclose(panel.loc[later, "return"], altered.loc[later, "return"])


def test_gap_features_are_not_in_the_general_feature_set():
    assert not set(GAP_FEATURES) & set(FULL)


def test_targets_match_their_definitions(wide, panel):
    close, open_ = wide["Close"][STOCKS], wide["Open"][STOCKS]
    day, stock = close.index[300], "S03"
    row = panel[(panel["Date"] == day) & (panel["Ticker"] == stock)].iloc[0]

    c0, c1, o1 = close.loc[day, stock], close[stock].iloc[301], open_[stock].iloc[301]
    next_returns = close.iloc[301] / close.iloc[300] - 1
    spy_next = wide["Close"]["SPY"].iloc[301] / wide["Close"]["SPY"].iloc[300] - 1

    assert row["fwd1"] == pytest.approx(c1 / c0 - 1, rel=1e-4)
    assert row["y_cc"] == float(c1 > c0)
    assert row["y_xs"] == float(next_returns[stock] > next_returns.median())
    assert row["y_mkt"] == float(next_returns[stock] > spy_next)
    assert row["y_co"] == float(o1 > c0)
    assert row["y_oc"] == float(c1 > o1)
    assert row["y_cc5"] == float(close[stock].iloc[305] > c0)
    assert row["y_cc20"] == float(close[stock].iloc[320] > c0)


def test_outcomes_are_missing_when_the_future_is_not_known_yet(wide, panel):
    last_day = wide["Close"].index[-1]
    last = panel[panel["Date"] == last_day]

    assert last[["y_cc", "y_xs", "y_mkt", "y_co", "y_oc", "y_cc5", "y_cc20", "y_big"]].isna().all().all()
    fifth_last = panel[panel["Date"] == wide["Close"].index[-5]]
    assert fifth_last["y_cc"].notna().all() and fifth_last["y_cc5"].isna().all()


def test_beats_median_target_is_balanced(panel):
    assert panel["y_xs"].mean() == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("target", ["next_day_up", "up_in_5_days", "up_in_20_days"])
def test_training_labels_never_reach_into_the_test_year(panel, target, monkeypatch):
    seen = {}

    def spy_model(X_train, y_train, X_test):
        seen["n_train"] = len(X_train)
        return np.full(len(X_test), 0.6)

    monkeypatch.setitem(__import__("research.evaluate", fromlist=["MODELS"]).MODELS, "spy", spy_model)
    label, _, horizon = TARGETS[target]
    pred = walk_forward(panel, target, FULL, "spy", [2017])

    data = panel.dropna(subset=[label, "lag_20"])
    days = np.sort(data["Date"].unique())
    first_test_day = pred["Date"].min()
    position = {d: i for i, d in enumerate(days)}
    allowed = data[data["Date"].map(position) + horizon < position[first_test_day]]

    assert pred["Date"].dt.year.eq(2017).all()
    assert seen["n_train"] == len(allowed)


@pytest.mark.parametrize("model", ["logit", "hgb"])
def test_models_find_no_edge_in_random_prices(panel, model):
    pred = walk_forward(panel, "beats_median", FULL, model, [2016, 2017])
    result = score(pred, 1)

    assert 0.46 < result["accuracy"] < 0.54
    assert abs(result["edge_t"]) < 3
    assert abs(result["ls_t"]) < 3


def test_models_find_an_edge_that_was_planted(wide):
    """Make each stock's next return depend on today's, and check it is found."""
    rng = np.random.default_rng(3)
    n = len(wide["Close"])
    shocks = rng.normal(0, 0.01, (n, len(STOCKS)))
    returns = np.zeros_like(shocks)
    for i in range(1, n):
        returns[i] = -0.5 * returns[i - 1] + shocks[i]
    planted = {name: frame.copy() for name, frame in wide.items()}
    close = 100 * np.exp(np.cumsum(returns, axis=0))
    for name in ["Open", "High", "Low", "Close"]:
        planted[name][STOCKS] = close

    pred = walk_forward(build_panel(planted), "next_day_up", ["lag_1"], "logit", [2016, 2017])
    result = score(pred, 1)

    assert result["accuracy"] > 0.6
    assert result["edge_t"] > 5
    assert result["ls_bps"] > 0


def test_lstm_scores_only_the_requested_years_and_finds_nothing_in_noise(wide, panel):
    pred = lstm_walk_forward(wide, panel, "next_day_up", [2017], seq_len=20, epochs=1)

    assert pred["Date"].dt.year.eq(2017).all()
    assert 0.44 < ((pred["p"] > 0.5) == pred["y"]).mean() < 0.56


def test_t_statistic_is_large_for_a_real_mean_and_small_for_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 2000)

    assert abs(newey_west_t(noise, 5)) < 3
    assert newey_west_t(noise + 0.5, 5) > 10
    assert np.isnan(newey_west_t(noise[:10], 5))


def test_t_statistic_shrinks_when_observations_overlap():
    rng = np.random.default_rng(0)
    smooth = pd.Series(rng.normal(0.1, 1, 2000)).rolling(20).mean().dropna().to_numpy()

    assert newey_west_t(smooth, 19) < 0.5 * newey_west_t(smooth, 0)
