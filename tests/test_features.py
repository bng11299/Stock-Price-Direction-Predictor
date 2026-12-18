import numpy as np
import pandas as pd
import pytest

from src.features import FEATURES, add_features, compute_rsi
from tests.conftest import make_prices


def test_target_is_whether_the_next_close_is_higher(prices):
    out = add_features(prices)

    close = prices.set_index("Date")["Close"]
    next_close = close.shift(-1)
    expected = (next_close > close).astype(int)

    assert (out["target"].to_numpy() == expected.loc[out["Date"]].to_numpy()).all()
    assert set(out["target"].unique()) == {0, 1}


def test_return_is_the_one_day_percentage_change():
    prices = make_prices(100)
    prices.loc[60, "Close"] = 100.0
    prices.loc[61, "Close"] = 110.0

    out = add_features(prices).set_index("Date")

    assert out.loc[prices.loc[61, "Date"], "return"] == pytest.approx(0.10)
    assert out.loc[prices.loc[60, "Date"], "target"] == 1


def test_last_day_is_dropped_because_its_direction_is_unknown(prices):
    out = add_features(prices)

    assert out["Date"].max() == prices["Date"].iloc[-2]


def test_features_do_not_use_future_prices(prices):
    cut = 800
    changed = prices.copy()
    changed.loc[cut + 1 :, "Close"] *= 3.0
    changed.loc[cut + 1 :, "Volume"] *= 7.0

    original = add_features(prices).set_index("Date")
    altered = add_features(changed).set_index("Date")

    # Rows up to the cut day may only see data up to that day. The cut day's
    # own target does look one day ahead, so compare features only.
    before = original.index[original.index <= prices.loc[cut, "Date"]]
    assert len(before) > 700
    pd.testing.assert_frame_equal(original.loc[before, FEATURES], altered.loc[before, FEATURES])

    # And the targets up to the day before the cut are untouched as well.
    assert (original.loc[before[:-1], "target"] == altered.loc[before[:-1], "target"]).all()


def test_rows_with_undefined_features_are_dropped(prices):
    prices.loc[300:330, "Close"] = 50.0  # a flat range makes pos_in_range 0/0
    flat_days = set(prices.loc[310:330, "Date"])

    out = add_features(prices)

    assert np.isfinite(out[FEATURES].to_numpy()).all()
    assert out["target"].notna().all()
    assert not flat_days & set(out["Date"])
    assert len(out) > 1000


def test_infinite_feature_values_are_dropped_not_passed_to_the_models(prices, monkeypatch):
    import src.features as features_module

    real_rsi = features_module.compute_rsi

    def rsi_with_one_infinity(series, period=14):
        out = real_rsi(series, period)
        out.iloc[500] = np.inf
        return out

    monkeypatch.setattr(features_module, "compute_rsi", rsi_with_one_infinity)
    out = add_features(prices)

    assert np.isfinite(out[FEATURES].to_numpy()).all()
    assert prices.loc[500, "Date"] not in set(out["Date"])


def test_input_frame_is_not_modified(prices):
    before = prices.copy()

    add_features(prices)

    pd.testing.assert_frame_equal(prices, before)


def test_rsi_is_100_for_a_series_that_only_rises_and_0_for_one_that_only_falls():
    rising = pd.Series(np.arange(1.0, 60.0))
    falling = pd.Series(np.arange(60.0, 1.0, -1.0))

    assert compute_rsi(rising).iloc[-1] == pytest.approx(100.0)
    assert compute_rsi(falling).iloc[-1] == pytest.approx(0.0)


def test_pos_in_range_stays_between_0_and_1(prices):
    out = add_features(prices)

    assert out["pos_in_range"].between(0, 1).all()
