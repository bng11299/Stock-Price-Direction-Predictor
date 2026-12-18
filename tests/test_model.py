import numpy as np
import pandas as pd
import pytest

from src.features import add_features
from src.model import (
    baseline_accuracy,
    boosting_model,
    chronological_split,
    evaluate_all,
    logistic_model,
    make_sequences,
    train_lstm,
    xgboost_model,
)
from tests.conftest import make_feature_frame

MODELS = [logistic_model, boosting_model, xgboost_model, train_lstm]


def test_split_puts_every_training_day_before_every_test_day(prices):
    df = add_features(prices)

    train, test = chronological_split(df, 0.8)

    assert len(train) + len(test) == len(df)
    assert len(train) == int(len(df) * 0.8)
    assert train["Date"].max() < test["Date"].min()


def test_split_rejects_too_little_data():
    with pytest.raises(ValueError, match="at least"):
        chronological_split(make_feature_frame(n=50))


@pytest.mark.parametrize("frac", [0, 1, -0.5, 1.5])
def test_split_rejects_bad_fraction(frac):
    with pytest.raises(ValueError, match="train_frac"):
        chronological_split(make_feature_frame(n=300), frac)


def test_baseline_guesses_the_majority_direction_of_the_training_rows():
    train = pd.DataFrame({"target": [1, 1, 1, 0]})
    test = pd.DataFrame({"target": [1, 0, 0, 0]})

    assert baseline_accuracy(train, test) == 0.25


def test_sequences_end_on_the_row_whose_label_they_carry():
    X = np.arange(10, dtype=float).reshape(10, 1)
    y = np.arange(10) * 100

    windows, labels, ends = make_sequences(X, y, seq_len=3)

    assert windows.shape == (8, 3, 1)
    assert windows[0, :, 0].tolist() == [0.0, 1.0, 2.0]
    assert labels[0] == 200
    assert (windows[:, -1, 0] == ends).all()
    assert (labels == ends * 100).all()


@pytest.mark.parametrize("seq_len, rows", [(0, 10), (-1, 10), (5, 3)])
def test_sequences_reject_impossible_lengths(seq_len, rows):
    with pytest.raises(ValueError):
        make_sequences(np.zeros((rows, 2)), np.zeros(rows), seq_len)


@pytest.mark.parametrize("model", MODELS)
def test_model_learns_an_obvious_signal(model):
    train, test = chronological_split(make_feature_frame(signal=True))

    assert model(train, test) > 0.85


def _spy_on_fit(monkeypatch, cls, seen):
    original = cls.fit

    def fit(self, X, *args, **kwargs):
        seen.append((cls.__name__, len(X)))
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(cls, "fit", fit)


def test_scalers_and_models_are_fitted_on_the_training_rows_only(monkeypatch):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    import src.model as model_module

    seen = []
    for cls in (StandardScaler, LogisticRegression, HistGradientBoostingClassifier, XGBClassifier):
        _spy_on_fit(monkeypatch, cls, seen)

    lstm_rows = []
    real_dataset = model_module.TensorDataset
    monkeypatch.setattr(
        model_module, "TensorDataset",
        lambda X, y: lstm_rows.append(len(X)) or real_dataset(X, y),
    )

    train, test = chronological_split(make_feature_frame(n=600))
    for model in (logistic_model, boosting_model, xgboost_model):
        model(train, test)
    train_lstm(train, test, seq_len=5, epochs=1)

    fitted = {name for name, _ in seen}
    assert fitted == {"StandardScaler", "LogisticRegression", "HistGradientBoostingClassifier", "XGBClassifier"}
    assert [name for name, _ in seen].count("StandardScaler") == 2  # logistic and LSTM
    assert all(rows == len(train) for _, rows in seen), seen
    # One training window per training row that has seq_len-1 rows before it.
    assert lstm_rows == [len(train) - 5 + 1]


@pytest.mark.parametrize("bad", [{"epochs": 0}, {"epochs": -1}, {"batch_size": 0}, {"seq_len": 0}])
def test_lstm_rejects_settings_that_would_skip_training(bad):
    train, test = chronological_split(make_feature_frame(n=300))

    with pytest.raises(ValueError):
        train_lstm(train, test, **bad)


@pytest.mark.parametrize("model", MODELS)
def test_model_cannot_beat_a_coin_flip_on_noise(model):
    """No model may find a pattern in labels that are coin flips. For the
    flexible models this also catches scoring on training rows, since they
    memorise noise in-sample."""
    train, test = chronological_split(make_feature_frame(n=3000, signal=False))

    assert 0.40 < model(train, test) < 0.60


@pytest.mark.parametrize("model", MODELS)
def test_score_comes_from_the_test_rows_only(model):
    """The pattern holds in training and is reversed in the test rows, so an
    honest score is near 0 and a score computed on training rows is near 1."""
    train, test = chronological_split(make_feature_frame(signal=True))
    test = test.assign(target=1 - test["target"])

    assert model(train, test) < 0.15


def test_same_seed_gives_the_same_scores(prices):
    df = add_features(prices)

    first = evaluate_all(df, epochs=2, seed=1)
    second = evaluate_all(df, epochs=2, seed=1)

    assert first == second


def test_evaluate_all_reports_every_model_and_the_baseline(prices):
    df = add_features(prices)

    scores = evaluate_all(df, epochs=1)

    assert set(scores) == {"n_test", "baseline", "logistic", "boosting", "xgboost", "lstm"}
    assert scores["n_test"] == len(df) - int(len(df) * 0.8)
    assert all(0.0 <= scores[k] <= 1.0 for k in scores if k != "n_test")
