"""Walk-forward scoring for the pooled experiments.

For each test year, a model is fitted on every earlier day (minus a gap as
long as the prediction horizon, so no training label reaches into the test
year) and then predicts that year. Scores are computed on the joined
predictions of all test years.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from research.panel import TARGETS


def newey_west_t(series, lags):
    """t-statistic of the mean of a daily series, allowing for autocorrelation."""
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 30:
        return float("nan")
    d = x - x.mean()
    var = d @ d / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    if var <= 0:
        return float("nan")
    return float(x.mean() / np.sqrt(var / n))


def fit_predict_logit(X_train, y_train, X_test):
    median = np.nanmedian(X_train, axis=0)
    mean = np.nanmean(X_train, axis=0)
    std = np.nanstd(X_train, axis=0)
    std[std == 0] = 1.0

    def prep(X):
        X = np.where(np.isnan(X), median, X)
        return np.clip((X - mean) / std, -5, 5)

    model = LogisticRegression(C=0.1, max_iter=300)
    model.fit(prep(X_train), y_train)
    return model.predict_proba(prep(X_test))[:, 1]


def fit_predict_hgb(X_train, y_train, X_test, seed=0):
    model = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
        l2_regularization=1.0, max_bins=63, early_stopping=False, random_state=seed,
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


MODELS = {"logit": fit_predict_logit, "hgb": fit_predict_hgb}


def walk_forward(panel, target, features, model, years):
    """Return one row per out-of-sample prediction: Date, Ticker, y, p, base, ret."""
    label, ret_col, horizon = TARGETS[target]
    data = panel.dropna(subset=[label, "lag_20"])
    days = np.sort(data["Date"].unique())
    fit_predict = MODELS[model]

    parts = []
    for year in years:
        test = data[data["Date"].dt.year == year]
        if test.empty:
            continue
        before = days[days < test["Date"].min()]
        if len(before) <= horizon:
            continue
        cutoff = before[-horizon]  # drop the last `horizon` days before the test year
        train = data[data["Date"] < cutoff]

        p = fit_predict(
            train[features].to_numpy(dtype=np.float32), train[label].to_numpy(dtype=int),
            test[features].to_numpy(dtype=np.float32),
        )
        parts.append(pd.DataFrame({
            "Date": test["Date"].to_numpy(), "Ticker": test["Ticker"].to_numpy(),
            "y": test[label].to_numpy(dtype=int), "p": p,
            "base": int(train[label].mean() >= 0.5), "ret": test[ret_col].to_numpy(),
        }))
    return pd.concat(parts, ignore_index=True)


def score(pred, horizon):
    """Summarise out-of-sample predictions.

    edge      accuracy minus the accuracy of always guessing the direction
              that was more common in training
    edge_t    t-statistic of that edge, computed on daily averages so that
              many stocks moving together on one day count as one observation
    ls_bps    average return, in basis points per holding period, of holding
              the tenth of stocks the model likes most against the tenth it
              likes least (before trading costs)
    """
    lags = max(horizon - 1, 5)
    correct = (pred["p"] > 0.5).astype(int) == pred["y"]
    base_correct = pred["base"] == pred["y"]
    daily_edge = (correct.astype(float) - base_correct.astype(float)).groupby(pred["Date"]).mean()

    rank = pred.groupby("Date")["p"].rank(pct=True)
    top, bottom = pred[rank > 0.9], pred[rank <= 0.1]
    spread = top.groupby("Date")["ret"].mean() - bottom.groupby("Date")["ret"].mean()
    decile_hit = (top["y"].sum() + (1 - bottom["y"]).sum()) / max(len(top) + len(bottom), 1)

    return {
        "n": len(pred),
        "days": pred["Date"].nunique(),
        "accuracy": float(correct.mean()),
        "baseline": float(base_correct.mean()),
        "edge": float(correct.mean() - base_correct.mean()),
        "edge_t": newey_west_t(daily_edge, lags),
        "auc": float(roc_auc_score(pred["y"], pred["p"])),
        "decile_hit": float(decile_hit),
        "ls_bps": float(spread.mean() * 1e4),
        "ls_t": newey_west_t(spread, lags),
    }
