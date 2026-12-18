"""Models for next-day direction, all scored the same way.

Every model is fitted on the earliest `train_frac` of the rows and scored on
the rows after them, which it has never seen. `baseline_accuracy` is the score
of always guessing the more common direction; a model is only interesting if
it beats that.
"""

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src.features import FEATURES

MIN_ROWS = 200


def chronological_split(df, train_frac=0.8):
    """Split into (train, test) by position: earliest rows train, latest test."""
    if not 0 < train_frac < 1:
        raise ValueError(f"train_frac must be between 0 and 1, got {train_frac}")
    if len(df) < MIN_ROWS:
        raise ValueError(f"need at least {MIN_ROWS} rows to evaluate, got {len(df)}")
    split = int(len(df) * train_frac)
    return df.iloc[:split], df.iloc[split:]


def _xy(part):
    return part[FEATURES].to_numpy(dtype=float), part["target"].to_numpy(dtype=int)


def baseline_accuracy(train, test):
    """Accuracy of always predicting the direction that was more common in train."""
    majority = int(train["target"].mean() >= 0.5)
    return float((test["target"] == majority).mean())


def logistic_model(train, test):
    X_train, y_train = _xy(train)
    X_test, y_test = _xy(test)

    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(max_iter=1000)
    model.fit(scaler.transform(X_train), y_train)

    return float(accuracy_score(y_test, model.predict(scaler.transform(X_test))))


def boosting_model(train, test, seed=0):
    X_train, y_train = _xy(train)
    X_test, y_test = _xy(test)

    model = HistGradientBoostingClassifier(random_state=seed)
    model.fit(X_train, y_train)

    return float(accuracy_score(y_test, model.predict(X_test)))


def xgboost_model(train, test, seed=0):
    X_train, y_train = _xy(train)
    X_test, y_test = _xy(test)

    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=seed,
    )
    model.fit(X_train, y_train)

    return float(accuracy_score(y_test, model.predict(X_test)))


class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])  # last timestep


def make_sequences(X, y, seq_len):
    """Build one window per row t >= seq_len-1.

    Window i holds rows t-seq_len+1 .. t and is labelled with y[t], the
    direction of the day after the window's last row. Returns the windows,
    their labels, and each window's last row index t.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be at least 1, got {seq_len}")
    if len(X) < seq_len:
        raise ValueError(f"need at least {seq_len} rows, got {len(X)}")

    ends = np.arange(seq_len - 1, len(X))
    windows = np.stack([X[t - seq_len + 1 : t + 1] for t in ends])
    return windows, y[ends], ends


def train_lstm(train, test, seq_len=5, epochs=10, batch_size=32, seed=0):
    if epochs < 1 or batch_size < 1:
        # Zero epochs would score a network that was never trained.
        raise ValueError(f"epochs and batch_size must be at least 1, got {epochs} and {batch_size}")
    torch.manual_seed(seed)

    X_train, y_train = _xy(train)
    X_test, y_test = _xy(test)
    n_train = len(X_train)

    # Scale with statistics from the training rows only.
    scaler = StandardScaler().fit(X_train)
    X_all = scaler.transform(np.vstack([X_train, X_test]))
    y_all = np.concatenate([y_train, y_test])

    # A window belongs to the test set when its label does. Test windows may
    # look back at the last few training rows; those are past prices, which a
    # real forecast made on that day would also have.
    windows, labels, ends = make_sequences(X_all, y_all, seq_len)
    is_test = ends >= n_train
    if not is_test.any() or is_test.all():
        raise ValueError("not enough rows to build both training and test sequences")

    X_tr = torch.tensor(windows[~is_test], dtype=torch.float32)
    y_tr = torch.tensor(labels[~is_test], dtype=torch.long)
    X_te = torch.tensor(windows[is_test], dtype=torch.float32)
    y_te = torch.tensor(labels[is_test], dtype=torch.long)

    loader = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    model = LSTMClassifier(input_size=X_tr.shape[2])
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_te).argmax(dim=1)

    return float((preds == y_te).float().mean().item())


def evaluate_all(df, train_frac=0.8, seq_len=5, epochs=10, seed=0):
    """Score every model on one feature frame. Returns a dict of accuracies."""
    train, test = chronological_split(df, train_frac)
    return {
        "n_test": len(test),
        "baseline": baseline_accuracy(train, test),
        "logistic": logistic_model(train, test),
        "boosting": boosting_model(train, test, seed=seed),
        "xgboost": xgboost_model(train, test, seed=seed),
        "lstm": train_lstm(train, test, seq_len=seq_len, epochs=epochs, seed=seed),
    }
