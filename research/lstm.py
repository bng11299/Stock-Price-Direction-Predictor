"""An LSTM on raw return sequences, pooled over all stocks.

Follows the set-up of Fischer & Krauss (2018) in a smaller form: the only
input is each stock's last `seq_len` daily returns.
"""

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from research.panel import TARGETS
from research.universe import CONTEXT


class ReturnLSTM(nn.Module):
    def __init__(self, hidden=25):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 2)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def lstm_walk_forward(wide, panel, target, years, seq_len=60, epochs=2, batch_size=2048, seed=0):
    label, ret_col, horizon = TARGETS[target]
    close = wide["Close"][[c for c in wide["Close"].columns if c not in CONTEXT]]
    ret = close.pct_change(fill_method=None).to_numpy(dtype=np.float32)

    # windows[i, j] = the seq_len returns of stock j ending on day i + seq_len - 1
    windows = sliding_window_view(ret, seq_len, axis=0)
    day_pos = {d: i for i, d in enumerate(close.index)}
    col_pos = {c: j for j, c in enumerate(close.columns)}

    data = panel[["Date", "Ticker", label, ret_col]].dropna(subset=[label])
    rows = data["Date"].map(day_pos).to_numpy() - (seq_len - 1)
    cols = data["Ticker"].map(col_pos).to_numpy()
    usable = rows >= 0
    data, rows, cols = data[usable], rows[usable], cols[usable]
    X_all = windows[rows, cols]
    complete = ~np.isnan(X_all).any(axis=1)
    data, X_all = data[complete].reset_index(drop=True), X_all[complete]

    days = np.sort(data["Date"].unique())
    parts = []
    for year in years:
        test_mask = (data["Date"].dt.year == year).to_numpy()
        if not test_mask.any():
            continue
        before = days[days < data.loc[test_mask, "Date"].min()]
        train_mask = (data["Date"] < before[-horizon]).to_numpy()

        mean, std = X_all[train_mask].mean(), X_all[train_mask].std()
        X_train = torch.from_numpy((X_all[train_mask] - mean) / std).unsqueeze(-1)
        y_train = torch.from_numpy(data.loc[train_mask, label].to_numpy(dtype=np.int64))
        X_test = torch.from_numpy((X_all[test_mask] - mean) / std).unsqueeze(-1)

        torch.manual_seed(seed)
        model = ReturnLSTM()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        generator = torch.Generator().manual_seed(seed)

        model.train()
        for _ in range(epochs):
            order = torch.randperm(len(X_train), generator=generator)
            for start in range(0, len(order), batch_size):
                idx = order[start : start + batch_size]
                optimizer.zero_grad()
                loss = criterion(model(X_train[idx]), y_train[idx])
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            p = torch.cat([
                torch.softmax(model(X_test[i : i + 8192]), dim=1)[:, 1] for i in range(0, len(X_test), 8192)
            ]).numpy()

        test = data[test_mask]
        parts.append(pd.DataFrame({
            "Date": test["Date"].to_numpy(), "Ticker": test["Ticker"].to_numpy(),
            "y": test[label].to_numpy(dtype=int), "p": p,
            "base": int(data.loc[train_mask, label].mean() >= 0.5), "ret": test[ret_col].to_numpy(),
        }))
    return pd.concat(parts, ignore_index=True)
