"""Turn target weights into a daily return series, with drift, a trading delay and costs.

A strategy hands the engine a table of target weights, one row per *decision day*
(the close whose prices the decision used). The engine trades `lag` trading days
later, either at that day's open or at its close, so no decision can earn the
return of the day it was made on. Weights drift with prices between trades, and
every trade pays `cost_bp` basis points per unit of value traded. Whatever is not
invested earns the T-bill rate.
"""

import numpy as np
import pandas as pd


def backtest(targets, prices, cash_r, cost_bp, lag=1, at="close", start=None):
    """Run the weights in `targets` and return a DataFrame with columns
    `ret` (daily portfolio return after costs), `turnover` and `gross`.

    targets: DataFrame, index = decision days, columns = assets, values = weights
             (negative allowed for shorts; the rest of the money sits in cash).
    prices:  {"Open": frame, "Close": frame} on the trading calendar.
    cash_r:  daily cash return Series on the same calendar.
    at:      "close" trades at the close `lag` days after the decision;
             "open" trades at that day's open.
    """
    if at not in ("open", "close"):
        raise ValueError("at must be 'open' or 'close'")
    if lag < 1:
        raise ValueError("lag must be at least 1 day: a decision cannot trade on its own close")
    close = prices["Close"]
    days = close.index
    assets = list(targets.columns)
    missing = [a for a in assets if a not in close.columns]
    if missing:
        raise ValueError(f"no prices for {missing}")

    c = close[assets].to_numpy(dtype=float)
    o = prices["Open"][assets].to_numpy(dtype=float) if at == "open" else None
    cash = cash_r.reindex(days).fillna(0.0).to_numpy()

    # Map each decision to the trading day it executes on.
    pos = days.get_indexer(targets.index)
    if (pos < 0).any():
        raise ValueError("decision days must be trading days")
    exec_pos = pos + lag
    plan = {}
    for p, row in zip(exec_pos, targets.to_numpy(dtype=float), strict=True):
        if p < len(days):
            plan[p] = np.nan_to_num(row)

    first = 0 if start is None else days.searchsorted(pd.Timestamp(start))
    n, k = len(days), len(assets)
    ret = np.zeros(n)
    turn = np.zeros(n)
    gross = np.zeros(n)
    w = np.zeros(k)  # current weights, as a fraction of portfolio value

    for t in range(1, n):
        prev_c, cur_c = c[t - 1], c[t]
        if at == "open" and t in plan:
            # Close(t-1) -> open(t) on the old weights, then trade, then open -> close.
            r_on = _safe_ret(o[t], prev_c)
            w, g1 = _drift(w, r_on, cash[t] * 0)  # no cash accrual overnight split; accrue below
            target = plan[t]
            _check_tradable(target, o[t], assets, days[t])
            tr = np.abs(target - w).sum()
            cost = tr * cost_bp / 1e4
            w = target.copy()
            r_id = _safe_ret(cur_c, o[t])
            port_id = (w * r_id).sum() + (1 - w.sum()) * cash[t]
            w, _ = _drift(w, r_id, cash[t])
            ret[t] = (1 + g1) * (1 - cost) * (1 + port_id) - 1
            turn[t] = tr
        else:
            r = _safe_ret(cur_c, prev_c)
            port = (w * r).sum() + (1 - w.sum()) * cash[t]
            w, _ = _drift(w, r, cash[t])
            ret[t] = port
            if at == "close" and t in plan:
                target = plan[t]
                _check_tradable(target, cur_c, assets, days[t])
                tr = np.abs(target - w).sum()
                cost = tr * cost_bp / 1e4
                ret[t] = (1 + ret[t]) * (1 - cost) - 1
                w = target.copy()
                turn[t] = tr
        gross[t] = np.abs(w).sum()

    out = pd.DataFrame({"ret": ret, "turnover": turn, "gross": gross}, index=days)
    return out.iloc[first:]


def _safe_ret(now, before):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = now / before - 1
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


def _drift(w, r, cash_r):
    """Weights after one period of returns; also the portfolio return."""
    port = (w * r).sum() + (1 - w.sum()) * cash_r
    if 1 + port <= 0:
        return np.zeros_like(w), port
    return w * (1 + r) / (1 + port), port


def _check_tradable(target, px, assets, day):
    bad = [a for a, wt, p in zip(assets, target, px, strict=True) if wt != 0 and not np.isfinite(p)]
    if bad:
        raise ValueError(f"weight on {bad} at {day.date()} but no price to trade at")


def blend(returns, weights=None):
    """Daily returns of a portfolio of strategy sleeves rebalanced to fixed weights
    every day (portfolio averaging). Each sleeve already carries its own costs."""
    frame = pd.concat(returns, axis=1).dropna()
    if weights is None:
        weights = np.full(frame.shape[1], 1 / frame.shape[1])
    return frame.to_numpy() @ np.asarray(weights)


def blend_series(returns, weights=None):
    frame = pd.concat(returns, axis=1).dropna()
    return pd.Series(blend(returns, weights), index=frame.index)
