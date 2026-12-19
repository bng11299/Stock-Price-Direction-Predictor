"""Building blocks: scores computed from prices up to a decision day, and the four
strategy shapes most published rules reduce to.

Every function that makes weights takes the close prices and a list of decision
days, and looks only at rows up to and including each decision day (the tests
change every later price and check the weights do not move).
"""

import numpy as np
import pandas as pd

from research.strategies.data import history_ok

M = 21  # trading days in a month


# ---------- scores (each returns a Series over assets for one decision day) ----------

def total_return(close, day, months, skip=0):
    px = close.loc[:day]
    end = px.iloc[-1 - skip * M] if skip else px.iloc[-1]
    start = px.iloc[-1 - (months + skip) * M]
    return end / start - 1


def mom_13612w(close, day):
    """Keller's fast momentum: weights 12, 4, 2, 1 on 1, 3, 6, 12-month returns."""
    r = {m: total_return(close, day, m) for m in (1, 3, 6, 12)}
    return (12 * r[1] + 4 * r[3] + 2 * r[6] + r[12]) / 4


def mom_13612u(close, day):
    r = [total_return(close, day, m) for m in (1, 3, 6, 12)]
    return sum(r) / 4


def sma_gap(close, day, days):
    px = close.loc[:day]
    return px.iloc[-1] / px.tail(days).mean() - 1


def sma12_momentum(close, day):
    """Price over its 12-month simple average of month-end prices, minus 1 (Keller's BAA 'SMA12')."""
    px = close.loc[:day]
    ends = px.groupby([px.index.year, px.index.month]).tail(1).tail(13)
    return ends.iloc[-1] / ends.mean() - 1


def realized_vol(close, day, days):
    r = close.loc[:day].pct_change(fill_method=None).tail(days)
    return r.std() * np.sqrt(252)


def score_fn(name, **kw):
    """Look up a score by name so strategies can be described as plain data."""
    table = {
        "ret": lambda c, d: total_return(c, d, kw["months"], kw.get("skip", 0)),
        "13612w": mom_13612w,
        "13612u": mom_13612u,
        "sma_gap": lambda c, d: sma_gap(c, d, kw["days"]),
        "sma12": sma12_momentum,
        "ret_over_vol": lambda c, d: total_return(c, d, kw["months"]) / realized_vol(c, d, kw.get("vol_days", 63)),
        "neg_vol": lambda c, d: -realized_vol(c, d, kw["days"]),
    }
    return table[name]


LOOKBACK = {"ret": None, "13612w": 12 * M, "13612u": 12 * M, "sma_gap": None, "sma12": 13 * M,
            "ret_over_vol": None, "neg_vol": None}


def lookback_days(name, **kw):
    if name in ("ret", "ret_over_vol"):
        return (kw["months"] + kw.get("skip", 0)) * M + 1
    if name in ("sma_gap", "neg_vol"):
        return kw["days"] + 1
    return LOOKBACK[name] + 1


# ---------- shape 1: rotation among ETFs, with an optional canary and cash rule ----------

def rotation(close, days, risky, defensive, score, score_kw=None, top=1,
             abs_filter=True, canary=None, canary_score="13612w", canary_breadth=1,
             defensive_top=1, defensive_score=None, weighting="equal", vol_days=63):
    """Monthly rotation. Hold the `top` risky assets by score. With `abs_filter`, a
    chosen asset whose score is not above zero is replaced by the defensive pick.
    With a canary list, if `canary_breadth` or more canaries have a negative
    canary score, the whole book goes defensive. The defensive pick is the best
    `defensive_top` of `defensive` by score (cash if `defensive` is empty or all
    of them score below zero when `defensive_score` is "abs")."""
    score_kw = score_kw or {}
    f = score_fn(score, **score_kw)
    need = lookback_days(score, **score_kw)
    cf = score_fn(canary_score)
    cneed = lookback_days(canary_score)
    cols = sorted(set(risky) | set(defensive) | set(canary or []))
    rows = []
    for day in days:
        ok = set(history_ok(close[cols], day, need))
        w = pd.Series(0.0, index=cols)
        risky_ok = [a for a in risky if a in ok]
        def_ok = [a for a in defensive if a in ok]
        go_defensive = False
        if canary:
            cok = [a for a in canary if a in set(history_ok(close[canary], day, cneed))]
            if cok:
                bad = (cf(close[cok], day) < 0).sum()
                go_defensive = bad >= canary_breadth
        slots = top
        picks = []
        if not go_defensive and risky_ok:
            s = f(close[risky_ok], day).dropna().sort_values(ascending=False)
            for a, v in s.head(top).items():
                if abs_filter and not v > 0:
                    continue
                picks.append(a)
        defensive_share = 1.0 if go_defensive else (slots - len(picks)) / slots
        if picks:
            share = (1 - defensive_share)
            w[picks] = _weights(close, day, picks, weighting, vol_days) * share
        if defensive_share > 0 and def_ok:
            s = f(close[def_ok], day).dropna().sort_values(ascending=False)
            chosen = s.head(defensive_top)
            if defensive_score == "abs":
                chosen = chosen[chosen > 0]
            if len(chosen):
                w[list(chosen.index)] += defensive_share / len(chosen)
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


def _weights(close, day, picks, weighting, vol_days):
    if weighting == "equal" or len(picks) == 1:
        return pd.Series(1 / len(picks), index=picks)
    v = realized_vol(close[picks], day, vol_days).replace(0, np.nan)
    inv = (1 / v).fillna(0)
    return inv / inv.sum() if inv.sum() > 0 else pd.Series(1 / len(picks), index=picks)


# ---------- shape 2: fixed mix with each asset switched by its own trend rule ----------

def trend_switch(close, days, mix, rule="sma", rule_days=210, months=12, cash_asset=None):
    """Each asset in `mix` (asset -> weight) is held when its own trend is up
    (price above its `rule_days` average, or positive `months` return), else that
    slice goes to `cash_asset` (or T-bills)."""
    cols = sorted(set(mix) | ({cash_asset} if cash_asset else set()))
    need = rule_days + 1 if rule == "sma" else months * M + 1
    rows = []
    for day in days:
        ok = set(history_ok(close[cols], day, need))
        w = pd.Series(0.0, index=cols)
        for a, wt in mix.items():
            if a not in ok:
                if cash_asset and cash_asset in ok:
                    w[cash_asset] += wt
                continue
            up = (sma_gap(close[[a]], day, rule_days)[a] > 0) if rule == "sma" else \
                 (total_return(close[[a]], day, months)[a] > 0)
            if up:
                w[a] += wt
            elif cash_asset and cash_asset in ok:
                w[cash_asset] += wt
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


# ---------- shape 3: volatility targeting of a fixed mix ----------

def vol_target(close, days, mix, target=0.10, vol_days=63, cap=1.0):
    """Scale a fixed mix so its trailing volatility is near `target`; the rest in T-bills."""
    cols = sorted(mix)
    wts = pd.Series(mix)[cols]
    rows = []
    for day in days:
        r = close[cols].loc[:day].pct_change(fill_method=None).tail(vol_days).dropna()
        w = pd.Series(0.0, index=cols)
        if len(r) >= vol_days * 0.8:
            pv = (r.to_numpy() @ wts.to_numpy()).std() * np.sqrt(252)
            scale = min(cap, target / pv) if pv > 0 else 0.0
            w = wts * scale
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


# ---------- shape 4: cross-sectional sort of the 143 stocks ----------

def xsec(close, days, score_frame_fn, quantile=0.2, long_short=True, need=0):
    """Long the top `quantile` of stocks by score (equal weight); with `long_short`
    also short the bottom `quantile`, giving a book that is zero net invested."""
    cols = list(close.columns)
    rows = []
    for day in days:
        ok = history_ok(close, day, need) if need else cols
        s = score_frame_fn(close[ok], day).replace([np.inf, -np.inf], np.nan).dropna()
        w = pd.Series(0.0, index=cols)
        k = max(1, round(len(s) * quantile))
        if len(s) >= 20:
            order = s.sort_values()
            w[order.index[-k:]] = 1 / k
            if long_short:
                w[order.index[:k]] = -1 / k
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


# ---------- shape 5: daily in-or-out timing of one asset ----------

def timing(close, days, asset, signal_fn):
    """Hold `asset` (weight 1) on days `signal_fn(close_series, day)` is True, else T-bills.
    `days` is every trading day; the engine trades only when the weight changes."""
    s = close[asset]
    vals = [1.0 if signal_fn(s.loc[:day]) else 0.0 for day in days]
    return pd.DataFrame({asset: vals}, index=pd.DatetimeIndex(days))


def only_changes(targets):
    """Drop decision rows that repeat the previous weights (saves engine work, same result)."""
    changed = targets.ne(targets.shift()).any(axis=1)
    changed.iloc[0] = True
    return targets[changed]
