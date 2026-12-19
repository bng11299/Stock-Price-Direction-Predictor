"""Tactical asset allocation (TAA) catalog: monthly ETF rotations read from Allocate
Smartly, Keller/Keuning, Antonacci and Faber write-ups (scout file S1_taa.md).

Conventions shared by every strategy here:
- "Cash" is zero weight; the engine pays T-bills on uninvested money. A rule that
  compares an asset with BIL uses BIL's own price when it has enough history and
  otherwise treats cash momentum as 0.
- An asset is eligible only when it has the history its lookback needs (history_ok).
  Rankings and breadth counts use eligible assets only. If nothing is eligible the row
  is all zeros.
- Momentum "on monthly closes" uses trading-day lags of 21/63/126/252 (blocks.M = 21).
  Month-end SMAs (BAA, PAA, Faber) use the last trading day of each calendar month.
- Every score looks only at rows up to the decision day.
- Tickers the scout mapped onto the allowed list: VGK and EWJ -> EFA (kept once),
  VWO -> EEM, VOO/VTI -> SPY, VEA/SCHF/SCZ -> EFA, BND -> AGG, PDBC/GSG -> DBC,
  IYR/ICF/RWX/REM -> VNQ (kept once).
"""

import math

import numpy as np
import pandas as pd

from research.strategies import blocks
from research.strategies.blocks import M
from research.strategies.data import history_ok, month_ends
from research.strategies.spec import Spec

ALLOWED = frozenset([
    "SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "GLD", "DBC", "TLT", "IEF", "SHY", "LQD",
    "HYG", "TIP", "BIL", "AGG", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV",
    "XLY",
])
AS = "https://allocatesmartly.com/"
BLOG = "https://indexswingtrader.blogspot.com/"


# ---------- shared helpers ----------

def _eligible(close, day, assets, need):
    """Those of `assets` with a price on `day` and `need` earlier prices."""
    have = [a for a in assets if a in close.columns]
    if not have:
        return []
    ok = set(history_ok(close[have], day, need))
    return [a for a in have if a in ok]


def _need(months):
    return max(months) * M + 1


def _avg_ret(months):
    """Score: average total return over the given month lookbacks."""
    def score(close, day):
        return pd.concat([blocks.total_return(close, day, m) for m in months], axis=1).mean(axis=1)
    return score


def _ranked(close, day, assets, score, need):
    """Scores of the eligible assets, best first (ties broken by ticker name)."""
    ok = _eligible(close, day, assets, need)
    if not ok:
        return pd.Series(dtype=float)
    s = score(close[ok], day).replace([np.inf, -np.inf], np.nan).dropna()
    return s.sort_index().sort_values(ascending=False, kind="stable")


def _cash_score(close, day, score, need):
    """BIL's score when it has the history, else 0 (the hurdle a cash slot must beat)."""
    s = _ranked(close, day, ["BIL"], score, need)
    return float(s.iloc[0]) if len(s) else 0.0


def _add(w, asset, amount):
    w[asset] = w.get(asset, 0.0) + amount


def _inv_vol(close, day, assets, vol_days):
    """Inverse-volatility weights (sum to 1) over `assets` from `vol_days` of returns."""
    v = blocks.realized_vol(close[assets], day, vol_days).replace(0, np.nan)
    inv = (1 / v).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if inv.sum() <= 0:
        return pd.Series(1 / len(assets), index=assets)
    return inv / inv.sum()


def _month_end_gap(close, day, n):
    """Price over the mean of the last `n` month-end prices (incl. the current one) - 1.
    NaN for an asset missing any of those `n` month-ends."""
    px = close.loc[:day].tail(n * 23 + 1)
    ends = px.groupby([px.index.year, px.index.month]).tail(1).tail(n)
    if len(ends) < n:
        return pd.Series(np.nan, index=close.columns)
    return (ends.iloc[-1] / ends.mean() - 1).where(ends.notna().all())


def _frac_positive(close, day, canaries, score, need):
    """Share of eligible canaries with a score above 0; None if none is eligible.
    An empty canary list means 'always risk-on' (1.0)."""
    if not canaries:
        return 1.0
    s = _ranked(close, day, canaries, score, need)
    return None if s.empty else float((s > 0).mean())


def _run(prices, days, cols, decide):
    """Call decide(close, day) -> {ticker: weight} on each day and stack the rows."""
    close = prices["Close"]
    cols = sorted(cols)
    rows = []
    for day in days:
        w = pd.Series(0.0, index=cols)
        for a, x in decide(close, day).items():
            w[a] += x
        total = w.sum()
        if total > 1:
            w = w / total
        rows.append(w)
    out = pd.DataFrame(rows, index=pd.DatetimeIndex(days), columns=cols)
    return out.astype(float)


def _variant(defaults, **changes):
    return {**defaults, **changes}


# ---------- Accelerating Dual Momentum ----------

def _adm(prices, days, p):
    """Hold the better of SPY/EFA by average 1-3-6 month return if it is above the
    threshold, else the defensive bond with the higher 1-month return."""
    risky, defensive = list(p["risky"]), list(p["defensive"])
    score = _avg_ret(p["months"])
    need, dneed = _need(p["months"]), p["def_months"] * M + 1

    def decide(c, day):
        s = _ranked(c, day, risky, score, need)
        if len(s) and s.iloc[0] > p["threshold"]:
            return {s.index[0]: 1.0}
        d = _ranked(c, day, defensive, _avg_ret((p["def_months"],)), dneed)
        return {d.index[0]: 1.0} if len(d) else {}

    return _run(prices, days, set(risky) | set(defensive), decide)


ADM_DEFAULTS = {"risky": ("SPY", "EFA"), "defensive": ("TLT", "TIP"), "months": (1, 3, 6),
                "def_months": 1, "threshold": 0.0}


# ---------- Hybrid Asset Allocation ----------

def _haa(prices, days, p):
    """TIP canary. Risk-on: top N by average 1-3-6-12 month return, equal weight; a
    held asset with negative momentum is replaced by IEF or cash, whichever has the
    higher momentum. Canary not positive: 100% IEF-or-cash the same way."""
    risky, safe = list(p["risky"]), p["safe"]
    score, need = _avg_ret(p["months"]), _need(p["months"])

    def safe_pick(c, day):
        s = _ranked(c, day, [safe], score, need)
        if s.empty or not s.iloc[0] > _cash_score(c, day, score, need):
            return None
        return safe

    def decide(c, day):
        w = {}
        if p["canary"]:
            can = _ranked(c, day, [p["canary"]], score, need)
            if can.empty:
                return {}
            if not can.iloc[0] > 0:
                pick = safe_pick(c, day)
                return {pick: 1.0} if pick else {}
        top = _ranked(c, day, risky, score, need).head(p["top"])
        for a, v in top.items():
            slot = 1 / p["top"]
            if v < 0:  # zero momentum is not negative: the asset stays
                a = safe_pick(c, day)
            if a:
                _add(w, a, slot)
        return w

    return _run(prices, days, set(risky) | {safe}, decide)


HAA_DEFAULTS = {"risky": ("SPY", "IWM", "EFA", "EEM", "VNQ", "DBC", "IEF", "TLT"),
                "safe": "IEF", "canary": "TIP", "top": 4, "months": (1, 3, 6, 12)}


# ---------- Kipnis Defensive Adaptive Asset Allocation ----------

def _kda(prices, days, p):
    """Canary share (EEM, AGG with 13612W above 0) goes to the top N investment assets
    with positive 13612W, inverse-volatility weighted with a minimum position; the rest
    goes to IEF if its 13612W is above 0, else cash."""
    invest, prot = list(p["invest"]), p["protection"]
    need = 12 * M + 1
    need_v = max(need, p["vol_days"] + 1)

    def decide(c, day):
        frac = _frac_positive(c, day, list(p["canary"]), blocks.mom_13612w, need)
        if frac is None:
            return {}
        w = {}
        if frac > 0:
            s = _ranked(c, day, invest, blocks.mom_13612w, need_v)
            picks = list(s[s > 0].head(p["top"]).index)
            if picks:
                iv = _inv_vol(c, day, picks, p["vol_days"])
                iv = iv[iv >= p["min_weight"]] if (iv >= p["min_weight"]).any() else iv.nlargest(1)
                for a, x in (iv / iv.sum()).items():
                    _add(w, a, frac * x)
        left = 1 - sum(w.values())
        if left > 1e-12:
            s = _ranked(c, day, [prot], blocks.mom_13612w, need)
            if len(s) and s.iloc[0] > 0:
                _add(w, prot, left)
        return w

    return _run(prices, days, set(invest) | {prot}, decide)


KDA_DEFAULTS = {"invest": ("SPY", "EFA", "EEM", "VNQ", "IEF", "TLT", "DBC", "GLD"),
                "canary": ("EEM", "AGG"), "protection": "IEF", "top": 5,
                "vol_days": 21, "min_weight": 0.02}


# ---------- Composite Dual Momentum ----------

def _cdm(prices, days, p):
    """Four modules at 25%: each holds the higher 12-month return of its pair if that
    beats BIL's 12-month return, else its slice stays in cash."""
    modules = [tuple(m) for m in p["modules"]]
    score, need = _avg_ret(p["months"]), _need(p["months"])

    def decide(c, day):
        hurdle = _cash_score(c, day, score, need) if p["hurdle"] == "bil" else 0.0
        w = {}
        for m in modules:
            s = _ranked(c, day, m, score, need)
            if len(s) and s.iloc[0] > hurdle:
                _add(w, s.index[0], 1 / len(modules))
        return w

    return _run(prices, days, {a for m in modules for a in m}, decide)


CDM_DEFAULTS = {"modules": (("SPY", "EFA"), ("LQD", "HYG"), ("VNQ",), ("GLD", "TLT")),
                "months": (12,), "hurdle": "bil"}


# ---------- Classical Asset Allocation (simplified Markowitz + momentum) ----------

def _cap_weights(d, caps):
    """Scale d to sum 1, cap each weight, and spread the excess over assets still
    below their cap in proportion to their weights. Excess nobody can take is cash."""
    w = d / d.sum()
    for _ in range(len(w)):
        over = w > caps + 1e-12
        if not over.any():
            break
        excess = (w[over] - caps[over]).sum()
        w[over] = caps[over]
        free = (~over) & (w > 0) & (w < caps - 1e-12)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return np.minimum(w, caps)


def _caa(prices, days, p):
    """SIMPLIFIED. Expected return = sum of 1-3-6-12 month returns less BIL's. Weights
    are proportional to positive excess return over variance (the diagonal
    mean-variance solution), capped, then the whole book is scaled down so its
    annualised volatility (monthly covariance, `cov_months` back) does not exceed the
    target. No leverage; the remainder is cash. Not a critical-line optimiser."""
    assets = list(p["assets"])
    score = lambda c, d: sum(blocks.total_return(c, d, m) for m in p["ret_months"])
    need = max(_need(p["ret_months"]), p["cov_months"] * M + 1)

    def decide(c, day):
        ok = _eligible(c, day, assets, need)
        if not ok:
            return {}
        mu = score(c[ok], day).replace([np.inf, -np.inf], np.nan).dropna()
        mu_cash = _cash_score(c, day, score, need)
        idx = [-1 - k * M for k in range(p["cov_months"], -1, -1)]
        monthly = c.loc[:day, list(mu.index)].iloc[idx].pct_change(fill_method=None).dropna()
        cov = monthly.cov().to_numpy() * 12
        var = np.maximum(np.diag(cov), 1e-8)
        d = np.maximum(mu.to_numpy() - mu_cash, 0.0) / var
        if d.sum() <= 0:
            return {}
        caps = pd.Series([1.0 if a in p["uncapped"] else p["cap"] for a in mu.index],
                         index=mu.index)
        w = _cap_weights(pd.Series(d, index=mu.index), caps)
        vol = float(np.sqrt(w.to_numpy() @ cov @ w.to_numpy()))
        if vol > p["target_vol"]:
            w = w * p["target_vol"] / vol
        return w[w > 0].to_dict()

    return _run(prices, days, assets, decide)


CAA_DEFAULTS = {"assets": ("SPY", "QQQ", "EFA", "EEM", "HYG", "IEF"), "uncapped": ("IEF",),
                "cap": 0.25, "target_vol": 0.05, "ret_months": (1, 3, 6, 12),
                "cov_months": 12}


# ---------- Bold Asset Allocation ----------

def _baa(prices, days, p):
    """Canary 13612W: all canaries above 0 -> offensive top N by month-end SMA momentum
    (price / mean of the last sma_months+1 month-ends - 1), equal weight. Otherwise
    defensive top M by the same score, a slot below BIL's score staying in cash."""
    off, deff, can = list(p["offense"]), list(p["defense"]), list(p["canary"])
    rel = lambda c, d: _month_end_gap(c, d, p["sma_months"] + 1)
    need, need_rel = 12 * M + 1, (p["sma_months"] + 1) * M

    def decide(c, day):
        s = _ranked(c, day, can, blocks.mom_13612w, need)
        if s.empty:
            return {}
        w = {}
        if (s > 0).all():
            for a in _ranked(c, day, off, rel, need_rel).head(p["top_off"]).index:
                _add(w, a, 1 / p["top_off"])
            return w
        hurdle = _cash_score(c, day, rel, need_rel)
        for a, v in _ranked(c, day, deff, rel, need_rel).head(p["top_def"]).items():
            if a != "BIL" and v > hurdle:
                _add(w, a, 1 / p["top_def"])
        return w

    return _run(prices, days, (set(off) | set(deff)) - {"BIL"}, decide)


BAA_CANARY = ("SPY", "EFA", "EEM", "AGG")
BAA_DEFENSE = ("TIP", "DBC", "BIL", "IEF", "TLT", "LQD", "AGG")
BAA_BAL = {"canary": BAA_CANARY, "defense": BAA_DEFENSE, "sma_months": 12, "top_def": 3,
           "offense": ("SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "DBC", "GLD", "TLT",
                       "HYG", "LQD"),
           "top_off": 6}
BAA_AGG = {**BAA_BAL, "offense": ("QQQ", "EEM", "EFA", "AGG"), "top_off": 1}


# ---------- Percentile Channels ----------

def _hysteresis(price, upper, lower):
    """Long once price closes above the upper channel, flat once it closes below the
    lower one, unchanged in between (and while the channel is still undefined)."""
    state, out = False, []
    for x, hi, lo in zip(price, upper, lower, strict=True):
        if x > hi:
            state = True
        elif x < lo:
            state = False
        out.append(state)
    return pd.Series(out, index=price.index)


def _pc(prices, days, p):
    """16 asset x lookback signals, each long above the entry percentile of the last L
    closes and flat below the exit percentile, judged at month-ends. Weight of an
    asset = its inverse-volatility share of the four assets x the fraction of its
    lookbacks that are long; the rest is cash."""
    close = prices["Close"]
    assets = [a for a in p["assets"] if a in close.columns]
    ends = month_ends(close.index)
    states = {}
    for a in assets:
        for lb in p["lookbacks"]:
            roll = close[a].rolling(lb)
            states[a, lb] = _hysteresis(close[a].loc[ends], roll.quantile(p["entry"]).loc[ends],
                                        roll.quantile(p["exit"]).loc[ends])

    def decide(c, day):
        ok = _eligible(c, day, assets, p["vol_days"])
        past = ends[ends <= day]
        if not ok or not len(past):
            return {}
        rp = _inv_vol(c, day, ok, p["vol_days"])
        last = past[-1]
        return {a: rp[a] * np.mean([states[a, lb][last] for lb in p["lookbacks"]])
                for a in ok}

    return _run(prices, days, p["assets"], decide)


PC_DEFAULTS = {"assets": ("SPY", "VNQ", "LQD", "DBC"), "lookbacks": (60, 120, 180, 252),
               "entry": 0.75, "exit": 0.25, "vol_days": 63}


# ---------- Protective Asset Allocation ----------

def _paa(prices, days, p):
    """Month-end momentum MOM = price / mean of the last L+1 month-ends - 1. Bond
    fraction BF = (risky assets with MOM <= 0) / (N (1 - pf/4)), capped at 1, goes to
    the best safe asset by MOM; each of the top `top` positive risky assets gets
    (1 - BF)/top and any slot without a positive asset also goes to the safe asset."""
    risky, safe = list(p["risky"]), list(p["safe"])
    mom = lambda c, d: _month_end_gap(c, d, p["lookback"] + 1)
    need = (p["lookback"] + 1) * M

    def decide(c, day):
        r = _ranked(c, day, risky, mom, need)
        if r.empty:
            return {}
        n = len(r)
        bf = min(1.0, int((r <= 0).sum()) / (n * (1 - p["pf"] / 4)))
        picks = list(r[r > 0].head(p["top"]).index)
        w = {a: (1 - bf) / p["top"] for a in picks}
        s = _ranked(c, day, safe, mom, need)
        if len(s):
            _add(w, s.index[0], 1 - sum(w.values()))
        return w

    return _run(prices, days, set(risky) | set(safe), decide)


PAA_DEFAULTS = {"risky": ("SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "DBC", "GLD", "HYG",
                          "LQD", "TLT"),
                "safe": ("SHY", "IEF"), "lookback": 12, "top": 6, "pf": 2}


# ---------- Defensive Asset Allocation (DAA-G12) ----------

def _daa(prices, days, p):
    """Cash fraction CF = min(1, bad canaries / breadth), where bad = 13612W <= 0. The
    top T risky assets by 13612W each get (1 - CF)/T; CF goes to the best cash-universe
    bond by 13612W."""
    risky, cash_u = list(p["risky"]), list(p["cash"])
    need = 12 * M + 1

    def decide(c, day):
        can = _ranked(c, day, list(p["canary"]), blocks.mom_13612w, need)
        if can.empty:
            return {}
        cf = min(1.0, int((can <= 0).sum()) / p["breadth"])
        w = {}
        if cf < 1:
            top = _ranked(c, day, risky, blocks.mom_13612w, need).head(p["top"])
            for a in top.index:
                _add(w, a, (1 - cf) / p["top"])
        if cf > 0:
            s = _ranked(c, day, cash_u, blocks.mom_13612w, need)
            if len(s):
                _add(w, s.index[0], cf)
        return w

    return _run(prices, days, set(risky) | set(cash_u), decide)


DAA_DEFAULTS = {"risky": ("SPY", "IWM", "QQQ", "EFA", "EEM", "VNQ", "DBC", "GLD", "TLT",
                          "HYG", "LQD"),
                "cash": ("SHY", "IEF", "LQD"), "canary": ("EEM", "AGG"), "top": 6,
                "breadth": 2}


# ---------- Vigilant Asset Allocation (VAA-G4) ----------

def _vaa(prices, days, p):
    """b = risk-on assets with 13612W <= 0. Of the T slots (1/T each), floor(b T / B)
    (at most T) go to the best risk-off asset by 13612W, replacing the weakest of the
    top T risk-on assets; the others hold the best risk-on assets."""
    on, off = list(p["risk_on"]), list(p["risk_off"])
    t = p["top"]
    need = 12 * M + 1

    def decide(c, day):
        s = _ranked(c, day, on, blocks.mom_13612w, need)
        if s.empty:
            return {}
        n_cash = min(t, math.floor(int((s <= 0).sum()) * t / p["breadth"]))
        w = {}
        for a in s.head(t - n_cash).index:
            _add(w, a, 1 / t)
        if n_cash:
            o = _ranked(c, day, off, blocks.mom_13612w, need)
            if len(o):
                _add(w, o.index[0], n_cash / t)
        return w

    return _run(prices, days, set(on) | set(off), decide)


VAA_DEFAULTS = {"risk_on": ("SPY", "EFA", "EEM", "AGG"), "risk_off": ("SHY", "IEF", "LQD"),
                "top": 1, "breadth": 1}


# ---------- Global Equities Momentum ----------

def _gem(prices, days, p):
    """If the US stock return beats the hurdle (BIL, or 0), hold the better of US and
    international stocks, else the defensive bond. `months` are averaged."""
    stocks, dfn = [p["us"], p["intl"]], p["defensive"]
    score, need = _avg_ret(p["months"]), _need(p["months"])

    def decide(c, day):
        d = {dfn: 1.0} if len(_ranked(c, day, [dfn], score, need)) else {}
        us = _ranked(c, day, [p["us"]], score, need)
        hurdle = _cash_score(c, day, score, need) if p["hurdle"] == "bil" else 0.0
        if us.empty or not us.iloc[0] > hurdle:
            return d
        return {_ranked(c, day, stocks, score, need).index[0]: 1.0}

    return _run(prices, days, set(stocks) | {dfn}, decide)


GEM_DEFAULTS = {"us": "SPY", "intl": "EFA", "defensive": "AGG", "months": (12,),
                "hurdle": "bil"}


# ---------- Parity portfolio with absolute momentum ----------

def _parity(prices, days, p):
    """Equal weights across the mix; an asset whose return beats the hurdle is held,
    otherwise its slice goes to the defensive bond (also if it lacks history)."""
    mix, dfn = list(p["mix"]), p["defensive"]
    score, need = _avg_ret(p["months"]), _need(p["months"])

    def decide(c, day):
        hurdle = _cash_score(c, day, score, need) if p["hurdle"] == "bil" else 0.0
        can_def = len(_ranked(c, day, [dfn], score, need)) > 0
        w = {}
        for a in mix:
            s = _ranked(c, day, [a], score, need)
            if len(s) and s.iloc[0] > hurdle:
                _add(w, a, 1 / len(mix))
            elif can_def:
                _add(w, dfn, 1 / len(mix))
        return w

    return _run(prices, days, set(mix) | {dfn}, decide)


PARITY_DEFAULTS = {"mix": ("SPY", "TLT", "VNQ", "LQD", "GLD"), "defensive": "AGG",
                   "months": (12,), "hurdle": "bil"}


# ---------- Adaptive Asset Allocation ----------

def _aaa(prices, days, p):
    """Top N of the universe by `months` return, weighted by inverse volatility over
    `vol_days` (a stand-in for equal risk contribution); no absolute filter."""
    assets = list(p["assets"])
    score = _avg_ret((p["months"],))
    need = max(_need((p["months"],)), p["vol_days"] + 1)

    def decide(c, day):
        picks = list(_ranked(c, day, assets, score, need).head(p["top"]).index)
        return _inv_vol(c, day, picks, p["vol_days"]).to_dict() if picks else {}

    return _run(prices, days, assets, decide)


AAA_DEFAULTS = {"assets": ("SPY", "EFA", "EEM", "VNQ", "IEF", "TLT", "DBC", "GLD"),
                "months": 6, "top": 5, "vol_days": 60}


# ---------- Faber GTAA 5 ----------

def _faber(prices, days, p):
    """Each asset gets an equal slice, held while its price is above the mean of its
    last `sma_months` month-end prices, else that slice is cash."""
    assets = list(p["assets"])
    need = p["sma_months"] * M + 1

    def decide(c, day):
        ok = _eligible(c, day, assets, need)
        if not ok:
            return {}
        gap = _month_end_gap(c[ok], day, p["sma_months"])
        return {a: 1 / len(assets) for a in ok if gap[a] > 0}

    return _run(prices, days, assets, decide)


FABER_DEFAULTS = {"assets": ("SPY", "EFA", "IEF", "DBC", "VNQ"), "sma_months": 10}


# ---------- Defense First ----------

def _defense_first(prices, days, p):
    """Rank the defensive assets (CASH = the UUP slot, scored as BIL) by average
    momentum; weights go down the ranking. A slot whose asset has negative excess
    momentum over BIL goes to the fallback stock ETF; the CASH slot stays in cash."""
    names = [a for a in p["assets"] if a != "CASH"]
    score, need = _avg_ret(p["months"]), _need(p["months"])

    def decide(c, day):
        hurdle = _cash_score(c, day, score, need)
        s = _ranked(c, day, names, score, need)
        if "CASH" in p["assets"]:
            s = pd.Series({**s.to_dict(), "CASH": hurdle}).sort_index()
            s = s.sort_values(ascending=False, kind="stable")
        fb_ok = len(_ranked(c, day, [p["fallback"]], score, need)) > 0
        w = {}
        for (a, v), wt in zip(s.items(), p["weights"], strict=False):
            if a == "CASH":
                continue
            if v - hurdle < 0:
                if fb_ok:
                    _add(w, p["fallback"], wt)
            else:
                _add(w, a, wt)
        return w

    return _run(prices, days, set(names) | {p["fallback"]}, decide)


DF_DEFAULTS = {"assets": ("TLT", "GLD", "DBC", "CASH"), "months": (1, 3, 6, 12),
               "weights": (0.4, 0.3, 0.2, 0.1), "fallback": "SPY"}


# ---------- the catalog ----------

def _spec(name, source, build, defaults, grid, notes):
    return Spec(name=name, family="taa", source=source, build=build, defaults=defaults,
                grid=grid, schedule="month", at="close", asset_class="etf", notes=notes)


SPECS: list[Spec] = [
    _spec(
        "ADM", AS + "taa-strategy-accelerating-dual-momentum/", _adm, ADM_DEFAULTS,
        [_variant(ADM_DEFAULTS, months=(3, 6, 12)),
         _variant(ADM_DEFAULTS, months=(1, 3, 6, 12)),
         _variant(ADM_DEFAULTS, def_months=3),
         _variant(ADM_DEFAULTS, defensive=("TLT",)),
         _variant(ADM_DEFAULTS, risky=("SPY", "EFA", "IWM"))],
        "SCZ (intl small cap) mapped to EFA (large cap; IWM would be US small cap, both "
        "a change). Score = mean of 1/3/6-month returns, 21-day months. If neither "
        "risk-on asset is eligible the defensive bond is held. Defensive = higher "
        "1-month total return of TLT/TIP (no sign test). Executed at the next close."),
    _spec(
        "HAA", AS + "hybrid-asset-allocation/", _haa, HAA_DEFAULTS,
        [_variant(HAA_DEFAULTS, top=3), _variant(HAA_DEFAULTS, top=5),
         _variant(HAA_DEFAULTS, canary=None),
         _variant(HAA_DEFAULTS, months=(3, 6, 12)),
         _variant(HAA_DEFAULTS, months=(1, 3, 6))],
        "PDBC mapped to DBC. Momentum = unweighted mean of 1/3/6/12-month returns. "
        "Negative momentum (< 0) replaces a held slot; exactly zero stays held. A slot "
        "replaced by cash is zero weight. Safe asset IEF is compared with BIL momentum "
        "(0 if BIL lacks history). Missing top-N slots are left in cash. Canary "
        "ineligible -> all zeros. TIP pre-1997 handling not applicable (ETF data)."),
    _spec(
        "KDA-DAA", AS + "ilya-kipnis-defensive-adaptive-asset-allocation/", _kda,
        KDA_DEFAULTS,
        [_variant(KDA_DEFAULTS, top=4), _variant(KDA_DEFAULTS, top=6),
         _variant(KDA_DEFAULTS, vol_days=63),
         _variant(KDA_DEFAULTS, canary=()),
         _variant(KDA_DEFAULTS, min_weight=0.22)],
        "VGK, EWJ -> EFA (kept once), RWX -> VNQ, so the 10-name universe has 8 tickers. "
        "SIMPLIFIED: inverse 21-day-volatility weights replace the min-variance "
        "optimisation (no correlation blend). 13612W with trading-day lags (divided by 4, "
        "same sign and ranking). Canary fraction = share of EEM/AGG above 0; that "
        "share is invested in the top N positive assets (weights sum to the share), "
        "the rest in IEF if its 13612W > 0 else cash. Positions < 2% are dropped and "
        "the rest renormalised."),
    _spec(
        "CompositeDM", AS + "antonaccis-composite-dual-momentum/", _cdm, CDM_DEFAULTS,
        [_variant(CDM_DEFAULTS, months=(6,)), _variant(CDM_DEFAULTS, months=(9,)),
         _variant(CDM_DEFAULTS, months=(3, 6, 9, 12)),
         _variant(CDM_DEFAULTS, hurdle="zero"),
         _variant(CDM_DEFAULTS, months=(6,), hurdle="zero")],
        "REM -> VNQ, so the real-estate module is VNQ alone against the BIL hurdle. "
        "12-month total return; failed absolute test leaves the 25% in cash. Hurdle is "
        "BIL's 12-month return, or 0 while BIL lacks history. Ties go to the first "
        "ticker alphabetically."),
    _spec(
        "ClassicalAA", AS + "classical-asset-allocation-combining-markowitz-momentum/",
        _caa, CAA_DEFAULTS,
        [_variant(CAA_DEFAULTS, target_vol=0.10), _variant(CAA_DEFAULTS, cap=0.35),
         _variant(CAA_DEFAULTS, cov_months=24),
         _variant(CAA_DEFAULTS, ret_months=(3, 6, 12)),
         _variant(CAA_DEFAULTS, target_vol=0.10, cap=0.35)],
        "EWJ -> EFA. SIMPLIFIED, not a critical-line optimiser: weights proportional to "
        "positive excess momentum (sum of 1/3/6/12-month returns less BIL's, or less 0) "
        "divided by variance; caps 25% except IEF; then the whole book is scaled down to "
        "the target volatility (5% defensive default, 10% offensive in the grid) from the "
        "monthly covariance of 12 months (21-day months). No leverage, remainder is cash. "
        "The source's /22 divisor is irrelevant here and dropped. The defensive "
        "IEF-to-cash shift is not implemented (unquantified in the source)."),
    _spec(
        "BAA-Balanced", AS + "bold-asset-allocation/", _baa, BAA_BAL,
        [_variant(BAA_BAL, top_off=4), _variant(BAA_BAL, top_off=8),
         _variant(BAA_BAL, top_def=2), _variant(BAA_BAL, sma_months=6),
         _variant(BAA_BAL, canary=("EEM", "AGG"))],
        "VGK, EWJ -> EFA (kept once), so the offense list has 11 tickers. Canary uses "
        "13612W with lag 21/63/126/252; relative momentum = price / mean of the last 13 "
        "calendar month-end prices - 1 (13 prices incl. the current one). BIL is not "
        "held: a defensive slot whose relative momentum is not above BIL's (0 if BIL "
        "lacks history) or that ranks as BIL itself is cash. Canaries use eligible "
        "members only."),
    _spec(
        "BAA-Aggressive", AS + "bold-asset-allocation/", _baa, BAA_AGG,
        [_variant(BAA_AGG, top_off=2), _variant(BAA_AGG, top_off=3),
         _variant(BAA_AGG, top_def=2), _variant(BAA_AGG, sma_months=6),
         _variant(BAA_AGG, canary=("EEM", "AGG"))],
        "Same machinery as BAA-Balanced with offense QQQ/EEM/EFA/AGG and top 1. "
        "Same mappings and cash treatment."),
    _spec(
        "PercentileChannels", AS + "david-varadis-percentile-channels/", _pc, PC_DEFAULTS,
        [_variant(PC_DEFAULTS, lookbacks=(120, 252)),
         _variant(PC_DEFAULTS, lookbacks=(60, 120)),
         _variant(PC_DEFAULTS, entry=0.7, exit=0.3),
         _variant(PC_DEFAULTS, entry=0.8, exit=0.2),
         _variant(PC_DEFAULTS, vol_days=126)],
        "Formula chosen by me (the source gives it only in images): channel = rolling "
        "75th/25th percentile of the last L closes (window includes today). Per asset and "
        "lookback, state flips long when the month-end close is above the upper channel "
        "and flat when below the lower, else unchanged (initial state flat). Weight = "
        "inverse-vol share (63 days) among the four assets x fraction of lookbacks long; "
        "the rest is cash. State is rebuilt from the start of the price history each call."),
    _spec(
        "PAA2", BLOG + "2016/04/introducing-protective-asset-allocation.html", _paa,
        PAA_DEFAULTS,
        [_variant(PAA_DEFAULTS, lookback=6), _variant(PAA_DEFAULTS, lookback=9),
         _variant(PAA_DEFAULTS, top=4), _variant(PAA_DEFAULTS, pf=1),
         _variant(PAA_DEFAULTS, pf=0)],
        "IYR -> VNQ, GSG -> DBC, VGK/EWJ -> EFA (kept once) so N = 11 not 12; N in the "
        "bond-fraction formula is the number of eligible risky assets. MOM(L) = price / "
        "mean of L+1 month-end prices - 1, L = 12 (the blog's only worked example). "
        "Safe = best of SHY/IEF by MOM regardless of sign. Any risky slot without a "
        "positive asset is added to the safe asset (fully invested)."),
    _spec(
        "DAA-G12", BLOG + "2018/07/announcing-defensive-asset-allocation.html", _daa,
        DAA_DEFAULTS,
        [_variant(DAA_DEFAULTS, breadth=1), _variant(DAA_DEFAULTS, top=3),
         _variant(DAA_DEFAULTS, top=4), _variant(DAA_DEFAULTS, top=5),
         _variant(DAA_DEFAULTS, cash=("SHY", "IEF"))],
        "VWO -> EEM, BND -> AGG, GSG -> DBC, VGK/EWJ -> EFA (kept once). LQD is in both "
        "the risky and cash lists as in the source. The page's 'top half' wording is "
        "ambiguous; implemented Keller's DAA rule: CF = bad canaries / B (B = 2), the top "
        "T=6 risky assets each get (1 - CF)/T and CF goes to the best cash bond by "
        "13612W. Monthly (the page does not say)."),
    _spec(
        "VAA-G4-T1", BLOG + "2017/07/breadth-momentum-and-vigilant-asset.html", _vaa,
        {**VAA_DEFAULTS, "top": 1},
        [_variant(VAA_DEFAULTS, top=1, breadth=2),
         _variant(VAA_DEFAULTS, top=1, breadth=3),
         _variant(VAA_DEFAULTS, top=1, risk_off=("IEF",)),
         _variant(VAA_DEFAULTS, top=1, risk_off=("SHY", "IEF")),
         _variant(VAA_DEFAULTS, top=1, risk_on=("SPY", "EFA", "EEM"))],
        "VOO -> SPY, VEA -> EFA, VWO -> EEM, BND -> AGG. 13612W with lags 21/63/126/252. "
        "Any risk-on asset with 13612W <= 0 sends the whole book to the best risk-off "
        "asset (SHY, IEF or LQD by 13612W, sign ignored). B = 1."),
    _spec(
        "VAA-G4-T2", BLOG + "2017/07/breadth-momentum-and-vigilant-asset.html", _vaa,
        {**VAA_DEFAULTS, "top": 2},
        [_variant(VAA_DEFAULTS, top=2, breadth=2),
         _variant(VAA_DEFAULTS, top=2, breadth=3),
         _variant(VAA_DEFAULTS, top=3),
         _variant(VAA_DEFAULTS, top=2, risk_off=("IEF",)),
         _variant(VAA_DEFAULTS, top=2, risk_on=("SPY", "EFA", "EEM"))],
        "As VAA-G4-T1 with T = 2, B = 1: any bad risk-on asset -> 100% best risk-off "
        "(floor(b T / B) >= T); none bad -> 50/50 in the best two risk-on."),
    _spec(
        "GEM", "https://freefloat.substack.com/p/global-equities-momentum", _gem,
        GEM_DEFAULTS,
        [_variant(GEM_DEFAULTS, months=(6,)), _variant(GEM_DEFAULTS, months=(9,)),
         _variant(GEM_DEFAULTS, months=(6, 7, 8, 9, 10, 11, 12)),
         _variant(GEM_DEFAULTS, hurdle="zero"),
         _variant(GEM_DEFAULTS, defensive="IEF")],
        "SCHF -> EFA, VOO -> SPY, BND -> AGG. Absolute test = SPY's 12-month return vs "
        "BIL's (0 while BIL lacks history); the source page does not state the hurdle, "
        "this is its secondary 'official' reading. Passing: the better of SPY/EFA; "
        "failing, or SPY not yet eligible: AGG. The 6-12 month average (GEM II) is in "
        "the grid."),
    _spec(
        "ParityAbsMom", "https://turingtrader-com.web.app/portfolios/antonacci-dual-momentum",
        _parity, PARITY_DEFAULTS,
        [_variant(PARITY_DEFAULTS, mix=("SPY", "IEF", "VNQ", "LQD", "GLD")),
         _variant(PARITY_DEFAULTS, months=(6,)), _variant(PARITY_DEFAULTS, months=(9,)),
         _variant(PARITY_DEFAULTS, hurdle="zero"),
         _variant(PARITY_DEFAULTS, defensive="IEF")],
        "The page names no tickers: tester mapping SPY, TLT (long Treasuries; IEF in "
        "grid), VNQ, LQD, GLD at 20% each, defensive AGG, hurdle BIL's 12-month return "
        "(0 while BIL lacks history). A slice whose asset lacks history goes to AGG."),
    _spec(
        "AAA", "https://www.r-bloggers.com/2023/12/adaptive-asset-allocation-replication/",
        _aaa, AAA_DEFAULTS,
        [_variant(AAA_DEFAULTS, months=3), _variant(AAA_DEFAULTS, months=12),
         _variant(AAA_DEFAULTS, top=4), _variant(AAA_DEFAULTS, top=3),
         _variant(AAA_DEFAULTS, vol_days=120)],
        "VTI -> SPY, VGK/EWJ -> EFA, ICF/RWX -> VNQ, each kept once: 8 tickers, not 10. "
        "6-month (126-day) momentum, top 5, no absolute filter. SIMPLIFIED: inverse "
        "60-day volatility replaces equal risk contribution (ignores correlations)."),
    _spec(
        "FaberGTAA5", "https://www.mebfaber.com/timing-model/", _faber, FABER_DEFAULTS,
        [_variant(FABER_DEFAULTS, sma_months=8), _variant(FABER_DEFAULTS, sma_months=12),
         _variant(FABER_DEFAULTS, sma_months=6),
         _variant(FABER_DEFAULTS, assets=("SPY", "EFA", "TLT", "DBC", "VNQ")),
         _variant(FABER_DEFAULTS, assets=("SPY", "EFA", "IEF", "GLD", "VNQ"))],
        "Asset list chosen by me (the source read gave none): SPY, EFA, IEF, DBC, VNQ at "
        "20% each (the usual GTAA 5: US stocks, foreign stocks, bonds, commodities, REITs). "
        "Held when the month-end price is above the mean of the last 10 calendar "
        "month-end prices (current included); otherwise that 20% is cash. Needs 10 "
        "month-ends of history per asset."),
    _spec(
        "DefenseFirst", AS + "carlsons-defense-first/", _defense_first, DF_DEFAULTS,
        [_variant(DF_DEFAULTS, weights=(0.25, 0.25, 0.25, 0.25)),
         _variant(DF_DEFAULTS, months=(3, 6, 12)),
         _variant(DF_DEFAULTS, months=(6, 12)),
         _variant(DF_DEFAULTS, fallback="QQQ"),
         _variant(DF_DEFAULTS, weights=(0.5, 0.3, 0.2, 0.0))],
        "UUP has no allowed ticker, so its slot is mapped to cash: it competes in the "
        "ranking with BIL's own momentum (excess 0, so never failing) and when it "
        "gets a weight that slice stays in cash. Ranking by average 1/3/6/12-month "
        "return (same order as excess over BIL); weights 40/30/20/10 down the ranking; "
        "a slot with negative excess momentum goes to SPY. If an asset lacks history the "
        "lower-ranked assets move up and unused weights stay in cash."),
]
