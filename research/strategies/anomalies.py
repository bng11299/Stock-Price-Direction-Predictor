"""Price-only equity anomalies on the 143 stocks, plus sector rotation and cross-asset
trend on the ETFs. Specs read by the anomaly and institutional scouts.

Stock books are long-short, equal weight, zero net invested, 10 bp per unit traded.
The stock list is today's large survivors, which flatters buying past winners and
handicaps shorting past losers (see research/README.md). Scores use only closes up to
the decision day; rolling windows are causal and tests check it.
"""

import numpy as np
import pandas as pd

from research.strategies.blocks import M, history_ok
from research.strategies.spec import Spec
from research.universe import CONTEXT

QP = "https://quantpedia.com/strategies/"


def _stocks(prices):
    return [c for c in prices["Close"].columns if c not in CONTEXT]


def _rets(close):
    return close.pct_change(fill_method=None)


def _sort_book(score, q, long_short=True, long_low=False):
    """Equal-weight top-q (bottom-q if long_low) long, the other end short."""
    s = score.replace([np.inf, -np.inf], np.nan).dropna()
    w = pd.Series(0.0, index=score.index)
    if len(s) < 20:
        return w
    k = max(1, round(len(s) * q))
    order = s.sort_values()
    lo, hi = order.index[:k], order.index[-k:]
    longs, shorts = (lo, hi) if long_low else (hi, lo)
    w[longs] = 1 / k
    if long_short:
        w[shorts] = -1 / k
    return w


def _overlap(rows, hold):
    """Average of the last `hold` monthly books: each cohort is held `hold` months."""
    frame = pd.DataFrame(rows)
    return frame.rolling(hold, min_periods=1).mean()


def _monthly_book(prices, days, score_at, q, hold=1, long_low=False, long_short=True, need=0):
    close = prices["Close"][_stocks(prices)]
    rows = []
    for day in days:
        ok = history_ok(close, day, need) if need else list(close.columns)
        score = pd.Series(np.nan, index=close.columns)
        if ok:
            score[ok] = score_at(close[ok], day)
        rows.append(_sort_book(score, q, long_short, long_low))
    out = _overlap(rows, hold) if hold > 1 else pd.DataFrame(rows)
    out.index = pd.DatetimeIndex(days)
    return out


def _ret(close, day, months, skip):
    px = close.loc[:day]
    if len(px) <= (months + skip) * M:
        return pd.Series(np.nan, index=close.columns)
    return px.iloc[-1 - skip * M] / px.iloc[-1 - (months + skip) * M] - 1


# ---------------- momentum family ----------------

def momentum(prices, days, p):
    """Jegadeesh-Titman: rank on the return from `months`+`skip` to `skip` months ago."""
    need = (p["months"] + p["skip"]) * M + 1
    return _monthly_book(prices, days, lambda c, d: _ret(c, d, p["months"], p["skip"]), p["q"],
                         p.get("hold", 1), need=need)


def concentrated_momentum(prices, days, p):
    """Siganos: 10 winners long, 10 losers short on the 12-month return, rebalanced each
    `every` months (rows in other months are NaN: no trade)."""
    close = prices["Close"][_stocks(prices)]
    rows = []
    for i, day in enumerate(days):
        if day.month % p["every"] != 0:
            rows.append(pd.Series(np.nan, index=close.columns))
            continue
        ok = history_ok(close, day, p["months"] * M + 1)
        s = _ret(close[ok], day, p["months"], 0) if ok else pd.Series(dtype=float)
        w = pd.Series(0.0, index=close.columns)
        s = s.dropna().sort_values()
        if len(s) >= 2 * p["n"]:
            w[s.index[-p["n"]:]] = 1 / p["n"]
            w[s.index[:p["n"]]] = -1 / p["n"]
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


def momentum_high_vol(prices, days, p):
    """Wei: momentum long-short inside the most volatile fifth of stocks; 6-month cohorts."""
    def score(c, d):
        r = _ret(c, d, p["months"], 0)
        vol = _rets(c.loc[:d]).tail(p["months"] * M).std()
        hot = vol >= vol.quantile(1 - p["vol_q"])
        return r.where(hot)
    return _monthly_book(prices, days, score, p["q"], p["hold"], need=p["months"] * M + 1)


def consistent_momentum(prices, days, p):
    """Top decile on both the t-7..t-1 and t-6..t return windows long, bottom on both short."""
    close = prices["Close"][_stocks(prices)]
    rows = []
    for day in days:
        ok = history_ok(close, day, 7 * M + 1)
        w = pd.Series(0.0, index=close.columns)
        if len(ok) >= 20:
            a = _ret(close[ok], day, 6, 1)
            b = _ret(close[ok], day, 6, 0)
            ra, rb = a.rank(pct=True), b.rank(pct=True)
            win = ra.index[(ra > 1 - p["q"]) & (rb > 1 - p["q"])]
            lose = ra.index[(ra <= p["q"]) & (rb <= p["q"])]
            if len(win) and len(lose):
                w[win] = 1 / len(win)
                w[lose] = -1 / len(lose)
        rows.append(w)
    out = _overlap(rows, p["hold"])
    out.index = pd.DatetimeIndex(days)
    return out


def frog_in_pan(prices, days, p):
    """Da, Gurun and Warachka: momentum among stocks whose gains came smoothly.
    ID = sign(past return) * (share of down days - share of up days); low ID = smooth.
    Long top-q momentum stocks with below-median ID among winners, short bottom-q with
    below-median ID among losers; held `hold` months."""
    def score(c, d):
        r = _ret(c, d, p["months"], 1)
        daily = _rets(c.loc[:d]).iloc[-(p["months"] + 1) * M:-M]
        pos, neg = (daily > 0).mean(), (daily < 0).mean()
        ident = np.sign(r) * (neg - pos)
        rk = r.rank(pct=True)
        win, lose = rk > 1 - p["q"], rk <= p["q"]
        smooth_win = win & (ident <= ident[win].median())
        smooth_lose = lose & (ident <= ident[lose].median())
        out = pd.Series(np.nan, index=c.columns)
        out[smooth_win] = 1.0
        out[smooth_lose] = -1.0
        out[~(smooth_win | smooth_lose)] = 0.0
        return out
    close = prices["Close"][_stocks(prices)]
    rows = []
    for day in days:
        ok = history_ok(close, day, (p["months"] + 1) * M + 1)
        w = pd.Series(0.0, index=close.columns)
        if len(ok) >= 20:
            s = score(close[ok], day)
            longs, shorts = s.index[s > 0], s.index[s < 0]
            if len(longs) and len(shorts):
                w[longs] = 1 / len(longs)
                w[shorts] = -1 / len(shorts)
        rows.append(w)
    out = _overlap(rows, p["hold"])
    out.index = pd.DatetimeIndex(days)
    return out


def overnight_momentum(prices, days, p):
    """Lou, Polk and Skouras: rank on the sum of overnight (close to next open) log
    returns over the past `months`."""
    stocks = _stocks(prices)
    on = np.log(prices["Open"][stocks] / prices["Close"][stocks].shift(1))
    def score(c, d):
        return on[c.columns].loc[:d].tail(p["months"] * M).sum(min_count=p["months"] * M // 2)
    return _monthly_book(prices, days, score, p["q"], need=p["months"] * M + 1)


def short_term_reversal(prices, days, p):
    """Buy last month's losers, sell its winners."""
    return _monthly_book(prices, days, lambda c, d: _ret(c, d, p["months"], 0), p["q"],
                         long_low=True, need=p["months"] * M + 1)


def seasonality(prices, days, p):
    """Heston and Sadka: rank on the stock's return in the same calendar month in each of
    the past `years` years (averaged)."""
    close = prices["Close"][_stocks(prices)]
    me = close.groupby([close.index.year, close.index.month]).tail(1)
    mret = me.pct_change(fill_method=None)
    mret.index = pd.PeriodIndex(mret.index, freq="M")
    def score(c, d):
        nxt = pd.Period(d, freq="M") + 1  # the month being traded
        lags = [nxt - 12 * y for y in range(1, p["years"] + 1)]
        have = [m for m in lags if m in mret.index and m <= pd.Period(d, freq="M")]
        if len(have) < p["years"]:
            return pd.Series(np.nan, index=c.columns)
        return mret.loc[have, c.columns].mean()
    return _monthly_book(prices, days, score, p["q"])


# ---------------- risk family ----------------

def _beta(c, spy, d, window):
    r = _rets(c.loc[:d]).tail(window)
    m = spy.loc[:d].pct_change(fill_method=None).tail(window)
    m = m - m.mean()
    rc = r - r.mean()
    return (rc.mul(m, axis=0)).sum() / (m @ m)


def bab(prices, days, p):
    """Frazzini-Pedersen: long the low-beta fifth, short the high-beta fifth, each leg
    scaled to a beta of one at formation (beta to SPY over `window` days)."""
    close = prices["Close"][_stocks(prices)]
    spy = prices["Close"]["SPY"]
    rows = []
    for day in days:
        ok = history_ok(close, day, p["window"] + 1)
        w = pd.Series(0.0, index=close.columns)
        if len(ok) >= 20:
            b = _beta(close[ok], spy, day, p["window"]).dropna()
            b = b[b > 0.1]
            if len(b) < 20:
                rows.append(w)
                continue
            k = max(1, round(len(b) * p["q"]))
            order = b.sort_values()
            lo, hi = order.index[:k], order.index[-k:]
            w[lo] = 1 / k / order[lo].mean()
            w[hi] = -1 / k / order[hi].mean()
            gross = w.abs().sum()
            if gross > p["max_gross"]:
                w *= p["max_gross"] / gross
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


def low_vol(prices, days, p):
    """Lowest-volatility fifth (realized vol over `days` days); long-only or long-short."""
    def score(c, d):
        return _rets(c.loc[:d]).tail(p["days"]).std()
    return _monthly_book(prices, days, score, p["q"], long_low=True, long_short=p["long_short"],
                         need=p["days"] + 1)


def idio_vol(prices, days, p):
    """Ang et al., one-factor version: residual volatility against SPY over the last
    month; long the calmest fifth, short the wildest."""
    spy = prices["Close"]["SPY"]
    def score(c, d):
        r = _rets(c.loc[:d]).tail(p["days"])
        m = spy.loc[:d].pct_change(fill_method=None).tail(p["days"])
        mc = m - m.mean()
        b = (r - r.mean()).mul(mc, axis=0).sum() / (mc @ mc)
        resid = r - np.outer(m, b)
        return resid.std()
    return _monthly_book(prices, days, score, p["q"], long_low=True, need=p["days"] + 1)


def max_effect(prices, days, p):
    """Bali, Cakici and Whitelaw: long stocks whose biggest daily gain last month was
    smallest, short those with the biggest."""
    def score(c, d):
        return _rets(c.loc[:d]).tail(p["days"]).max()
    return _monthly_book(prices, days, score, p["q"], long_low=True, need=p["days"] + 1)


# ---------------- earnings family ----------------

def _reaction(prices, events, window):
    """Abnormal return (stock minus SPY) over `window` days centred on each reaction day.
    The value is known at the close of the last day of the window."""
    close = prices["Close"]
    days = close.index
    out = []
    half = window // 2
    for t, d in zip(events["Ticker"], events["Date"], strict=True):
        if t not in close.columns:
            continue
        i = days.get_loc(d)
        a, b = i - half - 1, i + half
        if a < 0 or b >= len(days):
            continue
        r = close[t].iloc[b] / close[t].iloc[a] - 1
        m = close["SPY"].iloc[b] / close["SPY"].iloc[a] - 1
        if np.isfinite(r) and np.isfinite(m):  # a ticker can predate its price history (old GM)
            out.append((t, days[b], d, r - m))
    return pd.DataFrame(out, columns=["Ticker", "known", "Date", "ear"])


def pead_ear(prices, days, p):
    """Brandt et al., price-only half: after each announcement, rank the stock's 3-day
    abnormal reaction against the reactions of stocks currently being held; long the top
    fifth of live reactions, short the bottom fifth; each name held `hold` days from the
    day after the reaction is known."""
    events = prices["events"]
    ear = _reaction(prices, events, p["window"])
    stocks = _stocks(prices)
    cal = prices["Close"].index
    pos_known = cal.get_indexer(ear["known"])
    rows = []
    for day in days:
        i = cal.get_loc(day)
        live = ear[(pos_known <= i) & (pos_known > i - p["hold"])]
        live = live.drop_duplicates("Ticker", keep="last")
        priced = prices["Close"].loc[day]
        live = live[live["Ticker"].isin(priced.index[priced.notna()])]
        w = pd.Series(0.0, index=stocks)
        if len(live) >= 10:
            s = live.set_index("Ticker")["ear"].sort_values()
            k = max(1, round(len(s) * p["q"]))
            w[s.index[-k:]] = 1 / k
            w[s.index[:k]] = -1 / k
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


def announcement_premium(prices, days, p):
    """Frazzini-Lamont, simple form: long stocks expected to announce next month (they
    announced in that calendar month a year earlier), short the rest."""
    events = prices["events"]
    stocks = _stocks(prices)
    ev = events.assign(m=pd.PeriodIndex(events["Date"], freq="M"))
    rows = []
    for day in days:
        nxt = pd.Period(day, freq="M") + 1
        seen = ev[ev["Date"] <= day]
        expected = set(seen.loc[seen["m"] == nxt - 12, "Ticker"])
        w = pd.Series(0.0, index=stocks)
        priced = prices["Close"].loc[day]
        longs = [s for s in stocks if s in expected and np.isfinite(priced[s])]
        shorts = [s for s in stocks if s not in expected and np.isfinite(priced[s])]
        if len(longs) >= 5 and len(shorts) >= 5:
            w[longs] = 1 / len(longs)
            if p["long_short"]:
                w[shorts] = -1 / len(shorts)
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


# ---------------- ETF families on the same page ----------------

SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
TREND_ETFS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "GLD", "DBC", "TLT", "IEF", "LQD", "HYG", "TIP"]


def sector_rotation(prices, days, p):
    """Faber: hold the `top` sector SPDRs by `months` return, equal weight; with `trend`,
    a sector below its 10-month average is replaced by cash."""
    close = prices["Close"][SECTORS]
    rows = []
    for day in days:
        w = pd.Series(0.0, index=SECTORS)
        ok = history_ok(close, day, max(p["months"], 10) * M + 1)
        if ok:
            r = _ret(close[ok], day, p["months"], 0).sort_values(ascending=False).head(p["top"])
            for a in r.index:
                if p["trend"] and close[a].loc[:day].iloc[-1] < close[a].loc[:day].tail(10 * M).mean():
                    continue
                w[a] = 1 / p["top"]
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


def tsmom_etfs(prices, days, p):
    """Moskowitz, Ooi and Pedersen mapped to ETFs, long or flat: hold each ETF whose
    `months` return beats cash, inverse-volatility weights, scaled to `target` vol per
    asset and capped so the book is never levered."""
    close = prices["Close"][TREND_ETFS]
    irx = prices["Close"]["^IRX"]
    rows = []
    for day in days:
        w = pd.Series(0.0, index=TREND_ETFS)
        ok = history_ok(close, day, p["months"] * M + 1)
        if ok:
            r = _ret(close[ok], day, p["months"], 0)
            hurdle = float(irx.loc[:day].ffill().iloc[-1]) / 100 * p["months"] / 12
            vol = _rets(close[ok].loc[:day]).tail(p["vol_days"]).std() * np.sqrt(252)
            up = r[r > hurdle].index
            if len(up):
                raw = (p["target"] / vol[up]) / len(ok)
                w[up] = raw
                if w.sum() > 1:
                    w /= w.sum()
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


def trend_ensemble(prices, days, p):
    """Newfound: three trend models (total return, price over moving average, fast over
    slow average) at five lookbacks; each asset's long/flat signals are averaged; assets
    get inverse-volatility weights; the book is scaled toward `target` volatility, never
    above 100% invested."""
    close = prices["Close"][TREND_ETFS]
    looks = p["lookbacks"]
    rows = []
    for day in days:
        w = pd.Series(0.0, index=TREND_ETFS)
        ok = history_ok(close, day, max(looks) + 1)
        if ok:
            px = close[ok].loc[:day]
            sig = []
            for n in looks:
                sig.append(px.iloc[-1] / px.iloc[-1 - n] - 1 > 0)
                sig.append(px.iloc[-1] > px.tail(n).mean())
                sig.append(px.tail(max(2, n // 4)).mean() > px.tail(n).mean())
            strength = pd.concat(sig, axis=1).mean(axis=1)
            r = _rets(px).tail(63)
            vol = r.std() * np.sqrt(252)
            base = (1 / vol) / (1 / vol).sum() * strength
            pv = (r.fillna(0).to_numpy() @ base.to_numpy()).std() * np.sqrt(252)
            scale = min(1.0 / max(base.sum(), 1e-9), p["target"] / pv) if pv > 0 else 0.0
            w[ok] = base * scale
        rows.append(w)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(days))


def _g(defaults, **changes):
    return [{**defaults, **c} for c in changes["each"]]


MOM = {"months": 12, "skip": 1, "q": 0.2}
SPECS = [
    Spec("MOM_12_1", "anomaly", QP + "momentum-factor-effect-in-stocks", momentum, MOM,
         _g(MOM, each=[{"months": 6}, {"months": 9}, {"skip": 0}, {"q": 0.1}, {"q": 0.3}, {"hold": 3}]),
         asset_class="stock", notes="Quintiles, equal weight (source leaves X% open)."),
    Spec("MOM_CONC_10", "anomaly", QP + "momentum-effect-in-stocks-in-small-portfolios", concentrated_momentum,
         {"months": 12, "n": 10, "every": 12},
         _g({"months": 12, "n": 10, "every": 12}, each=[{"every": 6}, {"every": 1}, {"n": 5}, {"months": 6}]),
         asset_class="stock", notes="Rebalanced each December when every=12; no skip month (source silent)."),
    Spec("MOM_HIGHVOL", "anomaly", QP + "momentum-and-volatility", momentum_high_vol,
         {"months": 6, "vol_q": 0.2, "q": 0.2, "hold": 6},
         _g({"months": 6, "vol_q": 0.2, "q": 0.2, "hold": 6},
            each=[{"hold": 1}, {"months": 12}, {"vol_q": 0.33}, {"q": 0.33}]),
         asset_class="stock", notes="Size screen dropped (no market caps); 7-day skip dropped; "
         "return quintile within the top-volatility fifth, so the legs are small."),
    Spec("MOM_CONSISTENT", "anomaly", QP + "consistent-momentum-strategy", consistent_momentum,
         {"q": 0.1, "hold": 6}, _g({"q": 0.1, "hold": 6}, each=[{"q": 0.2}, {"q": 0.3}, {"hold": 1}]),
         asset_class="stock"),
    Spec("FROG_IN_PAN", "anomaly", "https://alphaarchitect.com/frog-in-the-pan/", frog_in_pan,
         {"months": 12, "q": 0.3, "hold": 6},
         _g({"months": 12, "q": 0.3, "hold": 6}, each=[{"q": 0.2}, {"hold": 1}, {"months": 6}]),
         asset_class="stock", notes="ID formula from the paper (page image unread); smooth = below the "
         "group median ID; long smooth winners, short smooth losers."),
    Spec("OVERNIGHT_MOM", "anomaly", "https://alphaarchitect.com/overnight-momentum/", overnight_momentum,
         {"months": 12, "q": 0.2}, _g({"months": 12, "q": 0.2}, each=[{"months": 1}, {"months": 6}, {"q": 0.1}]),
         asset_class="stock", notes="Sort on past overnight returns (the page decomposes momentum; this is "
         "the overnight-persistence trade it describes)."),
    Spec("STR_1M", "anomaly", QP + "short-term-reversal-in-stocks", short_term_reversal,
         {"months": 1, "q": 0.2}, _g({"months": 1, "q": 0.2}, each=[{"q": 0.1}, {"q": 0.3}]),
         asset_class="stock", notes="One-month version; the weekly version is a grid entry of the rules file "
         "only if implemented there."),
    Spec("SEASONALITY", "anomaly", QP + "12-month-cycle-in-cross-section-of-stocks-returns", seasonality,
         {"years": 1, "q": 0.1}, _g({"years": 1, "q": 0.1}, each=[{"years": 3}, {"years": 5}, {"q": 0.2}]),
         asset_class="stock", notes="Equal weight; top-30% size screen not reproducible."),
    Spec("BAB", "anomaly", QP + "betting-against-beta-factor-in-stocks", bab,
         {"window": 252, "q": 0.2, "max_gross": 3.0},
         _g({"window": 252, "q": 0.2, "max_gross": 3.0}, each=[{"window": 126}, {"q": 0.33}, {"max_gross": 2.0}]),
         asset_class="stock", notes="Quintile legs scaled to beta 1 (rank weighting simplified); beta to SPY; "
         "betas below 0.1 dropped so scaling stays bounded; gross capped."),
    Spec("LOW_VOL", "anomaly", QP + "low-volatility-factor-effect-in-stocks", low_vol,
         {"days": 252, "q": 0.2, "long_short": False},
         _g({"days": 252, "q": 0.2, "long_short": False},
            each=[{"days": 63}, {"days": 126}, {"long_short": True}, {"q": 0.33}]),
         asset_class="stock", notes="Source page unavailable; 12-month vol and quintile follow Newfound S-10."),
    Spec("IVOL", "anomaly", "https://doi.org/10.1111/j.1540-6261.2006.00836.x", idio_vol,
         {"days": 21, "q": 0.2}, _g({"days": 21, "q": 0.2}, each=[{"days": 63}, {"q": 0.1}]),
         asset_class="stock", notes="One factor (SPY) instead of Fama-French three."),
    Spec("MAX", "anomaly", "https://doi.org/10.1016/j.jfineco.2010.08.014", max_effect,
         {"days": 21, "q": 0.1}, _g({"days": 21, "q": 0.1}, each=[{"q": 0.2}, {"days": 63}]),
         asset_class="stock"),
    Spec("PEAD_EAR", "anomaly", QP + "post-earnings-announcement-effect", pead_ear,
         {"window": 3, "hold": 60, "q": 0.2},
         _g({"window": 3, "hold": 60, "q": 0.2}, each=[{"hold": 20}, {"hold": 40}, {"q": 0.33}]),
         schedule="day", asset_class="stock",
         notes="EAR only (no earnings surprise); stock minus SPY over 3 days; enters the close after the "
         "window ends (engine lag). Search 2 already tested earnings-reaction drift."),
    Spec("ANNOUNCE_PREMIUM", "anomaly", QP + "earnings-announcement-premium", announcement_premium,
         {"long_short": True}, [{"long_short": False}],
         asset_class="stock", notes="Volume-concentration sort dropped; equal weight; expected announcers "
         "= announced in the same calendar month a year earlier."),
    Spec("SECTOR_ROT", "taa", QP + "sector-momentum-rotational-system", sector_rotation,
         {"months": 12, "top": 3, "trend": False},
         _g({"months": 12, "top": 3, "trend": False},
            each=[{"months": 3}, {"months": 6}, {"top": 1}, {"top": 2}, {"trend": True}]),
         notes="Nine original sector SPDRs (XLC, XLRE excluded: short history)."),
    Spec("TSMOM_ETF", "trend", "https://doi.org/10.1016/j.jfineco.2011.11.003", tsmom_etfs,
         {"months": 12, "target": 0.10, "vol_days": 63},
         _g({"months": 12, "target": 0.10, "vol_days": 63},
            each=[{"months": 1}, {"months": 3}, {"months": 6}, {"target": 0.15}]),
         notes="13 ETFs instead of 58 futures; long or flat only (no shorts, no leverage); historical vol."),
    Spec("TREND_ENSEMBLE", "trend", "https://blog.thinknewfound.com/", trend_ensemble,
         {"lookbacks": [21, 42, 84, 168, 336], "target": 0.10},
         [{"lookbacks": [21, 42, 84, 168, 336], "target": 0.15},
          {"lookbacks": [63, 126, 252], "target": 0.10},
          {"lookbacks": [126, 252], "target": 0.10}],
         notes="Long/flat (no shorts); fast average = n/4 days; 13 ETFs; book capped at 100%."),
]
