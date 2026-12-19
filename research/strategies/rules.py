"""Practitioner trading rules (mean reversion, calendar, trend, breakout, volatility) as Specs.

Every rule holds ONE asset: weight 1.0 when in, 0.0 (T-bills) when out; the
volatility-managed rule holds a weight in [0, 1].

Timing convention (deliberate, pre-registered). `build` returns the weight chosen at the
close of each decision day. The engine trades `lag=1` day later. Rules that the sources
run as "enter at the signal close" are therefore run as "enter at the NEXT open"
(schedule="day", at="open"); the signal is never allowed to earn its own day.

Indicators are computed with trailing windows on closes (and highs/lows) only, restricted
to rows <= the last decision day, so row t of the output never depends on a later price.
Enter/exit rules use a small state loop: a position stays on until its exit condition is
true; the exit is not checked on the day of entry.

Calendar rules (schedule="day", at="close") know the calendar in advance but use no prices.
Each defines the set E of trading days whose close-to-close return it wants to earn. A
decision at the close of day t trades at the close of day t+1 and so earns the return of
day t+2, hence weight[t] = E[t+2]. "Hold from the close of the 2nd-last trading day"
therefore appears as weight 1 from the 3rd-last trading day. The trading calendar is the
price index itself: month ends, holidays (weekday gaps) and the like are read from the
dates of the rows passed in. If the data stop in the middle of a month, that month's last
row is treated as its last trading day.
"""

import numpy as np
import pandas as pd

from research.strategies.spec import Spec

TRADING_DAYS = 252
MONTH = 21  # trading days in a month (same as blocks.M)


# ---------- causal indicators ----------

def _px(prices, days, field, col):
    """Series of `field` for `col`, rows <= the last decision day."""
    return prices[field][col].loc[: days[-1]]


def _sma(s, n):
    return s.rolling(n).mean()


def _rsi(close, n):
    """Wilder RSI: exponential smoothing with alpha = 1/n of up and down moves."""
    d = close.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    au = up.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    ad = dn.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    tot = au + ad
    return 100.0 * au / tot.where(tot > 0)


def _ibs(close, high, low):
    """Internal bar strength (close - low) / (high - low); NaN on a zero-range bar."""
    rng = (high - low).where(high > low)
    return (close - low) / rng


def _state(enter, exit_):
    """Stay in from an entry until the exit is true. The exit is not checked on the entry day.
    NaN comparisons are False, so missing data neither enters nor exits."""
    e = np.asarray(enter, dtype=bool)
    x = np.asarray(exit_, dtype=bool)
    out = np.zeros(len(e))
    on = False
    for i in range(len(e)):
        if on:
            if x[i]:
                on = False
        elif e[i]:
            on = True
        out[i] = 1.0 if on else 0.0
    return out


def _frame(days, asset, values, index=None):
    """One-column weight frame indexed by `days`. `values` is an array aligned to `index`
    (the series index it was computed on), or a Series already; missing days are cash."""
    days = pd.DatetimeIndex(days)
    s = values if isinstance(values, pd.Series) else pd.Series(values, index=index)
    return pd.DataFrame({asset: s.reindex(days).fillna(0.0).astype(float)}, index=days)


# ---------- short-term mean reversion ----------

def _rsi_pullback(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    r = _rsi(c, p["rsi_n"])
    enter = (c > _sma(c, p["trend"])) & (r <= p["thresh"])
    exit_ = c > _sma(c, p["exit_sma"])
    return _frame(days, p["asset"], _state(enter, exit_), c.index)


def _double_sevens(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    n = p["n"]
    enter = (c > _sma(c, p["trend"])) & (c <= c.rolling(n).min())
    exit_ = c >= c.rolling(n).max()
    return _frame(days, p["asset"], _state(enter, exit_), c.index)


def _cum_rsi(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    r = _rsi(c, p["rsi_n"])
    enter = (c > _sma(c, p["trend"])) & ((r + r.shift(1)) < p["y"])
    exit_ = r > p["exit_rsi"]
    return _frame(days, p["asset"], _state(enter, exit_), c.index)


def _ibs_rsi(prices, days, p):
    a = p["asset"]
    c = _px(prices, days, "Close", a)
    ibs = _ibs(c, _px(prices, days, "High", a), _px(prices, days, "Low", a))
    enter = (ibs < p["ibs"]) & (_rsi(c, p["rsi_n"]) < p["rsi_thresh"])
    exit_ = c > c.shift(1)
    return _frame(days, a, _state(enter, exit_), c.index)


def _ibs_alone(prices, days, p):
    a = p["asset"]
    c = _px(prices, days, "Close", a)
    ibs = _ibs(c, _px(prices, days, "High", a), _px(prices, days, "Low", a))
    return _frame(days, a, _state(ibs < p["lo"], ibs > p["hi"]), c.index)


def _williams(prices, days, p):
    a = p["asset"]
    c = _px(prices, days, "Close", a)
    h = _px(prices, days, "High", a)
    lo = _px(prices, days, "Low", a)
    hh = h.rolling(p["n"]).max()
    ll = lo.rolling(p["n"]).min()
    wr = -100.0 * (hh - c) / (hh - ll).where(hh > ll)
    enter = wr < p["entry"]
    exit_ = (c > h.shift(1)) | (wr > p["exit_wr"])
    return _frame(days, a, _state(enter, exit_), c.index)


def _down_days(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    down = (c < c.shift(1)).astype(float)
    count = down.rolling(p["window"]).sum()
    enter = (count >= p["k"]) & (c > _sma(c, p["trend"])) & (c < _sma(c, p["exit_sma"]))
    exit_ = c > _sma(c, p["exit_sma"])
    return _frame(days, p["asset"], _state(enter, exit_), c.index)


def _bollinger(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    mid = _sma(c, p["n"])
    sd = c.rolling(p["n"]).std(ddof=0)
    enter = c < mid - p["k"] * sd
    exit_ = c > mid
    return _frame(days, p["asset"], _state(enter, exit_), c.index)


# ---------- calendar ----------

def _calendar_frame(prices, days, asset, earned, idx):
    """weight[t] = earned[t + 2]: decide at the close of t, trade at the close of t+1, earn day t+2."""
    days = pd.DatetimeIndex(days)
    pos = idx.get_indexer(days)
    ahead = pos + 2
    ok = (pos >= 0) & (ahead < len(idx))
    w = np.zeros(len(days))
    w[ok] = earned[ahead[ok]]
    return pd.DataFrame({asset: w}, index=days)


def _month_bounds(idx):
    """First and last row position of each calendar month present in `idx`, in order."""
    key = idx.year * 12 + idx.month
    pos = pd.Series(np.arange(len(idx)), index=idx)
    g = pos.groupby(key)
    return g.min().to_numpy(), g.max().to_numpy()


def _turn_of_month(prices, days, p):
    idx = prices["Close"].index
    first, last = _month_bounds(idx)
    e = np.zeros(len(idx), dtype=bool)
    for k in range(len(first)):
        e[max(last[k] - p["earn_last"] + 1, first[k]): last[k] + 1] = True
        if k + 1 < len(first):
            e[first[k + 1]: min(first[k + 1] + p["earn_first"], last[k + 1] + 1)] = True
    return _calendar_frame(prices, days, p["asset"], e, idx)


def _pre_holiday(prices, days, p):
    idx = prices["Close"].index
    d = idx.to_numpy().astype("datetime64[D]")
    e = np.zeros(len(idx), dtype=bool)
    if len(d) > 1:
        # weekdays from d[i] (inclusive) to the next trading day (exclusive): 1 normally,
        # more when a weekday holiday sits in between.
        e[:-1] = np.busday_count(d[:-1], d[1:]) > 1
    return _calendar_frame(prices, days, p["asset"], e, idx)


def _months_in(start, end):
    if start <= end:
        return set(range(start, end + 1))
    return set(range(start, 13)) | set(range(1, end + 1))


def _sell_in_may(prices, days, p):
    idx = prices["Close"].index
    e = np.isin(idx.month.to_numpy(), sorted(_months_in(p["start_month"], p["end_month"])))
    return _calendar_frame(prices, days, p["asset"], e, idx)


def _halloween(prices, days, p):
    idx = prices["Close"].index
    e = np.isin(idx.month.to_numpy(), sorted(_months_in(11, 4)))
    first, last = _month_bounds(idx)
    months = idx.month.to_numpy()
    for k in range(len(first)):
        if months[first[k]] == 10:
            e[max(last[k] - p["pre"] + 1, first[k]): last[k] + 1] = True
    return _calendar_frame(prices, days, p["asset"], e, idx)


def _opex_week(prices, days, p):
    idx = prices["Close"].index
    e = np.zeros(len(idx), dtype=bool)
    if len(idx):
        for ym in sorted(set(zip(idx.year, idx.month, strict=True))):
            d0 = pd.Timestamp(year=ym[0], month=ym[1], day=1)
            fri = d0 + pd.Timedelta(days=(4 - d0.weekday()) % 7 + 14)  # 3rd Friday
            if fri < idx[0] or fri > idx[-1]:
                continue  # calendar for that week is not (fully) in the data
            x = idx.searchsorted(fri, side="right") - 1  # Friday, or the trading day before it
            w0 = idx.searchsorted(fri - pd.Timedelta(days=4), side="left")  # Monday on
            e[w0 + p["skip_first"]: x + 1] = True
    return _calendar_frame(prices, days, p["asset"], e, idx)


# ---------- trend and breakout ----------

def _faber(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    key = (c.index.year * 12 + c.index.month).to_numpy()
    ends = c.groupby(key).last()
    ek, ev = ends.index.to_numpy(), ends.to_numpy()
    n = p["months"]
    now = c.reindex(days).to_numpy()
    out = np.zeros(len(days))
    for i, d in enumerate(days):
        m = int(np.searchsorted(ek, d.year * 12 + d.month))
        if m < n - 1 or not np.isfinite(now[i]):
            continue
        # n-1 completed month-end closes before d's month, plus today's close
        out[i] = float(now[i] > (ev[m - (n - 1): m].sum() + now[i]) / n)
    return pd.DataFrame({p["asset"]: out}, index=pd.DatetimeIndex(days))


def _sma_trend(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    return _frame(days, p["asset"], (c > _sma(c, p["n"])).astype(float))


def _high_proximity(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    near = c >= (1.0 - p["band"]) * c.rolling(p["high_n"]).max()
    return _frame(days, p["asset"], (near & (c > _sma(c, p["sma"]))).astype(float))


def _breakout(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    prior = c.shift(1)
    enter = c > prior.rolling(p["n"]).max()
    exit_ = c < prior.rolling(p["n"]).min()
    return _frame(days, p["asset"], _state(enter, exit_), c.index)


def _tsmom(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    up = (c / c.shift(p["months"] * MONTH) - 1.0) > 0
    return _frame(days, p["asset"], up.astype(float))


# ---------- volatility ----------

def _rsi2_vix(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    vix = _px(prices, days, "Close", "^VIX").reindex(c.index)
    r = _rsi(c, 2)
    enter = (r < p["thresh"]) & (vix > p["vix"])
    return _frame(days, p["asset"], _state(enter, r > p["exit_rsi"]), c.index)


def _vix_hold(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    sig = (_px(prices, days, "Close", "^VIX").reindex(c.index) > p["vix"]).to_numpy()
    out = np.zeros(len(c))
    left = 0
    for i in range(len(c)):
        if left > 0:  # inside a hold: new signals neither extend nor restart it
            out[i] = 1.0
            left -= 1
        elif sig[i]:
            out[i] = 1.0
            left = p["hold"] - 1
    return _frame(days, p["asset"], out, c.index)


def _vol_managed(prices, days, p):
    c = _px(prices, days, "Close", p["asset"])
    r = c.pct_change(fill_method=None)
    var = ((r ** 2).rolling(p["window"]).mean() * TRADING_DAYS).reindex(days)
    with np.errstate(divide="ignore", invalid="ignore"):
        if p["mode"] == "mm":
            inv = 1.0 / var
            c_inv = inv.replace([np.inf, -np.inf], np.nan).expanding(min_periods=12).mean()
            w = (inv / c_inv).clip(upper=1.0)
        else:
            w = (p["target_vol"] ** 2 / var).clip(upper=1.0)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 1.0)
    return pd.DataFrame({p["asset"]: w.to_numpy()}, index=pd.DatetimeIndex(days))


# ---------- the catalog ----------

def _grid(defaults, *changes):
    return [{**defaults, **c} for c in changes]


def _alt_assets(defaults, assets=("QQQ", "IWM", "EFA")):
    return [{"asset": a} for a in assets if a != defaults["asset"]]


_RSI2 = {"asset": "SPY", "rsi_n": 2, "thresh": 5, "trend": 200, "exit_sma": 5}
_D7 = {"asset": "SPY", "n": 7, "trend": 200}
_CUM = {"asset": "SPY", "rsi_n": 2, "y": 35, "trend": 200, "exit_rsi": 65}
_IBSR = {"asset": "SPY", "ibs": 0.25, "rsi_n": 21, "rsi_thresh": 45}
_IBS = {"asset": "SPY", "lo": 0.2, "hi": 0.8}
_WR = {"asset": "SPY", "n": 2, "entry": -90, "exit_wr": -30}
_DOWN = {"asset": "SPY", "k": 4, "window": 5, "trend": 200, "exit_sma": 5}
_TOM1 = {"asset": "SPY", "earn_last": 1, "earn_first": 3}
_TOM4 = {"asset": "SPY", "earn_last": 4, "earn_first": 3}
_PRE = {"asset": "SPY"}
_SIM = {"asset": "SPY", "start_month": 11, "end_month": 4}
_HAL = {"asset": "SPY", "pre": 5}
_OPEX = {"asset": "SPY", "skip_first": 1}
_FABER = {"asset": "SPY", "months": 10}
_SMA200 = {"asset": "SPY", "n": 200}
_HIGH = {"asset": "SPY", "band": 0.05, "high_n": 252, "sma": 30}
_BRK = {"asset": "SPY", "n": 9}
_RV = {"asset": "SPY", "thresh": 30, "vix": 20, "exit_rsi": 70}
_VIX = {"asset": "SPY", "vix": 30, "hold": 10}
_VM = {"asset": "SPY", "mode": "target", "target_vol": 0.15, "window": 21}
_TS = {"asset": "SPY", "months": 12}
_BB = {"asset": "SPY", "n": 20, "k": 2.0}

_CAL_NOTE = (
    "Calendar rule: schedule day, at close, weight[t] = E[t+2] where E is the set of days whose "
    "close-to-close return is earned (decide at close t, trade at close t+1, earn day t+2). "
    "The calendar is read from the price index. "
)
_DAILY_NOTE = (
    "Source enters at the signal close; run as signal at close t, trade at open t+1 "
    "(schedule day, at open, pre-registered). Indicators use closes up to t only. "
)

SPECS: list[Spec] = [
    Spec(
        name="RSI2_Connors", family="mean_reversion",
        source="https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/rsi-2",
        build=_rsi_pullback, defaults=_RSI2,
        grid=_grid(_RSI2, {"thresh": 10}, {"exit_sma": 3}, {"exit_sma": 10},
                   {"thresh": 10, "exit_sma": 10}, *_alt_assets(_RSI2, ("QQQ", "IWM"))),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "Default threshold 5 (chart) not 10 (text); grid has 10. Wilder RSI(2) "
        "(ewm alpha 1/2). Enter close > SMA200 and RSI(2) <= thresh; exit close > SMA(exit_sma); "
        "no stop, no time stop; exit not checked on entry day.",
    ),
    Spec(
        name="Double7s", family="mean_reversion",
        source="https://strategyquant.com/blog/larry-connors-double-7-strategy-tested-on-spy-and-8-other-markets/",
        build=_double_sevens, defaults=_D7,
        grid=_grid(_D7, {"n": 5}, {"n": 10}, {"trend": 100}, *_alt_assets(_D7)),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "Enter close > SMA200 and close <= lowest close of last n (incl. today); "
        "exit close >= highest close of last n (incl. today). Closes only; no stop/target/time exit. "
        "Source fills at the signal close; here next open.",
    ),
    Spec(
        name="CumRSI2", family="mean_reversion",
        source="https://trader.autochartist.com/?p=66427",
        build=_cum_rsi, defaults=_CUM,
        grid=_grid(_CUM, {"y": 50}, {"y": 25}, {"exit_rsi": 70}, {"y": 50, "exit_rsi": 70},
                   *_alt_assets(_CUM, ("QQQ", "IWM"))),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "Enter close > SMA200 and RSI(2)[t] + RSI(2)[t-1] < y; exit RSI(2) > 65 "
        "(plain RSI(2), not the sum). Source did not state execution timing. Y=35 default, 50 in grid.",
    ),
    Spec(
        name="IBS_RSI21", family="mean_reversion",
        source="https://quantifiedstrategies.substack.com/p/the-internal-bar-strength-ibs-indicator",
        build=_ibs_rsi, defaults=_IBSR,
        grid=_grid(_IBSR, {"ibs": 0.2}, {"ibs": 0.3}, {"rsi_thresh": 40}, {"rsi_thresh": 50},
                   *_alt_assets(_IBSR, ("QQQ", "IWM"))),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "IBS=(C-L)/(H-L), NaN on zero-range bars (no signal). Enter IBS < 0.25 and "
        "Wilder RSI(21) < 45; exit close > previous close (from a truncated search snippet; exit is "
        "unverified). Source page paywalled.",
    ),
    Spec(
        name="IBS_Alone", family="mean_reversion",
        source="https://www.quantconnect.com/docs/v2/writing-algorithms/indicators/supported-indicators/internal-bar-strength.md",
        build=_ibs_alone, defaults=_IBS,
        grid=_grid(_IBS, {"lo": 0.1}, {"lo": 0.3}, {"hi": 0.7}, {"hi": 0.9},
                   *_alt_assets(_IBS, ("QQQ", "IWM"))),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "Source gives only the entry IBS < 0.2. EXIT IS MY CHOICE: IBS > 0.8 "
        "(not published). Zero-range bars give no signal.",
    ),
    Spec(
        name="WilliamsR2", family="mean_reversion",
        source="https://quantifiedstrategies.substack.com/p/williams-r-trading-strategy-williams-203",
        build=_williams, defaults=_WR,
        grid=_grid(_WR, {"n": 3}, {"n": 5}, {"entry": -95}, {"exit_wr": -50},
                   *_alt_assets(_WR, ("QQQ", "IWM"))),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "%R(n) = -100 (HH-C)/(HH-LL) over n bars incl. today (High/Low). Enter %R < -90; "
        "exit close > previous bar's high OR %R > -30, not checked on the entry day. n=2 is the "
        "source's in-sample best of a 2-25 sweep (selection bias).",
    ),
    Spec(
        name="FourOfFiveDown", family="mean_reversion",
        source="https://quantifiedstrategies.substack.com/p/larry-connors-multiple-days-up-and-d41",
        build=_down_days, defaults=_DOWN,
        grid=_grid(_DOWN, {"k": 3}, {"k": 5}, {"window": 4, "k": 3}, {"exit_sma": 10},
                   *_alt_assets(_DOWN, ("QQQ", "IWM"))),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "Enter when >=4 of last 5 closes were down (close < prior close), close > SMA200 "
        "and close < SMA5. EXIT IS MY CHOICE (source silent): close > SMA(exit_sma=5). Grid k=3, 5.",
    ),
    Spec(
        name="Bollinger_Reversion", family="mean_reversion",
        source="https://bbarafat.github.io/Mean-Reversion/reports/mean-reversion.html",
        build=_bollinger, defaults=_BB,
        grid=_grid(_BB, {"n": 10}, {"n": 50}, {"k": 1.5}, {"k": 2.5},
                   *_alt_assets(_BB, ("QQQ", "IWM"))),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "Source snippet gave no window, width or exit. MY CHOICE: Bollinger(20, 2) with "
        "population std (ddof=0); enter close < lower band; exit close > middle band (SMA n).",
    ),
    Spec(
        name="TOM_Quantpedia", family="calendar",
        source="https://quantpedia.com/strategies/turn-of-the-month-in-equity-indexes",
        build=_turn_of_month, defaults=_TOM1,
        grid=_grid(_TOM1, {"earn_last": 2}, {"earn_last": 4}, {"earn_first": 2}, {"earn_first": 4},
                   *_alt_assets(_TOM1, ("QQQ", "IWM"))),
        schedule="day", at="close", asset_class="etf",
        notes=_CAL_NOTE + "Own SPY from the close of the 2nd-last trading day of the month to the close of "
        "the 3rd trading day of the next month: earns the last day's return and days 1-3 "
        "(earn_last=1, earn_first=3), i.e. window (-1,+3). Weight is 1 from the 3rd-last day's decision. "
        "Entry at that close (not the next open) because the dates are public.",
    ),
    Spec(
        name="TOM_QS_Last4First3", family="calendar",
        source="https://quantifiedstrategies.substack.com/p/turn-of-the-month-strategy",
        build=_turn_of_month, defaults=_TOM4,
        grid=_grid(_TOM4, {"earn_last": 5}, {"earn_last": 3}, {"earn_first": 2}, {"earn_first": 4},
                   *_alt_assets(_TOM4, ("QQQ", "IWM"))),
        schedule="day", at="close", asset_class="etf",
        notes=_CAL_NOTE + "In the market for the last 4 trading days of the month and the first 3 of the next "
        "(earn_last=4, earn_first=3: buy at the close of the 5th-last day). Source counting is vague; "
        "this is my reading.",
    ),
    Spec(
        name="PreHoliday", family="calendar",
        source="https://quantpedia.com/strategies/pre-holiday-effect",
        build=_pre_holiday, defaults=_PRE,
        grid=_grid(_PRE, *_alt_assets(_PRE)),
        schedule="day", at="close", asset_class="etf",
        notes=_CAL_NOTE + "Earn the return of the last trading day before every weekday market closure "
        "(buy at the previous close, sell at the pre-holiday close). Holidays are DERIVED from weekday "
        "gaps in the price index (so New Year, MLK, Presidents, Good Friday, Memorial, Juneteenth, "
        "July 4, Labor, Thanksgiving, Christmas, and any special closure such as 9/11, Sandy, 2018 and "
        "2025 national days of mourning). Election Day is not a closure, so excluded. A missing "
        "data row would be mistaken for a holiday.",
    ),
    Spec(
        name="SellInMay", family="calendar",
        source="https://quantpedia.com/strategies/market-seasonality-effect-in-world-equity-indexes",
        build=_sell_in_may, defaults=_SIM,
        grid=_grid(_SIM, {"start_month": 10, "end_month": 3}, {"start_month": 12, "end_month": 5},
                   *_alt_assets(_SIM)),
        schedule="day", at="close", asset_class="etf",
        notes=_CAL_NOTE + "Hold all trading days of months start_month..end_month (Nov-Apr), cash otherwise: "
        "buy at the last close of October, sell at the last close of April. Source gave no day-level dates.",
    ),
    Spec(
        name="HalloweenLast5", family="calendar",
        source="https://quantpedia.com/strategies/market-seasonality-effect-in-world-equity-indexes",
        build=_halloween, defaults=_HAL,
        grid=_grid(_HAL, {"pre": 3}, {"pre": 10}, {"pre": 21}, *_alt_assets(_HAL)),
        schedule="day", at="close", asset_class="etf",
        notes=_CAL_NOTE + "Sell-in-May window Nov-Apr plus the last `pre` (5) trading days of October; sold "
        "at the last close of April (source: exit at start of May). Futures/roll details dropped; "
        "source snippet only.",
    ),
    Spec(
        name="OPEX_Week", family="calendar",
        source="https://www.quantconnect.com/tutorials/strategy-library/option-expiration-week-effect",
        build=_opex_week, defaults=_OPEX,
        grid=_grid(_OPEX, {"skip_first": 0}, *_alt_assets(_OPEX), {"asset": "QQQ", "skip_first": 0}),
        schedule="day", at="close", asset_class="etf",
        notes=_CAL_NOTE + "Week containing the 3rd Friday (or the last trading day before it if closed). "
        "Default skip_first=1: buy at the close of the week's first trading day (Monday), earn Tue..expiry "
        "close; skip_first=0 buys at the previous close (earns Monday, proxying a Monday-open entry). "
        "SPY replaces OEF.",
    ),
    Spec(
        name="Faber_10M", family="trend",
        source="https://alphaarchitect.com/are-uber-simple-asset-allocation-systems-robust/",
        build=_faber, defaults=_FABER,
        grid=_grid(_FABER, {"months": 6}, {"months": 8}, {"months": 12}, *_alt_assets(_FABER)),
        schedule="month", at="close", asset_class="etf",
        notes="Month-end decision: hold if close > mean of the last `months` month-end closes (today's "
        "close as the current month's). Else T-bills (source silent on bonds). Source did not state "
        "execution; run as trade at the close following the decision (schedule month, at close). "
        "Sources disagree 10-month vs 200-day.",
    ),
    Spec(
        name="SMA200_Daily", family="trend",
        source="https://www.rdocumentation.org/packages/quantstrat/versions/0.8.2/topics/stratFaber",
        build=_sma_trend, defaults=_SMA200,
        grid=_grid(_SMA200, {"n": 100}, {"n": 150}, {"n": 250}, *_alt_assets(_SMA200)),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "In while close > SMA(n), out otherwise; no band or hysteresis. Snippet-only source.",
    ),
    Spec(
        name="High52W_SMA30", family="breakout",
        source="https://www.quantconnect.com/terminal/cache/embedded_backtest_66bbca3048d0f868ebe9693cedb2d0eb.html",
        build=_high_proximity, defaults=_HIGH,
        grid=_grid(_HIGH, {"band": 0.03}, {"band": 0.10}, {"high_n": 126}, {"sma": 50},
                   *_alt_assets(_HIGH, ("QQQ", "IWM"))),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "In while close within `band` (5%) of the highest close of the last 252 days AND "
        "close > SMA30; else T-bills (the source's short leg is dropped). 52-week high uses closes, "
        "my choice. Exit/execution not in the snippet.",
    ),
    Spec(
        name="Breakout9", family="breakout",
        source="https://br.tradingview.com/chart/DJA/CS3bA7T1-52-Week-High-Effect",
        build=_breakout, defaults=_BRK,
        grid=_grid(_BRK, {"n": 5}, {"n": 20}, {"n": 55}, *_alt_assets(_BRK, ("QQQ", "IWM"))),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "Enter on a close above the highest close of the previous n (9) days; exit on a "
        "close below the lowest close of the previous n days. Long only; same lookback both sides. "
        "Snippet-only source.",
    ),
    Spec(
        name="RSI2_VIX", family="volatility",
        source="https://backtest.substack.com/p/when-spy-pulls-back-and-vix-spikes",
        build=_rsi2_vix, defaults=_RV,
        grid=_grid(_RV, {"thresh": 20}, {"thresh": 40}, {"vix": 15}, {"vix": 25}, {"exit_rsi": 60},
                   {"asset": "QQQ"}),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "Enter when Wilder RSI(2) < 30 (level, not a cross) and ^VIX close > 20. "
        "EXIT IS MY CHOICE: RSI(2) > 70 (source silent). Snippet-only source.",
    ),
    Spec(
        name="VIX30_Hold", family="volatility",
        source="https://www.ivolatility.com/news/3127",
        build=_vix_hold, defaults=_VIX,
        grid=_grid(_VIX, {"hold": 5}, {"hold": 20}, {"vix": 25}, {"vix": 35},
                   {"asset": "QQQ"}),
        schedule="day", at="open", asset_class="etf",
        notes=_DAILY_NOTE + "Candidate rule, not a published backtest. When ^VIX close > 30 and not already "
        "holding, hold the asset for exactly `hold` (10) decision days (weights 1 on days t..t+hold-1, so "
        "open t+1 to open t+hold+1); signals during a hold are ignored; a fresh signal on the first day "
        "after a hold re-enters at once.",
    ),
    Spec(
        name="VolManaged", family="volatility",
        source="https://www.nber.org/papers/w22208",
        build=_vol_managed, defaults=_VM,
        grid=_grid(_VM, {"target_vol": 0.10}, {"target_vol": 0.20}, {"window": 63}, {"mode": "mm"},
                   {"asset": "QQQ"}, {"asset": "EFA"}),
        schedule="month", at="close", asset_class="etf",
        notes="Monthly. Realized variance = mean of squared daily returns over the last `window` (21) days "
        "x 252. Default mode 'target': weight = min(1, target_vol^2 / RV), target 15% annualized "
        "(Moreira-Muir's c is not in the readable source). Mode 'mm': weight = min(1, (1/RV) / "
        "expanding-mean(1/RV)) over the decision days so far (c set so the uncapped mean weight is 1; "
        "needs 12 decision days). No leverage (cap 1); the remainder earns T-bills. Executed at the "
        "following close.",
    ),
    Spec(
        name="TSMOM", family="trend",
        source="https://www.man.com/maninstitute/best-strategies-for-the-worst-crises",
        build=_tsmom, defaults=_TS,
        grid=_grid(_TS, {"months": 1}, {"months": 3}, {"months": 6}, *_alt_assets(_TS)),
        schedule="month", at="close", asset_class="etf",
        notes="Monthly. Long the asset if its return over the last months x 21 trading days is > 0, else "
        "T-bills (no short, my choice; sources give no sizing). Default 12 months (Hurst-Ooi-Pedersen "
        "century paper gives none; this is the common choice), 1/3/6 in the grid. Executed at the "
        "following close.",
    ),
]
