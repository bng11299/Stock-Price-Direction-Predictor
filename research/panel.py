"""Features and targets for the pooled (all stocks in one table) experiments.

Row (day t, stock s) holds features known at the close of day t. The one
exception is the GAP_FEATURES group, which uses the next morning's opening
price and is only allowed for the "decide at the open" target.
"""

import numpy as np
import pandas as pd

from research.universe import CONTEXT

BASE9 = ["return", "rsi", "vol_z", "mom_3", "mom_10", "trend_10", "vol_ratio", "vol_surge", "pos_in_range"]
LAGS = [f"lag_{k}" for k in range(1, 21)] + [f"cum_{m}" for m in range(40, 241, 20)]
OHLC = ["gap", "intra", "clv", "range", "park10", "streak", "dist_high", "volume_z",
        "on20", "on60", "intra20", "intra60", "vol20", "vol60", "mom_5", "mom_20"]
MARKET = ["spy_r1", "spy_r5", "spy_r20", "spy_vol20", "vix", "vix_chg1", "vix_chg5", "vix_over_rv",
          "tlt_r1", "tlt_r5", "resid_r1", "resid_r5", "breadth", "xs_disp"]
RANKS = [f"rk_{c}" for c in ["return", "mom_5", "mom_20", "vol20", "vol_surge", "gap", "intra", "clv"]]
CALENDAR = ["dow", "month", "day_of_month", "last_bday", "opex_week"]
GAP_FEATURES = ["gap_next", "rk_gap_next", "spy_gap_next"]

FULL = BASE9 + LAGS + OHLC + MARKET + RANKS + CALENDAR

# target name -> (label column, realised return column, horizon in days)
TARGETS = {
    "next_day_up": ("y_cc", "fwd1", 1),
    "beats_median": ("y_xs", "fwd1", 1),
    "beats_market": ("y_mkt", "fwd1", 1),
    "overnight_up": ("y_co", "gap_next", 1),
    "intraday_up_at_open": ("y_oc", "intra_next", 1),
    "up_in_5_days": ("y_cc5", "fwd5", 5),
    "beats_median_5_days": ("y_xs5", "fwd5", 5),
    "up_in_20_days": ("y_cc20", "fwd20", 20),
    "big_move": ("y_big", "abs_fwd1", 1),  # size of the move, not its direction
}


def _rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period).mean()
    return 100 - 100 / (1 + gain / loss)


def _streak(sign):
    """Signed run length: +3 after three positive days in a row, -2 after two negative."""
    out = np.zeros(sign.shape)
    values = np.nan_to_num(sign.to_numpy())
    out[0] = values[0]
    for i in range(1, len(values)):
        same = values[i] == values[i - 1]
        out[i] = np.where(values[i] == 0, 0, np.where(same, out[i - 1] + values[i], values[i]))
    return pd.DataFrame(out, index=sign.index, columns=sign.columns)


def _labelled(condition, known):
    """1.0/0.0 where the outcome is known, NaN where it is not."""
    return condition.astype("float32").where(known)


def build_panel(wide):
    """Turn {field: Date x Ticker} price frames into one long feature table."""
    stocks = [c for c in wide["Close"].columns if c not in CONTEXT]
    O, H, L, C, V = (wide[f][stocks] for f in ["Open", "High", "Low", "Close", "Volume"])
    V = V.where(V > 0)
    spy_c, spy_o = wide["Close"]["SPY"], wide["Open"]["SPY"]
    vix, tlt = wide["Close"]["^VIX"], wide["Close"]["TLT"]
    days = C.index

    f = {}
    ret = C.pct_change(fill_method=None)

    # --- the nine features of the original project
    f["return"] = ret
    f["rsi"] = _rsi(C)
    f["mom_3"] = C / C.shift(3) - 1
    f["mom_10"] = C / C.shift(10) - 1
    f["trend_10"] = C / C.rolling(10).mean() - 1
    roll_max, roll_min = C.rolling(10).max(), C.rolling(10).min()
    f["pos_in_range"] = (C - roll_min) / (roll_max - roll_min)
    vol5, vol20 = ret.rolling(5).std(), ret.rolling(20).std()
    f["vol_ratio"] = vol5 / vol20
    f["vol_z"] = (vol5 - vol5.rolling(20).mean()) / vol5.rolling(20).std()
    f["vol_surge"] = V / V.rolling(10).mean()

    # --- each of the last 20 daily returns, then longer cumulative returns
    for k in range(1, 21):
        f[f"lag_{k}"] = ret.shift(k - 1)
    for m in range(40, 241, 20):
        f[f"cum_{m}"] = C / C.shift(m) - 1

    # --- open/high/low structure, volatility, streaks
    gap = O / C.shift(1) - 1
    intra = C / O - 1
    f["gap"], f["intra"] = gap, intra
    f["clv"] = (C - L) / (H - L)
    f["range"] = (H - L) / C
    f["park10"] = np.sqrt((np.log(H / L) ** 2).rolling(10).mean())
    spy_ret = spy_c.pct_change(fill_method=None)
    f["streak"] = _streak(np.sign(ret.sub(spy_ret, axis=0)))
    f["dist_high"] = C / C.rolling(252).max() - 1
    log_v = np.log(V)
    f["volume_z"] = (log_v - log_v.rolling(20).mean()) / log_v.rolling(20).std()
    f["on20"], f["on60"] = gap.rolling(20).mean(), gap.rolling(60).mean()
    f["intra20"], f["intra60"] = intra.rolling(20).mean(), intra.rolling(60).mean()
    f["vol20"], f["vol60"] = vol20, ret.rolling(60).std()
    f["mom_5"] = C / C.shift(5) - 1
    f["mom_20"] = C / C.shift(20) - 1

    # --- market-wide context, the same value for every stock on a given day
    def spread(series):
        return pd.DataFrame(np.repeat(series.to_numpy()[:, None], len(stocks), axis=1), index=days, columns=stocks)

    spy_vol20 = spy_ret.rolling(20).std()
    f["spy_r1"] = spread(spy_ret)
    f["spy_r5"] = spread(spy_c / spy_c.shift(5) - 1)
    f["spy_r20"] = spread(spy_c / spy_c.shift(20) - 1)
    f["spy_vol20"] = spread(spy_vol20)
    f["vix"] = spread(vix)
    f["vix_chg1"] = spread(vix / vix.shift(1) - 1)
    f["vix_chg5"] = spread(vix / vix.shift(5) - 1)
    f["vix_over_rv"] = spread(vix / (spy_vol20 * np.sqrt(252) * 100))
    f["tlt_r1"] = spread(tlt.pct_change(fill_method=None))
    f["tlt_r5"] = spread(tlt / tlt.shift(5) - 1)
    f["resid_r1"] = ret.sub(spy_ret, axis=0)
    f["resid_r5"] = f["mom_5"].sub(spy_c / spy_c.shift(5) - 1, axis=0)
    f["breadth"] = spread((ret > 0).where(ret.notna()).mean(axis=1))
    f["xs_disp"] = spread(ret.std(axis=1))

    # --- where each stock ranks among the others today (0 = lowest, 1 = highest)
    for name in ["return", "mom_5", "mom_20", "vol20", "vol_surge", "gap", "intra", "clv"]:
        f[f"rk_{name}"] = f[name].rank(axis=1, pct=True)

    # --- calendar, computed from the date alone
    next_bday = days + pd.offsets.BDay(1)
    third_friday = [d for d in pd.date_range(days[0], days[-1] + pd.Timedelta(days=31), freq="WOM-3FRI")]
    opex_weeks = {(d.isocalendar().year, d.isocalendar().week) for d in third_friday}
    iso = days.isocalendar()
    f["dow"] = spread(pd.Series(days.day_of_week, index=days))
    f["month"] = spread(pd.Series(days.month, index=days))
    f["day_of_month"] = spread(pd.Series(days, index=days).groupby([days.year, days.month]).cumcount() + 1)
    f["last_bday"] = spread(pd.Series((next_bday.month != days.month).astype(float), index=days))
    f["opex_week"] = spread(pd.Series([float((y, w) in opex_weeks) for y, w in zip(iso.year, iso.week)], index=days))

    # --- known only at the next morning's open
    gap_next = gap.shift(-1)
    f["gap_next"] = gap_next
    f["rk_gap_next"] = gap_next.rank(axis=1, pct=True)
    f["spy_gap_next"] = spread((spy_o / spy_c.shift(1) - 1).shift(-1))

    # --- outcomes
    fwd1 = ret.shift(-1)
    fwd5 = C.shift(-5) / C - 1
    fwd20 = C.shift(-20) / C - 1
    intra_next = intra.shift(-1)
    spy_fwd1 = spy_ret.shift(-1)
    typical_move = ret.abs().rolling(60).median()

    t = {
        "fwd1": fwd1, "fwd5": fwd5, "fwd20": fwd20, "intra_next": intra_next, "abs_fwd1": fwd1.abs(),
        "y_cc": _labelled(fwd1 > 0, fwd1.notna()),
        "y_xs": _labelled(fwd1.gt(fwd1.median(axis=1), axis=0), fwd1.notna()),
        "y_mkt": _labelled(fwd1.gt(spy_fwd1, axis=0), fwd1.notna() & spread(spy_fwd1.notna())),
        "y_co": _labelled(gap_next > 0, gap_next.notna()),
        "y_oc": _labelled(intra_next > 0, intra_next.notna()),
        "y_cc5": _labelled(fwd5 > 0, fwd5.notna()),
        "y_xs5": _labelled(fwd5.gt(fwd5.median(axis=1), axis=0), fwd5.notna()),
        "y_cc20": _labelled(fwd20 > 0, fwd20.notna()),
        "y_big": _labelled(fwd1.abs() > typical_move, fwd1.notna() & typical_move.notna()),
    }

    columns = {**f, **t}
    out = pd.DataFrame(
        {name: frame.to_numpy(dtype="float32").ravel() for name, frame in columns.items()},
        index=pd.MultiIndex.from_product([days, stocks], names=["Date", "Ticker"]),
    ).reset_index()

    has_price = C.notna().to_numpy().ravel()
    out = out[has_price].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    return out
