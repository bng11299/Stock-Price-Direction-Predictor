"""Feature engineering for next-day direction prediction.

Every feature on row t is built only from prices and volume up to and
including day t. The target on row t is whether the close on day t+1 is
higher than the close on day t.
"""

import numpy as np

# The columns the models are trained on.
FEATURES = [
    "return",
    "rsi",
    "vol_z",
    "mom_3",
    "mom_10",
    "trend_10",
    "vol_ratio",
    "vol_surge",
    "pos_in_range",
]


def compute_rsi(series, period=14):
    """Wilder's RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def add_features(df):
    """Return a new frame with the feature columns and the target added.

    The input is not modified. Rows that cannot be used are dropped: the
    warm-up rows whose rolling windows are incomplete, rows where a feature
    is undefined (for example a flat 10-day range), and the final row, whose
    next-day direction is not known yet.
    """
    df = df.copy()
    close = df["Close"]
    volume = df["Volume"]

    df["return"] = close.pct_change()

    # Momentum
    df["mom_3"] = close / close.shift(3) - 1
    df["mom_10"] = close / close.shift(10) - 1
    df["rsi"] = compute_rsi(close)

    # Trend: distance from the 10-day average
    df["trend_10"] = close / close.rolling(10).mean() - 1

    # Where the close sits inside its 10-day range (0 = low, 1 = high)
    roll_max = close.rolling(10).max()
    roll_min = close.rolling(10).min()
    df["pos_in_range"] = (close - roll_min) / (roll_max - roll_min)

    # Volatility: short vs long, and how unusual the short one is
    vol_5 = df["return"].rolling(5).std()
    vol_20 = df["return"].rolling(20).std()
    df["vol_ratio"] = vol_5 / vol_20
    df["vol_z"] = (vol_5 - vol_5.rolling(20).mean()) / vol_5.rolling(20).std()

    # Volume relative to its 10-day average
    df["vol_surge"] = volume / volume.rolling(10).mean()

    # Target: 1 if tomorrow closes higher. The last row has no tomorrow, so it
    # stays NaN and is dropped below instead of being silently labelled "down".
    next_return = df["return"].shift(-1)
    df["target"] = (next_return > 0).astype(float).where(next_return.notna())

    # Guard: a ratio whose denominator rounds to zero gives inf, which
    # dropna() alone would keep and the tree models would reject.
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURES + ["target"]).reset_index(drop=True)
    df["target"] = df["target"].astype(int)

    return df


def save_processed(df, path):
    """Write a processed feature frame to CSV."""
    df.to_csv(path, index=False)
