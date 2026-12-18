import numpy as np
import pandas as pd
import pytest

from src.features import FEATURES


def make_prices(n=1200, seed=0):
    """A random-walk price history shaped like a cleaned download."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame(
        {
            "Date": pd.bdate_range("2015-01-01", periods=n),
            "Open": close,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        }
    )


def make_feature_frame(n=1500, seed=0, signal=True):
    """A frame with the model columns filled with noise.

    With signal=True the target is the sign of the "return" column, so any
    working model can learn it. With signal=False the target is a coin flip.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    if signal:
        df["target"] = (df["return"] > 0).astype(int)
    else:
        df["target"] = rng.integers(0, 2, n)
    return df


@pytest.fixture
def prices():
    return make_prices()
