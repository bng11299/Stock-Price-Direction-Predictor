"""The shape every strategy in the catalog takes, so one runner can score them all."""

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Spec:
    name: str  # unique, short, e.g. "HAA"
    family: str  # taa | trend | volatility | calendar | mean_reversion | breakout | anomaly
    source: str  # URL the rule was read from
    # build(prices, decision_days, params) -> DataFrame of target weights, index = decision_days.
    # prices: {"Open","High","Low","Close","Volume"} -> Date x Ticker frames, rows only up to
    # the last day the runner is allowed to see. Must use rows <= each decision day only, and
    # return zero weights (all cash) where history is too short.
    build: Callable[[dict, pd.DatetimeIndex, dict], pd.DataFrame]
    defaults: dict  # the parameters the source published
    grid: list = field(default_factory=list)  # up to 8 other full parameter dicts
    schedule: str = "month"  # month | week | day: which decision days the runner passes
    at: str = "close"  # the engine trades at the next day's open or close
    asset_class: str = "etf"  # etf (5 bp) or stock (10 bp)
    notes: str = ""  # ticker mappings and choices made where the source was silent


COST_BP = {"etf": 5.0, "stock": 10.0}
