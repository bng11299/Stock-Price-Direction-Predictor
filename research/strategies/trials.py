"""Recipes: a trial written as plain data, so discovery can record exactly what it tried
and validation can rebuild the same thing later on new years.

    {"kind": "base", "spec": "HAA", "params": {...}}
    {"kind": "blend", "weights": "equal" | "invvol", "parts": [recipe, ...]}
    {"kind": "regime", "part": recipe}            # only while SPY is above its 200-day average
    {"kind": "voltarget", "part": recipe, "target": 0.10}

Combinations work on the parts' daily returns after costs, and every decision in them
(regime, volatility, blend weights) is made at a month end from earlier data and applies
from the day after.
"""

import json

import numpy as np
import pandas as pd

from research.strategies import blocks, engine
from research.strategies.data import cash_returns, month_ends, week_ends
from research.strategies.spec import COST_BP


def key(recipe):
    return json.dumps(recipe, sort_keys=True, default=str)


def all_specs():
    from research.strategies import anomalies
    specs = list(anomalies.SPECS)
    for mod in ("taa", "rules"):
        try:
            specs += __import__(f"research.strategies.{mod}", fromlist=["SPECS"]).SPECS
        except ImportError:
            pass
    names = [s.name for s in specs]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"duplicate spec names: {sorted(dupes)}")
    return {s.name: s for s in specs}


class Runner:
    """Holds the loaded prices for one period and caches each recipe's daily returns."""

    def __init__(self, etfs, stocks, events, warmup_start):
        self.etfs, self.stocks = etfs, stocks
        self.stocks_with_events = {**stocks, "events": events}
        self.cash = cash_returns(etfs["Close"]["^IRX"])
        self.spy = etfs["Close"]["SPY"].pct_change(fill_method=None).fillna(0.0)
        # Equal weight of the 143 survivors, rebalanced daily, no costs: the benchmark for
        # anything that picks from that list, because the list itself beat SPY (it is
        # made of companies that are still large today).
        from research.universe import CONTEXT
        names = [c for c in stocks["Close"].columns if c not in CONTEXT]
        self.ew = stocks["Close"][names].pct_change(fill_method=None).mean(axis=1).reindex(
            self.cash.index).fillna(0.0)
        self.warmup = pd.Timestamp(warmup_start)
        self.specs = all_specs()
        self.cache, self.gross = {}, {}

    def decision_days(self, spec, prices):
        idx = prices["Close"].index
        idx = idx[idx >= self.warmup]
        if spec.schedule == "day":
            return idx
        if spec.schedule == "week":
            return week_ends(idx)
        return month_ends(idx)

    def score(self, recipe, start, end):
        """Scores against SPY; for anything holding stocks, the headline columns are
        against the equal-weight survivor portfolio and the SPY ones are kept as spy_*."""
        from research.strategies import stats

        r = self.returns(recipe).loc[start:end]
        vs_spy = stats.score(r, self.cash, self.spy)
        if not _is_stock(self, recipe):
            return {**vs_spy, "benchmark": "SPY"}
        vs_ew = stats.score(r, self.cash, self.ew)
        extra = {f"spy_{k}": vs_spy[k] for k in ("alpha_ann", "alpha_t", "appraisal_m", "beta") if k in vs_spy}
        return {**vs_ew, **extra, "benchmark": "EW143"}

    def returns(self, recipe):
        k = key(recipe)
        if k not in self.cache:
            self.cache[k] = self._compute(recipe)
        return self.cache[k]

    def _compute(self, r):
        kind = r["kind"]
        if kind == "base":
            spec = self.specs[r["spec"]]
            prices = self.stocks_with_events if spec.asset_class == "stock" else self.etfs
            days = self.decision_days(spec, prices)
            targets = spec.build(prices, days, r["params"]).dropna(how="all")
            if spec.schedule == "day":
                targets = blocks.only_changes(targets)
            out = engine.backtest(targets, prices, self.cash, COST_BP[spec.asset_class], lag=1, at=spec.at)
            ret = out["ret"].reindex(self.cash.index).fillna(self.cash)
            self.gross[key(r)] = float(out["gross"].loc[self.warmup:].mean()) or 1.0
            return ret
        if kind == "blend":
            parts = [self.returns(p) for p in r["parts"]]
            frame = pd.concat(parts, axis=1)
            if r["weights"] == "equal":
                return frame.mean(axis=1)
            vol = frame.rolling(63).std()
            w = (1 / vol).where(vol > 0)
            w = w.div(w.sum(axis=1), axis=0)
            w = _monthly_hold(w)
            return (frame * w).sum(axis=1).where(w.notna().any(axis=1), frame.mean(axis=1))
        if kind == "regime":
            part = self.returns(r["part"])
            spy = self.etfs["Close"]["SPY"]
            on = (spy > spy.rolling(200).mean()).astype(float).where(spy.rolling(200).count() == 200)
            on = _monthly_hold(on.to_frame()).iloc[:, 0].fillna(0.0)
            return self._switch(part, on, r["part"])
        if kind == "voltarget":
            part = self.returns(r["part"])
            vol = part.rolling(63).std() * np.sqrt(252)
            s = (r["target"] / vol).clip(upper=1.0).where(vol > 0)
            s = _monthly_hold(s.to_frame()).iloc[:, 0].fillna(0.0)
            return self._switch(part, s, r["part"])
        raise ValueError(f"unknown recipe kind {kind}")

    def _switch(self, part, exposure, part_recipe):
        """exposure * part + (1 - exposure) * cash, paying for changes in exposure."""
        gross = self.gross.get(key(part_recipe), 1.0)
        bp = COST_BP["stock"] if _is_stock(self, part_recipe) else COST_BP["etf"]
        change = exposure.diff().abs().fillna(exposure.abs())
        cost = change * gross * bp / 1e4
        return exposure * part + (1 - exposure) * self.cash - cost


def _is_stock(runner, recipe):
    if recipe["kind"] == "base":
        return runner.specs[recipe["spec"]].asset_class == "stock"
    parts = recipe.get("parts") or [recipe.get("part")]
    return any(_is_stock(runner, p) for p in parts if p)


def _monthly_hold(frame):
    """Take the value known at each month-end close and hold it from the next day to the
    next month end (decided at a close, applied from the following day)."""
    ends = month_ends(frame.index)
    held = frame.loc[frame.index.isin(ends)].reindex(frame.index).ffill()
    return held.shift(1)
