"""Earnings-announcement experiments.

    python -m research.run_events validation   # 2019 - 2023, compare candidates
    python -m research.run_events holdout      # 2024 - Oct 2026, scored once

The list of candidates, the rule that decides which of them go to the
holdout, and the bar they have to clear there were all written before the
validation was run. One thing changed afterwards, on an independent review:
the t-statistic's allowance for overlapping outcome windows was widened, and
both runs were repeated. That change can only make a result look weaker, and
it did not change which candidates went to the holdout.

Candidates (18):

  rule    Nothing is fitted. After an earnings announcement, predict that the
          stock keeps going the way it went on its reaction day, measured
          against the median stock, over the next 1, 5, 20 and 60 trading
          days. Once for all announcements, once only for big surprises
          (a reaction at least twice the stock's usual daily move).
  model   Logistic regression and gradient boosting fitted on earlier
          announcements, predicting 5 and 20 days ahead, with the seven
          announcement features alone and with the 83 price features added.
  daily   The every-day "beats the median stock tomorrow" model from the
          first search, with earnings context added to its inputs.

Selection: a candidate passes validation if either of its two measures
(accuracy edge, or return from following it) has a t-statistic of at least 3.
The best passing candidate per (group, horizon) goes to the holdout, four at
most, each tested on the measure it passed on. The plain 20-day rule always
goes as a reference, because it is the textbook claim.

Holdout bar: five results were scored on 2024 - Oct 2026 in the first search
and up to five more are scored here, so a result counts as confirmed only if
its t-statistic is at least 2.81 (the 1-in-20 level split across ten tests)
with the same sign as in validation.
"""

import sys
from pathlib import Path

import pandas as pd

from research.data import load_panel
from research.earnings import MARKET_TZ, assign_reaction_days, load_events
from research.evaluate import score, walk_forward
from research.events import (
    BIG_SURPRISE_Z,
    EVENT,
    EVENT_CONTEXT,
    HORIZONS,
    event_frames,
    event_score,
    event_table,
    event_walk_forward,
    rule_predictions,
    with_event_context,
)
from research.panel import FULL, build_panel
from research.universe import CONTEXT, EXPLORATION_END, HOLDOUT_YEARS, VALIDATION_YEARS

OUT_DIR = Path("results/research")
VALIDATION_FILE = OUT_DIR / "events_validation.csv"
HOLDOUT_FILE = OUT_DIR / "events_holdout.csv"
PERIOD_FILE = OUT_DIR / "events_rule_by_period.csv"

SELECTION = {"min_t": 3.0, "max_picks": 4}
REFERENCE = "rule/all/none/k20"
CONFIRM_T = 2.81
FEATURE_SETS = {"event": EVENT, "event+full": EVENT + FULL}
DAILY_FEATURES = FULL + EVENT_CONTEXT  # all known at the close; nothing from the next morning
PERIODS = {"2006-2009": range(2006, 2010), "2010-2014": range(2010, 2015),
           "2015-2018": range(2015, 2019), "2019-2023": range(2019, 2024)}


def is_confirmed(holdout_t, validation_t):
    """A holdout result counts only if it clears the bar with the sign it had in validation."""
    return bool(abs(holdout_t) >= CONFIRM_T and holdout_t * validation_t > 0)


def candidates():
    out = []
    for k in HORIZONS:
        out.append({"group": "rule", "features": "all", "model": "none", "horizon": k})
        out.append({"group": "rule", "features": "big", "model": "none", "horizon": k})
    for k in [5, 20]:
        for features in FEATURE_SETS:
            for model in ["logit", "hgb"]:
                out.append({"group": "model", "features": features, "model": model, "horizon": k})
    for model in ["logit", "hgb"]:
        out.append({"group": "daily", "features": "full+context", "model": model, "horizon": 1})
    for c in out:
        c["id"] = f"{c['group']}/{c['features']}/{c['model']}/k{c['horizon']}"
    return out


def select(validation, reference=None):
    """Decide which candidates go to the holdout, by the rule in the module docstring."""
    reference = REFERENCE if reference is None else reference
    v = validation.copy()
    measures = v[["edge_t", "ret_t"]].astype(float).fillna(float("-inf"))
    v["chosen_on"] = measures.idxmax(axis=1)
    v["best_t"] = measures.max(axis=1)
    passing = v[v["best_t"] >= SELECTION["min_t"]].sort_values("best_t", ascending=False)

    picks, seen = [], set()
    for _, row in passing.iterrows():
        key = (row["group"], row["horizon"])
        if key in seen or len(picks) == SELECTION["max_picks"]:
            continue
        seen.add(key)
        picks.append({"role": "passed", "id": row["id"], "chosen_on": row["chosen_on"]})
    if reference not in [p["id"] for p in picks]:
        picks.append({"role": "reference", "id": reference, "chosen_on": "edge_t"})
    return picks


def load(end):
    """Prices, panel and events, all cut off at `end` before anything is computed."""
    wide = load_panel(end=end)
    days = wide["Close"].index
    filings = load_events(end=end)
    if end is not None:
        limit = pd.Timestamp(end).normalize() + pd.Timedelta(days=1)
        accepted = filings["accepted"].dt.tz_convert(MARKET_TZ).dt.tz_localize(None)
        if days.max() >= limit or accepted.max() >= limit:
            raise ValueError(f"data from after {end} was loaded")

    events = assign_reaction_days(filings, days)
    stocks = [c for c in wide["Close"].columns if c not in CONTEXT]
    missing = sorted(set(stocks) - set(events["Ticker"]))
    if missing:
        raise ValueError(f"no earnings announcements were found for: {missing}")
    frames = event_frames(wide, events)
    panel = build_panel(wide)
    return days, frames, panel, event_table(panel, frames)


def check_events_look_real(frames, days):
    """Stop if the announcement days do not behave like announcement days.

    Checked on the exploration years only. A stock usually moves more on its
    reaction day than on the day before or the day after; if the dates were
    off by a day, or were not announcements at all, that would not hold.
    """
    keep = days <= pd.Timestamp(EXPLORATION_END)
    flag = frames["is_event"][keep]
    ret = frames["x_fwd1"].shift(1)[keep]  # x_fwd1 on day t-1 is day t's return against the median
    move = (ret / ret.rolling(60).std().shift(1)).abs()
    # Shifting the flags by +1 marks the day after each reaction day, by -1 the day before.
    before, on, after = (float(move.where(flag.shift(offset, fill_value=False)).stack().median()) for offset in (-1, 0, 1))
    ordinary = float(move.where(~flag).stack().median())
    per_year = flag.sum().sum() / flag.shape[1] / (keep.sum() / 252)
    print(f"events: {int(flag.sum().sum())} through {EXPLORATION_END}, {per_year:.1f} per stock per year; "
          f"typical move (in usual daily moves) day before {before:.2f}, reaction day {on:.2f}, "
          f"day after {after:.2f}, ordinary day {ordinary:.2f}", flush=True)
    if not (on > 1.5 * ordinary and on > before and on > after):
        raise ValueError("announcement days do not stand out from the days around them; check the dates")
    if not 2.5 <= per_year <= 6:
        raise ValueError(f"{per_year:.1f} announcements per stock per year is not plausible")


def predict(c, days, table, daily_panel, years):
    if c["group"] == "rule":
        min_z = BIG_SURPRISE_Z if c["features"] == "big" else None
        return rule_predictions(table, c["horizon"], years, days, min_z=min_z)
    if c["group"] == "model":
        return event_walk_forward(table, c["horizon"], FEATURE_SETS[c["features"]], c["model"], years, days)
    return walk_forward(daily_panel, "beats_median", DAILY_FEATURES, c["model"], years)


def summarise(c, pred, days):
    """Score one candidate. For the every-day model the return measure is the
    first search's: the best tenth of stocks minus the worst tenth each day."""
    if c["group"] == "daily":
        s = score(pred, 1)
        return {"n": s["n"], "days": s["days"], "accuracy": s["accuracy"], "baseline": s["baseline"],
                "edge": s["edge"], "edge_t": s["edge_t"], "ret_bps": s["ls_bps"], "ret_t": s["ls_t"]}
    return event_score(pred, c["horizon"], days)


def run_validation():
    days, frames, panel, table = load(EXPLORATION_END)
    check_events_look_real(frames, days)
    daily_panel = with_event_context(panel, frames)

    rows = []
    for c in candidates():
        result = summarise(c, predict(c, days, table, daily_panel, VALIDATION_YEARS), days)
        rows.append({**c, **result})
        print(f"{c['id']:32s} n={result['n']:6d} acc={result['accuracy']:.4f} base={result['baseline']:.4f} "
              f"edge={result['edge']:+.4f} t={result['edge_t']:+.2f} ret={result['ret_bps']:+7.1f}bps "
              f"t={result['ret_t']:+.2f}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validation = pd.DataFrame(rows)
    validation.to_csv(VALIDATION_FILE, index=False)

    # How the plain rule did in each stretch of the exploration years (description only).
    periods = []
    for c in [c for c in candidates() if c["group"] == "rule"]:
        for name, years in PERIODS.items():
            periods.append({**c, "period": name, **summarise(c, predict(c, days, table, None, list(years)), days)})
    pd.DataFrame(periods).to_csv(PERIOD_FILE, index=False)

    print("\ngoing to the holdout:", flush=True)
    for pick in select(validation):
        print(f"  {pick['role']:9s} {pick['id']}  (tested on {pick['chosen_on']})", flush=True)
    return validation


def run_holdout():
    if not VALIDATION_FILE.exists():
        raise ValueError("run the validation first: python -m research.run_events validation")
    if HOLDOUT_FILE.exists():
        raise ValueError(f"the holdout has already been scored; delete {HOLDOUT_FILE} to score it again")
    validation = pd.read_csv(VALIDATION_FILE)
    picks = select(validation)
    by_id = {c["id"]: c for c in candidates()}

    days, frames, panel, table = load(None)
    check_events_look_real(frames, days)
    daily_panel = with_event_context(panel, frames) if any(by_id[p["id"]]["group"] == "daily" for p in picks) else None

    rows = []
    for pick in picks:
        c = by_id[pick["id"]]
        pred = predict(c, days, table, daily_panel, HOLDOUT_YEARS)
        before = validation.set_index("id").loc[c["id"]]
        overall = summarise(c, pred, days)
        t_now, t_before = overall[pick["chosen_on"]], before[pick["chosen_on"]]
        confirmed = is_confirmed(t_now, t_before)
        common = {**c, "role": pick["role"], "chosen_on": pick["chosen_on"], "validation_t": float(t_before)}
        rows.append({**common, "year": "all", **overall, "confirmed": confirmed})
        for year, part in pred.groupby(pred["Date"].dt.year):
            rows.append({**common, "year": str(year), **summarise(c, part, days), "confirmed": ""})
        print(f"{pick['role']:9s} {c['id']:32s} n={overall['n']:6d} acc={overall['accuracy']:.4f} "
              f"base={overall['baseline']:.4f} edge={overall['edge']:+.4f} t={overall['edge_t']:+.2f} "
              f"ret={overall['ret_bps']:+7.1f}bps t={overall['ret_t']:+.2f}  "
              f"validation t={t_before:+.2f} -> holdout t={t_now:+.2f}  confirmed={confirmed}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(HOLDOUT_FILE, index=False)
    return result


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "validation":
        run_validation()
    elif mode == "holdout":
        run_holdout()
    else:
        raise SystemExit("usage: python -m research.run_events validation|holdout")
