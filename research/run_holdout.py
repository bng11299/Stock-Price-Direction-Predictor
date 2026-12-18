"""Score the chosen candidates on years the exploration never saw.

    python -m research.run_holdout              # 2024 - Oct 2026, the real test
    python -m research.run_holdout validation   # per-year view of 2019 - 2023

The list below was written down after the validation sweep and before any
holdout data was loaded. It has three parts:

  primary    passed the rule fixed before the sweep: a direction target whose
             validation accuracy edge had a t-statistic of at least 3.
  secondary  added after seeing validation, before touching the holdout:
             direction targets where the model's ranking of stocks (best
             tenth minus worst tenth) had a t-statistic of at least 3, best
             candidate per target.
  reference  not expected to pass; reported for context. The original
             question (does the stock close up tomorrow) and the size of the
             move, which is not a direction at all.

Five tests are run on the holdout, so a result counts as confirmed only if
its t-statistic is at least 2.58 (the 1-in-20 level split across five tests)
and has the same sign as in validation.
"""

import sys
from pathlib import Path

import pandas as pd

from research.data import load_panel
from research.evaluate import score, walk_forward
from research.panel import BASE9, FULL, GAP_FEATURES, TARGETS, build_panel
from research.universe import EXPLORATION_END, HOLDOUT_YEARS, VALIDATION_YEARS

CONFIRM_T = 2.58

# (role, target, feature-set name, columns, model, which measure it was chosen on)
CANDIDATES = [
    ("primary", "beats_median", "full", FULL, "hgb", "edge_t"),
    ("secondary", "intraday_up_at_open", "base9", BASE9 + GAP_FEATURES, "hgb", "ls_t"),
    ("secondary", "overnight_up", "full", FULL, "logit", "ls_t"),
    ("reference", "next_day_up", "base9", BASE9, "logit", "edge_t"),
    ("reference", "big_move", "full", FULL, "logit", "edge_t"),
]


def run(which="holdout"):
    if which == "validation":
        years, end, out = VALIDATION_YEARS, EXPLORATION_END, Path("results/research/validation_by_year.csv")
    elif which == "holdout":
        years, end, out = HOLDOUT_YEARS, None, Path("results/research/holdout.csv")
    else:
        raise ValueError(f"expected 'holdout' or 'validation', got {which!r}")

    panel = build_panel(load_panel(end=end))
    print(f"{which}: panel {panel['Date'].min().date()} to {panel['Date'].max().date()}, "
          f"{panel['Ticker'].nunique()} stocks, scoring years {years}", flush=True)

    rows = []
    for role, target, set_name, cols, model, chosen_on in CANDIDATES:
        horizon = TARGETS[target][2]
        pred = walk_forward(panel, target, cols, model, years)
        common = {"role": role, "target": target, "features": set_name, "model": model, "chosen_on": chosen_on}
        rows.append({**common, "year": "all", **score(pred, horizon)})
        for year, part in pred.groupby(pred["Date"].dt.year):
            rows.append({**common, "year": str(year), **score(part, horizon)})

        overall = rows[-1 - pred["Date"].dt.year.nunique()]
        print(f"{role:9s} {target:20s} {set_name:6s} {model:5s} acc={overall['accuracy']:.4f} "
              f"base={overall['baseline']:.4f} edge={overall['edge']:+.4f} t={overall['edge_t']:+.2f} "
              f"ls={overall['ls_bps']:+.1f}bps t={overall['ls_t']:+.2f}", flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(out, index=False)
    return result


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "holdout")
