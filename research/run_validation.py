"""Score every candidate on the 2019-2023 validation years.

    python -m research.run_validation

Data after 2023 is cut off when the prices are loaded, so nothing in this
script can see the holdout period.

The rule for what goes on to the holdout was fixed before this was first run
(see SELECTION below and research/select.py).
"""

import sys
import time
from pathlib import Path

import pandas as pd

from research.data import load_panel
from research.evaluate import score, walk_forward
from research.lstm import lstm_walk_forward
from research.panel import BASE9, FULL, GAP_FEATURES, LAGS, TARGETS, build_panel
from research.universe import EXPLORATION_END, VALIDATION_YEARS

OUT = Path("results/research/validation.csv")

FEATURE_SETS = {"base9": BASE9, "lags": LAGS, "full": FULL}
LSTM_TARGETS = ["next_day_up", "beats_median"]

# Fixed in advance: a candidate goes to the holdout only if its validation
# edge has a t-statistic of at least 3 (roughly what is needed for 1-in-20
# confidence after trying ~60 candidates), best five at most, one per target.
SELECTION = {"min_t": 3.0, "max_picks": 5}


def candidates():
    for target in TARGETS:
        extra = GAP_FEATURES if target == "intraday_up_at_open" else []
        for set_name, cols in FEATURE_SETS.items():
            for model in ["logit", "hgb"]:
                yield target, set_name, model, cols + extra
    for target in LSTM_TARGETS:
        yield target, "returns_60d", "lstm", None


def run(years=VALIDATION_YEARS, end=EXPLORATION_END, out=OUT, only=None):
    wide = load_panel(end=end)
    panel = build_panel(wide)
    print(f"panel: {len(panel):,} rows, {panel['Ticker'].nunique()} stocks, "
          f"{panel['Date'].min().date()} to {panel['Date'].max().date()}", flush=True)

    rows = []
    for target, set_name, model, cols in candidates():
        if only is not None and (target, set_name, model) not in only:
            continue
        started = time.time()
        if model == "lstm":
            pred = lstm_walk_forward(wide, panel, target, years)
        else:
            pred = walk_forward(panel, target, cols, model, years)
        result = {"target": target, "features": set_name, "model": model, **score(pred, TARGETS[target][2])}
        rows.append(result)
        print(f"{target:22s} {set_name:12s} {model:6s} acc={result['accuracy']:.4f} base={result['baseline']:.4f} "
              f"edge={result['edge']:+.4f} t={result['edge_t']:+.2f} auc={result['auc']:.3f} "
              f"ls={result['ls_bps']:+.1f}bps t={result['ls_t']:+.2f}  ({time.time() - started:.0f}s)", flush=True)

        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run()
    sys.exit(0)
