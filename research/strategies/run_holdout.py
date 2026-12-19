"""Search 5, holdout: at most three finalists, once, on January 2024 to October 2026.

Finalists are the validation passes ranked by validation alpha t (or, if none passed,
the three best by validation alpha t, labelled as such). They are written to
results/strategies/finalists.json before any holdout price is loaded.
Run:  python -m research.strategies.run_holdout
"""

import json
from pathlib import Path

import pandas as pd

from research.strategies.data import HOLDOUT_END
from research.strategies.run_discovery import WARMUP, load_period
from research.strategies.trials import Runner

OUT = Path("results/strategies")
START = "2024-01-01"
CONFIRM_T = 2.58


def pick_finalists(validation, frozen):
    by_trial = {f["trial"]: f for f in frozen}
    passed = validation[validation["passed"]].sort_values("alpha_t", ascending=False)
    label = "validation pass"
    if passed.empty:
        passed = validation.sort_values("alpha_t", ascending=False)
        label = "best by validation t (none passed)"
    return [{**by_trial[int(t)], "why": label} for t in passed["trial"].head(3)]


def main():
    done = OUT / "holdout.csv"
    if done.exists():
        raise SystemExit("holdout already ran; its result is in results/strategies/holdout.csv")
    frozen = json.loads((OUT / "frozen.json").read_text())["frozen"]
    validation = pd.read_csv(OUT / "validation.csv")
    validation = validation[validation["family"] != "control"]
    finalists = pick_finalists(validation, frozen)
    (OUT / "finalists.json").write_text(json.dumps(finalists, indent=1, default=float))

    etfs, stocks, events = load_period(HOLDOUT_END)
    runner = Runner(etfs, stocks, events, WARMUP)
    rows = []
    for f in finalists:
        s = runner.score(f["recipe"], START, HOLDOUT_END)
        rows.append({"trial": f["trial"], "why": f["why"], **s, "confirmed": s.get("alpha_t", 0) >= CONFIRM_T})
    table = pd.DataFrame(rows)
    table.to_csv(done, index=False)
    print(table.to_string())


if __name__ == "__main__":
    main()
