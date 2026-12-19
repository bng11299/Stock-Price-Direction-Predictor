"""Search 5, discovery: score every catalog strategy, its parameter grid, and the
pre-registered combinations on July 2008 to December 2018, count every trial, deflate,
and freeze at most ten for validation.

Prices after 2018-12-31 are never loaded. Run:  python -m research.strategies.run_discovery
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.strategies import stats
from research.strategies.data import DISCOVERY_END, EVAL_START, load_etfs, load_stocks
from research.strategies.trials import Runner, key

OUT = Path("results/strategies")
WARMUP = "2007-06-01"
MAX_FROZEN = 10
TOP_FOR_TRIPLES = 12
DSR_BAR = 0.95


def load_period(end):
    from research.earnings import assign_reaction_days, load_events

    etfs = load_etfs(end)
    stocks = load_stocks(end)
    events = assign_reaction_days(load_events(end=end), stocks["Close"].index)[["Ticker", "Date"]]
    return etfs, stocks, events


def base_recipes(runner):
    out = []
    for name, spec in sorted(runner.specs.items()):
        out.append(({"kind": "base", "spec": name, "params": spec.defaults}, spec.family, "published"))
        for g in spec.grid:
            out.append(({"kind": "base", "spec": name, "params": g}, spec.family, "permutation"))
    return out


def score_window(runner, recipe, start, end):
    return runner.score(recipe, start, end)


def run(runner, start=EVAL_START, end=DISCOVERY_END, out_dir=OUT, max_frozen=MAX_FROZEN):
    rows, monthly = [], {}

    def record(recipe, family, stage):
        try:
            s = score_window(runner, recipe, start, end)
        except Exception as exc:  # noqa: BLE001 -- a failing trial is still a trial: log it, count it
            s = {"error": f"{type(exc).__name__}: {exc}"}
        k = key(recipe)
        rows.append({"trial": len(rows) + 1, "family": family, "stage": stage, "recipe": k, **s})
        if "appraisal_m" in s:
            monthly[k] = stats.monthly(runner.returns(recipe).loc[start:end]) - stats.monthly(
                runner.cash.loc[start:end])

    published = []
    for recipe, family, stage in base_recipes(runner):
        record(recipe, family, stage)
        if stage == "published" and "appraisal_m" in rows[-1]:
            published.append((recipe, family, rows[-1]["appraisal_m"]))

    # Combinations, all pre-registered.
    for (a, _, _), (b, _, _) in itertools.combinations(published, 2):
        record({"kind": "blend", "weights": "equal", "parts": [a, b]}, "combo", "pair")
    best = [r for r, _, _ in sorted(published, key=lambda x: -x[2])[:TOP_FOR_TRIPLES]]
    for trio in itertools.combinations(best, 3):
        for w in ("equal", "invvol"):
            record({"kind": "blend", "weights": w, "parts": list(trio)}, "combo", f"triple_{w}")
    for recipe, family, _ in published:
        record({"kind": "regime", "part": recipe}, family, "regime_filter")
        record({"kind": "voltarget", "part": recipe, "target": 0.10}, family, "vol_target")
    for name, spec in sorted(runner.specs.items()):
        parts = [{"kind": "base", "spec": name, "params": p} for p in [spec.defaults, *spec.grid]]
        if len(parts) > 1:
            record({"kind": "blend", "weights": "equal", "parts": parts}, spec.family, "grid_ensemble")

    ledger = pd.DataFrame(rows)
    ok = ledger["appraisal_m"].notna() if "appraisal_m" in ledger else pd.Series(False, index=ledger.index)
    srs = ledger.loc[ok, "appraisal_m"].to_numpy()
    n_raw = len(ledger)
    n_eff = stats.effective_trials(pd.DataFrame(monthly)) if monthly else 0
    for col, n in (("dsr_raw", n_raw), ("dsr_eff", n_eff)):
        ledger[col] = np.nan
        for i in ledger.index[ok]:
            r = ledger.loc[i]
            ledger.loc[i, col], _ = stats.deflated_sharpe(r["appraisal_m"], r["n_months"], r["skew"],
                                                          r["kurt"], srs, n_eff=n)
    frozen = freeze(ledger, max_frozen)
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(out_dir / "ledger.csv", index=False)
    meta = {"period": [start, end], "trials_raw": n_raw, "trials_effective": n_eff,
            "sr0_eff": stats.expected_max_sr(n_eff, np.var(srs, ddof=1)) if len(srs) > 1 else None,
            "frozen": frozen}
    (out_dir / "frozen.json").write_text(json.dumps(meta, indent=1, default=float))
    return ledger, meta


def freeze(ledger, max_frozen):
    """Strategies passing the bar first, then the best of each family, up to max_frozen."""
    good = ledger.dropna(subset=["dsr_eff"]).sort_values("dsr_eff", ascending=False)
    picked = list(good[good["dsr_eff"] >= DSR_BAR].index[:max_frozen])
    for _, grp in good.groupby("family", sort=False):
        if len(picked) >= max_frozen:
            break
        top = grp.index[0]
        if top not in picked:
            picked.append(top)
    picked = sorted(picked, key=lambda i: -good.loc[i, "dsr_eff"])[:max_frozen]
    return [{"trial": int(good.loc[i, "trial"]), "family": good.loc[i, "family"],
             "stage": good.loc[i, "stage"], "dsr_eff": float(good.loc[i, "dsr_eff"]),
             "passed_bar": bool(good.loc[i, "dsr_eff"] >= DSR_BAR),
             "recipe": json.loads(good.loc[i, "recipe"])} for i in picked]


def main():
    if (OUT / "frozen.json").exists():
        raise SystemExit("discovery already ran and froze its list; delete nothing, read results/strategies/")
    etfs, stocks, events = load_period(DISCOVERY_END)
    assert etfs["Close"].index.max() <= pd.Timestamp(DISCOVERY_END)
    assert stocks["Close"].index.max() <= pd.Timestamp(DISCOVERY_END)
    runner = Runner(etfs, stocks, events, WARMUP)
    ledger, meta = run(runner)
    print(f"trials: {meta['trials_raw']} raw, {meta['trials_effective']} effective")
    cols = ["trial", "family", "stage", "alpha_ann", "alpha_t", "appraisal_m", "dsr_eff", "cagr", "max_dd"]
    print(ledger.sort_values("dsr_eff", ascending=False)[cols].head(25).to_string())


if __name__ == "__main__":
    main()
