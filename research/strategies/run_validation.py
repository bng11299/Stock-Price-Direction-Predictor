"""Search 5, validation: score only the strategies discovery froze, once, on 2019-2023.

Prices after 2023-12-31 are never loaded. The script refuses a recipe that is not in
results/strategies/frozen.json and refuses to run a second time.

Bars (PREREG, amendment 3, fixed before this script first ran). A frozen strategy
passes only if all hold:
  1. monthly alpha t >= 2 against its benchmark (SPY, or the survivor portfolio for stocks),
     and it survives Holm's correction across all frozen strategies (one-sided, 5%);
  2. daily alpha t >= 2 against the same benchmark;
  3. alpha t >= 2 against the benchmark and IEF together;
  4. at double cost: alpha >= 2% a year and a higher compound return than the benchmark.
Three control portfolios go through the same scorer; if one would pass bars 1-4 (without
Holm), the bars are reported as broken. Alpha with February-April 2020 removed is reported.
Run:  python -m research.strategies.run_validation
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from research.strategies import engine, stats
from research.strategies.data import VALIDATION_END
from research.strategies.run_discovery import WARMUP, load_period
from research.strategies.spec import COST_BP
from research.strategies.trials import Runner, _is_stock

OUT = Path("results/strategies")
START = "2019-01-01"
T_BAR = 2.0
MIN_ALPHA = 0.02
CONTROLS = {
    "50% SPY + 50% cash, daily": ({"SPY": 0.5}, "day"),
    "AGG": ({"AGG": 1.0}, "month"),
    "60/40 SPY/IEF, monthly": ({"SPY": 0.6, "IEF": 0.4}, "month"),
}


def bench_for(runner, recipe):
    return runner.ew if recipe is not None and _is_stock(runner, recipe) else runner.spy


def judge(runner, daily, bench, start, end):
    r = daily.loc[start:end]
    s = stats.score(r, runner.cash, bench)
    a_d, t_d = stats.alpha_daily(r, runner.cash, bench)
    ief = runner.etfs["Close"]["IEF"].pct_change(fill_method=None).fillna(0.0)
    a_2, t_2 = stats.alpha_two_factor(r, runner.cash, bench, ief)
    covid = r[~((r.index >= "2020-02-01") & (r.index <= "2020-04-30"))]
    s_ex = stats.score(covid, runner.cash, bench)
    bench_cagr = float((1 + bench.reindex(r.index).fillna(0)).prod() ** (12 / s["n_months"]) - 1)
    return {**s, "alpha_daily": a_d, "alpha_t_daily": t_d, "alpha_spy_ief": a_2, "alpha_t_spy_ief": t_2,
            "alpha_t_ex_covid": s_ex.get("alpha_t"), "bench_cagr": bench_cagr}


def control_returns(runner, mix, schedule):
    close = runner.etfs["Close"]
    idx = close.index[close.index >= runner.warmup]
    days = idx if schedule == "day" else pd.DatetimeIndex(
        pd.Series(idx, index=idx).groupby([idx.year, idx.month]).max().to_numpy())
    targets = pd.DataFrame([mix] * len(days), index=days)
    out = engine.backtest(targets, runner.etfs, runner.cash, COST_BP["etf"], lag=1, at="close")
    return out["ret"].reindex(runner.cash.index).fillna(runner.cash)


def bars(row):
    return (row["alpha_t"] >= T_BAR and row["alpha_t_daily"] >= T_BAR and row["alpha_t_spy_ief"] >= T_BAR
            and row["alpha_ann_2x"] >= MIN_ALPHA and row["cagr_2x"] > row["bench_cagr"])


def main():
    done = OUT / "validation.csv"
    if done.exists():
        raise SystemExit("validation already ran; its result is in results/strategies/validation.csv")
    frozen = json.loads((OUT / "frozen.json").read_text())["frozen"]
    etfs, stocks, events = load_period(VALIDATION_END)
    assert etfs["Close"].index.max() <= pd.Timestamp(VALIDATION_END)
    assert stocks["Close"].index.max() <= pd.Timestamp(VALIDATION_END)

    runner = Runner(etfs, stocks, events, WARMUP)
    rows = []
    for f in frozen:
        bench = bench_for(runner, f["recipe"])
        rows.append({"trial": f["trial"], "family": f["family"], "stage": f["stage"],
                     "benchmark": "EW143" if bench is runner.ew else "SPY",
                     **judge(runner, runner.returns(f["recipe"]), bench, START, VALIDATION_END)})
    for name, (mix, schedule) in CONTROLS.items():
        rows.append({"trial": 0, "family": "control", "stage": name, "benchmark": "SPY",
                     **judge(runner, control_returns(runner, mix, schedule), runner.spy, START, VALIDATION_END)})
    table = pd.DataFrame(rows)

    for k in COST_BP:  # the same recipes with every cost doubled
        COST_BP[k] *= 2
    runner2 = Runner(etfs, stocks, events, WARMUP)
    twice = []
    for f in frozen:
        twice.append(judge(runner2, runner2.returns(f["recipe"]), bench_for(runner2, f["recipe"]),
                           START, VALIDATION_END))
    for mix, schedule in CONTROLS.values():
        twice.append(judge(runner2, control_returns(runner2, mix, schedule), runner2.spy, START, VALIDATION_END))
    table["alpha_ann_2x"] = [t["alpha_ann"] for t in twice]
    table["cagr_2x"] = [t["cagr"] for t in twice]

    is_frozen = table["family"] != "control"
    p = 1 - st.norm.cdf(table.loc[is_frozen, "alpha_t"].to_numpy())
    table["holm_reject"] = False
    table.loc[is_frozen, "holm_reject"] = stats.holm(p)
    table["meets_bars"] = table.apply(bars, axis=1)
    table["passed"] = table["meets_bars"] & table["holm_reject"] & is_frozen
    broken = bool(table.loc[~is_frozen, "meets_bars"].any())
    table["bars_broken_by_a_control"] = broken

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(done, index=False)
    cols = ["trial", "family", "stage", "benchmark", "alpha_ann", "alpha_t", "alpha_t_daily", "alpha_t_spy_ief",
            "alpha_ann_2x", "cagr_2x", "bench_cagr", "max_dd", "alpha_t_ex_covid", "holm_reject", "passed"]
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(table[cols].to_string())
    print("controls break the bars:", broken)
    print("passed:", int(table["passed"].sum()), "of", int(is_frozen.sum()))
    assert np.isfinite(table.loc[is_frozen, "alpha_t"]).all()


if __name__ == "__main__":
    main()
