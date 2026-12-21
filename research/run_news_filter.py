"""Search 6 runner: news as a credibility filter (research/NEWS_FILTER.md).

    python -m research.run_news_filter choose    # 2019-2021, prices and news cut at 2021-12-31
    python -m research.run_news_filter test      # 2022 - 2023-11-28, once
    python -m research.run_news_filter holdout   # 2024 - Oct 2026, C3 only, once, only if C3 passed the test
"""

import json
import sys
from pathlib import Path

import pandas as pd

from research import news_filter as nf
from research.data import load_panel
from research.earnings import assign_reaction_days, load_events
from research.evaluate import walk_forward
from research.panel import BASE9, FULL, build_panel
from research.universe import CONTEXT

OUT = Path("results/research")
CHOOSE_FILE, TEST_FILE, HOLDOUT_FILE = (OUT / f"news_filter_{s}.csv" for s in ("choose", "test", "holdout"))
PICKS_FILE = OUT / "news_filter_picks.json"
CHOOSE_T, CONFIRM_T, MAX_PICKS, REFERENCE = 3.0, 2.58, 3, "C2"
STAGES = {
    "choose": {"years": [2019, 2020, 2021], "end": "2021-12-31"},
    "test": {"years": [2022, 2023], "end": "2023-11-30"},
    "holdout": {"years": [2024, 2025, 2026], "end": None},
}


def predictions(stage):
    cfg = STAGES[stage]
    wide = load_panel(end=cfg["end"])
    if cfg["end"] is not None and wide["Close"].index.max() > pd.Timestamp(cfg["end"]):
        raise ValueError("prices past the stage end were loaded")
    panel = build_panel(wide)
    xs = walk_forward(panel, "beats_median", FULL, "hgb", cfg["years"])
    up = walk_forward(panel, "next_day_up", BASE9, "logit", cfg["years"]) if stage != "holdout" else None
    return wide, xs, up


def news_inputs(wide, end):
    """has_news and tone frames (search 3's loader, same cut) and the earnings frame."""
    from research.run_news import load as load_news

    _, frames, _ = load_news(end)
    stocks = [c for c in wide["Close"].columns if c not in CONTEXT]
    has_news = frames["has_news"].reindex(index=wide["Close"].index, columns=stocks).fillna(False)
    tone_x = frames["news_tone_x"].reindex(index=wide["Close"].index, columns=stocks)
    return has_news, tone_x


def earnings_input(wide, end):
    stocks = [c for c in wide["Close"].columns if c not in CONTEXT]
    days = wide["Close"].index
    events = assign_reaction_days(load_events(end=end), days)
    return nf.earnings_frame(events, days, stocks)


def last_scored_day(days):
    return days[-1 - nf.TAIL_DAYS]


def run_stage(stage):
    cfg = STAGES[stage]
    wide, xs, up = predictions(stage)
    days = wide["Close"].index
    earn = earnings_input(wide, cfg["end"])
    if stage == "holdout":
        has_news = pd.DataFrame(False, index=days, columns=earn.columns)
        tone_x = has_news.astype(float) * float("nan")
    else:
        has_news, tone_x = news_inputs(wide, cfg["end"])
    marks = nf.markers(has_news, earn)
    last = last_scored_day(days)
    xs = nf.attach(xs, marks, tone_x, last)
    xs = xs[xs["Date"].dt.year.isin(cfg["years"])]
    rows = []
    if stage == "holdout":
        kept, ref = xs[~xs["earn_known"]], xs
        rows.append({"candidate": "C3", **nf.score_candidate(kept, ref)})
        return pd.DataFrame(rows), None
    up = nf.attach(up, marks, tone_x, last)
    up = up[up["Date"].dt.year.isin(cfg["years"])]
    for name, (kept, ref) in nf.candidates(xs, up).items():
        rows.append({"candidate": name, **nf.score_candidate(kept, ref)})
        fake_kept, fake_ref = nf.shuffle_outcomes(kept), nf.shuffle_outcomes(ref, seed=1)
        rows[-1]["fake_edge_t"] = nf.score_candidate(fake_kept, fake_ref)["edge_t"]
    diag = nf.diagnostic(xs)
    rows.append({"candidate": "C1", "edge": diag["difference"], "edge_t": diag["difference_t"],
                 "n": diag["n"], "kept_share": diag["quiet_share"],
                 "quiet_edge": diag["quiet_edge"], "news_edge": diag["news_edge"]})
    return pd.DataFrame(rows), xs


def pick(table):
    c = table[table["candidate"].isin(["C2", "C3", "C4", "C5", "C6"])]
    passed = c[c["lift_t"] >= CHOOSE_T].sort_values("lift_t", ascending=False)["candidate"].tolist()
    picks = [REFERENCE] + [p for p in passed if p != REFERENCE]
    return picks[:MAX_PICKS]


def claim(path):
    """Create the result file before scoring, so a stage can run only once."""
    with open(path, "x") as fh:
        fh.write("running\n")


def main(stage):
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "choose":
        table, _ = run_stage("choose")
        table.to_csv(CHOOSE_FILE, index=False)
        picks = pick(table)
        PICKS_FILE.write_text(json.dumps({"picks": picks}, indent=1))
    elif stage == "test":
        picks = json.loads(PICKS_FILE.read_text())["picks"]
        claim(TEST_FILE)
        table, _ = run_stage("test")
        table = table[table["candidate"].isin([*picks, "C1"])]
        table["passed"] = ((table["edge_t"] >= CONFIRM_T) & (table["lift_t"] >= CONFIRM_T)
                           & (table["lift_within"] > 0) & (table["candidate"] != "C1"))
        table.to_csv(TEST_FILE, index=False)
    elif stage == "holdout":
        test = pd.read_csv(TEST_FILE)
        if not bool(test.loc[test["candidate"] == "C3", "passed"].any()):
            raise SystemExit("C3 did not pass the test; the holdout is not run (pre-registered)")
        claim(HOLDOUT_FILE)
        table, _ = run_stage("holdout")
        table["passed"] = (table["edge_t"] >= CONFIRM_T) & (table["lift_t"] >= CONFIRM_T)
        table.to_csv(HOLDOUT_FILE, index=False)
    else:
        raise SystemExit(f"unknown stage {stage!r}")
    cols = [c for c in ["candidate", "n", "kept_share", "y_share", "accuracy", "baseline", "edge", "edge_t", "lift",
                        "lift_t", "lift_within", "lift_within_t", "fake_edge_t", "quiet_edge", "news_edge", "passed"] if c in table]
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        print(table[cols].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "choose")
