"""Headline-sentiment experiments.

    python -m research.run_news validation   # 2019 - 2021, compare candidates
    python -m research.run_news test         # 2022 - November 2023, scored once

The headline data (FNSPID) stops in 2023, so this search cannot use the
2024 - Oct 2026 holdout of the earlier searches and does not touch it. Its
own held-back period is 2022 to November 2023: those prices were seen by the
earlier searches, but no news feature was, and every candidate here uses news
only.

The list of candidates, the rule that decides which go to the test period,
and the bar they have to clear there were written, and independently
reviewed, before any result was seen.

Candidates (13), all predicting whether a stock beats the day's median stock:

  rule    Nothing is fitted. Three signals, each over three outcomes.
            tone      the stock's headlines are more positive than the median
                      stock's that day
            strong    the same, only for the most positive and most negative
                      fifth of that day's stocks
            surprise  the stock's headlines are more positive than its own
                      average over the previous 60 days
          Outcomes: the next session from open to close (decided at the open);
          the day after that session; the five days after it.
  model   Logistic regression and gradient boosting fitted on earlier
          stock-days, using seven news features, for the next session and for
          the day after it.

Selection: a candidate passes validation if either of its two measures
(accuracy edge, or return from following it) has a t-statistic of at least 3.
The best passing candidate per (group, outcome) goes to the test period, four
at most, each tested on the measure it passed on. The plain tone rule for the
next session always goes, as the reference.

Test bar: at most five results are scored on the test period, so a result
counts as confirmed only if its t-statistic is at least 2.58 (the 1-in-20
level split across five tests) with the same sign as in validation.
"""

import sys
from pathlib import Path

import pandas as pd

from research.data import load_panel
from research.events import event_score, event_t, event_walk_forward, rule_predictions
from research.news import assign_news_days, load_headlines
from research.news_features import (
    NEWS,
    daily_tone,
    news_frames,
    news_table,
    session_view,
)
from research.run_events import SELECTION, select
from research.sentiment import load_tone
from research.universe import CONTEXT, EXPLORATION_END

OUT_DIR = Path("results/research")
VALIDATION_FILE = OUT_DIR / "news_validation.csv"
TEST_FILE = OUT_DIR / "news_test.csv"

NEWS_FIT_END = "2018-12-31"          # the years no candidate is ever scored on
NEWS_EXPLORATION_END = "2021-12-31"
NEWS_VALIDATION_YEARS = [2019, 2020, 2021]
NEWS_TEST_YEARS = [2022, 2023]
NEWS_TEST_END = EXPLORATION_END  # 2023-12-31: nothing from the 2024 - 2026 holdout is ever loaded here

REFERENCE = "rule/tone/none/session"
CONFIRM_T = 2.58
OUTCOMES = {"session": 1, "k1": 1, "k5": 5}  # name -> horizon in days used for purging and overlap
SIGNALS = {"tone": "news_tone_x", "strong": "news_tone_x", "surprise": "news_tone_surprise"}
MIN_COVERAGE = 0.15
MAX_SAME_SESSION_SHARE = 0.15


def candidates():
    out = []
    for signal in SIGNALS:
        for outcome in OUTCOMES:
            out.append({"group": "rule", "features": signal, "model": "none", "horizon": outcome})
    for outcome in ["session", "k1"]:
        for model in ["logit", "hgb"]:
            out.append({"group": "model", "features": "news", "model": model, "horizon": outcome})
    for c in out:
        c["id"] = f"{c['group']}/{c['features']}/{c['model']}/{c['horizon']}"
    return out


def is_confirmed(test_t, validation_t):
    """A test result counts only if it clears the bar with the sign it had in validation."""
    return bool(abs(test_t) >= CONFIRM_T and test_t * validation_t > 0)


def judge(pick, overall, validation):
    """(validation t, test t, confirmed) for one pick, on the measure it was chosen on and no other."""
    t_before = float(validation.set_index("id").loc[pick["id"], pick["chosen_on"]])
    t_now = float(overall[pick["chosen_on"]])
    return t_before, t_now, is_confirmed(t_now, t_before)


def load(end):
    """Prices and news, all cut off at `end` before anything is computed."""
    wide = load_panel(end=end)
    days = wide["Close"].index
    stocks = [c for c in wide["Close"].columns if c not in CONTEXT]
    headlines = load_headlines(stocks, end=end)
    limit = pd.Timestamp(end).normalize()
    if days.max() > limit or headlines["day"].max() > limit:
        raise ValueError(f"data from after {end} was loaded")

    headlines = assign_news_days(headlines, days)
    # Tones are only read here. Scoring is a separate step, so that a run can
    # never start a long scoring job or overwrite the tone file by accident.
    headlines = headlines.assign(tone=load_tone().reindex(headlines["title"]).to_numpy())
    if headlines["tone"].isna().any():
        raise ValueError(f"{int(headlines['tone'].isna().sum())} headlines have no tone; "
                         "run python -m research.prepare_news score first")
    frames = news_frames(wide, daily_tone(headlines))
    return days, frames, news_table(frames)


def _strong_spread(frames, keep, outcome, days):
    """Average of `outcome` for the most positive fifth minus the most negative fifth, and its t."""
    rank, strong = frames["news_tone_rank"][keep], frames["news_strong"][keep] == 1
    side = (rank > 0.5).astype(float) * 2 - 1
    signed = (side * outcome[keep]).where(strong).stack()
    dates = signed.index.get_level_values(0)
    return 2 * float(signed.mean()) * 1e4, event_t(signed.to_numpy(), dates, days, 5)


def check_news_looks_real(frames, days):
    """Stop if the headlines do not behave like news about these stocks.

    Two facts are checked, neither on a year that any candidate is scored on
    in the test period:

    1. Headlines mostly describe what a stock has just done, so stocks with
       the most positive headlines should have beaten those with the most
       negative ones on the last full day before the headlines are used.
    2. That link should be far weaker with the session the headlines are
       used in. If a share of headlines carried dates earlier than they were
       really written, part of the same-day link would leak into the session
       and show up here as a large effect.
    """
    keep = days <= pd.Timestamp(NEWS_EXPLORATION_END)
    recent = keep & (days >= pd.Timestamp(NEWS_EXPLORATION_END) - pd.DateOffset(years=3))
    coverage = float(frames["has_news"][recent].to_numpy().mean())

    # x_fwd1 on day t-2 is the return of day t-1 against the median.
    before_bps, before_t = _strong_spread(frames, keep, frames["x_fwd1"].shift(2), days)
    fit_years = days <= pd.Timestamp(NEWS_FIT_END)
    fit_before_bps, _ = _strong_spread(frames, fit_years, frames["x_fwd1"].shift(2), days)
    fit_session_bps, _ = _strong_spread(frames, fit_years, frames["x_session"], days)
    share = fit_session_bps / fit_before_bps if fit_before_bps > 0 else float("inf")

    print(f"news: {int(frames['has_news'][keep].to_numpy().sum())} stock-days with headlines through "
          f"{NEWS_EXPLORATION_END}; {coverage:.0%} of stock-days covered in the last three years; on the day before, "
          f"stocks with strongly positive headlines beat strongly negative ones by {before_bps:.0f} bp (t = {before_t:.1f}); "
          f"through {NEWS_FIT_END} the same gap in the session itself is {share:.0%} of that", flush=True)
    if coverage < MIN_COVERAGE:
        raise ValueError(f"only {coverage:.0%} of stock-days have headlines")
    if not (before_bps > 0 and before_t >= 5):
        raise ValueError("headline tone does not line up with the price moves the headlines describe")
    if not share < MAX_SAME_SESSION_SHARE:
        raise ValueError("headline tone lines up with the session it is used in almost as well as with the day "
                         "before; some headlines are probably dated earlier than they were written")


def predict(c, days, table, years):
    horizon = OUTCOMES[c["horizon"]]
    data = session_view(table) if c["horizon"] == "session" else table
    if c["group"] == "rule":
        signal = SIGNALS[c["features"]]
        data = data[data[signal] != 0]  # a stock exactly at the median tone gives no signal either way
        if c["features"] == "strong":
            data = data[data["news_strong"] == 1]
        return rule_predictions(data, horizon, years, days, signal=signal)
    return event_walk_forward(data, horizon, NEWS, c["model"], years, days, signal="news_tone")


def summarise(c, pred, days):
    return event_score(pred, OUTCOMES[c["horizon"]], days)


def show(prefix, c, r):
    print(f"{prefix}{c['id']:30s} n={r['n']:6d} acc={r['accuracy']:.4f} base={r['baseline']:.4f} "
          f"edge={r['edge']:+.4f} t={r['edge_t']:+.2f} ret={r['ret_bps']:+6.1f}bps t={r['ret_t']:+.2f}", flush=True)


def run_validation():
    days, frames, table = load(NEWS_EXPLORATION_END)
    check_news_looks_real(frames, days)

    rows = []
    for c in candidates():
        result = summarise(c, predict(c, days, table, NEWS_VALIDATION_YEARS), days)
        rows.append({**c, **result})
        show("", c, result)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validation = pd.DataFrame(rows)
    validation.to_csv(VALIDATION_FILE, index=False)
    print("\ngoing to the test period:", flush=True)
    for pick in select(validation, REFERENCE):
        print(f"  {pick['role']:9s} {pick['id']}  (tested on {pick['chosen_on']})", flush=True)
    return validation


def run_test():
    if not VALIDATION_FILE.exists():
        raise ValueError("run the validation first: python -m research.run_news validation")
    validation = pd.read_csv(VALIDATION_FILE)
    picks = select(validation, REFERENCE)
    if len(picks) > SELECTION["max_picks"] + 1:
        raise ValueError("more candidates were selected than the test bar allows for")
    by_id = {c["id"]: c for c in candidates()}

    days, frames, table = load(NEWS_TEST_END)
    check_news_looks_real(frames, days)

    # Claim the one look before anything is scored: if the run dies half-way,
    # the file is still there and a second run is refused.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(TEST_FILE, "x", encoding="utf-8") as claim:
            claim.write("scoring started; if this is all the file holds, the run did not finish\n")
    except FileExistsError:
        raise ValueError(f"the test period has already been scored; delete {TEST_FILE} to score it again") from None

    rows = []
    for pick in picks:
        c = by_id[pick["id"]]
        pred = predict(c, days, table, NEWS_TEST_YEARS)
        overall = summarise(c, pred, days)
        t_before, t_now, confirmed = judge(pick, overall, validation)
        common = {**c, "role": pick["role"], "chosen_on": pick["chosen_on"], "validation_t": t_before}
        rows.append({**common, "year": "all", **overall, "confirmed": confirmed})
        for year, part in pred.groupby(pred["Date"].dt.year):
            rows.append({**common, "year": str(year), **summarise(c, part, days), "confirmed": ""})
        show(f"{pick['role']:9s} ", c, overall)
        print(f"          validation t={t_before:+.2f} -> test t={t_now:+.2f}  confirmed={confirmed}", flush=True)

    result = pd.DataFrame(rows)
    result.to_csv(TEST_FILE, index=False)
    return result


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "validation":
        run_validation()
    elif mode == "test":
        run_test()
    else:
        raise SystemExit("usage: python -m research.run_news validation|test")
