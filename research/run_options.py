"""Option experiments: can the predictable part of how far a stock moves be traded?

    python -m research.run_options validation   # straddles expiring by the end of 2023
    python -m research.run_options holdout      # straddles from record days after 2023, scored once

The earlier searches confirmed one thing: how far a stock will move can be
predicted from its past moves. Options are priced on exactly that, so this
search asks whether the prediction knows anything the option price does not,
by enough to pay the gap between the buying and selling price.

Once a month, on the first day the option database has a record, one straddle
per stock is entered at the quoted prices and held until it expires about a
month later. The candidates, the selection rule and the bar were fixed, and
independently reviewed, before any result was seen.

Candidates (5). Three are about money: a monthly return on what is paid or
received for the straddles, at the quoted prices.

  sell_all              sell every straddle at the bid (the reference: is
                        there a reward simply for selling insurance?)
  hv_iv/long_short      buy the fifth of straddles whose stock has lately moved
                        most compared with what its options imply, sell the
                        fifth where it has moved least
  model_iv/long_short   the same with a fitted forecast of next month's
                        movement in place of last month's

Two are about information, with no trade involved. A straddle held to expiry
pays on one final price, which is a very noisy reading of how much a stock
moved, so the money candidates can only detect a large effect. These ask the
underlying question directly:

  hv_iv/info            did the stocks the signal ranked highest go on to move
  model_iv/info         more over the option's life, compared with what their
                        options implied, than the stocks it ranked lowest?

A record day is left out, in either period, if its quotes do not sit tightly
around that day's closing prices: they were then not taken at the close, and
neither the signals nor the payoff would match them.

Selection: a candidate goes to the holdout if its monthly average is positive
with a t-statistic of at least 3 on validation and a bootstrap p-value of at
most 0.01; four at most. The reference always goes, for description only.

Holdout bar: at most five results are scored on option outcomes from 2024
on, which no earlier search looked at. A result counts as confirmed only if
its t-statistic is at least 2.58 with the same sign as in validation AND its
bootstrap p-value is at most 0.01. The second condition is there because
option returns are lopsided and a t-statistic alone is too easily impressed
by them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.data import load_panel
from research.options import (
    MIN_TRADES,
    SAME_SCALE,
    add_outcomes,
    add_signals,
    bootstrap_p,
    monthly_returns,
    monthly_t,
    off_close_days,
    pick_straddles,
)
from research.options_data import load_quotes, load_spot, months, months_on_disk
from research.universe import END, EXPLORATION_END

OUT_DIR = Path("results/research")
VALIDATION_FILE = OUT_DIR / "options_validation.csv"
HOLDOUT_FILE = OUT_DIR / "options_holdout.csv"
MONTHLY_FILE = OUT_DIR / "options_validation_monthly.csv"

REFERENCE = "sell_all"
CANDIDATES = {
    "sell_all": (None, "sell_all"),
    "hv_iv/long_short": ("hv_iv", "long_short"),
    "model_iv/long_short": ("model_iv", "long_short"),
    "hv_iv/info": ("hv_iv", "info"),
    "model_iv/info": ("model_iv", "info"),
}
SELECTION = {"min_t": 3.0, "max_picks": 4}
CONFIRM_T = 2.58
MAX_P = 0.01
MIN_MONTHS = {"validation": 40, "holdout": 24}


def is_confirmed(holdout_t, holdout_p, validation_t):
    """A holdout result counts only if it clears the bar with the sign it had in validation
    and survives the bootstrap check."""
    return bool(abs(holdout_t) >= CONFIRM_T and holdout_t * validation_t > 0 and holdout_p <= MAX_P)


def select(validation):
    """Which candidates go to the holdout: positive, t >= 3 and bootstrap p <= 0.01, best first,
    four at most; plus the reference."""
    passing = validation[(validation["t"] >= SELECTION["min_t"]) & (validation["mean"] > 0) & (validation["p"] <= MAX_P)]
    picks = [{"role": "passed", "id": name}
             for name in passing.sort_values("t", ascending=False)["id"].head(SELECTION["max_picks"])]
    if REFERENCE not in [p["id"] for p in picks]:
        picks.append({"role": "reference", "id": REFERENCE})
    return picks


def load(end):
    """Every usable straddle whose outcome is known by `end`, with prices and quotes cut off there first."""
    limit = pd.Timestamp(end)
    days = load_panel(end=end)["Close"].index           # the trading calendar
    spot = load_spot(end=end)
    quotes = load_quotes(end=end)
    if days.max() > limit or spot.index.max() > limit or quotes["expiration"].max() > limit:
        raise ValueError(f"data from after {end} was loaded")
    close = spot.reindex(days)

    absent_months = sorted(set(months(last=str(limit.date()))) - months_on_disk())
    unpriced = sorted(set(quotes["Ticker"]) - set(close.columns))
    print(f"months with no quotes on disk: {absent_months}; stocks with quotes but no prices: {unpriced}", flush=True)

    trades = add_outcomes(pick_straddles(quotes), close)
    loose = off_close_days(trades)
    print("record days left out because their quotes were not taken at the close: "
          f"{[str(day.date()) for day in loose]}", flush=True)
    trades = trades[~trades["date"].isin(loose)]
    return add_signals(trades.reset_index(drop=True), close)


def check_options_look_real(trades, period):
    """Stop if the option data does not behave like option data.

    The checks on prices and quotes look at every straddle that will be
    scored; the one check that needs an outcome (do options price movement at
    all) looks at the exploration years only.
    """
    scored = trades[trades["date"] <= pd.Timestamp(EXPLORATION_END)] if period == "validation" else \
        trades[trades["date"] > pd.Timestamp(EXPLORATION_END)]
    per_month = scored.groupby("date").size()
    full_months = int((per_month >= MIN_TRADES).sum())

    # 1. The stock price implied by the call and put should match that day's close, and
    #    match it better than the close of the day before (else the dates are off by one).
    same_scale = (scored["scale"] - 1).abs() < SAME_SCALE
    gap_same = float((scored["parity"] / scored["close_at_entry"] - 1).abs()[same_scale].median())
    gap_before = float((scored["parity"] / scored["close_day_before"] - 1).abs()[same_scale].median())
    still_loose = len(off_close_days(scored))
    # 2. A straddle's price should be what its own implied volatility says it is.
    life = scored["days_out"] / 365
    level = float((scored["mid"] / (0.798 * scored["iv"] * np.sqrt(life) * scored["base"])).median())
    # 3. The gap between buying and selling price should be a plausible share of the price.
    spread = float(scored["spread"].median())
    # 4. Options should price movement: stocks with higher implied volatility should go on to move more.
    past = trades[trades["settle"] <= pd.Timestamp(EXPLORATION_END)].dropna(subset=["life_var"])
    link = past.groupby("date").apply(
        lambda day: day["iv"].corr(np.sqrt(day["life_var"]), method="spearman") if len(day) >= MIN_TRADES else np.nan,
        include_groups=False)
    link = float(link.median())

    print(f"options ({period}): {len(scored)} straddles in {full_months} months with at least {MIN_TRADES}; "
          f"{int((~same_scale).sum())} are on stocks that have split since; the price implied by the quotes is "
          f"{gap_same:.2%} from that day's close and {gap_before:.2%} from the close before; a straddle costs "
          f"{level:.2f} times what its implied volatility says; its buying price is typically {spread:.1%} above "
          f"its selling price; implied volatility ranks stocks' later movement with a correlation of {link:.2f}",
          flush=True)
    if full_months < MIN_MONTHS[period]:
        raise ValueError(f"only {full_months} months have enough straddles")
    if not gap_same < 0.01:
        raise ValueError("the option quotes do not line up with the closing prices of the same day")
    if not gap_same < gap_before:
        raise ValueError("the option quotes line up better with the day before: the dates are off by one")
    if still_loose:
        raise ValueError("a record day whose quotes were not taken at the close was not left out")
    if not 0.85 <= level <= 1.15:
        raise ValueError(f"straddles cost {level:.2f} times what their implied volatility says, which is not plausible")
    if not 0.002 <= spread <= 0.3:
        raise ValueError(f"a typical bid-ask gap of {spread:.1%} is not plausible")
    if not link >= 0.3:
        raise ValueError("implied volatility does not rank stocks by how much they went on to move")


def monthly(trades):
    """Month-by-month figure for every candidate, plus the at-midpoint and one-sided versions for description."""
    out = {}
    plain = monthly_returns(trades)
    out["sell_all"], out["mid_all"] = plain["sell_all"], plain["mid_all"]
    for signal in ("hv_iv", "model_iv"):
        ranked = monthly_returns(trades, signal)
        for column in ("long_short", "info", "short_leg", "long_leg", "long_short_mid"):
            out[f"{signal}/{column}"] = ranked[column]
    return pd.DataFrame(out)


def summarise(table):
    rows = []
    for name in CANDIDATES:
        mean, t, n = monthly_t(table[name])
        rows.append({"id": name, "months": n, "mean": mean, "t": t, "p": bootstrap_p(table[name]),
                     "share_positive": float((table[name].dropna() > 0).mean())})
    return pd.DataFrame(rows)


def show(row, extra=""):
    print(f"{row['id']:22s} months={int(row['months']):3d} mean={row['mean']:+.4f} t={row['t']:+.2f} "
          f"p={row['p']:.3f} positive in {row['share_positive']:.0%} of months{extra}", flush=True)


def run_validation():
    trades = load(EXPLORATION_END)
    check_options_look_real(trades, "validation")
    table = monthly(trades)
    validation = summarise(table)
    for _, row in validation.iterrows():
        show(row)
    for name in ("mid_all", "hv_iv/long_short_mid", "model_iv/long_short_mid"):
        mean, t, n = monthly_t(table[name])
        print(f"  (no trading cost) {name:24s} months={n:3d} mean={mean:+.4f} t={t:+.2f}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validation.to_csv(VALIDATION_FILE, index=False)
    table.to_csv(MONTHLY_FILE, index_label="date")
    print("\ngoing to the holdout:", flush=True)
    for pick in select(validation):
        print(f"  {pick['role']:9s} {pick['id']}", flush=True)
    return validation


def run_holdout():
    if not VALIDATION_FILE.exists():
        raise ValueError("run the validation first: python -m research.run_options validation")
    validation = pd.read_csv(VALIDATION_FILE)
    if sorted(validation["id"]) != sorted(CANDIDATES) or not {"mean", "t", "p"} <= set(validation.columns):
        raise ValueError(f"{VALIDATION_FILE} does not hold this run's candidates; run the validation again")
    picks = select(validation)
    if len(picks) > SELECTION["max_picks"] + 1:
        raise ValueError("more candidates were selected than the holdout bar allows for")

    trades = load(END)
    check_options_look_real(trades, "holdout")
    fresh = trades[trades["date"] > pd.Timestamp(EXPLORATION_END)]

    # Claim the one look before anything is scored, so a run that dies half-way cannot be repeated.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with open(HOLDOUT_FILE, "x", encoding="utf-8") as claim:
            claim.write("scoring started; if this is all the file holds, the run did not finish\n")
    except FileExistsError:
        raise ValueError(f"the holdout has already been scored; delete {HOLDOUT_FILE} to score it again") from None

    scores = summarise(monthly(fresh)).set_index("id")
    before = validation.set_index("id")
    rows = []
    for pick in picks:
        row = scores.loc[pick["id"]]
        validation_t = float(before.loc[pick["id"], "t"])
        # The reference never passed a bar, so it is reported and nothing more is claimed for it.
        verdict = is_confirmed(float(row["t"]), float(row["p"]), validation_t) if pick["role"] == "passed" else "reference"
        rows.append({"role": pick["role"], "id": pick["id"], **row.to_dict(), "validation_t": validation_t,
                     "confirmed": verdict})
        show({"id": pick["id"], **row.to_dict()}, f"  validation t={validation_t:+.2f}  confirmed={verdict}")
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
        raise SystemExit("usage: python -m research.run_options validation|holdout")
