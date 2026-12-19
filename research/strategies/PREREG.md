# Search 5: published strategies and their combinations, pre-registration

Written 2026-12-19, before any strategy in this folder was scored on real prices.

## Question

Do strategies published on strategy websites, papers and practitioner blogs, and
combinations of them, beat holding SPY by enough to be worth trading in a small
account, once trading costs are paid and the number of configurations tried is
counted?

## Sources

Four scouts (Haiku subagents) read strategy websites and wrote rule specs:
tactical asset allocation (Allocate Smartly, Faber, Antonacci, Keller), price-only equity
anomalies (Quantpedia, Alpha Architect, CXO), practitioner rules (Connors,
Quantified Strategies, QuantConnect, calendar effects) and institutional research
(AQR, Newfound, Man). Each strategy is first run with **the parameters its source
published**. Where a source left a choice open, the choice is recorded in the
catalog before it is scored.

## Data and periods

- Daily adjusted prices for 25 ETFs, `^VIX` and the 13-week T-bill yield (`^IRX`), and for
  the 143-stock survivor universe. Cash earns the T-bill yield known the day before.
- **Discovery:** months July 2008 to December 2018 (126 months). This is the only period
  used to choose anything. The discovery script loads prices only up to 2018-12-31.
- **Validation:** 2019 to 2023 (60 months). It runs once, and only for strategies written
  to `results/strategies/frozen.json` at the end of discovery. The script refuses
  anything not in that file and refuses a second run.
- **Holdout:** January 2024 to October 2026 (34 months), for at most three finalists
  named in advance. These years have been looked at in earlier searches for *other*
  signals, and broad market moves in them are known, so the holdout is weaker than in
  searches 1–4. Months after October 2026 are fully unseen and will be the forward test.

## Execution and costs

- Monthly and weekly strategies decide at a close and trade at the **next day's close**.
- Daily rules decide at a close and trade at the **next day's open**. Rules whose sources
  trade at the signal close are run this way too: that is what a person who sees the
  close can do.
- Costs: **5 bp** per unit of value traded for ETFs, **10 bp** for single stocks. Every
  passing strategy is re-run at double cost.
- Long-only, no leverage (sum of weights ≤ 1), except the cross-sectional stock books,
  which are long-short and zero net invested.

## What counts as a trial

Every configuration scored in discovery is appended to `results/strategies/ledger.csv`,
including:
1. each strategy at its published parameters;
2. each permutation of its parameters (a small grid around the published values);
3. combinations: equal-weight pairs of all published-parameter strategies; equal- and
   inverse-volatility-weight triples of the 12 best by discovery appraisal ratio; each
   strategy with an SPY 200-day trend filter on top; each strategy scaled to 10% annual
   volatility; and each strategy's own parameter grid averaged into one ensemble.

## Score

The monthly **appraisal ratio**: alpha against SPY (excess returns over T-bills,
regressed on SPY's excess return) divided by the residual standard deviation. The
alpha t-statistic uses Newey-West with 3 lags.

## Bars

- **Discovery:** deflated Sharpe probability ≥ 0.95, computed on the appraisal ratio
  against the best ratio expected by luck among all trials (raw count, and separately the
  effective count from principal components of trial returns). At most 10 strategies are
  frozen: those passing the bar, then the best of each family by deflated probability,
  until 10. Ranking and the bar use the **effective** count (the raw count is reported);
  this was settled before the first discovery run.
- Combinations are made on the parts' daily returns after costs. Regime, volatility and
  blend weights are set at month ends from earlier data and apply from the next day.
- **Validation:** alpha > 0 with t ≥ 2.0, still positive at double cost.
- **Holdout:** a strategy is confirmed only if alpha t ≥ 2.58 (the bar of searches 1–4).
  With 34 months, a smaller t is reported but does not count.

## Amendments after the first discovery run (2026-12-19)

The first run (kept in `results/strategies/run1/`) had 2,356 trials, 26 effective, and
none passed the bar (best deflated probability 0.949). Two faults were found in it, and
discovery was run once more with both fixed. The bars and freezing rule did not change.

1. **Bug:** eight earnings-based trials crashed. Earnings filings of the old General Motors
   were matched to the ticker GM, whose prices start in November 2010. The earnings books
   now skip any stock without a price on the decision day (test added).
2. **Survivorship control:** every top combination contained long-only low-volatility
   stocks, whose alpha against SPY (5.8% a year) is about the premium that equal-weighting
   today's survivors earns for free (5.4% a year, measured in the 2026-12-17 triage).
   Validation cannot remove that, because the survivor list flatters every year up to
   2026. So any trial that holds stocks is now scored against an **equal-weight portfolio
   of the same 143 stocks**, rebalanced daily at no cost. Its alpha against SPY is still
   recorded (`spy_*` columns). ETF-only trials keep SPY. This change can only make
   passing harder.

## Amendment 3, after two Opus reviews and before validation (2026-12-19)

The second discovery run (2,469 trials, 28 effective) froze 8 strategies, one per family;
none passed the bar (best 0.944). A code audit rebuilt every trial exactly and found no
look-ahead. A statistics review found that the score rewards tiny leftover volatility:
50% SPY + 50% cash, rebalanced daily, outscores every trial on 0.3% a year of alpha. It
also found that monthly regressions miss most of the market exposure of rules that switch
in and out within a month. The validation bars are therefore tightened. Every change only
makes passing harder. A frozen strategy now passes only if:

1. monthly alpha t ≥ 2 against its benchmark, surviving Holm's correction across the 8
   (one-sided, 5%);
2. alpha t ≥ 2 on **daily** returns (Newey-West, 5 lags);
3. alpha t ≥ 2 against the benchmark **and IEF together**, so holding bonds is not alpha;
4. at double cost, alpha ≥ **2% a year** and a compound return above the benchmark's.

Three controls go through the same scorer: 50% SPY + 50% cash rebalanced daily, AGG, and
60/40 SPY/IEF. If any meets bars 1–4 (without Holm), the bars are reported as broken.
Alpha with February–April 2020 removed is reported too.

Noted, not changed (changing them after seeing results would itself be a choice made on
outcomes):
- The deflated probability depends on two settings that pull in opposite directions. The
  effective count falls as combinations are added: base trials alone give 43, and at 43 the
  top trial scores 0.893. The luck variance is taken across all trials (0.0154), about twice
  pure sampling noise (0.008); noise alone would give the top trial 0.997. Its near-pass also
  rests on skew from turn-of-month days in October–November 2008.
- The triples were built from the 12 best parts by discovery score, so they were selected on
  the outcome.
- The engine restarts a long-short book that loses more than 100% in a day, instead of
  ending it. This affects losing trials only.
- Pre-holiday dates come from gaps in the price calendar, so two unplanned closures
  (Hurricane Sandy 2012, the Bush funeral 2018) were known a few days early. Both made the
  rule look worse.
- Blends rebalance daily at no cost; short sales earn full T-bill interest with no borrow fee.
- Only 8 strategies were frozen: there are 8 families and none passed the bar.

## Expected outcome

Most published strategies were found in-sample, many in small stocks or before
2008, and a large share are known to have decayed. The prior is that nothing clears
the deflated bar and survives validation. Many tactical allocation strategies should
show lower drawdowns than SPY with alpha near zero: a smoother ride, not extra return.

## Paying for tokens

$50 a month is $600 a year. Extra return over SPY needed per account size:
$30k at 2% a year, $60k at 1%, $120k at 0.5%. This is research, not investment advice.
