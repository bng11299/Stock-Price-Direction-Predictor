# Search 5: published strategies and their combinations — null

Run 2026-12-19. Rules: [PREREG.md](PREREG.md), including three amendments made before
validation. Hashes of the code before each run: `results/strategies/prereg_hashes.txt`.

## What was tried

Four Haiku scouts read strategy websites and papers; two Sonnet models and I turned
their specs into 56 strategies, all tested on synthetic prices for look-ahead before any
real price was scored:

| Family | Strategies | Examples |
|---|---|---|
| Tactical allocation | 18 | HAA, BAA, DAA, VAA, PAA2, GEM, Composite and Accelerating Dual Momentum, Adaptive AA, Faber GTAA, sector rotation |
| Price-only stock anomalies | 14 | 12-1 momentum, frog-in-the-pan, overnight momentum, short-term reversal, seasonality, BAB, low volatility, IVOL, MAX, earnings drift and premium |
| Mean reversion | 8 | Connors RSI(2), Double 7s, cumulative RSI, IBS, Williams %R, Bollinger |
| Calendar | 6 | turn of month (two windows), pre-holiday, sell in May, Halloween, options-expiration week |
| Trend, volatility, breakout | 10 | 200-day and 10-month averages, time-series momentum, a trend ensemble, volatility-managed SPY, VIX rules, 9-day breakout |

Each ran at its published parameters, then with 3–8 nearby parameter sets, then in
equal-weight pairs, equal- and inverse-volatility triples, under a 200-day trend filter,
scaled to 10% volatility, and averaged over its own parameter grid: **2,469 trials** in
discovery (July 2008 – December 2018).

## Results

**Discovery.** 906 of 2,469 trials had alpha t above 2. That says more about the period
than the strategies: in these years plain bonds "beat" SPY on this measure (IEF alpha
t 2.85). After deflating for the number of trials (28 effective), none passed the 0.95 bar;
the best, a turn-of-month + Parity + RSI(2)/VIX triple, reached 0.944 (0.09 against the raw
count). Its score came from holding little stock in late 2008: from July 2009 on it returned
7.3% a year against SPY's 13.4%.

**Validation, 2019–2023, run once on the 8 frozen strategies (best of each family):**

| Frozen strategy | Alpha a year | Alpha t | Return a year | Benchmark return |
|---|---|---|---|---|
| Triple: turn of month, Parity, RSI(2)+VIX | −0.4% | −0.20 | 6.5% | 15.6% |
| VAA-G4 (a parameter variant) | −2.2% | −0.69 | 1.8% | 15.6% |
| Williams %R(2) (variant) | 0.1% | 0.04 | 6.7% | 15.6% |
| Low volatility, scaled to 10% vol | −2.5% | −0.87 | 6.6% | 18.0% (survivors) |
| Volatility-managed QQQ | 6.2% | 2.05 | 14.0% | 15.6% |
| Sell in May under a trend filter | −1.1% | −0.26 | 4.5% | 15.6% |
| Time-series momentum on QQQ | 7.8% | 1.71 | 20.8% | 15.6% |
| 9-day breakout (variant) | 0.2% | 0.06 | 8.9% | 15.6% |

**None passed** (bars: monthly and daily alpha t ≥ 2, Holm across the 8, alpha against
SPY and IEF together, at least 2% a year and above the benchmark at double cost). No
control portfolio met the bars either, so the bars were not broken. The two QQQ strategies
came closest; both are mostly a bet on tech stocks (holding QQQ alone had alpha t 1.94 in
discovery).

**Holdout, January 2024 – October 2026,** for the three best by validation t (labelled "none
passed"): volatility-managed QQQ −2.2% a year (t −0.75), time-series momentum on QQQ
−2.3% (t −0.67, beta 1.32), breakout −0.1% (t −0.03).

## What it means

Published strategies, and the combinations of them tried here, did not beat SPY in a way
that survived new years. The discovery winners were mostly reproducing their own papers
(several were published with backtests covering 2008–2018) and benefiting from one crash.
For a small account none of them would pay $50 a month: alpha near zero after 2018,
lower total returns than SPY, and, for a taxable trader, short-term gains on every trade.

Two lessons about the method, both found by the reviewers rather than planned:
- A ratio of alpha to leftover volatility rewards strategies that barely differ from the
  benchmark: 50% SPY + 50% cash beat every trial on it. Trivial controls belong in the
  scorer from the start.
- An effective trial count from principal components *falls* as combinations of the same
  parts are added (43 for the base trials, 28 with combinations), so it undercorrects a
  combinatorial search.

## Reproduce

```
python -m research.strategies.run_discovery    # refuses if results/strategies/frozen.json exists
python -m research.strategies.run_validation   # refuses a second run
python -m research.strategies.run_holdout      # refuses a second run
```

ETF prices are downloaded on first use (`data/raw/etf_prices.csv.gz`, gitignored). The first
discovery run, before amendments 1–2, is kept in `results/strategies/run1/`.
