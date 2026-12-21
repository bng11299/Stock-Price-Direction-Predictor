# Stock-Price-Direction-Predictor

Can anything predict whether a large US stock will beat the others, well enough to
trade on? This repository runs six searches for such a signal. The first four each
add a different kind of information: past prices, earnings announcements, news
headlines and option prices. The fifth tests 56 strategies published on strategy
websites and in papers, and 2,469 combinations and variants of them. The sixth asks
whether the price model becomes credible once days with news are filtered out. Each search fixed its candidates and pass mark in code
before seeing any result, and scored them once on data it had not looked at.

**All six came back null.** The best candidates looked real on the years they
were chosen on and failed on the years that came after. The one thing that could
be predicted, how far a stock will move but not which way, is already in option
prices.

A null result is only worth something if the search could have found a real
signal and would not have invented a false one. Most of the code here exists to
show that it could and would not: see [How the searches were guarded](#how-the-searches-were-guarded).

## The six searches

143 large US companies, 2005 to October 2026. Candidates were compared on
2019–2023 (*validation*) and the survivors scored once on 2024–October 2026 (the
*holdout*), unless noted: the headline data ends in November 2023, so search 3
compared on 2019–2021 and tested on 2022–November 2023. *t* is how many standard errors a result lies from zero;
the bar on the holdout was 2.58 or higher, raised as more results were scored on it.

| # | Information added | Best candidate | Validation | Out of sample | Result |
|---|---|---|---|---|---|
| 1 | Prices and volume: 56 candidates (9 targets, 3 feature sets, logistic, boosting, LSTM) | Beats the day's median stock | +0.76 points accuracy, t = 4.1 | +0.02 points, t = 0.1 | Null |
| 2 | Earnings announcement times from SEC filings: 18 candidates | Daily model with earnings inputs | +0.78 points, t = 4.3 | +0.18 points, t = 0.8 | Null |
| 3 | Tone of 407,177 news headlines (FinBERT): 13 candidates | More positive news than the median stock | +0.88 points, t = 2.5 | +0.68 points, t = 2.2 (2022–Nov 2023) | Null, below the bar |
| 4 | Real option quotes at bid and ask, 90 months: 5 candidates | Sell every straddle (reference) | −10.0% of premium a month, t = −1.9 | −7.7% a month, t = −1.9 | Null, and loses money |
| 5 | Published strategies (allocation, anomalies, Connors-style, calendar, trend) and combinations: 2,469 trials | Turn of month + Parity + RSI(2)/VIX triple | Alpha −0.4% a year, t = −0.2 (2019–23) | Not run (failed validation) | Null |
| 6 | News as a filter on search 1's model (headlines, earnings days, tone): 6 candidates | Skip days with known news or earnings (reference) | Lift +0.21 points, t = 0.7 (2019–21) | Lift −0.25 points, t = −0.4 (2022–Nov 2023) | Null |

What each one showed:

1. **Prices.** The best of 56 candidates was right 51.1% of the time against a
   50.4% baseline, positive in every validation year, and then scored 50.4% against
   50.4% on the holdout. That is what the best of many tries usually does. The
   only thing that held up was whether tomorrow's move will be *larger than
   usual* (+6.9 points, then +4.9, t = 5.7), which says nothing about direction.
2. **Earnings.** The textbook idea, that a stock keeps drifting the way it moved
   on its earnings day, was there in 2006–2009 (+14 bp the next day, t = 2.7) and
   faded to +5 bp (t = 1.3) by 2019–2023. Prices now take the news in on the day.
3. **Headlines.** The plain rule was right slightly more often than not in both
   periods, never by enough to pass, and worth about 1 bp a trade before costs of
   several times that.
4. **Options.** Neither volatility forecast knew anything the option prices did
   not (information t = −0.9 and −1.3). The gap between buying and selling a
   straddle was about 10% of its price, and every strategy lost roughly that.
5. **Published strategies.** Four scouting models read strategy sites and papers;
   56 strategies ran at their published settings, with parameter variants, pairs,
   triples, trend filters and volatility targets. Discovery ran on 2008–2018, a
   different split from searches 1–4. Nothing cleared the bar after counting the
   trials. The eight frozen for 2019–2023 all failed, with alpha between −2.5% and
   +7.8% a year and none above t = 2.05. Several were reproducing the authors' own
   backtest years and one crash. [research/strategies/RESULTS.md](research/strategies/RESULTS.md).
6. **News as a filter.** The idea: news makes a price-based prediction less credible,
   so skip news days or switch to headline tone on them. The price model was about as
   accurate on news days as on quiet ones (difference t = 0.09, then −0.79). Skipping
   them added nothing, and switching to tone made it worse.
   [research/NEWS_FILTER.md](research/NEWS_FILTER.md).

Taken at face value anyway, the largest unconfirmed edges were 1 to 8 bp a day
before costs, against an estimated 2.4 to 12 bp a day to trade them. Nothing here
is a basis for trading, and none of it is investment advice.

Full method, numbers and limits for each search: [research/README.md](research/README.md).

## How the searches were guarded

- **Fixed before looking.** Each search's candidates, the rule for which go
  forward, and the pass marks were written in code before any result was seen;
  from the second search on, they were also reviewed independently first. In the
  first search, two holdout candidates were added after the validation results but
  before any holdout data was loaded. The validation bar was 3 because many
  candidates were tried; the holdout bar was raised each time another result was
  scored on it.
- **Holdout cut at load time and scored once.** Holdout prices were removed when
  the data was loaded, for the whole search. From the second search on, the
  scoring scripts refuse to score the holdout a second time.
- **No look-ahead.** Tests alter future prices and check that no feature changes;
  check that training answers never reach into the year being predicted; and spy
  on model fitting to confirm it sees training rows only.
- **A fake market.** The models and rules of every search are run on random data
  where no signal exists by construction, and must find nothing there.
- **Checks that the data is what it claims.** Stocks moved 1.96 times their usual
  amount on the recorded earnings days, against 0.53 on ordinary days. About
  6,000 headlines that state their own date matched it through November 2023
  (December 2023 did not, and was dropped). A checksum caught a
  resumed download that had silently lost 75,688 headlines. Option quotes implied
  each day's closing price to within 0.20%.
- **Tests that are tested.** 944 automated tests (504 for searches 1–4). During development, bugs were
  injected deliberately to confirm the tests catch them; all 73 were caught.

## Where it started

The repository began with a narrower question: can a model trained on one stock's
past prices and volume predict whether it closes higher tomorrow? Four models on
ten stocks, 2010–2023, each scored on its last 700 trading days:

| Ticker | Baseline | Logistic | Boosting | XGBoost | LSTM |
|--------|---------:|---------:|---------:|--------:|-----:|
| AAPL | 0.527 | 0.504 | 0.526 | 0.516 | 0.523 |
| MSFT | 0.514 | 0.493 | 0.480 | 0.529 | 0.494 |
| XOM  | 0.467 | 0.519 | 0.510 | 0.503 | 0.499 |
| JPM  | 0.510 | 0.509 | 0.493 | 0.454 | 0.466 |
| UNH  | 0.537 | 0.530 | 0.491 | 0.517 | 0.524 |
| WMT  | 0.543 | 0.531 | 0.557 | 0.511 | 0.523 |
| CAT  | 0.520 | 0.487 | 0.511 | 0.507 | 0.480 |
| KO   | 0.543 | 0.509 | 0.507 | 0.500 | 0.511 |
| BA   | 0.500 | 0.493 | 0.521 | 0.470 | 0.503 |
| NVDA | 0.531 | 0.497 | 0.493 | 0.480 | 0.480 |
| **Mean** | **0.519** | **0.507** | **0.509** | **0.499** | **0.500** |

*Baseline* always predicts the direction that was more common in training. With
700 test days a coin flip lands between 0.463 and 0.537 about 95% of the time; 38
of the 40 model scores do, which is what 40 coin flips would produce. That result
is what prompted the wider searches above.

The models use nine features from each day's price and volume (returns, momentum,
RSI, range position, volatility, relative volume), are trained on the first 80% of
days and scored on the last 20%, split by date and never shuffled. Prices are
Yahoo Finance, adjusted for splits and dividends; Yahoo revises these over time,
so a fresh download can shift the numbers in the third decimal.

## Repository

| Path | What it is |
|---|---|
| `main.py`, `src/` | The original ten-stock experiment |
| `research/` | Searches 1–4 ([research/README.md](research/README.md)) and search 6 ([NEWS_FILTER.md](research/NEWS_FILTER.md)) |
| `research/strategies/` | Search 5: [PREREG.md](research/strategies/PREREG.md), [RESULTS.md](research/strategies/RESULTS.md), the strategy catalogs and harness |
| `results/strategies/` | Search 5 trial ledger, frozen list, validation and holdout tables |
| `results/metrics/`, `results/research/` | Summary results (raw data is downloaded, not stored) |
| `tests/` | The test suite |

## Run it

Tested on Python 3.13, Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The first run downloads prices into `data/raw/`; later runs work offline. Results go
to `results/metrics/all_results.csv`.

```powershell
.\.venv\Scripts\python.exe main.py --tickers AAPL MSFT --epochs 5   # a subset, faster
.\.venv\Scripts\python.exe main.py --refresh                        # re-download prices
```

Tests:

```powershell
.\.venv\Scripts\python.exe -m pytest              # offline, about 2 minutes
.\.venv\Scripts\python.exe -m pytest -m network   # also checks real downloads
```

Commands to reproduce each search, and the data each one downloads, are in
[research/README.md](research/README.md#reproduce).

## Limits

- **Survivors only.** The stocks are companies that were large when the list was
  written, so all of them survived. That lifts how often they went up, and every
  model is compared against that same lifted baseline.
- **The holdout has been used.** Several results have now been scored on
  2024–October 2026, so only data after October 2026 is fully unseen.
- **Large stocks only.** Published effects of this kind are usually strongest in
  small, illiquid stocks, which are not tested here.
- **Trading costs are estimates** for the stock searches; only the options search
  measured them, from quoted prices.
- Nothing in this repository is investment advice.
