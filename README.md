# Stock-Price-Direction-Predictor

Can a model trained on a stock's past prices and volume predict whether it closes
higher or lower tomorrow? This project tests four models on ten large US stocks,
2010–2023.

**Short answer: no.** On days the models had never seen, none of them does better
on average than always guessing whichever direction was more common in the past.

## Results

Accuracy on the last 20% of trading days (700 days per stock), which no model saw
during training. *Baseline* is the score from always predicting whichever direction
was more common in the training period ("up" for every stock here except XOM).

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

With 700 test days, a coin flip scores between 0.463 and 0.537 about 95% of the
time. Of the 40 model scores above, 38 fall inside that range and two fall outside
(one high, one low), which is what 40 coin flips would be expected to produce. The
baseline averages 0.519 because these stocks rose on slightly more than half of all
days.

Prices come from Yahoo Finance and are adjusted for splits and dividends. Yahoo
revises adjusted prices over time, so a fresh download can shift these numbers in
the third decimal place.

## Does any variation work?

A follow-up search tried 56 variations on 143 stocks: other definitions of
direction (beating the market, overnight, intraday, 5- and 20-day), 83 features,
and pooled models, with 2024–October 2026 held back and scored once at the end.
The best candidate looked real for five years (51.1% against a 50.4% baseline) and
then scored level with the baseline on the held-back years. No direction target
held up. The only thing that did was predicting whether tomorrow's move will be
larger than usual, which says nothing about its direction.

A second search added earnings announcement dates from SEC filings, the first
input that is not a price. It asked whether a stock keeps moving the way it moved
on its earnings day. Eighteen variations were tried and none held up. The drift
shows in the older data (about +0.14% the next day in 2006–2009) and shrinks
steadily to an amount that cannot be told from zero by 2019–2023.

A third search scored the tone of 407,000 news headlines and asked whether
stocks with more positive headlines do better in the next session. The plain
rule was right slightly more often than not in both periods it was scored on
(50.5% and 50.7%), which is under the bar set for it beforehand, and worth about
0.01% per trade before costs of several times that.

A fourth search used real option quotes to ask whether the one predictable
thing, how far a stock will move, can be traded. It cannot. Option prices
already contained that prediction, and the gap between buying and selling
prices (about 10% of an option's price) made every strategy lose money.

None of this is a basis for trading: no direction was confirmed, the size of the
move is already priced in, and the largest unconfirmed effects are about the size
of what it costs to trade them.

Details and numbers are in [research/README.md](research/README.md).

## Run it

Tested on Python 3.13, Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

The first run downloads prices into `data/raw/`; later runs reuse them and work
offline. Results are written to `results/metrics/all_results.csv`.

```powershell
.\.venv\Scripts\python.exe main.py --tickers AAPL MSFT --epochs 5   # a subset, faster
.\.venv\Scripts\python.exe main.py --refresh                        # re-download prices
```

## How it works

1. **Data** (`src/data_loader.py`): daily prices per ticker, validated and cached.
2. **Features** (`src/features.py`): nine signals computed from each day's closing
   price and volume and the days before it: one-day return, 3- and 10-day momentum,
   RSI, distance from the 10-day average, position in the 10-day range, short- vs
   long-term volatility, and volume relative to its 10-day average.
3. **Target**: 1 if the next day's close is higher than today's, otherwise 0.
4. **Models** (`src/model.py`): logistic regression, scikit-learn histogram gradient
   boosting, XGBoost, and an LSTM that reads the last five days of features.
5. **Scoring**: each model is trained on the first 80% of days and scored on the
   last 20%. The split is by date, never shuffled, so a model is always tested on
   days that come after everything it learned from.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest              # offline, ~10 seconds (longer the first time)
.\.venv\Scripts\python.exe -m pytest -m network   # also checks a real download
```

The tests check, among other things, that no feature changes when future prices are
altered, that every model scores near 50% on pure noise (a model scored on its own
training rows would not), and that ticker symbols and dates are rejected unless they
are well-formed, before any network request or file is made.

## Limits

- Ten hand-picked large companies that all survived to 2023; nothing here says how
  the models would do on stocks that failed or were delisted.
- Daily closing prices and volume only. No news, fundamentals, or intraday data.
- Accuracy only. Trading costs and position sizing are not modelled, and nothing in
  this repository is investment advice.
