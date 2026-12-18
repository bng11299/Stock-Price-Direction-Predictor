# Research: is there any version of this problem that works?

The main experiment found that four models cannot predict whether one stock closes
up tomorrow. This folder asks a wider question: across different definitions of
"direction", richer inputs, more stocks and more data, does *anything* hold up on
data the search never saw?

**Result: no direction target held up. The size of tomorrow's move did.**

Two further searches added information that does not come from prices:
[earnings announcement dates](#second-search-earnings-announcements) and
[the tone of news headlines](#third-search-headline-sentiment). Nothing was
confirmed in either. The headline rule came closest, and
[its size is far below trading costs](#could-any-of-this-make-money).

A [fourth search](#fourth-search-options) tested whether the predictable size of
the move can be traded through options. It cannot: option prices already
contained the prediction, and trading them cost about 10% of their price.

## Method

- **Stocks:** 143 large US companies in one pooled table, 2005 to October 2026,
  plus SPY, the VIX and long Treasuries (TLT) as market context.
- **Three periods.** Models are fitted on data from 2005 onward. 2019–2023 is the
  *validation* period, used freely to compare ideas. 2024–October 2026 is the
  *holdout*: its prices were cut off at load time during the whole search and were
  scored exactly once, at the end, for a list of candidates fixed beforehand.
- **Walk-forward scoring.** For each test year a model is fitted on every earlier
  day and predicts that year. Training stops as many days before the test year as
  the prediction looks ahead, so no training answer comes from the test year.
- **What was tried (56 candidates):**
  - Nine targets: closes up tomorrow; beats the day's median stock; beats SPY;
    up overnight (close to next open); up intraday, decided at the open with the
    opening gap known; up over 5 days; beats the median over 5 days; up over 20
    days; and, for contrast, whether tomorrow's move is larger than usual.
  - Three input sets: the original nine features; the last 20 daily returns plus
    longer cumulative returns (after Krauss, Do & Huck 2017); and 83 features
    adding open/high/low structure, volatility, streaks, market context, each
    stock's rank among the others that day, and calendar effects.
  - Models: logistic regression, gradient boosting, and an LSTM on 60-day return
    sequences (after Fischer & Krauss 2018).
- **Two measures.** *Edge* is accuracy minus the accuracy of always guessing the
  direction that was more common in training. *Spread* is the average return, in
  basis points (hundredths of a percent) per day, of the tenth of stocks the model
  likes most minus the tenth it likes least, before trading costs.
- **Significance.** Each measure comes with a t-statistic: how many standard errors
  it is from zero, computed on daily averages so that 143 stocks moving together
  count as one observation. About 2 is what chance alone produces one time in
  twenty. Because 56 candidates were tried, the bar on validation was 3. Because
  five results were checked on the holdout, the bar there was 2.58.

## Results

Validation is 1,257 trading days (about 180,000 predictions); the holdout is 710
days (about 101,500).

| Candidate | Measure | Validation 2019–2023 | Holdout 2024–Oct 2026 | Held up? |
|---|---|---|---|---|
| Beats the day's median (83 features, boosting) | Edge | +0.76 points, t = 4.1 | +0.02 points, t = 0.1 | No |
| Up intraday, decided at the open (9 features + gap, boosting) | Spread | +13.4 bp/day, t = 4.9 | +3.4 bp/day, t = 0.9 | No |
| Up overnight (83 features, logistic) | Spread | +11.0 bp/day, t = 5.3 | +7.3 bp/day, t = 2.2 | No (same sign, under the bar) |
| *Reference:* closes up tomorrow (9 features, logistic) | Edge | +0.19 points, t = 0.7 | −0.02 points, t = −0.1 | No |
| *Reference:* tomorrow's move is larger than usual (83 features, logistic) | Edge | +6.9 points, t = 6.7 | +4.9 points, t = 5.7 | **Yes** |

The first row passed the rule set before the search began. The second and third
were added after seeing validation results but before any holdout data was loaded,
because their ranking of stocks looked strong even though their accuracy did not.
The two reference rows were not expected to pass and are there for context.

Full numbers: `results/research/validation.csv` (all 56 candidates),
`validation_by_year.csv`, and `holdout.csv`.

## What this means

- **Direction is not predictable here.** The best candidate out of 56 looked
  convincing for five years (51.1% against a 50.4% baseline, positive in every
  validation year) and then scored 50.4% against 50.4% on the next three years.
  That is the expected fate of the best of many tries, and it matches the
  literature: Fischer & Krauss report that this kind of daily signal on S&P 500
  stocks was largely gone after 2010.
- **Overnight direction is the one loose end.** Its spread kept its sign and most
  of its size, but 2.2 is below the bar for five tests. It should be read as "not
  shown", not as a finding. Capturing it would also mean trading every stock at
  both the close and the open each day, and the costs of that were not modelled.
- **How much a stock will move is predictable**, on validation and holdout alike.
  This is volatility clustering: calm days follow calm days. It says nothing about
  which way the move goes, so it does not help with the question this project asks.
- The original single-stock, close-to-close question shows nothing in any form:
  pooled data, 83 features, boosting and the LSTM all land within noise of the
  baseline.

## Second search: earnings announcements

Everything above used prices and volume only. This search adds one new kind of
information: the moment each company announced its quarterly results. The idea
tested is the oldest one in this area, that a stock keeps drifting in the
direction it moved on the announcement.

**Result: nothing held up.**

### Method

- **Announcement times.** A company sends its results to the SEC on a form 8-K
  under item 2.02, and SEC's public index records the second each filing was
  accepted. 13,910 such filings were collected for the same stocks, back to 2004.
- **Reaction day.** Each announcement is assigned to the first trading day whose
  close comes after it: the same day if it was accepted before 4 pm New York time,
  otherwise the next trading day. Every input is known at that close.
- **A check that the dates are right.** On reaction days a stock typically moved
  1.96 times its usual daily amount, against 0.64 the day before, 0.77 the day
  after and 0.53 on an ordinary day. The run stops if that pattern is missing.
- **Outcome.** Whether the stock beats the median stock over the next 1, 5, 20 or
  60 trading days.
- **Candidates (18), fixed in code before any result was seen:**
  - *Rule, nothing fitted (8).* Predict that the stock keeps going the way it went
    on its reaction day. Once for all announcements and once for big surprises
    only (a reaction at least twice the stock's usual daily move), at each of the
    four horizons.
  - *Fitted models (8).* Logistic regression and gradient boosting trained on
    earlier announcements, 5 and 20 days ahead, using seven announcement features
    (the reaction and its overnight and daytime parts, volume, the run-up before,
    the previous announcement's reaction) alone and with the 83 price features.
  - *Every-day model (2).* The first search's best candidate ("beats the day's
    median stock tomorrow") with four earnings inputs added: whether today is a
    reaction day, days since the last one, and how the last one went.
- **Selection, also fixed beforehand.** A candidate goes to the holdout if either
  of its measures has a t-statistic of at least 3 on validation, best per group
  and horizon, four at most. The plain 20-day rule always goes, as the textbook
  claim. With five results already scored on the holdout and up to five more
  here, the bar there was raised to 2.81.

### Results

Validation is about 3,000 announcements (2019–2023); the holdout about 1,670
(2024–October 2026).

| Candidate | Measure | Validation 2019–2023 | Holdout 2024–Oct 2026 | Held up? |
|---|---|---|---|---|
| Keeps going the same way for 20 days (plain rule) | Edge | +0.03 points, t = 0.0 | +0.30 points, t = 0.3 | No |
| Every-day model with earnings inputs (boosting) | Edge | +0.78 points, t = 4.3 | +0.18 points, t = 0.8 | No |
| Best of the 16 earnings-only candidates: big surprises, next day | Return | +9.0 bp, t = 1.8 | not scored | Did not reach the holdout |

*Return* is the average gain against the median stock from following the
prediction, before trading costs. Full numbers: `results/research/events_validation.csv`,
`events_rule_by_period.csv` and `events_holdout.csv`.

### What this means

- **None of the 16 earnings-only candidates came near the bar.** The largest
  t-statistic among them was 1.8. Fitted models did no better than the plain
  rule.
- **The every-day model passed validation for the old reason, not the new one.**
  It is the first search's best candidate with four inputs added, and the inputs
  moved its validation edge from +0.76 to +0.78 points. It then failed on the
  holdout a second time.
- **The drift used to be there and has faded.** Following the plain rule for one
  day earned, against the median stock:

  | Years | Average per announcement | t |
  |---|---|---|
  | 2006–2009 | +14.1 bp | 2.7 |
  | 2010–2014 | +8.7 bp | 2.8 |
  | 2015–2018 | +6.9 bp | 1.8 |
  | 2019–2023 | +4.9 bp | 1.3 |

  These four rows describe the exploration years and are not a test. They match
  Martineau (2022), who finds that for large stocks the drift after earnings has
  been gone since about 2006: prices now take in the news on the day itself.

### Limits of this search

- **A filing can trail the announcement.** Some companies publish in the morning
  and file hours later. Their reaction day is then one day late, which weakens a
  real effect but cannot leak the future. Four filings made after an early
  (1 pm) close are dated a day early; no input uses anything after its own day's
  close either way.
- **One change after the results were seen.** An independent review found that
  the t-statistic under-counted overlapping outcome windows. The allowance was
  widened and both runs repeated. No number moved by more than 0.1 and the same
  two candidates went to the holdout. Nothing here is committed yet, so the
  order of these steps rests on this description, not on a commit history.
- **Not every filing is quarterly results.** Item 2.02 also covers things like
  monthly sales figures and early warnings. A filing within five trading days of
  an earlier one is treated as the same announcement.
- **Older years are thinner.** A company that reorganised has its earlier filings
  under an old registration number. Those were added for eleven companies; early
  years of a few others may still be missing. Every test year has about four
  announcements per stock.
- **Large companies only.** The published drift is strongest in small stocks,
  which this project does not cover.

## Third search: headline sentiment

This search asks whether the tone of the news about a stock says which way it
will go next.

**Result: not confirmed. The plain rule was slightly right in both periods, by
too little to pass its test and by far too little to trade.**

### Method

- **Headlines.** FNSPID (Dong, Fan & Peng 2024) is a public collection of
  financial news tagged by stock. From its 15.5 million records, the 407,177
  headlines published on nasdaq.com about these stocks were used, 2009 to
  November 2023. They cover 100 of the 143 stocks, 88 to 100 of them in any year
  from 2019 on. A second publisher in the same file stops in June 2020, before
  the test years, and was left out so that the years a rule is chosen on and
  the years it is tested on hold the same kind of news.
- **Tone.** Each headline is scored from −1 (negative) to +1 (positive) by
  FinBERT, a language model trained on financial text from before these years.
  A newer general-purpose model could know how the years turned out, which would
  be a leak.
- **Timing.** The file records a date for each headline but, in 99.9% of cases,
  no time of day. A headline dated day D is therefore first used at the open of
  the next trading day, when it is certainly public.
- **Checks that the data is what it claims.**
  - About 6,000 headlines state their own date in the title ("Pre-Market Most
    Active for Nov 14, 2023"). Every one through November 2023 matched its
    recorded date. December 2023 did not, and is left out.
  - On the day before the headlines are used, stocks with the most positive
    headlines had beaten those with the most negative by 29 bp (t = 15.5): the
    tone scores do describe what the stocks just did. In the session the
    headlines are used in, that gap was 11% as large. The run stops if either
    figure looks wrong.
  - The download is checked against the checksum the dataset publishes. A first
    download that was interrupted and resumed turned out to be silently damaged,
    missing 75,688 of these headlines and 19 of the stocks.
- **Periods.** Rules were compared on 2019–2021 and the held-back test period
  is 2022 to November 2023. The headline data stops in 2023, so this search
  could not use the 2024–October 2026 holdout and never loads it. The earlier
  searches had seen the 2022–2023 prices but no news, and every candidate here
  uses news only.
- **Candidates (13), fixed and independently reviewed before any result was
  seen.** All predict whether a stock beats the day's median stock.
  - *Rules, nothing fitted (9).* Three signals: the stock's headlines are more
    positive than the median stock's that day; the same for the most positive
    and most negative fifth only; and more positive than the stock's own average
    over the previous 60 days. Each over three outcomes: the next session from
    open to close, the day after it, and the five days after it.
  - *Fitted models (4).* Logistic regression and gradient boosting on seven news
    features, for the next session and the day after.
- **Selection and bar.** As before, a candidate needs a t-statistic of at least
  3 on validation to go to the test period, and the plain tone rule for the next
  session always goes as the reference. With at most five results scored there,
  the bar on the test period was 2.58.

### Results

Validation is about 36,400 stock-days with news; the test period 34,823 over
482 trading days.

| Candidate | Measure | Validation 2019–2021 | Test 2022–Nov 2023 | Held up? |
|---|---|---|---|---|
| More positive headlines than the median stock → beats it next session | Edge | +0.88 points, t = 2.5 | +0.68 points, t = 2.2 | No (same sign, under the bar) |
| Same rule, return from following it | Return | +1.2 bp, t = 1.2 | +1.0 bp, t = 1.1 | Not a test |
| Best of the other twelve: strongest tones, the day after | Edge | +1.43 points, t = 2.3 | not scored | Did not reach the test period |

Full numbers: `results/research/news_validation.csv` and `news_test.csv`.

### What this means

- **No candidate passed validation.** The largest t-statistic among the 13 was
  2.5, against a bar of 3. Fitted models did no better than the plain rule, and
  nothing showed beyond the first session.
- **The reference was right slightly more often than not, twice.** It scored
  50.5% on validation and 50.7% on the test period, against baselines of 49.6%
  and 50.0%. Neither clears its bar, so by the rule set beforehand this is "not
  shown". It is the nearest thing to a signal in the project, and it is uneven:
  +1.2 points in 2022 and +0.2 in 2023.
- **Even taken at face value it is too small to use.** Following the rule earned
  about 1 bp per stock per session before costs, and buying at the open and
  selling at the close costs several times that (see the next section).

### Limits of this search

- **Dates only.** With no time of day, a headline waits until the next open. The
  published evidence for news tone is strongest in the first hours after a
  story, which this cannot see.
- **Patchy coverage.** 43 of the 143 stocks have no headlines in the file, and
  which stocks have news changes from year to year.
- **Headlines, not articles.** Many are lists ("stocks that hit new highs") tagged
  to dozens of companies, so their tone is partly a record of the previous day's
  price move.
- **The test period's prices were not new.** Only the news was. A fully fresh test
  would need headlines from 2024 on, which this dataset does not have.
- **The sentiment model's licence is non-commercial**, which is fine for this
  project and would matter for any other use.

## Fourth search: options

The one thing the earlier searches confirmed is that how far a stock will move
can be predicted from its past moves. That cannot be traded with stock alone,
because the direction stays a coin flip. It can be traded with options, whose
prices are the market's own forecast of the same thing. This search asks
whether the prediction knows anything the option prices do not, by enough to
pay for trading them.

**Result: no. Option prices already contained everything the forecasts knew,
and the gap between buying and selling prices made every strategy lose money.**

### Method

- **Option prices.** A public, community-maintained database of US option quotes
  (DoltHub `post-no-preference/options`), with bids, asks and implied volatility,
  from February 2019. On the first recorded day of each month, the
  near-the-money options expiring about a month later were fetched for the same
  stocks over 93 months. 12,668 straddles were scored, over 90 of them: the
  December 2023 straddles expire in 2024 and so belong to neither period, and
  three days are left out (below).
- **The trade.** A straddle is a call and a put at the same strike: it pays the
  distance the stock ends from the strike, in either direction, so it is a bet
  on the size of the move alone. Each one is entered at the quoted prices and
  held to expiry. A buyer pays the asking price and a seller receives the bid,
  so the cost of trading is measured from the quotes, not assumed.
- **Signals, all known at entry.** The stock's movement over the last month
  minus the volatility its options imply; and the same with a forecast fitted
  each year on earlier years only.
- **Candidates (5), fixed and independently reviewed before any result was
  seen.** Three are about money at the quoted prices: sell every straddle (the
  reference); and buy the fifth of straddles each signal rates most underpriced
  while selling the fifth it rates most overpriced, for each signal. Two are about
  information with no trade involved: did the stocks each signal rated highest go
  on to move more, compared with what their options implied, than those it rated
  lowest?
- **Checks that the data is what it claims.** The stock price implied by each
  call and put matched that day's close to within 0.20%, against 1.05% for the
  close the day before. Straddle prices matched their own implied volatility
  (ratio 1.01). Implied volatility ranked how much stocks went on to move with a
  correlation of 0.76. Three record days in 2026 were quoted before the close,
  which shows as option-implied prices that lag the day's moves; a rule set
  before any outcome was seen left them out.
- **Periods.** Validation is straddles that expired by the end of 2023 (59
  months). The holdout is straddles entered from 2024 on (31 months), scored
  once. No earlier search looked at option prices. The stock prices of those
  years had been seen before, though only through the stock-only searches.
- **Bars.** A candidate needed a positive monthly average with a t-statistic of
  at least 3 on validation, and a bootstrap check that allows for lopsided
  returns, to reach the holdout. There it needed 2.58 with the same sign.

### Results

| Candidate | Validation 2019–2023 | Holdout 2024–Oct 2026 |
|---|---|---|
| Sell every straddle (reference) | −10.0% of premium a month, t = −1.9 | −7.7% a month, t = −1.9 |
| Buy "underpriced", sell "overpriced": last month's movement | −10.3% a month, t = −2.7 | not scored |
| The same with the fitted forecast | −8.6% a month, t = −2.4 | not scored |
| Information, last month's movement | t = −0.9 | not scored |
| Information, fitted forecast | t = −1.3 | not scored |

With no trading cost, at the midpoint between the bid and the ask, the two
buy-and-sell strategies earned +2.1% and +4.1% a month (t = 0.6 and 1.1), and
buying every straddle earned +3.0% (t = 0.6): no reliable gain either way.

Full numbers: `results/research/options_validation.csv`,
`options_validation_monthly.csv` and `options_holdout.csv`.

### What this means

- **Option prices already knew what the forecasts knew.** Neither signal picked
  out stocks that went on to move more than their options implied. The movement
  that is predictable from past prices is predictable to option traders too, and
  is in the price.
- **The cost of trading options is large.** A straddle's buying price was
  typically 9.6% above its selling price in 2019–2023 and 10.5% from 2024. A
  strategy that buys some and sells others pays roughly that every month, and it
  shows: every money candidate lost about that much.
- **There was no reward for selling insurance either.** Index options are known
  to be priced above the movement that follows. On these single stocks, at
  quoted prices, selling every straddle lost money in both periods.

### Limits of this search

- **One snapshot a month, held to expiry.** Traders who adjust daily, or trade
  inside the spread, face different costs; quoted prices are the cost to an
  ordinary trader.
- **Community data.** The quotes come from a volunteer project. The checks above
  found them consistent, apart from the three days left out.
- **Two stocks had quotes but no prices** (BK and MMC, renamed since) and are
  not scored.
- **Short sample.** 59 and 31 months are few for strategies whose returns come
  in lopsided bursts, which is why a bootstrap check was added to the bar.

## Could any of this make money?

Not on this evidence. A trading strategy needs an edge that is both real and
larger than what it costs to trade, and nothing here clears the first test.

The table takes the held-back results at face value anyway and sets them against
costs. The first three strategies buy the tenth of stocks a model likes most and
sell short the tenth it likes least, every day. The last two follow a rule one
stock at a time, measured against the median stock.

| Strategy (2024–Oct 2026 unless stated) | Gross gain per day | t | Cost per day | Left over |
|---|---|---|---|---|
| Beats the median stock tomorrow | +3.9 bp | 0.8 | 2.4 to 10.8 bp | between −6.9 and +1.5 bp |
| Intraday, decided at the open | +3.4 bp | 0.9 | 4 to 12 bp | between −8.6 and −0.6 bp |
| Overnight | +7.3 bp | 2.2 | 4 to 12 bp | between −4.7 and +3.3 bp |
| After earnings, 20 days (per announcement) | +8.5 bp | 0.5 | 4 to 12 bp | between −3.5 and +4.5 bp |
| Headline tone, next session (per stock, 2022–Nov 2023) | +1.0 bp | 1.1 | 4 to 12 bp | between −11.0 and −3.0 bp |

- **Where the costs come from.** These are assumptions, not measurements. Trading
  a large US stock costs roughly 1 to 3 bp each way (half the gap between the
  buying and selling price, plus the price moving against the order). A daily
  strategy that replaces 60% to 90% of its holdings each day pays that four times
  over: selling and buying, on both the long and the short side. The overnight
  and intraday strategies replace everything every day. Borrowing fees for the
  short side and taxes are left out and would make it worse.
- **The gains are not established.** A t-statistic of 0.8 or 0.9 means the true
  figure could as easily be zero or negative. Only the overnight row comes close
  to mattering, and it did not clear the bar set for it.
- **Costs are certain and the edge is not.** Even the most favourable corner of
  each range is a fraction of a basis point to a few basis points a day, earned
  only if the cheapest cost assumption and the full unproven gain both hold.
- **The one confirmed result cannot be traded either.** Predicting how far a
  stock will move is real, but option prices already contain that prediction,
  and buying and selling options cost about 10% of their price. The fourth
  search tested this with real option quotes, and every strategy lost money at
  the prices a trader would actually pay.

This section is an analysis of the project's results, not investment advice.

## Limits

- **Survivorship.** The stock list is companies that were large when the list was
  written, so every one of them survived. This lifts the baseline (they went up
  more often than a random stock) but each model is compared against that same
  baseline.
- **Yahoo data.** Opening prices in particular are less reliable than closes, which
  matters for the overnight and intraday targets. Five symbols failed to download
  and were left out.
- **The holdout is spent.** Seven results have now been scored on it: five in the
  first search and two in the second, each from a list fixed beforehand. Every
  further look raises the bar a result has to clear, and nothing tuned after
  seeing it counts as evidence until new months accumulate. The headline search
  did not touch it.
- **"Beats the median" is slightly stacked against the models in the first two
  searches.** With 143 stocks, one of them is the median each day and can never
  beat it, so "lags" is right 50.35% of the time and that is the baseline a
  model has to beat. A model with no skill scores 50.0%, about a third of a
  point below it. This makes those edges conservative; the return measures are
  not affected. The headline search leaves the median stock out instead.
- Not investment advice. Costs appear only as the rough ranges in the section
  above; position sizing and risk are not modelled.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m research.run_validation          # ~25 minutes
.\.venv\Scripts\python.exe -m research.run_holdout validation  # per-year view
.\.venv\Scripts\python.exe -m research.run_holdout             # the holdout
```

The first run downloads the price panel to `data/raw/research_panel.csv.gz`.

The earnings search:

```powershell
.\.venv\Scripts\python.exe -m research.run_events validation   # ~2 minutes
.\.venv\Scripts\python.exe -m research.run_events holdout
```

Its first run fetches the filing times from SEC into
`data/raw/earnings_events.csv`. SEC asks automated clients to identify
themselves; set the `SEC_USER_AGENT` environment variable to your own name and
contact address before a large download.

The headline search:

```powershell
& .\research\download_news.ps1                                  # 23 GB, checked against its checksum
.\.venv\Scripts\python.exe -m research.prepare_news             # extract headlines, score tone (~1 hour on a CPU)
.\.venv\Scripts\python.exe -m research.run_news validation
.\.venv\Scripts\python.exe -m research.run_news test            # refuses to run twice
```

Once `prepare_news` has finished, the 23 GB file in `data/raw/news/` is no longer
needed and can be deleted.

The options search:

```powershell
.\.venv\Scripts\python.exe -m research.options_data              # ~2 hours; safe to stop and run again
.\.venv\Scripts\python.exe -m research.run_options validation
.\.venv\Scripts\python.exe -m research.run_options holdout      # refuses to run twice
```

## References

- Dong, Fan & Peng (2024), *FNSPID: A Comprehensive Financial News Dataset in Time
  Series*, KDD 2024.
- Araci (2019), *FinBERT: Financial Sentiment Analysis with Pre-trained Language
  Models*, arXiv:1908.10063.
- Martineau (2022), *Rest in Peace Post-Earnings Announcement Drift*, Critical
  Finance Review 11(3–4).
- Krauss, Do & Huck (2017), *Deep neural networks, gradient-boosted trees, random
  forests: Statistical arbitrage on the S&P 500*, EJOR 259(2).
- Fischer & Krauss (2018), *Deep learning with long short-term memory networks for
  financial market predictions*, EJOR 270(2).
- Christoffersen & Diebold (2006), *Financial asset returns, direction-of-change
  forecasting, and volatility dynamics*, Management Science 52(8).
