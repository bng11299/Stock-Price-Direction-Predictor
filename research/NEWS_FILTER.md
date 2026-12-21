# Search 6: news as a credibility filter on the price model — pre-registration

Written 2026-12-19, before any result of this search was computed.

## The idea

News moves a stock for reasons its past prices cannot show, so a prediction made from
prices alone should be less credible on days news arrives. If so, the price model
might be worth something on quiet days even though it was worth nothing overall
(search 1), and on news days the headline tone might be the better guide (search 3).

## The model being filtered

Search 1's primary candidate, unchanged: *beats the day's median stock tomorrow*,
83 features, gradient boosting, refitted each year on all earlier days
(`research.evaluate.walk_forward`). A prediction is made at the close of day t for
the return from that close to the next. The original question (*closes up tomorrow*,
nine features, logistic) is also filtered, as candidate C6.

## News markers, and when each is known

- **Headlines known (`news_known`)**: the stock has a headline dated on the previous
  trading day, or on the calendar days after it and before day t. Dates carry no time,
  so a headline dated D is only treated as known before the open of the next trading day
  (search 3's rule). Nothing dated day t is used. Known at the close of day t.
- **Earnings known (`earn_known`)**: the stock's earnings reaction falls on day t or day
  t+1 (from SEC 8-K item 2.02 filings). Day t+1 counts as known because release dates
  are scheduled and announced in advance. This is an assumption, and it is true for
  most large companies. It is wrong for unscheduled releases (profit warnings,
  pre-announcements), which are among the biggest surprises. Treating them as known
  removes them from "quiet" days, so this assumption biases the result **toward the filter
  working**.
- **News in the window (`news_window`), diagnostic only, not tradable**: a headline
  dated on day t or day t+1, or an earnings reaction on day t+1. It uses news that
  arrived after the prediction was made, so it can test the idea but not trade it. It is
  slightly wider than the window: weekend headlines after day t+1 are included, and so are
  headlines dated day t that came out before its close. This adds noise to C1 only.
- **Covered stocks**: news markers mean something only for stocks the headline file
  follows. A stock counts as covered in year Y if it had headlines on at least 20 days
  in year Y−1. For stocks outside the file, "no headlines" means no data, not a quiet day.

## Candidates (fixed now)

| | What | Stocks | Kind |
|---|---|---|---|
| C1 | Edge on rows *without* window news minus edge on rows *with* it | covered | diagnostic (the idea itself) |
| C2 | **Reference:** keep only rows with no known headlines and no known earnings | covered | filter |
| C3 | Keep only rows with no known earnings | all 143 | filter |
| C4 | Switch: on rows with known headlines, predict with search 3's tone rule (tone above the day's median → beats the median); elsewhere use the model | covered | switch (expected to lose: see below) |
| C5 | Agreement: drop rows with known headlines whose tone points the other way from the model | covered | filter |
| C6 | C2 applied to *closes up tomorrow* (9 features, logistic) | covered | filter |

Each is scored by **edge**: accuracy minus the accuracy of always guessing the more
common direction in training, with a Newey-West t on daily averages (search 1's
`evaluate.score`). Each also reports:
- **lift**: the daily edge on the kept rows minus the daily edge of the unfiltered model on
  the same stocks and days, with its t. This is what the filter adds.
- **lift within stocks**: the same after removing each stock's own average edge, so a filter
  cannot gain just by keeping the less newsy stocks, which may be easier to predict.
- the share of kept rows whose outcome was "beats the median" (or "up" for C6), because a
  filter that shifts that share can create edge against a fixed baseline.

## Periods and bars

- **Choose:** 2019–2021 (prices loaded to 2021-12-31). C2–C6 go on to the test if **lift
  t ≥ 3**. C2 always goes on as the reference. At most three go on.
- **Test:** 2022-01-01 to 2023-11-28 (the headline file ends 2023-11-30; the window
  needs two more days). Bar: edge t ≥ 2.58 **and** lift t ≥ 2.58 **and** lift within
  stocks above zero. Scored once.
- **Holdout:** January 2024 to October 2026, **for C3 only** (the only candidate that does
  not need headlines) and only if it passes the test. Bar: edge t ≥ 2.58 and lift
  t ≥ 2.58. C3 drops only about 3% of rows, so it is expected to fail.
- **C1** is reported on both periods with no bar to pass. The idea predicts a positive
  difference. A difference near zero when the model has no edge anywhere means there
  was no credibility for news to take away.

## Guards

- Every loader cuts at the period's end before anything is computed, and the runner
  asserts the cut held. The test and holdout stages refuse a second run.
- A fake market: day-shuffled outcomes must give every candidate an edge near zero.
- Tests change headlines and earnings after a cut date and check that nothing known at
  that date moves (`news_window` is labelled as using the future). The markers use no
  prices. The model's predictions come from search 1's walk-forward code, which trains
  only on earlier years.
- An independent Opus review of the design and code was done before any result. Its
  fixes (bars moved to lift, within-stock lift, the C5 tie rule, the known numbers
  below) were made before the first run.

## What has been seen already

- The unfiltered model, from `results/research/validation_by_year.csv`: about +1.0 points
  on 2019–2021 (t ≈ 4.3), +0.32 in 2022 and +0.33 in 2023 (combined t ≈ 1.2). On
  2024–October 2026: +0.02 (t 0.1).
- The tone rule C4 uses, for the close-to-close return: +0.02 points, t 0.07, on 2019–2021
  (search 3, `rule/tone/none/k1`). Search 3's +0.88 was for the open-to-close session, which
  this target cannot use. C4 replaces roughly 60% of covered rows with that rule, so it is
  expected to lose. It is kept because sentiment on news days is part of the idea.
- Power: about 22,000 quiet covered rows on 2019–2021 and 14,000 on the test. C2 needs an
  edge of about 1.6 points to reach its bars, about five times the model's known edge on
  the test years.

No period here is fresh for the model or the rule. What is new is the conditioning on news.
The prior: a model with almost no edge overall rarely gains one on a subset, and any lift
found on 2019–2021 is likely to shrink.

## Results (run 2026-12-19)

**Choose, 2019–2021** (`results/research/news_filter_choose.csv`). No candidate reached a
lift t of 3, so only the reference went on:

| | What | Rows kept | Edge (t) | Lift (t) | Lift within stocks (t) |
|---|---|---|---|---|---|
| C1 | Quiet window minus news window (diagnostic) | 27% quiet | +1.15 vs +1.08 points | difference +0.06 (0.09) | – |
| C2 | No known headlines or earnings (reference) | 44% | +1.18 (2.82) | +0.21 (0.68) | −0.19 (−0.63) |
| C3 | No known earnings | 97% | +1.03 (4.10) | +0.03 (0.75) | +0.03 (0.79) |
| C4 | Tone rule on news days | 100% | +0.43 (1.64) | **−0.67 (−2.62)** | −0.67 (−2.62) |
| C5 | Drop rows where tone disagrees | 73% | +1.29 (3.61) | +0.24 (1.35) | +0.12 (0.66) |
| C6 | C2 on "closes up tomorrow" | 44% | +0.32 (1.05) | −0.12 (−0.65) | +0.06 (0.36) |

Fake-market edge t for every candidate was between −2.15 and −0.43.

**Test, 2022 – 2023-11-28** (`results/research/news_filter_test.csv`), run once:

| | Rows kept | Edge (t) | Lift (t) | Lift within stocks (t) | Passed |
|---|---|---|---|---|---|
| C2 | 23% | +0.54 pooled, daily t 0.06 | −0.25 (−0.41) | −0.07 (−0.12) | No |
| C1 | 10% quiet | −0.26 vs +0.35 points | difference −0.90 (−0.79) | – | – |

The holdout was not run: C3 did not pass the choose stage, so it never reached the test.

## What it means

The idea was that news takes away from a price prediction's credibility. In both
periods the price model was about as accurate on stock-days with news as on days without
it. In 2022–2023 it was slightly better on news days, and in neither period was the
difference distinguishable from zero. Filtering out news days did not improve the model,
and switching to headline tone on news days made it worse, as search 3's numbers said it
would. The model had little edge to protect in the first place (+0.3 points in 2022–2023),
and news was not what was hiding a larger one.

Two limits: headlines carry dates but not times, so news during the session cannot be
separated from news after it. And coverage grew: 44% of covered rows were "quiet" in
2019–2021 but only 23% in 2022–2023, so the filter kept far fewer rows in the test.
