# STATE — Stock-Price-Direction-Predictor

Updated 2026-12-20. One writer at a time; current state only. Details live in
`research/README.md`; read the section you need, not the whole file.

## Where it stands

Question: can anything predict whether a large US stock goes up or down, well enough
to trade? Six pre-registered searches so far, none confirmed a signal:

| Search | Code | Result |
|---|---|---|
| 1. Prices only (56 variants, 143 stocks) | `run_validation.py`, `run_holdout.py` | Best 51.1% vs 50.4% baseline on 2019–23, level with baseline on 2024–Oct 2026. Only the *size* of tomorrow's move is predictable. |
| 2. Earnings drift (SEC dates) | `run_events.py` | Drift real in 2006–09 (~+0.14% next day), gone by 2019–23. |
| 3. Headline tone (FNSPID + FinBERT, 407k headlines) | `run_news.py` | 50.5% / 50.7%, edge t = 2.15 on test, under the 2.58 bar; ~1 bp a trade before costs. |
| 4. Options: straddles priced at bid/ask (DoltHub quotes, 2019–Oct 2026) | `run_options.py` | Volatility forecast already in option prices (info t −0.9, −1.3). Every strategy lost 8–10% of premium a month after the ~10% bid-ask gap; sell_all holdout −7.7%/month, t −1.9. |
| 5. Published strategies + combinations (56 strategies from 4 scout reports, 2,469 trials) | `research/strategies/run_*.py`; write-up `research/strategies/RESULTS.md` | Discovery 2008–18: none passed the deflated bar (best 0.944). Validation 2019–23: 0 of 8 frozen passed (best vol-managed QQQ t 2.05, daily t 1.45). Holdout (labelled, none passed): all three negative alpha. |
| 6. News as a credibility filter on search 1's model (headlines, earnings days, tone) | `research/run_news_filter.py`; doc `research/NEWS_FILTER.md` | News days not less predictable (difference t 0.09 on 2019–21, −0.79 on 2022–23). Reference filter C2 lift t 0.68, then −0.41. Tone switch worse (t −2.6). Holdout not run (C3 never qualified). |

## Repo state

- Branch `research/four-searches` pushed to GitHub 2026-12-19 at 13ac2d2 (searches 1–4,
  README rewrite). The triage note was stripped from every commit before the push; a local
  copy is in `private/` (ignored via `.git/info/exclude`). `main` still shows only the original
  upload — merging is the owner's call. Search 5 committed (f02acfa) and pushed on the same
  branch 2026-12-19. Search 6 (news filter) committed and pushed 2026-12-20. The repo is public:
  ask before any push, no AI credit lines in commits.
- Ruff on the whole tree reports the empty `notebooks/exploration.ipynb` from the original
  upload; lint the code with `ruff check research tests src main.py`.
- Tests: `.\.venv\Scripts\python.exe -m pytest` → 944 passed, 3 deselected (network).
  Lint: ruff clean. All 73 injected bugs (mutation runs, searches 1–4) caught; search 5
  had no mutation run — its leak checks are perturbation tests plus an Opus code audit.
- ETF prices for search 5: `data/raw/etf_prices.csv.gz` (25 ETFs, ^VIX, ^IRX, 2005–Oct 2026).

## Method every search follows (keep it)

1. Candidates, selection rule and bars fixed in code before any result is seen.
2. Independent adversarial review of the code *before* running results.
3. Look-ahead guards: cut data at `end` before computing anything, then assert the cut held.
4. A fake market where the signal is worthless by construction; every candidate must find nothing there.
5. Mutation testing: inject bugs, confirm tests fail, restore files with a hash check.
   Never edit files while an injection run is going.
6. Holdout scored once, claimed with `open(path, "x")` before scoring. Bar: t ≥ 2.58
   (Newey-West, 1 lag, n−1), plus block-bootstrap p ≤ 0.01 for monthly series.

Caveat for any new search: 2024–Oct 2026 price outcomes have been looked at four times.
A new signal's holdout on those years is still unseen for *that signal*, but the only
fully untouched test is forward (months after Oct 2026).

**2026-12-17 triage** (working note kept locally, not in the repo): 25 generated hypotheses for
making the project pay for its tokens, judged by two reviewers. No trading route clears
costs at a small retail account, and the universe cannot detect edges under ~100 bp/month.
The reviewer's power runs **also saw 2024–Oct 2026** for residual reversal, pre-earnings,
BAB, VIX rebound, vol-managed SPY, residual momentum, low-beta and turn of month — for
those, only months after Oct 2026 are unseen. Shortlisted tests on untouched data:
cosine "Lazy Prices", 8-K governance events (count gate first), merger arbitrage.
**Open decision for the owner:** the published-strategy search took the number 5 (2026-12-19);
the options-as-direction idea below is now a candidate search 6, alongside cosine Lazy Prices.
Search 5 also used 2024–Oct 2026 for three more strategies (vol-managed QQQ, TSMOM QQQ,
9-day breakout).

## Data on disk (gitignored)

- `data/raw/options/quotes_*.csv` — 93 files, **one snapshot day per month** (first record
  day), 2019-02 → 2026-10. Columns: date, Ticker, expiration, strike, call_put, bid, ask,
  vol (implied vol), delta. Filter at download: |delta| 0.30–0.70, 18–50 days to expiry.
  Loader: `research/options_data.load_quotes(end)`; spot: `load_spot(end)`.
- `research/options.py` already has: put-call parity price base with split handling,
  off-close snapshot detection (3 days in 2026 dropped), realized-vol features,
  `monthly_t`, `bootstrap_p`.
- News headlines + tones, SEC earnings dates, Yahoo prices: see `research/README.md`.

## Candidate next search — option prices as a *direction* signal

Chosen 2026-11-17. Predict next-month stock returns (not option P&L) from option quotes:

- **IV spread** (Cremers & Weinbaum 2010): call IV − put IV at matched strike and expiry.
  Fits existing data as-is.
- **Skew** (Xing, Zhang & Zhao 2010): OTM put IV − ATM call IV. With the 0.30 delta floor
  only a mild version is possible from disk (put |delta| ≈ 0.30 vs call delta ≈ 0.50);
  a proper one needs a re-download with lower deltas — decide before seeing results.
- Possibly change in IV month over month (An, Ang, Bali & Cakici 2014), if the
  `volatility_history` table supports it.

Design points to settle in code before results: enter at the close of the trading day
*after* the snapshot (options close later than stocks; same-day returns would leak);
long-short top/bottom 20% by signal, plus a rank-IC measure; trading cost at a realistic
stock spread; validation 2019–2023, holdout 2024–Oct 2026; reference candidate named in
advance. Prior: published effects were largest in small, illiquid stocks and shrank
over time — a null result is the most likely outcome.
