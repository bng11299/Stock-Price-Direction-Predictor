"""Run the next-day direction experiment for a list of tickers.

    python main.py
    python main.py --tickers AAPL MSFT --epochs 5
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from src.data_loader import load_prices, validate_ticker
from src.features import add_features, save_processed
from src.model import evaluate_all

DEFAULT_TICKERS = [
    "AAPL",  # tech
    "MSFT",  # tech
    "XOM",   # energy
    "JPM",   # finance
    "UNH",   # healthcare
    "WMT",   # retail
    "CAT",   # industrials
    "KO",    # consumer defensive
    "BA",    # aerospace
    "NVDA",  # high-vol tech
]

MODELS = ["logistic", "boosting", "xgboost", "lstm"]
PROCESSED_DIR = Path("data/processed")
RESULTS_PATH = Path("results/metrics/all_results.csv")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2023-12-31")
    parser.add_argument("--epochs", type=positive_int, default=10, help="LSTM training epochs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--refresh", action="store_true", help="re-download cached prices")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # This run replaces the results file, so a failed run cannot leave the
    # previous run's numbers behind looking current.
    RESULTS_PATH.unlink(missing_ok=True)

    results = []
    failures = []
    done = set()

    for raw_ticker in args.tickers:
        try:
            ticker = validate_ticker(raw_ticker)
            if ticker in done:
                continue  # "AAPL aapl" must not count twice in the averages
            done.add(ticker)
            print(f"\n===== {ticker} =====")

            prices = load_prices(ticker, args.start, args.end, refresh=args.refresh)
            features = add_features(prices)
            save_processed(features, PROCESSED_DIR / f"features_{ticker}.csv")

            scores = evaluate_all(features, epochs=args.epochs, seed=args.seed)
        except (ValueError, OSError) as err:
            print(f"SKIPPED {raw_ticker!r}: {err}", file=sys.stderr)
            failures.append(raw_ticker)
            continue

        print(
            f"test days: {scores['n_test']}  baseline: {scores['baseline']:.3f}  "
            + "  ".join(f"{m}: {scores[m]:.3f}" for m in MODELS)
        )
        results.append({"ticker": ticker, **scores})
        # Saved after every ticker so a crash later on keeps what is finished.
        pd.DataFrame(results).to_csv(RESULTS_PATH, index=False)

    if results:
        results_df = pd.DataFrame(results)

        print("\nFINAL RESULTS (accuracy on the held-out last 20% of days):")
        print(results_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

        mean = results_df[["baseline"] + MODELS].mean()
        # 95% band for the accuracy of a coin flip on one ticker's test set.
        noise = 1.96 * (0.25 / results_df["n_test"].mean()) ** 0.5
        print("\nMean across tickers:")
        print(mean.to_string(float_format=lambda v: f"{v:.3f}"))
        print(
            f"\nA model that guessed at random would land within +/-{noise:.3f} of 0.500 "
            "on a single ticker, so differences smaller than that are noise."
        )
        print(f"\nSaved to {RESULTS_PATH}")

    if failures:
        print(f"\nFailed tickers: {failures}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
