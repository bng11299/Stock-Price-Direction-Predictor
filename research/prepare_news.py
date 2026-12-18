"""Pull the research stocks' headlines out of the downloaded news file and score their tone.

    python -m research.prepare_news          # extract the headlines, then score them
    python -m research.prepare_news score    # only score what the headline cache already holds

Scoring is slow on a CPU (about 100 headlines a second) but is saved every
10,000 headlines, so it can be stopped and started again. Only one copy of
this should run at a time: each rewrites the same tone file.
"""

import sys

from research.news import build_cache, load_headlines
from research.sentiment import tone_of
from research.universe import STOCKS


def main(mode=""):
    if mode not in ("", "score"):
        raise SystemExit("usage: python -m research.prepare_news [score]")
    if mode == "":
        build_cache(STOCKS)
    headlines = load_headlines(STOCKS)
    print(f"{len(headlines)} usable headlines, {headlines['title'].nunique()} distinct", flush=True)
    tone_of(headlines["title"])
    print("done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:2])
