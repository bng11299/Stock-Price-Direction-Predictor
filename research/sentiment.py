"""The tone of a headline, scored by FinBERT.

FinBERT (Araci 2019) is a language model fine-tuned to label financial
sentences as positive, negative or neutral. It was trained on text from
before the years tested here, so it cannot know how those years turned out;
a newer general-purpose model could, which would be a leak.

The model version is pinned, and only its safetensors weights are loaded (a
plain data format; the older pickle format can run code when opened).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
MAX_TOKENS = 48  # headlines are short; longer ones are cut
# The file name carries the model version and token limit, so changing either starts a fresh cache.
CACHE = Path(f"data/raw/news_tone_{REVISION[:8]}_{MAX_TOKENS}.csv.gz")
COLUMNS = ["title", "tone"]


def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
    model.eval()
    index = {str(name).lower(): int(i) for i, name in model.config.id2label.items()}
    if set(index) != {"positive", "negative", "neutral"}:
        raise ValueError(f"unexpected labels in the sentiment model: {sorted(index)}")
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    return tokenizer, model, index


def score_titles(titles, model=None, batch_size=128, report_every=None):
    """Return tone = P(positive) - P(negative), between -1 and 1, for each title."""
    import torch

    titles = list(titles)
    if not all(isinstance(t, str) and t for t in titles):
        raise ValueError("every title must be a non-empty string")
    if not titles:
        return np.zeros(0, dtype=np.float32)
    tokenizer, network, index = model or load_model()

    order = np.argsort([len(t) for t in titles])  # similar lengths together: less padding
    tone = np.zeros(len(titles), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(titles), batch_size):
            rows = order[start : start + batch_size]
            batch = tokenizer([titles[i] for i in rows], padding=True, truncation=True, max_length=MAX_TOKENS,
                              return_tensors="pt")
            prob = torch.softmax(network(**batch).logits, dim=1).numpy()
            tone[rows] = prob[:, index["positive"]] - prob[:, index["negative"]]
            if report_every and (start // batch_size) % report_every == 0:
                print(f"scored {start + len(rows)} of {len(titles)} headlines", flush=True)
    return tone


def load_tone():
    """The cached tone of every headline scored so far, as a Series indexed by title."""
    if not CACHE.exists():
        return pd.Series(dtype="float32", name="tone")
    cached = pd.read_csv(CACHE, dtype={"title": str}, keep_default_na=False)
    if list(cached.columns) != COLUMNS:
        raise ValueError(f"{CACHE} does not have the expected columns {COLUMNS}")
    tone = pd.to_numeric(cached["tone"], errors="coerce")
    if tone.isna().any() or (tone.abs() > 1).any() or cached["title"].duplicated().any():
        raise ValueError(f"{CACHE} holds tones that are missing, out of range or duplicated")
    return pd.Series(tone.to_numpy(dtype="float32"), index=cached["title"], name="tone")


def tone_of(titles, chunk=10_000):
    """Tone for each title, scoring and caching any that have not been scored before."""
    wanted = pd.unique(pd.Series(list(titles), dtype=str))
    known = load_tone()
    missing = [t for t in wanted if t not in known.index]
    model = load_model() if missing else None
    for start in range(0, len(missing), chunk):
        part = missing[start : start + chunk]
        scores = pd.Series(score_titles(part, model=model, report_every=40), index=part, name="tone")
        known = pd.concat([known, scores])
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        partial = CACHE.with_name(CACHE.name + ".partial")
        known.rename_axis("title").reset_index().to_csv(partial, index=False, compression="gzip")
        os.replace(partial, CACHE)
        print(f"cached {len(known)} headline tones ({start + len(part)} of {len(missing)} new)", flush=True)
    return known.reindex(wanted)
