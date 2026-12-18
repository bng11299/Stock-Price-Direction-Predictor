import csv
import functools
import types

import numpy as np
import pandas as pd
import pytest

from research import news, run_news, sentiment
from research.events import event_score, rule_predictions
from research.news import (
    assign_news_days,
    build_cache,
    clean_title,
    extract_headlines,
    load_headlines,
)
from research.news_features import (
    MIN_STOCKS,
    NEWS,
    daily_tone,
    news_frames,
    news_table,
    session_view,
)
from research.run_events import select
from research.run_news import REFERENCE, candidates, check_news_looks_real
from tests.test_events import STOCKS, make_wide

HEADER = ["Unnamed: 0", "Date", "Article_title", "Stock_symbol", "Url", "Publisher", "Author", "Article",
          "Lsa_summary", "Luhn_summary", "Textrank_summary", "Lexrank_summary"]
NASDAQ = "https://www.nasdaq.com/articles/a-story"


def write_raw(path, rows, extra_text=""):
    """Write rows of (date, title, symbol[, url[, article]]) the way the FNSPID file is laid out."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for i, row in enumerate(rows):
            date, title, symbol, url, article = (list(row) + [NASDAQ, ""])[:5]
            writer.writerow([f"{i}.0", date, title, symbol, url, "", "", article, "", "", "", ""])
        handle.write(extra_text)


# --- reading the raw file


def test_headlines_of_the_wanted_stocks_are_pulled_out(tmp_path):
    path = tmp_path / "raw.csv"
    write_raw(path, [
        ("2020-06-05 06:30:54 UTC", "Apple shares rise", "AAPL"),
        ("2020-06-04 00:00:00 UTC", "Berkshire buys more", "BRK.B"),
        ("2020-06-03 00:00:00 UTC", "lower-case symbol", "aapl"),
        ("2020-06-02 00:00:00 UTC", "Another company", "ZZZZ"),
        ("2016-11-11 00:00:00 UTC", "A story with no stock at all", "", NASDAQ, "long text"),
        ("2019-01-02 00:00:00 UTC", "Under the old ticker", "FB"),
    ])

    found, counts = extract_headlines(path, ["AAPL", "BRK-B", "META"])

    assert list(found.columns) == ["Ticker", "stamp", "title"]
    assert list(found["Ticker"]) == ["AAPL", "BRK-B", "AAPL", "META"]
    assert list(found["stamp"])[:2] == ["2020-06-05 06:30:54", "2020-06-04 00:00:00"]
    assert counts["rows_read"] == 6 and counts["rows_for_these_stocks"] == 4 and counts["kept"] == 4


def test_only_articles_from_the_one_publisher_are_kept(tmp_path):
    path = tmp_path / "raw.csv"
    write_raw(path, [
        ("2020-06-01 00:00:00 UTC", "Kept", "AAPL", "https://www.nasdaq.com/articles/x"),
        ("2020-06-01 00:00:00 UTC", "Other publisher", "AAPL", "https://www.benzinga.com/news/x"),
        ("2020-06-01 00:00:00 UTC", "Look-alike host", "AAPL", "https://www.nasdaq.com.evil.example/x"),
        ("2020-06-01 00:00:00 UTC", "Not https", "AAPL", "http://www.nasdaq.com/articles/x"),
        ("2020-06-01 00:00:00 UTC", "No link", "AAPL", ""),
    ])

    found, counts = extract_headlines(path, ["AAPL"])

    assert list(found["title"]) == ["Kept"]
    assert counts["other_publisher"] == 4


def test_an_article_body_cannot_smuggle_in_a_headline(tmp_path):
    path = tmp_path / "raw.csv"
    body = f'First line.\n9.0,2021-01-05 00:00:00 UTC,Planted headline,AAPL,{NASDAQ},,,,,,,\nLast line, with "quotes".'
    write_raw(path, [("2021-01-04 00:00:00 UTC", "Real headline", "AAPL", NASDAQ, body)])

    found, _ = extract_headlines(path, ["AAPL"])

    assert list(found["title"]) == ["Real headline"]


def test_a_title_that_swallowed_other_rows_is_dropped(tmp_path):
    path = tmp_path / "raw.csv"
    swallowed = f'Start of a title,AAPL,{NASDAQ} 1.0,2020-06-02 00:00:00 UTC,Second title'
    write_raw(path, [("2020-06-01 00:00:00 UTC", swallowed, "AAPL"), ("2020-06-03 00:00:00 UTC", "Fine", "AAPL")])

    found, counts = extract_headlines(path, ["AAPL"])

    assert list(found["title"]) == ["Fine"] and counts["merged_rows"] == 1


@pytest.mark.parametrize("date", [
    "2020-06-05", "2020-06-05 06:30:54", "0000-01-01 00:00:00 UTC", "2020-06-05T06:30:54Z", "yesterday", "",
    "2020-06-05 06:30:54 UTC; DROP TABLE", "2020-02-30 00:00:00 UTC", "2020-13-01 00:00:00 UTC",
    "2020-06-05 99:99:99 UTC", "٢٠٢٠-06-05 06:30:54 UTC",
])
def test_rows_with_a_malformed_or_impossible_timestamp_are_dropped(date, tmp_path):
    path = tmp_path / "raw.csv"
    write_raw(path, [(date, "Bad date", "AAPL"), ("2020-06-05 06:30:54 UTC", "Good date", "AAPL")])

    found, counts = extract_headlines(path, ["AAPL"])

    assert list(found["title"]) == ["Good date"] and counts["bad_timestamp"] == 1


def test_titles_are_cleaned_and_cut_and_empty_ones_dropped(tmp_path):
    path = tmp_path / "raw.csv"
    write_raw(path, [
        ("2020-06-01 00:00:00 UTC", "  Two\twords\x00\x1b[31m and\na break  ", "AAPL"),
        ("2020-06-02 00:00:00 UTC", "x" * 5000, "AAPL"),
        ("2020-06-03 00:00:00 UTC", "   ", "AAPL"),
        ("2020-06-04 00:00:00 UTC", "", "AAPL"),
        ("2020-06-05 00:00:00 UTC", "In\u200bvisible \u202emarks\ufeff", "AAPL"),
    ])

    found, counts = extract_headlines(path, ["AAPL"])

    assert list(found["title"]) == ["Two words [31m and a break", "x" * 300, "In visible marks"]
    assert counts["empty_title"] == 2
    assert clean_title(None) is None and clean_title(float("nan")) is None and clean_title(5) is None


def test_a_line_with_too_many_fields_does_no_harm(tmp_path):
    path = tmp_path / "raw.csv"
    write_raw(path, [("2020-06-01 00:00:00 UTC", "Before", "AAPL")],
              extra_text=f"a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p\r\n5.0,2020-06-02 00:00:00 UTC,After,AAPL,{NASDAQ},,,,,,,\r\n")

    found, counts = extract_headlines(path, ["AAPL"])

    assert list(found["title"]) == ["Before", "After"] and counts["kept"] == 2


def test_a_symbol_that_only_looks_like_a_research_stock_is_not_accepted(tmp_path):
    path = tmp_path / "raw.csv"
    write_raw(path, [("2020-06-01 00:00:00 UTC", "Dotless i", "ıbm"), ("2020-06-01 00:00:00 UTC", "Real", "IBM")])

    found, _ = extract_headlines(path, ["IBM"])

    assert list(found["title"]) == ["Real"]


@pytest.mark.parametrize("tickers", [["AAPL", "aapl"], ["../x"], ["AAPL;"], [5], ["TOOLONGX"]])
def test_only_plain_symbols_can_be_asked_for(tickers, tmp_path):
    path = tmp_path / "raw.csv"
    write_raw(path, [])

    with pytest.raises(ValueError, match="plain upper-case symbols"):
        extract_headlines(path, tickers)


def test_a_file_with_nothing_wanted_gives_an_empty_table(tmp_path):
    path = tmp_path / "raw.csv"
    write_raw(path, [("2020-06-01 00:00:00 UTC", "Other", "ZZZZ")])

    found, counts = extract_headlines(path, ["AAPL"])
    assert len(found) == 0 and list(found.columns) == ["Ticker", "stamp", "title"] and counts["kept"] == 0


# --- the headline cache


@pytest.fixture
def raw(tmp_path, monkeypatch):
    folder = tmp_path / "news"
    folder.mkdir()
    monkeypatch.setattr(news, "RAW_DIR", folder)
    monkeypatch.setattr(news, "CACHE", tmp_path / "news_headlines.csv.gz")
    return folder


def test_the_cache_holds_each_headline_once_and_says_what_is_missing(raw, capsys):
    write_raw(raw / news.RAW_FILE, [
        ("2020-06-01 00:00:00 UTC", "Same story", "AAPL"),
        ("2020-06-01 00:00:00 UTC", "Same story", "AAPL"),
        ("2020-06-01 00:00:00 UTC", "Same story", "MSFT"),
        ("2023-11-06 00:00:00 UTC", "Later story", "AAPL"),
    ])

    built = build_cache(["AAPL", "MSFT", "NKE"])

    assert len(built) == 3 and not built.duplicated().any()
    out = capsys.readouterr().out
    assert "rows_read 4" in out and "none for: ['NKE']" in out
    assert news.CACHE.exists() and not news.CACHE.with_name(news.CACHE.name + ".partial").exists()
    assert sorted(load_headlines(["AAPL", "MSFT"])["title"]) == ["Later story", "Same story", "Same story"]
    assert list(load_headlines(["MSFT"])["title"]) == ["Same story"]


def test_a_missing_raw_file_is_reported(raw):
    with pytest.raises(ValueError, match="is missing"):
        build_cache(["AAPL"])
    assert not news.CACHE.exists()


def write_cache(rows):
    news.CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["Ticker", "stamp", "title"]).to_csv(news.CACHE, index=False, compression="gzip")


def test_headlines_are_dated_by_day_and_late_ones_moved_to_the_next(raw):
    write_cache([
        ("AAPL", "2020-06-01 00:00:00", "midnight"),
        ("AAPL", "2020-06-01 18:59:59", "evening"),
        ("AAPL", "2020-06-01 19:00:00", "late"),
        ("AAPL", "2020-06-30 23:10:00", "late on the last of the month"),
    ])

    days = load_headlines(["AAPL"]).set_index("title")["day"].dt.strftime("%Y-%m-%d")

    assert days.to_dict() == {"midnight": "2020-06-01", "evening": "2020-06-01", "late": "2020-06-02",
                              "late on the last of the month": "2020-07-01"}


def test_headlines_after_the_cut_off_are_never_loaded(raw):
    write_cache([
        ("AAPL", "2021-12-31 00:00:00", "last day"),
        ("AAPL", "2021-12-31 20:00:00", "late on the last day"),   # counts as 1 January
        ("AAPL", "2022-01-03 00:00:00", "after"),
        ("AAPL", "2023-11-30 00:00:00", "last good day"),
        ("AAPL", "2023-12-01 00:00:00", "unreliable tail"),
        ("AAPL", "2024-02-01 00:00:00", "impossible"),
    ])

    assert list(load_headlines(["AAPL"], end="2021-12-31")["title"]) == ["last day"]
    assert list(load_headlines(["AAPL"], end="2023-12-31")["title"]) == [
        "last day", "late on the last day", "after", "last good day"]
    assert list(load_headlines(["AAPL"])["title"]) == ["last day", "late on the last day", "after", "last good day"]


def test_a_cache_with_the_wrong_columns_or_a_bad_timestamp_is_rejected(raw):
    write_cache([("AAPL", "2021-12-31 00:00:00", "ok")])
    pd.read_csv(news.CACHE).rename(columns={"stamp": "when"}).to_csv(news.CACHE, index=False, compression="gzip")
    with pytest.raises(ValueError, match="expected columns"):
        load_headlines(["AAPL"])

    for bad in ["31 December 2021", "2021-02-30 00:00:00", "2021-12-31 00:00:00 UTC"]:
        write_cache([("AAPL", bad, "bad")])
        with pytest.raises(ValueError, match="not a real"):
            load_headlines(["AAPL"])


# --- which trading day a headline can first be used on


DAYS = pd.bdate_range("2024-01-02", "2024-08-30").difference(pd.DatetimeIndex(["2024-07-04"]))


def usable(*dated):
    headlines = pd.DataFrame({"Ticker": "AAA", "day": pd.to_datetime(list(dated)), "title": "t"})
    return list(assign_news_days(headlines, DAYS)["Date"].dt.strftime("%Y-%m-%d"))


@pytest.mark.parametrize(("dated", "expected"), [
    ("2024-03-05", "2024-03-06"),  # Tuesday -> Wednesday
    ("2024-03-01", "2024-03-04"),  # Friday -> Monday
    ("2024-03-02", "2024-03-04"),  # Saturday -> Monday
    ("2024-03-03", "2024-03-04"),  # Sunday -> Monday
    ("2024-07-03", "2024-07-05"),  # the day before a holiday
    ("2024-07-04", "2024-07-05"),  # the holiday itself
])
def test_a_headline_is_usable_on_the_first_trading_day_after_its_date(dated, expected):
    assert usable(dated) == [expected]


def test_a_headline_is_never_usable_on_the_day_it_is_dated():
    every_day = pd.date_range("2024-01-02", "2024-08-29")
    headlines = pd.DataFrame({"Ticker": "AAA", "day": every_day, "title": "t"})

    out = assign_news_days(headlines, DAYS)

    assert len(out) == len(every_day)
    assert (out["Date"] > out["day"]).all() and (out["Date"] - out["day"]).max() <= pd.Timedelta(days=4)


def test_headlines_outside_the_calendar_are_dropped():
    assert usable("2023-12-29", "2024-08-30", "2024-09-10") == []
    assert usable("2024-08-29") == ["2024-08-30"]
    empty = pd.DataFrame({"Ticker": [], "day": pd.to_datetime([]), "title": []})
    assert len(assign_news_days(empty, DAYS)) == 0


# --- scoring tone


class FakeTokenizer:
    """Stands in for the real tokenizer: each title's 'encoding' is the number it ends with."""

    def __call__(self, titles, padding, truncation, max_length, return_tensors):
        import torch

        assert padding is True and truncation is True and max_length == sentiment.MAX_TOKENS and return_tensors == "pt"
        return {"value": torch.tensor([[float(t.split()[-1])] for t in titles])}


def fake_network(index):
    """Stands in for the model: pushes the 'positive' score up and the 'negative' one down by the title's number."""
    def network(value):
        import torch

        logits = torch.zeros(len(value), 3)
        logits[:, index["positive"]] = value[:, 0]
        logits[:, index["negative"]] = -value[:, 0]
        return types.SimpleNamespace(logits=logits)
    return network


@pytest.mark.parametrize("index", [
    {"positive": 0, "negative": 1, "neutral": 2}, {"negative": 0, "neutral": 1, "positive": 2},
])
def test_each_title_gets_its_own_tone_with_the_right_sign(index):
    values = [2.0, -3.0, 0.0, 1.0, -0.5, 4.0, -1.5]
    titles = [("word " * (7 - i)) + str(v) for i, v in enumerate(values)]  # lengths differ, so batches are re-ordered

    tone = sentiment.score_titles(titles, model=(FakeTokenizer(), fake_network(index), index), batch_size=3)

    expected = [(np.exp(v) - np.exp(-v)) / (np.exp(v) + np.exp(-v) + 1) for v in values]
    assert tone == pytest.approx(expected, abs=1e-5)
    assert len(sentiment.score_titles([], model="unused")) == 0


@pytest.mark.parametrize("titles", [["ok", ""], ["ok", None], ["ok", 5]])
def test_only_real_text_is_scored(titles):
    with pytest.raises(ValueError, match="non-empty string"):
        sentiment.score_titles(titles, model="unused")


def test_the_model_is_loaded_at_its_pinned_version_from_the_safe_file_format(monkeypatch):
    import transformers

    asked = {}

    class FakeModel:
        config = types.SimpleNamespace(id2label={0: "positive", 1: "negative", 2: "neutral"})

        def eval(self):
            asked["eval"] = True

    def tokenizer_from(name, **kwargs):
        asked["tokenizer"] = (name, kwargs)
        return "tokenizer"

    def model_from(name, **kwargs):
        asked["model"] = (name, kwargs)
        return FakeModel()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer_from)
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", model_from)

    tokenizer, _, index = sentiment.load_model()

    assert tokenizer == "tokenizer" and index == {"positive": 0, "negative": 1, "neutral": 2} and asked["eval"]
    assert asked["tokenizer"] == (sentiment.MODEL, {"revision": sentiment.REVISION})
    assert asked["model"] == (sentiment.MODEL, {"revision": sentiment.REVISION, "use_safetensors": True})
    assert len(sentiment.REVISION) == 40 and sentiment.REVISION[:8] in sentiment.CACHE.name

    FakeModel.config = types.SimpleNamespace(id2label={0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})
    with pytest.raises(ValueError, match="unexpected labels"):
        sentiment.load_model()


@pytest.fixture
def tone_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(sentiment, "CACHE", tmp_path / "news_tone.csv.gz")
    calls = []

    def fake_score(titles, model=None, batch_size=128, report_every=None):
        calls.append(list(titles))
        return np.array([len(t) / 100 for t in titles], dtype=np.float32)

    monkeypatch.setattr(sentiment, "score_titles", fake_score)
    monkeypatch.setattr(sentiment, "load_model", lambda: "model")
    return calls


def test_each_headline_is_scored_once_and_then_read_from_the_cache(tone_cache):
    first = sentiment.tone_of(["aa", "bbbb", "aa", "NA", "null"])
    assert first.to_dict() == pytest.approx({"aa": 0.02, "bbbb": 0.04, "NA": 0.02, "null": 0.04})
    assert tone_cache == [["aa", "bbbb", "NA", "null"]]

    second = sentiment.tone_of(["bbbb", "cccccc", "NA"])
    assert second.to_dict() == pytest.approx({"bbbb": 0.04, "cccccc": 0.06, "NA": 0.02})
    assert tone_cache[1:] == [["cccccc"]]
    assert len(sentiment.load_tone()) == 5


def test_scoring_is_saved_as_it_goes(tone_cache):
    sentiment.tone_of([f"title {i}" for i in range(25)], chunk=10)

    assert [len(batch) for batch in tone_cache] == [10, 10, 5]
    assert len(sentiment.load_tone()) == 25


@pytest.mark.parametrize("rows", [
    [("a", 1.5)], [("a", "high")], [("a", 0.1), ("a", 0.2)], [("a", float("nan"))],
])
def test_a_tone_cache_with_impossible_values_is_rejected(rows, tone_cache):
    pd.DataFrame(rows, columns=["title", "tone"]).to_csv(sentiment.CACHE, index=False, compression="gzip")

    with pytest.raises(ValueError, match="missing, out of range or duplicated"):
        sentiment.load_tone()


@pytest.mark.network
def test_the_tone_model_tells_good_news_from_bad():
    good, bad, flat = sentiment.score_titles([
        "Shares surge after the company beats profit estimates and raises its outlook",
        "Stock plunges as the company cuts its forecast and warns of losses",
        "Company to present at an investor conference next week",
    ])

    assert good > 0.5 and bad < -0.5 and abs(flat) < 0.3


# --- daily news features


def make_daily(days, seed=0, share=0.6):
    """Random headlines: each stock has news on about `share` of days."""
    rng = np.random.default_rng(seed)
    rows = [(day, stock, int(rng.integers(1, 6)), float(rng.uniform(-1, 1)))
            for day in days for stock in STOCKS if rng.random() < share]
    return pd.DataFrame(rows, columns=["Date", "Ticker", "n", "tone"])


@pytest.fixture(scope="module")
def made():
    wide, _ = make_wide()
    daily = make_daily(wide["Close"].index)
    return wide, daily, news_frames(wide, daily)


def test_news_features_use_no_prices_at_all(made):
    wide, daily, frames = made
    rng = np.random.default_rng(1)
    other = {name: frame * rng.uniform(0.5, 2.0, frame.shape) for name, frame in wide.items()}
    again = news_frames(other, daily)

    for name in [*NEWS, "news_tone_rank", "news_strong", "has_news"]:
        pd.testing.assert_frame_equal(frames[name], again[name], obj=name)
    assert not np.allclose(frames["x_fwd1"].stack(), again["x_fwd1"].stack())
    assert not [name for name in NEWS if name.startswith(("y_", "x_"))]


def test_news_features_do_not_use_later_news(made):
    wide, daily, frames = made
    days = wide["Close"].index
    cut = 900
    changed = daily.copy()
    later = changed["Date"] > days[cut]
    changed.loc[later, "tone"] = -changed.loc[later, "tone"]
    changed.loc[later, "n"] += 3
    again = news_frames(wide, changed)

    for name in [*NEWS, "news_tone_rank", "news_strong"]:
        pd.testing.assert_frame_equal(frames[name].iloc[: cut + 1], again[name].iloc[: cut + 1], obj=name)
    assert not np.allclose(frames["news_tone"].iloc[cut + 5 :].stack(), again["news_tone"].iloc[cut + 5 :].stack())


def test_news_features_match_their_definitions(made):
    wide, daily, frames = made
    days = wide["Close"].index
    stock = "S07"
    tone = daily.pivot(index="Date", columns="Ticker", values="tone").reindex(index=days, columns=STOCKS)
    n = daily.pivot(index="Date", columns="Ticker", values="n").reindex(index=days, columns=STOCKS).fillna(0)
    t = next(i for i in range(400, 500) if not np.isnan(tone[stock].iloc[i]))
    table = news_table(frames).set_index(["Date", "Ticker"])
    row = table.loc[(days[t], stock)]

    today = tone.iloc[t]
    below, above = (today <= today[stock]).sum(), (today >= today[stock]).sum()
    assert row["news_n"] == n[stock].iloc[t]
    assert row["news_tone"] == pytest.approx(today[stock], rel=1e-5)
    assert row["news_tone_x"] == pytest.approx(today[stock] - today.median(), rel=1e-4, abs=1e-6)
    assert row["news_tone_rank"] == pytest.approx(below / today.notna().sum(), rel=1e-4)
    assert row["news_strong"] == float(below <= 0.2 * today.notna().sum() or above <= 0.2 * today.notna().sum())
    assert row["news_tone_surprise"] == pytest.approx(today[stock] - tone[stock].iloc[t - 60 : t].mean(), rel=1e-3, abs=1e-5)
    assert row["news_surge"] == pytest.approx(n[stock].iloc[t] / n[stock].iloc[t - 60 : t].mean(), rel=1e-4)
    assert row["news_tone_5"] == pytest.approx(tone[stock].iloc[t - 4 : t + 1].mean(), rel=1e-4, abs=1e-6)
    assert row["news_n_5"] == n[stock].iloc[t - 4 : t + 1].sum()

    assert len(table) == frames["has_news"].sum().sum() == len(daily)
    assert table["news_tone"].notna().all()


def test_stocks_are_only_compared_when_enough_of_them_have_news():
    wide, _ = make_wide()
    days = wide["Close"].index
    few = pd.DataFrame({"Date": days[300], "Ticker": STOCKS[: MIN_STOCKS - 1], "n": 1, "tone": 0.5})
    enough = pd.DataFrame({"Date": days[301], "Ticker": STOCKS[:MIN_STOCKS], "n": 1,
                           "tone": np.linspace(-1, 1, MIN_STOCKS)})
    uneven = pd.DataFrame({"Date": days[302], "Ticker": STOCKS[:14], "n": 1, "tone": np.linspace(-1, 1, 14)})
    frames = news_frames(wide, pd.concat([few, enough, uneven], ignore_index=True))

    assert frames["news_tone"].iloc[300].notna().sum() == MIN_STOCKS - 1
    assert frames["news_tone_x"].iloc[300].isna().all() and frames["news_strong"].iloc[300].isna().all()
    assert frames["news_tone_x"].iloc[301].notna().sum() == MIN_STOCKS
    # The two most positive and the two most negative of ten; and the same number on each side of fourteen.
    assert list(frames["news_strong"].iloc[301].dropna()) == [1, 1, 0, 0, 0, 0, 0, 0, 1, 1]
    assert list(frames["news_strong"].iloc[302].dropna()) == [1, 1] + [0] * 10 + [1, 1]


def test_a_stocks_usual_tone_needs_ten_days_of_news_behind_it():
    wide, _ = make_wide()
    days = wide["Close"].index
    thin = pd.DataFrame({"Date": list(days[300:305]) + [days[310]], "Ticker": "S00", "n": 1, "tone": 0.5})
    thick = pd.DataFrame({"Date": list(days[290:302]) + [days[310]], "Ticker": "S01", "n": 1, "tone": 0.5})
    frames = news_frames(wide, pd.concat([thin, thick], ignore_index=True))

    assert np.isnan(frames["news_tone_surprise"]["S00"].iloc[310])
    assert frames["news_tone_surprise"]["S01"].iloc[310] == pytest.approx(0.0)


def test_news_for_unknown_stocks_days_or_missing_prices_is_ignored(made):
    wide, daily, frames = made
    days = wide["Close"].index
    extra = pd.DataFrame({"Date": [days[5], pd.Timestamp("1999-01-04"), days[5]], "Ticker": ["NOPE", "S01", "SPY"],
                          "n": 1, "tone": 0.3})
    again = news_frames(wide, pd.concat([daily, extra], ignore_index=True))
    pd.testing.assert_frame_equal(again["news_tone"], frames["news_tone"])

    gappy = {name: frame.copy() for name, frame in wide.items()}
    for frame in gappy.values():
        frame.loc[days[:200], "S03"] = np.nan
    without = news_frames(gappy, daily)
    assert without["news_tone"]["S03"].iloc[:200].isna().all() and (without["news_n"]["S03"].iloc[:200] == 0).all()


def test_the_session_outcome_is_the_same_days_open_to_close(made):
    wide, _, frames = made
    close, open_ = wide["Close"][STOCKS], wide["Open"][STOCKS]
    table = news_table(frames)
    row = table.iloc[len(table) // 2]
    intra = close.loc[row["Date"]] / open_.loc[row["Date"]] - 1

    assert row["x_session"] == pytest.approx(intra[row["Ticker"]] - intra.median(), rel=1e-3, abs=1e-6)
    assert row["y_session"] == float(intra[row["Ticker"]] > intra.median())

    view = session_view(table)
    assert (view["y_x1"] == table["y_session"]).all() and (view["x_fwd1"] == table["x_session"]).all()
    assert "y_session" not in view.columns and (view["y_x5"].dropna() == table["y_x5"].dropna()).all()


def test_beating_the_median_is_exactly_a_coin_flip_even_with_an_odd_number_of_stocks(made):
    wide, daily, _ = made
    odd = {name: frame.drop(columns="S39") for name, frame in wide.items()}  # 39 stocks: one of them is the median
    frames = news_frames(odd, daily)

    for label, ret in [("y_session", "x_session"), ("y_x1", "x_fwd1"), ("y_x5", "x_fwd5")]:
        known = frames[label].iloc[10:-10]
        assert (known.notna().sum(axis=1) == 38).all()                # the median stock itself is left out
        assert (known.mean(axis=1) == 0.5).all()
        assert (frames[ret].iloc[10:-10][known.isna()].stack().dropna() == 0).all()


def test_daily_tone_counts_and_averages_headlines():
    headlines = pd.DataFrame({
        "Date": pd.to_datetime(["2020-01-02"] * 4 + ["2020-01-03"]),
        "Ticker": ["A", "A", "A", "B", "A"], "tone": [0.1, 0.2, 0.9, -1.0, 0.5],
    })
    daily = daily_tone(headlines).set_index(["Date", "Ticker"])

    assert daily.loc[(pd.Timestamp("2020-01-02"), "A")].to_dict() == pytest.approx({"n": 3, "tone": 0.4})
    assert len(daily) == 3


# --- the run: what was fixed in advance


def test_the_candidate_list_is_the_one_described():
    listed = candidates()
    ids = [c["id"] for c in listed]

    assert len(ids) == 13 and len(set(ids)) == 13
    assert REFERENCE in ids
    assert sum(c["group"] == "rule" for c in listed) == 9
    assert sum(c["group"] == "model" for c in listed) == 4
    assert run_news.NEWS_TEST_END == "2023-12-31" and max(run_news.NEWS_TEST_YEARS) == 2023
    assert max(run_news.NEWS_VALIDATION_YEARS) < min(run_news.NEWS_TEST_YEARS)
    assert pd.Timestamp(run_news.NEWS_EXPLORATION_END).year == max(run_news.NEWS_VALIDATION_YEARS)
    assert pd.Timestamp(run_news.NEWS_FIT_END).year < min(run_news.NEWS_VALIDATION_YEARS)


def test_selection_uses_the_news_reference():
    rows = [{**c, "edge_t": 0.0, "ret_t": 0.0} for c in candidates()]
    assert select(pd.DataFrame(rows), REFERENCE) == [{"role": "reference", "id": REFERENCE, "chosen_on": "edge_t"}]

    rows[3].update(edge_t=3.5)
    picks = select(pd.DataFrame(rows), REFERENCE)
    assert [p["id"] for p in picks] == [rows[3]["id"], REFERENCE]


@pytest.mark.parametrize(("test_t", "validation_t", "expected"), [
    (2.6, 4.0, True), (2.57, 4.0, False), (-3.5, 4.0, False), (-3.5, -4.0, True), (float("nan"), 4.0, False),
])
def test_a_test_result_needs_the_bar_and_the_same_sign(test_t, validation_t, expected):
    assert run_news.is_confirmed(test_t, validation_t) is expected


def test_a_pick_is_judged_only_on_the_measure_it_was_chosen_on():
    validation = pd.DataFrame([{"id": "a", "edge_t": 4.0, "ret_t": -1.0}, {"id": "b", "edge_t": 9.0, "ret_t": 9.0}])
    weak_edge_strong_return = {"edge_t": 1.0, "ret_t": 5.0}

    assert run_news.judge({"id": "a", "chosen_on": "edge_t"}, weak_edge_strong_return, validation) == (4.0, 1.0, False)
    assert run_news.judge({"id": "a", "chosen_on": "ret_t"}, weak_edge_strong_return, validation) == (-1.0, 5.0, False)
    assert run_news.judge({"id": "a", "chosen_on": "edge_t"}, {"edge_t": 3.0, "ret_t": -5.0}, validation) == (4.0, 3.0, True)


@pytest.mark.parametrize("c", candidates(), ids=lambda c: c["id"])
def test_each_candidate_is_scored_on_its_own_signal_and_outcome(c, monkeypatch):
    table = pd.DataFrame({
        "Date": pd.Timestamp("2020-01-02"), "Ticker": list("ABCD"),
        "news_tone": [0.5, -0.5, 0.1, 0.0], "news_tone_x": [0.4, -0.6, 0.0, -0.1], "news_tone_surprise": [0.2, 0.0, -0.3, 0.1],
        "news_strong": [1.0, 1.0, 0.0, 0.0],
        "y_x1": 11.0, "x_fwd1": 12.0, "y_x5": 51.0, "x_fwd5": 52.0, "y_session": 91.0, "x_session": 92.0,
    })
    seen = {}

    def spy_rule(data, horizon, years, days, signal="ear"):
        seen.update(kind="rule", data=data, horizon=horizon, years=years, signal=signal)
        return "rule predictions"

    def spy_model(data, horizon, features, model, years, days, signal="ear"):
        seen.update(kind="model", data=data, horizon=horizon, years=years, signal=signal, features=features, model=model)
        return "model predictions"

    def spy_score(pred, horizon, days):
        seen.update(scored=pred, score_horizon=horizon)
        return "score"

    monkeypatch.setattr(run_news, "rule_predictions", spy_rule)
    monkeypatch.setattr(run_news, "event_walk_forward", spy_model)
    monkeypatch.setattr(run_news, "event_score", spy_score)

    pred = run_news.predict(c, "days", table, [2020])
    assert run_news.summarise(c, pred, "days") == "score"

    days_ahead = {"session": 1, "k1": 1, "k5": 5}[c["horizon"]]
    assert seen["kind"] == c["group"] and seen["scored"] == f"{c['group']} predictions"
    assert seen["horizon"] == seen["score_horizon"] == days_ahead and seen["years"] == [2020]
    # The outcome columns the scorer will read hold the right outcome: 9x = session, 1x = next day, 5x = five days.
    label, ret = f"y_x{days_ahead}", f"x_fwd{days_ahead}"
    marker = {"session": 90, "k1": 10, "k5": 50}[c["horizon"]]
    assert (seen["data"][label] == marker + 1).all() and (seen["data"][ret] == marker + 2).all()

    if c["group"] == "model":
        assert seen["features"] == NEWS and seen["model"] == c["model"] and seen["signal"] == "news_tone"
        assert list(seen["data"]["Ticker"]) == list("ABCD")
    else:
        signal = {"tone": "news_tone_x", "strong": "news_tone_x", "surprise": "news_tone_surprise"}[c["features"]]
        assert seen["signal"] == signal
        expected = {"tone": list("ABD"), "strong": list("AB"), "surprise": list("ACD")}[c["features"]]
        assert list(seen["data"]["Ticker"]) == expected  # no signal at exactly zero; strong only where flagged


# --- the whole run on made-up data


@functools.cache
def make_story(seed=7, follow=0.0):
    """Made-up prices and headlines. Each headline's tone leans toward how its stock
    did (against the median) on the day it is dated; with `follow`, the stock's next
    session is also pushed that much, open to close, in the direction of the tone.
    Each day opens near the previous close, so a day's move shows up in its own session.
    The result is shared between tests, so tests must not change it in place."""
    wide, _ = make_wide(seed=seed)
    days = wide["Close"].index
    rng = np.random.default_rng(seed)
    returns = wide["Close"][STOCKS].pct_change()
    past = np.sign(returns.sub(returns.median(axis=1), axis=0).to_numpy())

    has_news = rng.random(past.shape) < 0.6
    has_news[:70] = False
    has_news[-1] = False
    tone = np.clip(0.6 * past + rng.normal(0, 0.4, past.shape), -1, 1)
    stamps = days.strftime("%Y-%m-%d 00:00:00")
    rows, tones = [], {}
    for i, s in zip(*np.nonzero(has_news)):
        title = f"{STOCKS[s]} story {i}"
        rows.append((STOCKS[s], stamps[i], title))
        tones[title] = float(tone[i, s])
    push_values = np.zeros(past.shape)
    push_values[1:] = np.where(has_news[:-1], follow * np.sign(tone[:-1]), 0.0)
    push = pd.DataFrame(push_values, index=days, columns=STOCKS)

    close = wide["Close"][STOCKS] * (1 + push).cumprod()
    open_ = (close.shift(1) * np.exp(rng.normal(0, 0.002, close.shape))).fillna(close)
    wide["Close"][STOCKS], wide["Open"][STOCKS] = close, open_
    wide["High"][STOCKS] = np.maximum(open_, close) * 1.002
    wide["Low"][STOCKS] = np.minimum(open_, close) * 0.998
    headlines = pd.DataFrame(rows, columns=["Ticker", "stamp", "title"])
    return wide, headlines, pd.Series(tones, name="tone")


def dated(headlines):
    return headlines.assign(day=pd.to_datetime(headlines["stamp"].str[:10]))


@pytest.fixture
def fake_run(tmp_path, monkeypatch):
    wide, headlines, tones = make_story(follow=0.001)

    def load_panel(end=None):
        return {name: frame[frame.index <= pd.Timestamp(end)] if end else frame for name, frame in wide.items()}

    def fake_load_headlines(tickers, end=None):
        out = dated(headlines)
        return out[out["day"] <= pd.Timestamp(end)] if end else out

    monkeypatch.setattr(run_news, "load_panel", load_panel)
    monkeypatch.setattr(run_news, "load_headlines", fake_load_headlines)
    monkeypatch.setattr(run_news, "load_tone", lambda: tones)
    monkeypatch.setattr(run_news, "NEWS_FIT_END", "2017-12-31")
    monkeypatch.setattr(run_news, "NEWS_EXPLORATION_END", "2019-12-31")
    monkeypatch.setattr(run_news, "NEWS_VALIDATION_YEARS", [2018, 2019])
    monkeypatch.setattr(run_news, "NEWS_TEST_YEARS", [2020])
    monkeypatch.setattr(run_news, "NEWS_TEST_END", "2020-06-30")
    monkeypatch.setattr(run_news, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run_news, "VALIDATION_FILE", tmp_path / "news_validation.csv")
    monkeypatch.setattr(run_news, "TEST_FILE", tmp_path / "news_test.csv")
    return wide, headlines, tones


def test_nothing_after_the_cut_off_is_loaded(fake_run):
    days, frames, table = run_news.load("2018-12-31")

    assert days.max() == pd.Timestamp("2018-12-31") and table["Date"].max() <= days.max()
    assert frames["has_news"].index.max() == days.max()
    assert table[table["Date"] > days[-5]]["y_x5"].isna().all()


def test_the_run_stops_if_a_loader_hands_back_later_data(fake_run, monkeypatch):
    wide, _, _ = fake_run

    monkeypatch.setattr(run_news, "load_panel", lambda end=None: wide)
    with pytest.raises(ValueError, match="after 2018-12-31"):
        run_news.load("2018-12-31")


def test_the_run_stops_if_later_headlines_are_handed_back(fake_run, monkeypatch):
    _, headlines, _ = fake_run

    monkeypatch.setattr(run_news, "load_headlines", lambda tickers, end=None: dated(headlines))
    with pytest.raises(ValueError, match="after 2018-12-31"):
        run_news.load("2018-12-31")


def test_the_run_never_scores_tone_itself_and_stops_if_one_is_missing(fake_run, monkeypatch):
    _, _, tones = fake_run
    assert not hasattr(run_news, "tone_of")

    monkeypatch.setattr(run_news, "load_tone", lambda: tones.iloc[50:])
    with pytest.raises(ValueError, match="50 headlines have no tone"):
        run_news.load("2020-06-30")


def test_validation_then_test_scores_the_selected_candidates_once(fake_run, tmp_path, capsys):
    with pytest.raises(ValueError, match="run the validation first"):
        run_news.run_test()

    validation = run_news.run_validation()
    by_id = validation.set_index("id")
    assert list(validation["id"]) == [c["id"] for c in candidates()]
    assert by_id.loc[REFERENCE, "accuracy"] > 0.53 and by_id.loc[REFERENCE, "ret_t"] > 5
    assert 5 < by_id.loc[REFERENCE, "ret_bps"] < 15                       # a 10 bp push was planted
    assert by_id.loc["rule/strong/none/session", "n"] < 0.5 * by_id.loc[REFERENCE, "n"]
    # The push lasts one session only, so nothing should show after it, for rules or fitted models.
    for later in ["rule/tone/none/k1", "rule/tone/none/k5", "model/news/logit/k1", "model/news/hgb/k1"]:
        assert abs(by_id.loc[later, "ret_t"]) < 3 and abs(by_id.loc[later, "edge_t"]) < 3
    assert by_id.loc["model/news/logit/session", "ret_t"] > 5
    assert by_id["baseline"].between(0.47, 0.53).all()
    out = capsys.readouterr().out
    assert "going to the test period" in out and REFERENCE in out

    picks = select(validation, REFERENCE)
    result = run_news.run_test()
    overall = result[result["year"] == "all"].set_index("id")
    assert list(overall.index) == [p["id"] for p in picks]
    assert set(result["year"]) == {"all", "2020"}
    assert bool(overall.loc[REFERENCE, "confirmed"]) and overall.loc[REFERENCE, "accuracy"] > 0.53

    with pytest.raises(ValueError, match="already been scored"):
        run_news.run_test()


def test_a_test_run_that_dies_half_way_cannot_be_repeated(fake_run, tmp_path, monkeypatch):
    run_news.run_validation()
    real = run_news.summarise

    def dies(c, pred, days):
        raise RuntimeError("power cut")

    monkeypatch.setattr(run_news, "summarise", dies)
    with pytest.raises(RuntimeError, match="power cut"):
        run_news.run_test()
    assert (tmp_path / "news_test.csv").exists()

    monkeypatch.setattr(run_news, "summarise", real)
    with pytest.raises(ValueError, match="already been scored"):
        run_news.run_test()


def test_the_run_stops_before_scoring_if_the_headlines_do_not_look_real(fake_run, tmp_path, monkeypatch):
    _, _, tones = fake_run
    shuffled = pd.Series(np.random.default_rng(3).permutation(tones.to_numpy()), index=tones.index)
    monkeypatch.setattr(run_news, "load_tone", lambda: shuffled)

    with pytest.raises(ValueError, match="does not line up"):
        run_news.run_validation()
    assert not (tmp_path / "news_validation.csv").exists()


def test_the_rule_finds_nothing_when_tone_says_nothing_about_the_future():
    wide, headlines, tones = make_story(follow=0.0)
    days, frames = frames_for(wide, headlines, tones)
    table = news_table(frames)

    for data, horizon in [(session_view(table), 1), (table, 1), (table, 5)]:
        result = event_score(rule_predictions(data, horizon, [2018, 2019], days, signal="news_tone_x"), horizon, days)
        assert 0.47 < result["accuracy"] < 0.53
        assert abs(result["edge_t"]) < 3 and abs(result["ret_t"]) < 3


# --- the check that the headlines are real


def frames_for(wide, headlines, tones):
    days = wide["Close"].index
    usable_on = assign_news_days(dated(headlines), days)
    return days, news_frames(wide, daily_tone(usable_on.assign(tone=tones.reindex(usable_on["title"]).to_numpy())))


@pytest.fixture
def periods(monkeypatch):
    monkeypatch.setattr(run_news, "NEWS_FIT_END", "2017-12-31")
    monkeypatch.setattr(run_news, "NEWS_EXPLORATION_END", "2019-12-31")


def test_headlines_that_follow_the_price_pass_the_check(periods, capsys):
    days, frames = frames_for(*make_story())

    check_news_looks_real(frames, days)
    assert "stock-days with headlines" in capsys.readouterr().out


def test_tone_unrelated_to_the_price_does_not_pass(periods):
    wide, headlines, tones = make_story()
    shuffled = pd.Series(np.random.default_rng(3).permutation(tones.to_numpy()), index=tones.index)
    days, frames = frames_for(wide, headlines, shuffled)

    with pytest.raises(ValueError, match="does not line up"):
        check_news_looks_real(frames, days)


def test_headlines_dated_a_day_late_do_not_pass(periods):
    wide, headlines, tones = make_story()
    late = headlines.assign(stamp=(pd.to_datetime(headlines["stamp"]) + pd.offsets.BDay(1)).dt.strftime("%Y-%m-%d 00:00:00"))
    days, frames = frames_for(wide, late, tones)

    with pytest.raises(ValueError, match="does not line up"):
        check_news_looks_real(frames, days)


@pytest.mark.parametrize("share", [0.25, 0.5, 1.0])
def test_headlines_dated_a_day_early_do_not_pass(share, periods):
    """The dangerous direction: a headline dated before it was written would be used in the very session it describes."""
    wide, headlines, tones = make_story()
    early = np.random.default_rng(5).random(len(headlines)) < share
    stamp = pd.to_datetime(headlines["stamp"])
    shifted = headlines.assign(stamp=stamp.where(~early, stamp - pd.offsets.BDay(1)).dt.strftime("%Y-%m-%d 00:00:00"))
    days, frames = frames_for(wide, shifted, tones)

    with pytest.raises(ValueError, match="dated earlier than they were written|does not line up"):
        check_news_looks_real(frames, days)


def test_too_little_recent_coverage_does_not_pass(periods):
    wide, headlines, tones = make_story()
    old_only = headlines[pd.to_datetime(headlines["stamp"]) < "2017-01-01"]   # plenty overall, none in the last three years
    days, frames = frames_for(wide, old_only, tones)

    with pytest.raises(ValueError, match="stock-days have headlines"):
        check_news_looks_real(frames, days)


def test_the_check_only_looks_at_the_exploration_years(monkeypatch):
    wide, headlines, tones = make_story()
    days = wide["Close"].index
    # Tone lines up with prices only after day 800; the check may look no further than day 799.
    early = pd.to_datetime(headlines["stamp"].str[:10]) <= days[799]
    mixed = tones.copy()
    mixed[headlines.loc[early, "title"]] = np.random.default_rng(4).permutation(tones[headlines.loc[early, "title"]].to_numpy())
    monkeypatch.setattr(run_news, "NEWS_FIT_END", str(days[500].date()))
    monkeypatch.setattr(run_news, "NEWS_EXPLORATION_END", str(days[799].date()))
    days, frames = frames_for(wide, headlines, mixed)

    with pytest.raises(ValueError, match="does not line up"):
        check_news_looks_real(frames, days)


def test_the_strong_rule_only_scores_the_strongest_fifths(fake_run):
    days, _, table = run_news.load("2019-12-31")
    by_id = {c["id"]: c for c in candidates()}

    everyone = run_news.predict(by_id["rule/tone/none/k1"], days, table, [2019])
    strong = run_news.predict(by_id["rule/strong/none/k1"], days, table, [2019])
    expected = table[(table["Date"].dt.year == 2019) & (table["news_strong"] == 1)].dropna(subset=["y_x1", "news_tone_x"])

    assert len(strong) == len(expected)
    assert 0.3 * len(everyone) < len(strong) < 0.5 * len(everyone)
