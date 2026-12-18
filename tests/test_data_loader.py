import sys
import types

import pandas as pd
import pytest

from src import data_loader
from src.data_loader import clean_prices, load_prices, validate_date, validate_ticker
from tests.conftest import make_prices


@pytest.mark.parametrize(
    "raw, expected",
    [("AAPL", "AAPL"), ("aapl", "AAPL"), (" msft ", "MSFT"), ("BRK-B", "BRK-B"), ("BF.B", "BF.B")],
)
def test_validate_ticker_accepts_real_symbols(raw, expected):
    assert validate_ticker(raw) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        " ",
        "../../etc/passwd",
        "..\\..\\secrets",
        "AAPL/..",
        "AAPL;rm -rf",
        "AAPL MSFT",
        "AAPL\nMSFT",
        "A" * 20,
        "1AAPL",
        "AAPL.",
        "$(whoami)",
        "http://evil.example/x",
        None,
        123,
        ["AAPL"],
    ],
)
def test_validate_ticker_rejects_everything_else(bad):
    with pytest.raises(ValueError):
        validate_ticker(bad)


def test_validate_date_accepts_iso_dates():
    assert validate_date("2010-01-01") == "2010-01-01"


@pytest.mark.parametrize("bad", ["2023-13-01", "yesterday", "", "2023-01-01/../x", None, "01/02/2023"])
def test_validate_date_rejects_everything_else(bad):
    with pytest.raises(ValueError):
        validate_date(bad)


def test_clean_prices_flattens_yfinance_columns(prices):
    raw = prices.set_index("Date")
    raw.columns = pd.MultiIndex.from_product([raw.columns, ["AAPL"]], names=["Price", "Ticker"])

    cleaned = clean_prices(raw)

    assert list(cleaned.columns) == ["Date", "Open", "High", "Low", "Close", "Volume"]
    assert len(cleaned) == len(prices)


def test_clean_prices_sorts_and_removes_duplicate_dates(prices):
    shuffled = pd.concat([prices.iloc[::-1], prices.iloc[:5]])

    cleaned = clean_prices(shuffled)

    assert cleaned["Date"].is_monotonic_increasing
    assert cleaned["Date"].is_unique
    assert len(cleaned) == len(prices)


def test_clean_prices_rejects_empty_frame(prices):
    with pytest.raises(ValueError, match="empty"):
        clean_prices(prices.iloc[0:0])


def test_clean_prices_rejects_missing_columns(prices):
    with pytest.raises(ValueError, match="missing columns"):
        clean_prices(prices.drop(columns=["Volume"]))


def test_clean_prices_rejects_non_positive_prices(prices):
    prices.loc[10, "Close"] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        clean_prices(prices)


def test_clean_prices_drops_unparseable_rows(prices):
    prices["Close"] = prices["Close"].astype(object)
    prices.loc[3, "Close"] = "not a number"

    cleaned = clean_prices(prices)

    assert len(cleaned) == len(prices) - 1


def _fake_yfinance(monkeypatch, frame):
    calls = []

    def download(ticker, **kwargs):
        calls.append((ticker, kwargs))
        return frame

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=download))
    return calls


def test_load_prices_downloads_once_then_uses_cache(tmp_path, monkeypatch, prices):
    monkeypatch.setattr(data_loader, "RAW_DIR", tmp_path)
    calls = _fake_yfinance(monkeypatch, prices.set_index("Date"))

    first = load_prices("aapl", "2015-01-01", "2020-01-01")
    second = load_prices("AAPL", "2015-01-01", "2020-01-01")

    assert len(calls) == 1
    assert calls[0][0] == "AAPL"
    assert [p.name for p in tmp_path.iterdir()] == ["prices_AAPL_2015-01-01_2020-01-01.csv"]
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("ticker", ["CON", "NUL", "PRN", "AUX", "COM1", "LPT9", "CON.A"])
def test_cache_file_name_is_never_a_windows_device_name(ticker):
    import os

    path = data_loader.cache_path(validate_ticker(ticker), "2015-01-01", "2020-01-01")

    assert not os.path.isreserved(path.name)
    assert path.parent == data_loader.RAW_DIR


@pytest.mark.parametrize("bad", ["ß", "ﬁ", "ＡＡＰＬ", "AAPL\u200b"])
def test_validate_ticker_rejects_non_ascii_lookalikes(bad):
    with pytest.raises(ValueError):
        validate_ticker(bad)


@pytest.mark.parametrize("bad", ["20230101", "2023-W01-1", "2023-1-1", " 2023-01-01"])
def test_validate_date_accepts_only_the_dashed_form(bad):
    with pytest.raises(ValueError):
        validate_date(bad)


def test_load_prices_rejects_an_end_date_in_the_future(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "RAW_DIR", tmp_path)
    calls = _fake_yfinance(monkeypatch, make_prices().set_index("Date"))

    with pytest.raises(ValueError, match="future"):
        load_prices("AAPL", "2015-01-01", "2999-01-01")
    assert calls == []


def test_clean_prices_rejects_data_without_dates(prices):
    with pytest.raises(ValueError, match="missing columns"):
        clean_prices(prices.drop(columns=["Date"]))


def test_clean_prices_rejects_blank_dates(prices):
    prices["Date"] = prices["Date"].astype(object)
    prices.loc[5, "Date"] = ""

    with pytest.raises(ValueError, match="valid date"):
        clean_prices(prices)


def test_clean_prices_rejects_negative_volume(prices):
    prices.loc[10, "Volume"] = -1.0

    with pytest.raises(ValueError, match="negative volume"):
        clean_prices(prices)


def test_load_prices_refresh_downloads_again(tmp_path, monkeypatch, prices):
    monkeypatch.setattr(data_loader, "RAW_DIR", tmp_path)
    calls = _fake_yfinance(monkeypatch, prices.set_index("Date"))

    load_prices("AAPL", "2015-01-01", "2020-01-01")
    load_prices("AAPL", "2015-01-01", "2020-01-01", refresh=True)

    assert len(calls) == 2


def test_load_prices_raises_when_nothing_is_returned(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "RAW_DIR", tmp_path)
    _fake_yfinance(monkeypatch, pd.DataFrame())

    with pytest.raises(ValueError, match="no price data"):
        load_prices("AAPL", "2015-01-01", "2020-01-01")
    assert list(tmp_path.iterdir()) == []


def test_load_prices_rejects_bad_input_before_touching_network_or_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(data_loader, "RAW_DIR", tmp_path)
    calls = _fake_yfinance(monkeypatch, make_prices().set_index("Date"))

    with pytest.raises(ValueError):
        load_prices("../../outside", "2015-01-01", "2020-01-01")
    with pytest.raises(ValueError):
        load_prices("AAPL", "2015-01-01", "../../outside")
    with pytest.raises(ValueError, match="before"):
        load_prices("AAPL", "2020-01-01", "2015-01-01")

    assert calls == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.network
def test_real_download_matches_known_market_history(tmp_path, monkeypatch):
    """16 March 2020 was the worst day of the COVID crash; 13 March was a sharp rally."""
    from src.features import add_features

    monkeypatch.setattr(data_loader, "RAW_DIR", tmp_path)
    df = add_features(load_prices("AAPL", "2019-01-01", "2020-12-31")).set_index("Date")

    assert df.loc["2020-03-16", "return"] < -0.10
    assert df.loc["2020-03-13", "return"] > 0.10
    assert df.loc["2020-03-12", "target"] == 1  # the 13th closed higher
    assert df.loc["2020-03-13", "target"] == 0  # the 16th closed lower
