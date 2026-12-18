import pandas as pd
import pytest

import main as main_module
from tests.conftest import make_prices


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """Run main() in an empty folder with the download replaced by fake prices."""
    calls = []

    def fake_load(ticker, start, end, refresh=False):
        calls.append(ticker)
        return make_prices(seed=len(calls))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main_module, "load_prices", fake_load)
    return calls


def test_main_writes_results_for_each_ticker(offline, tmp_path):
    code = main_module.main(["--tickers", "aapl", "MSFT", "--epochs", "1"])

    assert code == 0
    assert offline == ["AAPL", "MSFT"]

    results = pd.read_csv(tmp_path / "results" / "metrics" / "all_results.csv")
    assert list(results.columns) == ["ticker", "n_test", "baseline", "logistic", "boosting", "xgboost", "lstm"]
    assert results["ticker"].tolist() == ["AAPL", "MSFT"]
    assert results.drop(columns=["ticker", "n_test"]).apply(lambda col: col.between(0, 1)).all().all()
    assert (tmp_path / "data" / "processed" / "features_AAPL.csv").exists()


def test_main_counts_a_repeated_ticker_once(offline, tmp_path):
    code = main_module.main(["--tickers", "AAPL", "aapl", " AAPL ", "--epochs", "1"])

    assert code == 0
    assert offline == ["AAPL"]
    results = pd.read_csv(tmp_path / "results" / "metrics" / "all_results.csv")
    assert results["ticker"].tolist() == ["AAPL"]


@pytest.mark.parametrize("epochs", ["0", "-3", "two"])
def test_main_refuses_to_score_an_untrained_lstm(offline, epochs):
    with pytest.raises(SystemExit) as exit_info:
        main_module.main(["--tickers", "AAPL", "--epochs", epochs])

    assert exit_info.value.code == 2
    assert offline == []


def test_main_keeps_finished_tickers_when_a_later_one_cannot_be_saved(offline, tmp_path, monkeypatch, capsys):
    real_save = main_module.save_processed

    def save(df, path):
        if "MSFT" in str(path):
            raise PermissionError("file is open in another program")
        real_save(df, path)

    monkeypatch.setattr(main_module, "save_processed", save)
    code = main_module.main(["--tickers", "AAPL", "MSFT", "--epochs", "1"])

    assert code == 1
    assert "SKIPPED 'MSFT'" in capsys.readouterr().err
    results = pd.read_csv(tmp_path / "results" / "metrics" / "all_results.csv")
    assert results["ticker"].tolist() == ["AAPL"]


def test_main_removes_stale_results_when_every_ticker_fails(offline, tmp_path):
    stale = tmp_path / "results" / "metrics" / "all_results.csv"
    stale.parent.mkdir(parents=True)
    stale.write_text("ticker,lstm\nOLD,0.99\n")

    code = main_module.main(["--tickers", "not a ticker"])

    assert code == 1
    assert not stale.exists()


def test_main_passes_the_date_range_through(offline, monkeypatch):
    seen = []
    monkeypatch.setattr(
        main_module, "load_prices",
        lambda ticker, start, end, refresh=False: seen.append((start, end, refresh)) or make_prices(),
    )

    main_module.main(["--tickers", "AAPL", "--start", "2012-03-01", "--end", "2020-06-30", "--refresh", "--epochs", "1"])

    assert seen == [("2012-03-01", "2020-06-30", True)]


def test_main_skips_a_bad_ticker_and_reports_failure(offline, tmp_path, capsys):
    code = main_module.main(["--tickers", "../../etc/passwd", "AAPL", "--epochs", "1"])

    assert code == 1
    assert offline == ["AAPL"]  # the bad one never reached the loader
    assert "SKIPPED" in capsys.readouterr().err

    results = pd.read_csv(tmp_path / "results" / "metrics" / "all_results.csv")
    assert results["ticker"].tolist() == ["AAPL"]
    written = {p.name for p in (tmp_path / "data" / "processed").iterdir()}
    assert written == {"features_AAPL.csv"}


def test_main_writes_no_results_when_every_ticker_fails(offline, tmp_path):
    code = main_module.main(["--tickers", "not a ticker"])

    assert code == 1
    assert not (tmp_path / "results" / "metrics" / "all_results.csv").exists()
