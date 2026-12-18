import http.client
import io
import json
import ssl
import typing
import urllib.error

import pandas as pd
import pytest

from research import earnings
from research.earnings import (
    assign_reaction_days,
    download_events,
    fetch_json,
    fetch_ticker_events,
    load_events,
    parse_filings,
    user_agent,
)


def block(forms, items, accepted=None, accession=None):
    n = len(forms)
    return {
        "form": forms,
        "items": items,
        "acceptanceDateTime": accepted or [f"2024-02-{i + 1:02d}T21:30:23.000Z" for i in range(n)],
        "accessionNumber": accession or [f"0000320193-24-{i:06d}" for i in range(n)],
    }


class FakeResponse:
    def __init__(self, body, url=None):
        self.body, self.url = body, url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, limit=-1):
        self.limits.append(limit)
        return self.body if limit < 0 else self.body[:limit]

    limits: typing.ClassVar[list] = []


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(earnings.time, "sleep", lambda seconds: None)


def serve(monkeypatch, body, url=None):
    """Make urlopen return `body`; record the requests it was given."""
    seen = []

    def fake_open(request):
        seen.append(request)
        return FakeResponse(body, url or request.full_url)

    monkeypatch.setattr(earnings, "_open", fake_open)
    monkeypatch.setattr(FakeResponse, "limits", [])
    return seen


def failing_with(monkeypatch, make_error, succeed_after=None):
    """Make every request fail with `make_error(request)`, or only the first `succeed_after`."""
    calls = []

    def fake_open(request):
        calls.append(request)
        if succeed_after is not None and len(calls) > succeed_after:
            return FakeResponse(b'{"ok": true}', request.full_url)
        raise make_error(request)

    monkeypatch.setattr(earnings, "_open", fake_open)
    return calls


# --- reading SEC's filing index


def test_only_original_earnings_filings_are_picked():
    rows = parse_filings(block(
        ["8-K", "8-K", "10-Q", "8-K/A", "8-K", "8-K"],
        ["2.02,9.01", "5.02,9.01", "", "2.02,9.01", "7.01,2.02", "12.02"],
    ))

    assert [accession for _, accession in rows] == ["0000320193-24-000000", "0000320193-24-000004"]
    assert rows[0][0] == pd.Timestamp("2024-02-01 21:30:23", tz="UTC")


@pytest.mark.parametrize("bad", [
    None,
    [],
    {"form": ["8-K"], "items": ["2.02"], "acceptanceDateTime": ["2024-02-01T21:30:23.000Z"]},
    {"form": ["8-K", "8-K"], "items": ["2.02"], "acceptanceDateTime": ["x"], "accessionNumber": ["y"]},
    {"form": "8-K", "items": "2.02", "acceptanceDateTime": "x", "accessionNumber": "y"},
])
def test_a_malformed_filing_index_is_rejected(bad):
    with pytest.raises(ValueError, match="malformed"):
        parse_filings(bad)


@pytest.mark.parametrize("accepted", [
    "2024-02-01 21:30:23", "2024-02-01T21:30:23", "2024-13-45T21:30:23.000Z", "yesterday", 20240201, None,
    "0000-01-01T00:00:00Z", "9999-12-31T23:59:59Z",
])
def test_an_earnings_filing_with_a_bad_timestamp_is_rejected(accepted):
    with pytest.raises(ValueError):
        parse_filings(block(["8-K"], ["2.02"], accepted=[accepted]))


@pytest.mark.parametrize("accession", ["../../etc/passwd", "0000320193-24-0000001", "", None, 5])
def test_an_earnings_filing_with_a_bad_filing_number_is_rejected(accession):
    with pytest.raises(ValueError, match="filing number"):
        parse_filings(block(["8-K"], ["2.02"], accession=[accession]))


# --- the network boundary


@pytest.mark.parametrize("name", [
    "../secrets.json", "CIK123.json", "CIK0000320193.json/../x", "https://evil.example/CIK0000320193.json",
    "CIK0000320193-submissions-1.json", "CIK0000320193.json?x=1", "", None, 320193,
])
def test_only_well_formed_file_names_are_requested(name, monkeypatch):
    seen = serve(monkeypatch, b"{}")

    with pytest.raises(ValueError, match="unexpected SEC file name"):
        fetch_json(name)
    assert seen == []


def test_a_good_file_is_fetched_from_sec_with_the_client_name(monkeypatch, no_sleep):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    seen = serve(monkeypatch, json.dumps({"filings": {}}).encode())

    assert fetch_json("CIK0000320193.json") == {"filings": {}}
    assert seen[0].full_url == "https://data.sec.gov/submissions/CIK0000320193.json"
    assert seen[0].get_header("User-agent") == earnings.DEFAULT_AGENT


@pytest.mark.parametrize("url", [
    "https://evil.example/submissions/CIK0000320193.json",
    "http://data.sec.gov/submissions/CIK0000320193.json",
    "https://data.sec.gov/submissions/CIK0000000099.json",       # the right host, another company
    "https://data.sec.gov/submissions/../../anything/else",
])
def test_a_response_from_any_other_address_is_rejected(url, monkeypatch, no_sleep):
    serve(monkeypatch, b"{}", url=url)

    with pytest.raises(ValueError, match="another address"):
        fetch_json("CIK0000320193.json")


def test_a_redirect_is_refused_before_anything_is_sent_to_the_new_address(monkeypatch, no_sleep):
    """Run two real servers on this machine: the first redirects to the second.
    The second must never hear from us, since the request carries the client name."""
    import http.server
    import threading

    hits = []

    class Target(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.headers.get("User-Agent"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    target = http.server.HTTPServer(("127.0.0.1", 0), Target)

    class Redirector(Target):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target.server_port}/collect")
            self.end_headers()

    redirector = http.server.HTTPServer(("127.0.0.1", 0), Redirector)
    for server in (target, redirector):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(earnings, "BASE_URL", f"http://127.0.0.1:{redirector.server_port}/submissions/")
    monkeypatch.setenv("SEC_USER_AGENT", "Example Research someone@example.com")
    try:
        with pytest.raises(ValueError, match="redirect"):
            fetch_json("CIK0000320193.json")
    finally:
        for server in (target, redirector):
            server.shutdown()
            server.server_close()

    assert hits == []


def test_an_oversized_response_is_rejected_without_being_read_in_full(monkeypatch, no_sleep):
    monkeypatch.setattr(earnings, "MAX_BYTES", 100)
    serve(monkeypatch, b'{"a": "' + b"x" * 200 + b'"}')

    with pytest.raises(ValueError, match="larger than"):
        fetch_json("CIK0000320193.json")
    assert FakeResponse.limits == [101]


@pytest.mark.parametrize("body", [b"[1, 2, 3]", b'"text"', b"not json", b"\xff\xfe", b'{"a":' + b"[" * 200_000])
def test_a_response_that_is_not_a_json_object_is_rejected(body, monkeypatch, no_sleep):
    serve(monkeypatch, body)

    with pytest.raises(ValueError):
        fetch_json("CIK0000320193.json")


@pytest.mark.parametrize(("code", "attempts"), [(403, 1), (404, 1), (503, 4), (429, 4)])
def test_http_errors_are_reported_and_only_temporary_ones_retried(code, attempts, monkeypatch, no_sleep):
    calls = failing_with(monkeypatch, lambda r: urllib.error.HTTPError(r.full_url, code, "nope", {}, io.BytesIO(b"")))

    with pytest.raises(ValueError, match=f"HTTP {code}"):
        fetch_json("CIK0000320193.json")
    assert len(calls) == attempts


@pytest.mark.parametrize("error", [
    urllib.error.URLError("no route"), TimeoutError(), ConnectionResetError(), ssl.SSLError("bad record"),
    http.client.RemoteDisconnected("closed"), http.client.IncompleteRead(b"half"), http.client.BadStatusLine("x"),
])
def test_a_broken_connection_is_retried_and_then_reported(error, monkeypatch, no_sleep):
    calls = failing_with(monkeypatch, lambda r: error)

    with pytest.raises(ValueError, match="could not reach SEC") as raised:
        fetch_json("CIK0000320193.json")
    assert len(calls) == 4
    assert type(error).__name__ in str(raised.value)


def test_a_request_that_fails_once_succeeds_on_the_retry(monkeypatch, no_sleep):
    calls = failing_with(monkeypatch, lambda r: ConnectionResetError(), succeed_after=1)

    assert fetch_json("CIK0000320193.json") == {"ok": True}
    assert len(calls) == 2


def test_the_default_client_name_holds_no_contact_details(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)

    assert "@" not in user_agent()


@pytest.mark.parametrize("value", ["name\r\nX-Injected: 1", "name\nother", "nаme", "x" * 201, ""])
def test_a_client_name_that_could_break_the_request_is_rejected(value, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", value)

    with pytest.raises(ValueError) as error:
        user_agent()
    assert value not in str(error.value) or value == ""


def test_a_custom_client_name_is_used(monkeypatch, no_sleep):
    monkeypatch.setenv("SEC_USER_AGENT", "Example Research someone@example.com")
    seen = serve(monkeypatch, b"{}")

    fetch_json("CIK0000320193.json")
    assert seen[0].get_header("User-agent") == "Example Research someone@example.com"


# --- one stock's filings


def test_older_filings_and_earlier_registrations_are_all_read(monkeypatch):
    files = {
        "CIK0000000011.json": {"filings": {
            "recent": block(["8-K"], ["2.02"], accession=["0000000011-24-000001"]),
            "files": [{"name": "CIK0000000011-submissions-001.json"}],
        }},
        "CIK0000000011-submissions-001.json": block(["8-K"], ["2.02"], accession=["0000000011-10-000001"]),
        "CIK0000000007.json": {"filings": {"recent": block(["8-K"], ["2.02"], accession=["0000000007-05-000001"])}},
    }
    monkeypatch.setitem(earnings.CIKS, "TEST", [11, 7])
    monkeypatch.setattr(earnings, "fetch_json", lambda name: files[name])

    found = [accession for _, accession in fetch_ticker_events("TEST")]
    assert found == ["0000000011-24-000001", "0000000011-10-000001", "0000000007-05-000001"]


@pytest.mark.parametrize("extra", [
    [{"name": "CIK0000000099-submissions-001.json"}],
    [{"name": "https://evil.example/x.json"}],
    [{"name": None}],
    ["CIK0000000011-submissions-001.json"],
    {"name": "CIK0000000011-submissions-001.json"},
])
def test_a_record_cannot_point_at_another_companys_files(extra, monkeypatch):
    record = {"filings": {"recent": block(["8-K"], ["2.02"]), "files": extra}}
    asked = []

    def fake_fetch(name):
        asked.append(name)
        return record

    monkeypatch.setitem(earnings.CIKS, "TEST", [11])
    monkeypatch.setattr(earnings, "fetch_json", fake_fetch)

    with pytest.raises(ValueError, match="unexpected"):
        fetch_ticker_events("TEST")
    assert asked == ["CIK0000000011.json"]


def test_a_record_cannot_make_us_fetch_the_same_file_over_and_over(monkeypatch):
    asked = []

    def fake_fetch(name):
        asked.append(name)
        if name == "CIK0000000011.json":
            return {"filings": {"recent": block([], []), "files": [{"name": "CIK0000000011-submissions-001.json"}] * 300}}
        return block(["8-K"], ["2.02"])

    monkeypatch.setitem(earnings.CIKS, "TEST", [11])
    monkeypatch.setattr(earnings, "fetch_json", fake_fetch)

    assert len(fetch_ticker_events("TEST")) == 1
    assert asked == ["CIK0000000011.json", "CIK0000000011-submissions-001.json"]


def test_a_record_listing_an_absurd_number_of_files_is_rejected(monkeypatch):
    names = [{"name": f"CIK0000000011-submissions-{i % 1000:03d}.json"} for i in range(earnings.MAX_EXTRA_FILES + 1)]
    asked = []

    def fake_fetch(name):
        asked.append(name)
        return {"filings": {"recent": block([], []), "files": names}}

    monkeypatch.setitem(earnings.CIKS, "TEST", [11])
    monkeypatch.setattr(earnings, "fetch_json", fake_fetch)

    with pytest.raises(ValueError, match="unexpected form"):
        fetch_ticker_events("TEST")
    assert asked == ["CIK0000000011.json"]


def test_every_research_stock_has_a_registration_number():
    from research.universe import STOCKS

    assert set(STOCKS) <= set(earnings.CIKS)
    assert all(isinstance(c, int) and 0 < c < 10**10 for ciks in earnings.CIKS.values() for c in ciks)
    assert all(len(ciks) == len(set(ciks)) >= 1 for ciks in earnings.CIKS.values())


def test_a_record_without_a_filing_index_is_rejected(monkeypatch):
    monkeypatch.setitem(earnings.CIKS, "TEST", [11])
    monkeypatch.setattr(earnings, "fetch_json", lambda name: {"filings": "none"})

    with pytest.raises(ValueError, match="no filing index"):
        fetch_ticker_events("TEST")


# --- the cache


@pytest.fixture
def cache(tmp_path, monkeypatch):
    path = tmp_path / "raw" / "earnings_events.csv"
    monkeypatch.setattr(earnings, "CACHE", path)
    return path


def stamp(text):
    return pd.Timestamp(text, tz="UTC")


def test_download_writes_a_clean_cache_and_skips_a_stock_that_fails(cache, monkeypatch, capsys):
    def fake(ticker):
        if ticker == "BAD":
            raise ValueError("SEC returned HTTP 404 for CIK0000000001.json")
        return [(stamp("2024-02-01 21:30:23"), f"{ticker}-1"), (stamp("2024-02-01 21:30:23"), f"{ticker}-1"),
                (stamp("2023-11-02 20:30:00"), f"{ticker}-0")]

    monkeypatch.setattr(earnings, "fetch_ticker_events", fake)
    events = download_events(["AAA", "BAD", "CCC", "DDD", "EEE", "FFF"])

    assert list(events.columns) == ["Ticker", "accepted", "accession"]
    assert len(events) == 10 and set(events["Ticker"]) == {"AAA", "CCC", "DDD", "EEE", "FFF"}
    assert events["accepted"].iloc[0] == "2023-11-02T20:30:00Z"
    assert "BAD: skipped" in capsys.readouterr().out
    assert cache.exists() and not cache.with_suffix(".partial").exists()
    pd.testing.assert_frame_equal(pd.read_csv(cache), events)


def test_download_stops_when_too_many_stocks_fail(cache, monkeypatch):
    def fake(ticker):
        if ticker != "AAA":
            raise ValueError("SEC returned HTTP 403")
        return [(stamp("2024-02-01 21:30:23"), "a-1")]

    monkeypatch.setattr(earnings, "fetch_ticker_events", fake)

    with pytest.raises(ValueError, match="could not be fetched for 2 of 3"):
        download_events(["AAA", "BBB", "CCC"])
    assert not cache.exists()


def write_cache(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["Ticker", "accepted", "accession"]).to_csv(path, index=False)


def test_filings_after_the_cut_off_are_never_loaded(cache):
    write_cache(cache, [
        ("AAA", "2023-12-29T21:30:00Z", "a"),   # last trading day of 2023, after the close
        ("AAA", "2024-01-01T03:00:00Z", "b"),   # still 31 December in New York
        ("AAA", "2024-01-01T05:00:00Z", "c"),   # midnight, 1 January in New York
        ("AAA", "2024-02-01T21:30:00Z", "d"),
    ])

    assert list(load_events(end="2023-12-31")["accession"]) == ["a", "b"]
    assert list(load_events()["accession"]) == ["a", "b", "c", "d"]
    assert str(load_events()["accepted"].dt.tz) == "UTC"


def test_a_cache_with_the_wrong_columns_or_bad_times_is_rejected(cache):
    write_cache(cache, [("AAA", "2023-12-29T21:30:00Z", "a")])
    pd.read_csv(cache).rename(columns={"accepted": "when"}).to_csv(cache, index=False)
    with pytest.raises(ValueError, match="expected columns"):
        load_events()

    write_cache(cache, [("AAA", "29 December 2023", "a")])
    with pytest.raises(ValueError):
        load_events()


# --- which trading day an announcement belongs to


DAYS = pd.bdate_range("2024-01-02", "2024-08-30").difference(pd.DatetimeIndex(["2024-07-04"]))


def reaction(*accepted, ticker="AAA"):
    events = pd.DataFrame({"Ticker": ticker, "accepted": pd.to_datetime(list(accepted), utc=True), "accession": "x"})
    return list(assign_reaction_days(events, DAYS)["Date"].dt.strftime("%Y-%m-%d"))


@pytest.mark.parametrize(("accepted", "expected"), [
    ("2024-02-01T21:30:23Z", "2024-02-02"),  # 16:30 in winter: after the close, so the next day
    ("2024-01-30T12:00:00Z", "2024-01-30"),  # 07:00, before the open
    ("2024-01-30T20:30:00Z", "2024-01-30"),  # 15:30 in winter: before the close
    ("2024-07-30T20:30:00Z", "2024-07-31"),  # the same UTC time in summer is 16:30: after the close
    ("2024-07-30T19:59:59Z", "2024-07-30"),  # one second before the close
    ("2024-07-30T20:00:00Z", "2024-07-31"),  # at the close
    ("2024-03-02T15:00:00Z", "2024-03-04"),  # Saturday
    ("2024-03-01T22:00:00Z", "2024-03-04"),  # Friday after the close
    ("2024-07-03T21:00:00Z", "2024-07-05"),  # after the close before a holiday
    ("2024-07-04T14:00:00Z", "2024-07-05"),  # on the holiday itself
])
def test_an_announcement_belongs_to_the_first_close_after_it(accepted, expected):
    assert reaction(accepted) == [expected]


def test_announcements_outside_the_calendar_are_dropped():
    assert reaction("2023-12-20T12:00:00Z", "2024-08-30T21:00:00Z", "2024-09-10T12:00:00Z") == []
    assert reaction("2024-08-30T12:00:00Z") == ["2024-08-30"]


def test_a_second_filing_within_a_week_is_the_same_announcement():
    events = pd.DataFrame({
        "Ticker": ["AAA", "AAA", "AAA", "BBB", "AAA"],
        "accepted": pd.to_datetime([
            "2024-02-01T21:30:00Z",  # reaction day 2 February
            "2024-02-07T12:00:00Z",  # three trading days later: dropped
            "2024-02-12T12:00:00Z",  # six trading days after the first: kept
            "2024-02-07T12:00:00Z",  # another stock: kept
            "2024-02-01T22:00:00Z",  # same evening as the first: dropped
        ], utc=True),
        "accession": list("abcde"),
    })

    out = assign_reaction_days(events, DAYS)

    assert sorted(out["accession"]) == ["a", "c", "d"]
    assert not out.duplicated(["Ticker", "Date"]).any()


def test_no_events_gives_an_empty_result():
    empty = pd.DataFrame({"Ticker": [], "accepted": pd.to_datetime([], utc=True), "accession": []})

    assert len(assign_reaction_days(empty, DAYS)) == 0


# --- the real thing


@pytest.mark.network
def test_apples_known_announcements_are_found_and_dated_correctly():
    found = fetch_ticker_events("AAPL")
    events = pd.DataFrame({"Ticker": "AAPL", "accepted": [a for a, _ in found], "accession": [n for _, n in found]})

    assert len(events) >= 80
    # Apple reported after the close on 1 February 2024 and on 28 January 2020.
    days = pd.bdate_range("2020-01-02", "2024-12-31")
    dated = assign_reaction_days(events, days)
    reaction_days = set(dated["Date"].dt.strftime("%Y-%m-%d"))
    assert {"2024-02-02", "2020-01-29"} <= reaction_days
    assert "2024-02-01" not in reaction_days
