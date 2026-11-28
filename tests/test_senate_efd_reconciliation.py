from datetime import date
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from analyzer.models import ReportOutcome, TickerOrigin
from analyzer.senate_efd import (
    SenateEFDError,
    SenateEFDSource,
    SenateRefreshSummary,
    SenateReportFetchResult,
    SenateRowValidationError,
    _DERIVATION_COLUMNS,
    _NORMALIZED_TRANSACTION_COLUMNS,
)
from .conftest import make_raw_trade


KATIE_REPORT_ID = "37900303-65bf-467d-962b-76555d510b28"
KATIE_REPORT_PATH = f"/search/view/ptr/{KATIE_REPORT_ID}/"
KATIE_REPORT_URL = f"https://efdsearch.senate.gov{KATIE_REPORT_PATH}"


def _source() -> SenateEFDSource:
    source = object.__new__(SenateEFDSource)
    source.ingestion_generation = "generation-2026-08-09"
    source.report_inventory = []
    source.last_refresh_summary = None
    source._today = date(2026, 11, 17)
    return source


_raw_trade = partial(make_raw_trade, "generation-2026-08-09")


def _report_inventory_row(**overrides):
    report = {
        "chamber": "senate",
        "source_record_id": KATIE_REPORT_ID,
        "report_path": KATIE_REPORT_PATH,
        "member": "Katie Britt",
        "official_filing_date": pd.Timestamp("2026-01-29"),
        "outcome": "parsed",
        "artifact_sha256": "a" * 64,
        "landing_sha256": "a" * 64,
        "paper_artifact_sha256": None,
        "paper_artifact_url": None,
        "error_message": None,
        "raw_row_count": 1,
        "accepted_row_count": 1,
        "rejected_row_count": 0,
        "ingestion_generation": "generation-2026-08-09",
    }
    report.update(overrides)
    return report


def _ready_persistence_source(report=None):
    class Database:
        @staticmethod
        def persist_source_refresh(**kwargs):
            return len(kwargs["transactions"])

    source = _source()
    source.db = Database()
    source.last_refresh_summary = SenateRefreshSummary(
        found=1, parsed=1, paper_only=0, unavailable=0, failed=0
    )
    source.report_inventory = [report or _report_inventory_row()]
    return source


def test_katie_britt_jpm_canary_preserves_provenance_and_normalizes_sale():
    result = _source()._normalize([_raw_trade()])

    assert len(result) == 1
    row = result.iloc[0]
    assert row["chamber"] == "senate"
    assert row["source_record_id"] == KATIE_REPORT_ID
    assert row["source_row_id"] == "official:1"
    assert row["chamber_member_key"] == "senate:KATIE BRITT"
    assert row["ticker"] == "JPM"
    assert row["ticker_origin"] == "official"
    assert row["transaction_type"] == "Sale"
    assert row["raw_transaction_subtype"] == "Sale (Full)"
    assert row["amount_raw"] == "$1,001 - $15,000"
    assert row["raw_owner"] == "Spouse"
    assert row["raw_asset_class"] == "Stock"
    assert row["raw_asset_description"] == "JPMorgan Chase & Co. Common Stock"
    assert row["official_filing_date"] == pd.Timestamp("2026-01-29")
    assert row["available_date"] == pd.Timestamp("2026-01-29")
    assert row["notification_date"] == pd.Timestamp("2026-01-29")
    assert row["disclosure_date"] == pd.Timestamp("2026-01-29")
    assert row["amends_source_record_id"] is None
    assert row["ingestion_generation"] == "generation-2026-08-09"
    assert row["artifact_sha256"] == "a" * 64


def test_rick_scott_coupon_canary_is_non_equity_not_a_ticker():
    asset = (
        "Harris County Texas Toll Road Revenue Bond "
        "Rate/Coupon:5.25% Matures:08/15/2049"
    )

    ticker, candidate, origin = SenateEFDSource._resolve_ticker(
        "--", asset, "Municipal Bond"
    )

    assert ticker is None
    assert candidate is None
    assert origin is TickerOrigin.NON_EQUITY
    assert SenateEFDSource._normalize_instrument_type("Municipal Bond") == "bond"


def test_stock_option_asset_class_is_not_normalized_as_stock():
    assert SenateEFDSource._normalize_instrument_type("Stock Option") == "option"


def test_report_html_preserves_raw_fields_and_artifact_hash():
    html = """
    <html><head><title>eFD: Print Periodic Transaction Report</title></head><body>
    <table class="table-striped">
      <thead><tr>
        <th>#</th><th>Transaction Date</th><th>Notification Date</th><th>Owner</th>
        <th>Ticker</th><th>Asset Name</th><th>Asset Type</th>
        <th>Type</th><th>Amount</th>
      </tr></thead>
      <tbody><tr>
        <td>1</td><td>01/28/2026</td><td>01/29/2026</td><td>Spouse</td>
        <td>JPM</td><td>JPMorgan Chase &amp; Co. Common Stock</td><td>Stock</td>
        <td>Sale (Full)</td><td>$1,001 - $15,000</td>
      </tr></tbody>
    </table>
    </body></html>
    """

    class Response:
        url = KATIE_REPORT_URL
        status_code = 200
        text = html
        content = html.encode()

    source = _source()
    source._request_with_retry = lambda *args, **kwargs: Response()

    result = source._fetch_report_transactions(KATIE_REPORT_PATH)

    assert result.outcome is ReportOutcome.PARSED
    assert result.landing_sha256 == hashlib.sha256(html.encode()).hexdigest()
    assert result.transactions == (
        {
            "source_row_id": "official:1",
            "ticker": "JPM",
            "ticker_raw": "JPM",
            "ticker_candidate": None,
            "ticker_origin": "official",
            "asset_name": "JPMorgan Chase & Co. Common Stock",
            "asset_type": "Stock",
            "owner": "SP",
            "owner_raw": "Spouse",
            "type": "Sale (Full)",
            "transaction_subtype_raw": "Sale (Full)",
            "transaction_date": "01/28/2026",
            "notification_date": "01/29/2026",
            "amount_range": "$1,001 - $15,000",
            "amount_range_raw": "$1,001 - $15,000",
        },
    )


def test_report_without_official_row_id_uses_artifact_order_key():
    html = """
    <html><head><title>eFD: Print Periodic Transaction Report</title></head><body>
    <table class="table-striped">
      <thead><tr>
        <th>Transaction Date</th><th>Owner</th><th>Ticker</th>
        <th>Asset Name</th><th>Asset Type</th><th>Type</th><th>Amount</th>
      </tr></thead>
      <tbody><tr>
        <td>01/28/2026</td><td>Spouse</td><td>JPM</td>
        <td>JPMorgan Chase</td><td>Stock</td><td>Sale (Full)</td>
        <td>$1,001 - $15,000</td>
      </tr></tbody>
    </table></body></html>
    """

    class Response:
        url = KATIE_REPORT_URL
        status_code = 200
        text = html
        content = html.encode()

    source = _source()
    source._request_with_retry = lambda *args, **kwargs: Response()

    result = source._fetch_report_transactions(KATIE_REPORT_PATH)

    assert result.outcome is ReportOutcome.PARSED
    assert result.transactions[0]["source_row_id"] == "table:000001"


def test_same_and_cross_report_rows_are_never_collapsed_without_row_ids():
    first = _raw_trade()
    same_report_duplicate = _raw_trade(source_row_id="official:2")
    second_report_id = "22222222-2222-2222-2222-222222222222"
    cross_report_duplicate = _raw_trade(
        doc_id=second_report_id,
        source_record_id=second_report_id,
        source_report_path=f"/search/view/ptr/{second_report_id}/",
        filed_date=pd.Timestamp("2026-05-11"),
        official_filing_date=pd.Timestamp("2026-05-11"),
        available_date=pd.Timestamp("2026-05-11"),
        artifact_sha256="2" * 64,
    )

    result = _source()._normalize(
        [first, same_report_duplicate, cross_report_duplicate]
    )

    assert len(result) == 3
    assert result["source_record_id"].tolist() == [
        KATIE_REPORT_ID,
        KATIE_REPORT_ID,
        second_report_id,
    ]
    assert result["source_row_id"].tolist() == [
        "official:1",
        "official:2",
        "official:1",
    ]
    assert result["available_date"].tolist() == [
        pd.Timestamp("2026-01-29"),
        pd.Timestamp("2026-01-29"),
        pd.Timestamp("2026-05-11"),
    ]
    assert result["amends_source_record_id"].isna().all()


def test_refresh_accounts_for_parsed_and_verified_paper_reports(monkeypatch):
    reports = [
        {
            "senator": "Katie Britt",
            "report_path": KATIE_REPORT_PATH,
            "filed_date": pd.Timestamp("2026-01-29"),
        },
        {
            "senator": "Paper Senator",
            "report_path": "/search/view/ptr/paper/",
            "filed_date": pd.Timestamp("2026-01-30"),
        },
    ]
    parsed = {
        key: value
        for key, value in _raw_trade().items()
        if key
        not in {
            "doc_id",
            "source_record_id",
            "source_report_path",
            "senator",
            "filed_date",
            "official_filing_date",
            "available_date",
            "amends_source_record_id",
            "ingestion_generation",
            "artifact_sha256",
        }
    }
    outcomes = iter(
        [
            SenateReportFetchResult(
                outcome=ReportOutcome.PARSED,
                transactions=(parsed,),
                landing_sha256="a" * 64,
            ),
            SenateReportFetchResult(
                outcome=ReportOutcome.PAPER_ONLY,
                landing_sha256="b" * 64,
                paper_artifact_sha256="c" * 64,
                paper_artifact_url=(
                    "https://efdsearch.senate.gov/media/paper-filings/report.pdf"
                ),
            ),
        ]
    )
    source = _source()
    source._open_session = lambda: None
    source._search_reports = lambda start, end: reports
    source._fetch_report_transactions = lambda path: next(outcomes)
    monkeypatch.setattr("analyzer.senate_efd.time.sleep", lambda _: None)

    result = source.fetch_all_trades(date(2026, 1, 1), date(2026, 2, 1))

    assert result.attrs["refresh_summary"] == {
        "found": 2,
        "parsed": 1,
        "paper_only": 1,
        "unavailable": 0,
        "failed": 0,
    }
    assert [row["outcome"] for row in source.report_inventory] == [
        "parsed",
        "paper_only",
    ]
    assert result.iloc[0]["artifact_sha256"] == "a" * 64
    assert source.report_inventory[1]["landing_sha256"] == "b" * 64
    assert source.report_inventory[1]["paper_artifact_sha256"] == "c" * 64
    assert (
        source.report_inventory[1]["paper_artifact_url"]
        == "https://efdsearch.senate.gov/media/paper-filings/report.pdf"
    )


def test_unavailable_report_is_inventoried_without_discarding_parsed_siblings(monkeypatch):
    parsed = {
        key: value
        for key, value in _raw_trade().items()
        if key
        not in {
            "doc_id",
            "source_record_id",
            "source_report_path",
            "senator",
            "filed_date",
            "official_filing_date",
            "available_date",
            "amends_source_record_id",
            "ingestion_generation",
            "artifact_sha256",
        }
    }
    source = _source()
    source._open_session = lambda: None
    source._search_reports = lambda start, end: [
        {
            "senator": "Katie Britt",
            "report_path": KATIE_REPORT_PATH,
            "filed_date": pd.Timestamp("2026-01-29"),
        },
        {
            "senator": "Unavailable Senator",
            "report_path": "/search/view/ptr/22222222-2222-2222-2222-222222222222/",
            "filed_date": pd.Timestamp("2026-01-31"),
        },
    ]
    outcomes = iter(
        [
            SenateReportFetchResult(
                outcome=ReportOutcome.PARSED,
                transactions=(parsed,),
                landing_sha256="a" * 64,
            ),
            SenateReportFetchResult(
                outcome=ReportOutcome.UNAVAILABLE, landing_sha256="d" * 64
            ),
        ]
    )
    source._fetch_report_transactions = lambda path: next(outcomes)
    monkeypatch.setattr("analyzer.senate_efd.time.sleep", lambda _: None)

    result = source.fetch_all_trades(date(2026, 1, 1), date(2026, 2, 1))

    assert len(result) == 1
    assert source.last_refresh_summary.complete is False
    assert source.last_refresh_summary == SenateRefreshSummary(
        found=2, parsed=1, paper_only=0, unavailable=1, failed=0
    )
    assert source.report_inventory[1]["outcome"] == "unavailable"
    assert source.report_inventory[1]["landing_sha256"] == "d" * 64
    with pytest.raises(SenateEFDError, match="unavailable=1"):
        source.last_refresh_summary.require_complete()


def test_partial_refresh_returns_and_persists_parsed_reports_when_one_fails(
    tmp_path, monkeypatch, caplog
):
    from analyzer.persistence.database import Database

    parsed = {
        key: value
        for key, value in _raw_trade().items()
        if key
        not in {
            "doc_id",
            "source_record_id",
            "source_report_path",
            "senator",
            "filed_date",
            "official_filing_date",
            "available_date",
            "amends_source_record_id",
            "ingestion_generation",
            "artifact_sha256",
        }
    }
    broken_path = "/search/view/ptr/33333333-3333-3333-3333-333333333333/"
    reports = [
        {
            "senator": "Katie Britt",
            "report_path": KATIE_REPORT_PATH,
            "filed_date": pd.Timestamp("2026-01-29"),
        },
        {
            "senator": "Broken Senator",
            "report_path": broken_path,
            "filed_date": pd.Timestamp("2026-01-29"),
        },
    ]

    def fetch(path):
        if path == broken_path:
            raise SenateEFDError("layout changed")
        return SenateReportFetchResult(
            outcome=ReportOutcome.PARSED,
            transactions=(parsed,),
            landing_sha256="a" * 64,
        )

    monkeypatch.setattr("analyzer.senate_efd.time.sleep", lambda _: None)
    with Database(tmp_path / "senate.duckdb") as db:
        source = SenateEFDSource(
            data_dir=tmp_path,
            db=db,
            ingestion_generation="generation-2026-08-09",
            today=date(2026, 11, 17),
        )
        source._open_session = lambda: None
        source._search_reports = lambda start, end: reports
        source._fetch_report_transactions = fetch

        with caplog.at_level("WARNING"):
            frame = source.fetch_all_trades(date(2026, 1, 1), date(2026, 2, 1))
            inserted = source.save_to_db(frame)

        assert len(frame) == 1
        assert inserted == 1
        assert source.last_refresh_summary == SenateRefreshSummary(
            found=2, parsed=1, paper_only=0, unavailable=0, failed=1
        )
        assert broken_path in caplog.text
        assert db.conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 1
        assert db.conn.execute("SELECT COUNT(*) FROM source_reports").fetchone()[0] == 1


def test_request_with_retry_retries_all_attempts_on_401_and_403(monkeypatch):
    from types import SimpleNamespace
    from analyzer import senate_efd

    monkeypatch.setattr(senate_efd.time, "sleep", lambda _: None)
    source = _source()
    opens = []
    seen_tokens = []

    class FakeSession:
        def __init__(self, responses):
            self._responses = responses

        def request(self, method, url, **kwargs):
            seen_tokens.append((kwargs.get("headers") or {}).get("X-CSRFToken"))
            return SimpleNamespace(status_code=next(self._responses))

    responses = iter([403, 401, 403, 200])
    source._session = FakeSession(responses)
    source._csrf_token = "tok-0"

    def fake_open():
        opens.append(len(opens) + 1)
        source._csrf_token = f"tok-{len(opens)}"
        source._session = FakeSession(responses)
        return source._csrf_token

    source._open_session = fake_open
    resp = source._request_with_retry(
        "POST", KATIE_REPORT_URL, headers={"X-CSRFToken": "tok-0"}
    )
    assert resp.status_code == 200
    assert opens == [1, 2, 3]
    assert seen_tokens == ["tok-0", "tok-1", "tok-2", "tok-3"]

    # Exhausting all 4 attempts raises SenateEFDBlockedError.
    always_403 = iter([403, 403, 403, 403])
    source._session = FakeSession(always_403)
    opens.clear()
    source._open_session = lambda: opens.append(1) or setattr(source, "_session", FakeSession(always_403))
    with pytest.raises(senate_efd.SenateEFDBlockedError, match="after 4 attempts"):
        source._request_with_retry("GET", KATIE_REPORT_URL)
    assert len(opens) == 3


def test_summary_rejects_unaccounted_reports():
    with pytest.raises(ValueError, match="accounting mismatch"):
        SenateRefreshSummary(
            found=4,
            parsed=1,
            paper_only=1,
            unavailable=1,
            failed=0,
        )


def test_http_200_login_and_empty_table_are_failed_not_paper_or_parsed():
    pages = [
        "<html><head><title>eFD Login</title></head><body>Sign in</body></html>",
        """
        <html><head><title>eFD: Print Periodic Transaction Report</title></head>
        <body><table class="table-striped">
          <thead><tr><th>Transaction Date</th><th>Owner</th><th>Asset Name</th>
          <th>Type</th><th>Amount</th></tr></thead><tbody></tbody>
        </table></body></html>
        """,
    ]
    source = _source()

    for html in pages:

        class Response:
            url = KATIE_REPORT_URL
            status_code = 200
            text = html
            content = html.encode()

        source._request_with_retry = lambda *args, **kwargs: Response()
        result = source._fetch_report_transactions(KATIE_REPORT_PATH)
        assert result.outcome is ReportOutcome.FAILED
        assert result.landing_sha256 == hashlib.sha256(html.encode()).hexdigest()


def test_paper_only_requires_allowlisted_fetched_pdf_and_separate_hashes():
    html = """
    <html><head><title>eFD: Print Periodic Transaction Report</title></head>
    <body><a href="/media/paper-filings/report.pdf">Download paper filing</a></body>
    </html>
    """
    pdf = b"%PDF-1.7 official paper bytes"
    paper_url = "https://efdsearch.senate.gov/media/paper-filings/report.pdf"

    class LandingResponse:
        url = KATIE_REPORT_URL
        status_code = 200
        text = html
        content = html.encode()

    class PaperResponse:
        url = paper_url
        status_code = 200
        text = ""
        content = pdf

    responses = iter([LandingResponse(), PaperResponse()])
    source = _source()
    source._request_with_retry = lambda *args, **kwargs: next(responses)

    result = source._fetch_report_transactions(KATIE_REPORT_PATH)

    assert result.outcome is ReportOutcome.PAPER_ONLY
    assert result.landing_sha256 == hashlib.sha256(html.encode()).hexdigest()
    assert result.paper_artifact_sha256 == hashlib.sha256(pdf).hexdigest()
    assert result.paper_artifact_url == paper_url


def test_source_supplied_debt_word_tickers_are_preserved_but_inference_is_guarded():
    for supplied in ("BOND", "NOTE"):
        ticker, candidate, origin = SenateEFDSource._resolve_ticker(
            supplied,
            "Example issuer corporate debt security",
            "Corporate Bond",
        )
        assert ticker == supplied
        assert candidate is None
        assert origin is TickerOrigin.OFFICIAL

    ticker, candidate, origin = SenateEFDSource._resolve_ticker(
        "--",
        "Example Treasury Note Matures:01/01/2030 (NOTE)",
        "",
    )
    assert ticker is None
    assert candidate is None
    assert origin is TickerOrigin.NON_EQUITY


def test_ambiguous_description_ticker_remains_unverified_and_not_stock():
    ticker, candidate, origin = SenateEFDSource._resolve_ticker(
        "--", "Acme Holdings (ACME)", ""
    )

    assert ticker is None
    assert candidate == "ACME"
    assert origin is TickerOrigin.UNVERIFIED
    assert SenateEFDSource._normalize_instrument_type("") == "unknown"
    normalized = _source()._normalize(
        [
            _raw_trade(
                ticker=None,
                ticker_raw="--",
                ticker_candidate=candidate,
                ticker_origin=TickerOrigin.UNVERIFIED.value,
            )
        ]
    )
    assert normalized.iloc[0]["ticker"] is None
    assert normalized.iloc[0]["ticker_candidate"] == "ACME"
    with pytest.raises(SenateRowValidationError):
        _source()._normalize(
            [
                _raw_trade(
                    ticker="ACME",
                    ticker_candidate="ACME",
                    ticker_origin=TickerOrigin.UNVERIFIED.value,
                )
            ]
        )


@pytest.mark.parametrize(
    "final_url",
    [
        "https://efdsearch.senate.gov/search/view/ptr/a-different-record/",
        f"https://evil.example{KATIE_REPORT_PATH}",
    ],
)
def test_final_response_must_stay_on_exact_official_record_path(final_url):
    html = "<html><head><title>eFD: Print Periodic Transaction Report</title></head></html>"

    class Response:
        url = final_url
        status_code = 200
        text = html
        content = html.encode()

    source = _source()
    source._request_with_retry = lambda *args, **kwargs: Response()
    result = source._fetch_report_transactions(KATIE_REPORT_PATH)
    assert result.outcome is ReportOutcome.FAILED
    assert "official path" in result.error_message


@pytest.mark.parametrize(
    "paper_href,paper_url,paper_content",
    [
        ("https://evil.example/report.pdf", None, None),
        (
            "/media/paper-filings/report.pdf",
            "https://efdsearch.senate.gov/media/paper-filings/report.pdf",
            b"not pdf",
        ),
        (
            "/media/paper-filings/report.pdf",
            "https://evil.example/report.pdf",
            b"%PDF-1.7 bytes",
        ),
    ],
)
def test_paper_artifact_rejects_external_bad_or_redirected_content(
    paper_href, paper_url, paper_content
):
    html = f"""<html><head><title>eFD: Print Periodic Transaction Report</title></head>
    <body><a href="{paper_href}">paper filing</a></body></html>"""

    class Landing:
        url = KATIE_REPORT_URL
        status_code = 200
        text = html
        content = html.encode()

    responses = [Landing()]
    if paper_url is not None:
        responses.append(
            type(
                "Paper",
                (),
                {
                    "url": paper_url,
                    "status_code": 200,
                    "text": "",
                    "content": paper_content,
                },
            )()
        )
    source = _source()
    calls = iter(responses)
    source._request_with_retry = lambda *args, **kwargs: next(calls)

    result = source._fetch_report_transactions(KATIE_REPORT_PATH)
    assert result.outcome is ReportOutcome.FAILED
    assert result.paper_artifact_sha256 is None
    assert result.paper_artifact_url is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"transaction_date": pd.NaT},
        {"transaction_date": float("nan")},
        {"transaction_date": ""},
        {"official_filing_date": pd.NaT},
        {"available_date": ""},
        {"transaction_date": "01/30/2026"},
        {"notification_date": "01/30/2026"},
        {"transaction_date": "01/01/2200"},
    ],
)
def test_date_null_domain_and_chronology_values_are_rejected(overrides):
    with pytest.raises(SenateRowValidationError) as exc_info:
        _source()._normalize([_raw_trade(**overrides)])
    assert exc_info.value.rejected_count == 1


def test_duplicate_or_blank_source_row_ids_fail_normalization():
    with pytest.raises(SenateRowValidationError) as duplicate:
        _source()._normalize([_raw_trade(), _raw_trade()])
    assert duplicate.value.accepted_count == 0
    assert duplicate.value.rejected_count == 2

    for field, value in (
        ("source_row_id", "  "),
        ("source_row_id", None),
        ("source_record_id", "  "),
    ):
        with pytest.raises(SenateRowValidationError) as blank:
            _source()._normalize([_raw_trade(**{field: value})])
        assert blank.value.rejected_count == 1


def test_duplicate_official_row_ids_fail_report_classification():
    html = """<html><head><title>eFD: Print Periodic Transaction Report</title></head>
    <table class="table-striped"><thead><tr><th>#</th><th>Transaction Date</th>
    <th>Owner</th><th>Asset Name</th><th>Type</th><th>Amount</th></tr></thead>
    <tbody><tr><td>1</td><td>01/28/2026</td><td>Self</td><td>Acme</td>
    <td>Purchase</td><td>$1,001 - $15,000</td></tr>
    <tr><td>1</td><td>01/28/2026</td><td>Self</td><td>Acme</td>
    <td>Purchase</td><td>$1,001 - $15,000</td></tr></tbody></table></html>"""

    class Response:
        url = KATIE_REPORT_URL
        status_code = 200
        text = html
        content = html.encode()

    source = _source()
    source._request_with_retry = lambda *a, **k: Response()
    result = source._fetch_report_transactions(KATIE_REPORT_PATH)
    assert result.outcome is ReportOutcome.FAILED
    assert len(result.transactions) == 2
    assert "duplicate source row IDs" in result.error_message


def test_malformed_row_is_left_out_without_failing_its_report(monkeypatch):
    good = {
        key: value
        for key, value in _raw_trade().items()
        if key
        not in {
            "doc_id",
            "source_record_id",
            "source_report_path",
            "senator",
            "filed_date",
            "official_filing_date",
            "available_date",
            "amends_source_record_id",
            "ingestion_generation",
            "artifact_sha256",
        }
    }
    malformed = {**good, "transaction_date": "not-a-date"}
    report = {
        "senator": "Katie Britt",
        "report_path": KATIE_REPORT_PATH,
        "filed_date": pd.Timestamp("2026-01-29"),
    }
    source = _source()
    source._open_session = lambda: None
    source._search_reports = lambda start, end: [report]
    source._fetch_report_transactions = lambda path: SenateReportFetchResult(
        outcome=ReportOutcome.PARSED,
        transactions=(good, malformed),
        landing_sha256="a" * 64,
    )
    monkeypatch.setattr("analyzer.senate_efd.time.sleep", lambda _: None)

    frame = source.fetch_all_trades(date(2026, 1, 1), date(2026, 2, 1))

    # Per-row admission: the malformed row is counted and left out; its sibling lands.
    assert len(frame) == 1
    assert source.last_refresh_summary == SenateRefreshSummary(
        found=1, parsed=1, paper_only=0, unavailable=0, failed=0
    )
    assert source.report_inventory[0]["artifact_sha256"] == "a" * 64
    assert source.report_inventory[0]["raw_row_count"] == 2
    assert source.report_inventory[0]["accepted_row_count"] == 1
    assert source.report_inventory[0]["rejected_row_count"] == 1
    assert source.report_inventory[0]["error_message"] is None


def test_direct_normalization_keeps_valid_rows_and_counts_the_malformed_one():
    frame = _source()._normalize([_raw_trade(), _raw_trade(transaction_date="not-a-date")])

    assert len(frame) == 1
    assert frame.attrs["rejected_row_count"] == 1
    assert frame.attrs["findings"] == {"invalid_chronology": 1}


def test_malformed_notification_is_not_treated_as_absent():
    with pytest.raises(SenateRowValidationError) as failure:
        _source()._normalize([_raw_trade(notification_date="not-a-date")])
    assert failure.value.findings == {"invalid_chronology": 1}


def test_senate_normalization_replays_against_explicit_time():
    source = _source()
    row = _raw_trade()
    with pytest.raises(SenateRowValidationError):
        source._normalize([row], as_of_date=date(2025, 1, 1))
    first = source._normalize([row], as_of_date=date(2026, 11, 17))
    second = source._normalize([row], as_of_date=date(2026, 11, 17))
    pd.testing.assert_frame_equal(first, second)


def test_senate_fixed_today_bounds_normalization_independent_of_wall_clock(
    tmp_path, monkeypatch
):
    from analyzer import senate_efd

    class Database:
        @staticmethod
        def persist_source_refresh(**kwargs):
            return len(kwargs["transactions"])

    source = SenateEFDSource(
        data_dir=tmp_path,
        db=Database(),
        ingestion_generation="generation-2026-08-09",
        today=date(2026, 11, 17),
    )
    source.last_refresh_summary = SenateRefreshSummary(
        found=1, parsed=1, paper_only=0, unavailable=0, failed=0
    )
    source.report_inventory = [
        _report_inventory_row(official_filing_date=pd.Timestamp("2026-11-30"))
    ]

    class LaterWallClock:
        @staticmethod
        def today():
            return date(2026, 12, 31)

    monkeypatch.setattr(senate_efd, "date", LaterWallClock)
    future_trade = _raw_trade(
        transaction_date="11/29/2026",
        official_filing_date=pd.Timestamp("2026-11-30"),
        available_date=pd.Timestamp("2026-11-30"),
        notification_date="11/30/2026",
    )
    try:
        with pytest.raises(SenateRowValidationError):
            source._normalize([future_trade])
        frame = source._normalize([future_trade], as_of_date=date(2026, 12, 31))
        with pytest.raises(SenateEFDError, match="transaction dates are incomplete or invalid"):
            source.save_to_db(frame)
    finally:
        source.close()


def test_partial_senate_report_can_persist_its_admitted_sibling():
    source = _ready_persistence_source(
        _report_inventory_row(raw_row_count=2, rejected_row_count=1)
    )
    frame = source._normalize(
        [_raw_trade(), _raw_trade(transaction_date="not-a-date")]
    )
    assert source.save_to_db(frame) == 1


def test_proxy_and_browser_impersonation_cover_handshake_and_requests(monkeypatch):
    from analyzer import senate_efd
    from types import SimpleNamespace

    calls = []

    class Session:
        cookies = {"csrftoken": "fixture-token"}

        def response(self, method, url, **kwargs):
            assert self.proxies == {
                "http": "http://proxy.invalid:8080",
                "https": "http://proxy.invalid:8080",
            }
            calls.append((method, url))
            return SimpleNamespace(
                status_code=200,
                text='<input name="csrfmiddlewaretoken" value="fixture-token">',
            )

        def get(self, url, **kwargs):
            return self.response("GET", url, **kwargs)

        def post(self, url, **kwargs):
            return self.response("POST", url, **kwargs)

        def request(self, method, url, **kwargs):
            return self.response(method, url, **kwargs)

    def session(**kwargs):
        assert kwargs["impersonate"] == senate_efd.BROWSER_IMPERSONATE
        return Session()

    monkeypatch.setenv("SENATE_EFD_PROXY", "http://proxy.invalid:8080")
    monkeypatch.setattr(senate_efd.cffi_requests, "Session", session)
    source = _source()
    source._session = None
    source._open_session()
    source._request_with_retry("GET", KATIE_REPORT_URL)
    assert [method for method, _ in calls] == ["GET", "POST", "GET"]


def test_save_refuses_database_that_would_drop_provenance():
    source = _source()
    source.db = object()
    source.last_refresh_summary = SenateRefreshSummary(
        found=1, parsed=1, paper_only=0, unavailable=0, failed=0
    )
    source.report_inventory = [{"source_record_id": KATIE_REPORT_ID}]

    with pytest.raises(SenateEFDError, match="persist_source_refresh"):
        source.save_to_db(source._normalize([_raw_trade()]))


def test_save_calls_atomic_refresh_persistence_with_inventory_and_rows():
    calls = []

    class Database:
        @staticmethod
        def persist_source_refresh(**kwargs):
            calls.append(kwargs)
            return len(kwargs["transactions"])

    source = _source()
    source.db = Database()
    source.last_refresh_summary = SenateRefreshSummary(
        found=1, parsed=1, paper_only=0, unavailable=0, failed=0
    )
    source.report_inventory = [_report_inventory_row()]
    frame = source._normalize([_raw_trade()])

    inserted = source.save_to_db(frame)

    assert inserted == 1
    assert len(calls) == 1
    assert calls[0]["source"] == "senate_efd"
    assert calls[0]["chamber"] == "senate"
    assert calls[0]["ingestion_generation"] == "generation-2026-08-09"
    assert calls[0]["transactions"].equals(frame)
    assert calls[0]["reports"].to_dict("records") == source.report_inventory


def test_save_rejects_duplicate_source_row_identity_and_incomplete_refresh():
    class Database:
        @staticmethod
        def persist_source_refresh(**kwargs):
            raise AssertionError("persistence must not be called")

    source = _source()
    source.db = Database()
    source.last_refresh_summary = SenateRefreshSummary(
        found=1, parsed=1, paper_only=0, unavailable=0, failed=0
    )
    source.report_inventory = [_report_inventory_row()]
    frame = source._normalize([_raw_trade()])
    duplicated = pd.concat([frame, frame], ignore_index=True)

    with pytest.raises(SenateEFDError, match="must be unique"):
        source.save_to_db(duplicated)

    invalid_date = frame.copy()
    invalid_date.loc[0, "available_date"] = pd.NaT
    with pytest.raises(SenateEFDError, match="provenance values are incomplete"):
        source.save_to_db(invalid_date)

    invalid_chronology = frame.copy()
    invalid_chronology.loc[0, "transaction_date"] = pd.Timestamp("2026-01-30")
    with pytest.raises(SenateEFDError, match="dates are incomplete or invalid"):
        source.save_to_db(invalid_chronology)

    source.last_refresh_summary = SenateRefreshSummary(
        found=2, parsed=2, paper_only=0, unavailable=0, failed=0
    )
    source.report_inventory = source.report_inventory * 2
    with pytest.raises(SenateEFDError, match="Duplicate Senate report inventory ID"):
        source.save_to_db(frame)

    source.last_refresh_summary = SenateRefreshSummary(
        found=1, parsed=0, paper_only=0, unavailable=1, failed=0
    )
    with pytest.raises(SenateEFDError, match="no parsed or paper-only reports to persist"):
        source.save_to_db(frame)


@pytest.mark.parametrize(
    "ticker,candidate,origin,raw_ticker,description,asset_class",
    [
        ("JPM", None, "official", "JPM", "JPMorgan", "Stock"),
        ("JPM", None, "asset_description", "--", "JPMorgan (JPM)", "Stock"),
        (None, "ACME", "unverified", "--", "Acme Holdings (ACME)", ""),
        (None, None, "non_equity", "--", "Treasury Note", "Bond"),
        (None, None, "missing", "--", "Private holding", ""),
        (None, None, "invalid", "bad!", "Private holding", ""),
        (None, "STOCK", "invalid", "--", "Private holding (STOCK)", "Stock"),
    ],
)
def test_save_accepts_every_valid_ticker_provenance_matrix_case(
    ticker, candidate, origin, raw_ticker, description, asset_class
):
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame.loc[
        0,
        [
            "ticker",
            "ticker_candidate",
            "ticker_origin",
            "raw_ticker",
            "asset_description",
            "raw_asset_description",
            "raw_asset_class",
            "instrument_type",
        ],
    ] = [
        ticker,
        candidate,
        origin,
        raw_ticker,
        description,
        description,
        asset_class,
        source._normalize_instrument_type(asset_class),
    ]

    assert source.save_to_db(frame) == 1


@pytest.mark.parametrize(
    "ticker,candidate,origin",
    [
        ("JPM", None, "bogus"),
        (None, None, "official"),
        ("JPM", "ACME", "official"),
        ("bad!", None, "asset_description"),
        ("BOND", None, "asset_description"),
        ("ACME", "ACME", "unverified"),
        (None, "bad!", "unverified"),
        ("BOND", None, "non_equity"),
        (None, "BOND", "non_equity"),
        ("JPM", None, "missing"),
        (None, "ACME", "missing"),
        ("JPM", None, "invalid"),
        (None, "ACME", "invalid"),
    ],
)
def test_save_rejects_every_invalid_ticker_provenance_matrix_case(
    ticker, candidate, origin
):
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame.loc[0, ["ticker", "ticker_candidate", "ticker_origin"]] = [
        ticker,
        candidate,
        origin,
    ]

    with pytest.raises(SenateEFDError, match="ticker"):
        source.save_to_db(frame)


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"outcome": "bogus"}, "Unknown Senate report outcome"),
        ({"raw_row_count": 2}, "row accounting is invalid"),
        ({"raw_row_count": -1, "accepted_row_count": -1}, "row counts are invalid"),
        (
            {"raw_row_count": 2, "accepted_row_count": 2},
            "count does not match transaction rows",
        ),
        (
            {"artifact_sha256": "z" * 64, "landing_sha256": "z" * 64},
            "landing hash is invalid",
        ),
        ({"artifact_sha256": "b" * 64}, "landing hash is invalid"),
        ({"paper_artifact_sha256": "c" * 64}, "Nonpaper Senate report"),
    ],
)
def test_save_rejects_bogus_report_outcome_counts_and_hashes(overrides, error):
    source = _ready_persistence_source(_report_inventory_row(**overrides))
    frame = source._normalize([_raw_trade()])

    with pytest.raises(SenateEFDError, match=error):
        source.save_to_db(frame)


def test_save_requires_complete_report_schema_and_exact_summary_counts():
    report = _report_inventory_row()
    del report["raw_row_count"]
    source = _ready_persistence_source(report)
    frame = source._normalize([_raw_trade()])
    with pytest.raises(SenateEFDError, match="schema mismatch"):
        source.save_to_db(frame)

    source = _ready_persistence_source()
    source.last_refresh_summary = SenateRefreshSummary(
        found=1, parsed=0, paper_only=1, unavailable=0, failed=0
    )
    with pytest.raises(SenateEFDError, match="outcome counts do not match"):
        source.save_to_db(frame)


def test_save_requires_parsed_transaction_hash_to_equal_report_landing_hash():
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame.loc[0, "artifact_sha256"] = "b" * 64

    with pytest.raises(SenateEFDError, match="does not match report landing"):
        source.save_to_db(frame)


def test_save_accepts_verified_paper_without_transactions_and_rejects_with_rows():
    paper_url = "https://efdsearch.senate.gov/media/paper-filings/report.pdf"
    report = _report_inventory_row(
        outcome="paper_only",
        raw_row_count=0,
        accepted_row_count=0,
        artifact_sha256="b" * 64,
        landing_sha256="b" * 64,
        paper_artifact_sha256="c" * 64,
        paper_artifact_url=paper_url,
    )
    source = _ready_persistence_source(report)
    source.last_refresh_summary = SenateRefreshSummary(
        found=1, parsed=0, paper_only=1, unavailable=0, failed=0
    )
    assert source.save_to_db(source._normalize([])) == 0

    frame = source._normalize(
        [
            _raw_trade(
                artifact_sha256="b" * 64,
            )
        ]
    )
    with pytest.raises(SenateEFDError, match="Nonparsed Senate report"):
        source.save_to_db(frame)


@pytest.mark.parametrize(
    "column",
    [
        "member",
        "source_report_path",
        "raw_ticker",
        "raw_transaction_subtype",
        "raw_asset_description",
        "raw_asset_class",
        "raw_owner",
        "amount_raw",
    ],
)
def test_save_requires_transaction_report_and_raw_binding_columns(column):
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()]).drop(columns=[column])

    with pytest.raises(SenateEFDError, match="schema mismatch"):
        source.save_to_db(frame)


@pytest.mark.parametrize(
    "column,value,error",
    [
        ("member", "Another Senator", "member mismatch"),
        ("source_report_path", "/search/view/ptr/wrong/", "report path mismatch"),
        ("official_filing_date", pd.Timestamp("2026-01-28"), "dates"),
        ("available_date", pd.Timestamp("2026-01-28"), "dates"),
        ("disclosure_date", pd.Timestamp("2026-01-28"), "filing date binding"),
    ],
)
def test_save_rejects_each_transaction_report_binding_mutation(column, value, error):
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame.loc[0, column] = value

    with pytest.raises(SenateEFDError, match=error):
        source.save_to_db(frame)


def test_save_rejects_report_path_record_id_and_transaction_doc_id_mutations():
    source = _ready_persistence_source(
        _report_inventory_row(report_path="/search/view/ptr/wrong/")
    )
    frame = source._normalize([_raw_trade()])
    with pytest.raises(SenateEFDError, match="path/record ID mismatch"):
        source.save_to_db(frame)

    source = _ready_persistence_source()
    frame.loc[0, "doc_id"] = "wrong-doc"
    with pytest.raises(SenateEFDError, match="doc_id mismatch"):
        source.save_to_db(frame)


def test_save_rejects_raw_subtype_and_normalized_type_disagreement():
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame.loc[0, "raw_transaction_subtype"] = "Purchase"

    with pytest.raises(SenateEFDError, match="subtype binding mismatch"):
        source.save_to_db(frame)


@pytest.mark.parametrize("mutation", ["raw_ticker", "description", "asset_class"])
def test_save_rederives_exact_ticker_triple_from_raw_fields(mutation):
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame.loc[
        0,
        [
            "ticker",
            "ticker_candidate",
            "ticker_origin",
            "raw_ticker",
            "asset_description",
            "raw_asset_description",
            "raw_asset_class",
            "instrument_type",
        ],
    ] = [
        None,
        "ACME",
        "unverified",
        "--",
        "Acme Holdings (ACME)",
        "Acme Holdings (ACME)",
        "",
        "unknown",
    ]
    if mutation == "raw_ticker":
        frame.loc[0, "raw_ticker"] = "MSFT"
    elif mutation == "description":
        frame.loc[0, ["asset_description", "raw_asset_description"]] = [
            "Beta Holdings (BETA)",
            "Beta Holdings (BETA)",
        ]
    else:
        frame.loc[0, "raw_asset_class"] = "Stock"
        frame.loc[0, "instrument_type"] = "stock"

    with pytest.raises(SenateEFDError, match="ticker/raw binding mismatch"):
        source.save_to_db(frame)


@pytest.mark.parametrize(
    "column,value,error",
    [
        ("raw_owner", "Self", "owner binding mismatch"),
        ("amount_raw", "$15,001 - $50,000", "amount binding mismatch"),
        ("raw_asset_class", "Bond", "asset class binding mismatch"),
    ],
)
def test_save_rejects_owner_amount_and_asset_raw_binding_mutations(
    column, value, error
):
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame.loc[0, column] = value

    with pytest.raises(SenateEFDError, match=error):
        source.save_to_db(frame)


def test_normalized_persisted_column_derivation_checklist_is_exhaustive():
    frame = _source()._normalize([_raw_trade()])
    assert set(frame.columns) == set(_NORMALIZED_TRANSACTION_COLUMNS)
    assert len(_DERIVATION_COLUMNS) == len(set(_DERIVATION_COLUMNS))
    assert set(_DERIVATION_COLUMNS) == set(_NORMALIZED_TRANSACTION_COLUMNS)


@pytest.mark.parametrize(
    "report_path",
    [
        f"https://efdsearch.senate.gov{KATIE_REPORT_PATH}",
        f"{KATIE_REPORT_PATH}?download=1",
        f"{KATIE_REPORT_PATH}#fragment",
        f"/search/view/ptr/../ptr/{KATIE_REPORT_ID}/",
        f"/search/view/ptr/{KATIE_REPORT_ID}",
        f" {KATIE_REPORT_PATH}",
    ],
)
def test_save_rejects_noncanonical_or_external_report_paths(report_path):
    source = _ready_persistence_source(_report_inventory_row(report_path=report_path))
    frame = source._normalize([_raw_trade()])

    with pytest.raises(SenateEFDError, match="path/record ID mismatch"):
        source.save_to_db(frame)


def test_save_rejects_external_transaction_report_path():
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame.loc[0, "source_report_path"] = (
        f"https://efdsearch.senate.gov{KATIE_REPORT_PATH}"
    )

    with pytest.raises(SenateEFDError, match="report path mismatch"):
        source.save_to_db(frame)


@pytest.mark.parametrize(
    "column,value,error",
    [
        ("asset_description", "Different description", "asset description mismatch"),
        ("member_key", "WRONG MEMBER", "member key mismatch"),
        ("chamber_member_key", "house:KATIE BRITT", "member key mismatch"),
    ],
)
def test_save_rejects_three_persisted_derivation_mutations(column, value, error):
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame.loc[0, column] = value

    with pytest.raises(SenateEFDError, match=error):
        source.save_to_db(frame)


def test_save_rejects_unexpected_transaction_and_report_inventory_fields():
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    frame["unexpected_transaction_field"] = "not allowed"
    with pytest.raises(SenateEFDError, match="schema mismatch.*unexpected"):
        source.save_to_db(frame)

    source = _ready_persistence_source(
        _report_inventory_row(unexpected_report_field="not allowed")
    )
    frame = source._normalize([_raw_trade()])
    with pytest.raises(SenateEFDError, match="schema mismatch.*unexpected"):
        source.save_to_db(frame)


def test_nan_raw_ticker_is_missing_not_literal_nan_ticker():
    ticker, candidate, origin = SenateEFDSource._resolve_ticker(
        float("nan"), "Private holding", ""
    )
    assert ticker is None
    assert candidate is None
    assert origin is TickerOrigin.MISSING

    source = _ready_persistence_source()
    frame = source._normalize(
        [
            _raw_trade(
                ticker=None,
                ticker_raw=float("nan"),
                ticker_candidate=None,
                ticker_origin=TickerOrigin.MISSING.value,
                asset_name="Private holding",
                asset_type="",
            )
        ]
    )
    assert pd.isna(frame.iloc[0]["raw_ticker"])
    assert source.save_to_db(frame) == 1


def test_save_rejects_inventory_member_with_surrounding_whitespace():
    source = _ready_persistence_source(_report_inventory_row(member=" Katie Britt "))
    frame = source._normalize([_raw_trade()])

    with pytest.raises(SenateEFDError, match="member must be nonblank and stripped"):
        source.save_to_db(frame)


@pytest.mark.parametrize("column", ["ticker_candidate", "member"])
def test_save_rejects_duplicate_nullable_and_nonnullable_column_labels(column):
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    duplicated = pd.concat([frame, frame[[column]]], axis=1)
    assert duplicated.columns.is_unique is False

    with pytest.raises(SenateEFDError, match="schema mismatch.*unique=False"):
        source.save_to_db(duplicated)


def test_save_rejects_noncanonical_transaction_column_order():
    source = _ready_persistence_source()
    frame = source._normalize([_raw_trade()])
    reordered = frame[[*frame.columns[1:], frame.columns[0]]]
    assert set(reordered.columns) == set(frame.columns)
    assert reordered.columns.is_unique

    with pytest.raises(SenateEFDError, match="canonical_order=False"):
        source.save_to_db(reordered)


def test_katie_and_rick_real_artifact_hashed_canaries():
    """Pin the live eFD landing artifacts for Katie Britt and Rick Scott.

    Runs only when PTR_OCR_CANARY_DATA points at a corpus containing a staged
    Senate generation under ``.staging/senate/<generation>/`` (the layout the
    staged rebuild produces for sibling tracks). Absent corpus or generation
    skips cleanly; a staged generation must match the pinned artifact hashes,
    report accounting, and transaction row identities exactly.
    """
    data_dir_value = os.environ.get("PTR_OCR_CANARY_DATA")
    if not data_dir_value:
        pytest.skip("set PTR_OCR_CANARY_DATA to run local corpus canaries")
    data_dir = Path(data_dir_value)
    inventories = sorted(data_dir.glob(".staging/senate/*/report_inventory.jsonl"))
    if not inventories:
        pytest.skip("staged senate corpus is absent")
    generation = inventories[-1].parent
    inventory = [
        json.loads(line) for line in (generation / "report_inventory.jsonl").open()
    ]
    transactions = [
        json.loads(line) for line in (generation / "transactions.jsonl").open()
    ]

    katie_report_id = "37900303-65bf-467d-962b-76555d510b28"
    rick_report_id = "d20def77-73a7-44e0-8be0-b9b05492deed"
    pinned = {
        katie_report_id: {
            "hash": "e12d1400f5a8556d905ad5d1edc0b215770b856d605d01c254355171def6297b",
            "member": "Katie Britt",
            "official_filing_date": "2026-01-29T00:00:00",
            "raw_row_count": 1,
            "accepted_row_count": 1,
        },
        rick_report_id: {
            "hash": "114d871e6f7400596ee58f10286a9a9e468363da987fd0076bd7e1979a678f3b",
            "member": "Rick Scott",
            "official_filing_date": "2026-08-03T00:00:00",
            "raw_row_count": 12,
            "accepted_row_count": 12,
        },
    }
    by_report_id = {row["source_record_id"]: row for row in inventory}
    for report_id, expected in pinned.items():
        assert report_id in by_report_id, report_id
        row = by_report_id[report_id]
        assert row["outcome"] == "parsed"
        assert row["artifact_sha256"] == expected["hash"]
        assert row["landing_sha256"] == expected["hash"]
        assert row["member"] == expected["member"]
        assert row["official_filing_date"] == expected["official_filing_date"]
        assert row["raw_row_count"] == expected["raw_row_count"]
        assert row["accepted_row_count"] == expected["accepted_row_count"]
        assert row["rejected_row_count"] == 0

    katie_transactions = [
        tx for tx in transactions if tx["source_record_id"] == katie_report_id
    ]
    assert [tx["source_row_id"] for tx in katie_transactions] == ["official:1"]
    katie_tx = katie_transactions[0]
    assert katie_tx["ticker"] == "JPM"
    assert katie_tx["transaction_date"] == "2026-01-28T00:00:00"
    assert katie_tx["transaction_type"] == "Sale"
    assert katie_tx["artifact_sha256"] == pinned[katie_report_id]["hash"]

    rick_transactions = [
        tx for tx in transactions if tx["source_record_id"] == rick_report_id
    ]
    assert sorted(
        int(tx["source_row_id"].split(":")[1]) for tx in rick_transactions
    ) == list(range(1, 13))
    assert len(rick_transactions) == 12
    assert all(tx["ticker"] is None for tx in rick_transactions)
    assert all(
        tx["artifact_sha256"] == pinned[rick_report_id]["hash"]
        for tx in rick_transactions
    )
