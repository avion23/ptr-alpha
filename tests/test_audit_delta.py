"""Tests for scripts/audit_delta.py (offline: no live network, no real DB)."""

import json
from datetime import date, datetime

import duckdb
import pandas as pd
import pytest

from scripts import audit_delta


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _canned_archives():
    """Official archives; 2015-2020 use the pinned canary counts, doc 8218519
    lives in 2021 (canary)."""
    archives = {}
    for year in range(2015, 2021):
        count = audit_delta.PINNED_PTR_COUNTS_2015_2020[year]
        archives[year] = {
            "year": year,
            "error": None,
            "http_status": 200,
            "metadata_records": count,
            "ptr_expected": count,
            "ptr_doc_ids": [f"{year}{i:05d}" for i in range(1, count + 1)],
            "last_modified": "Mon, 01 Jan 2018 00:00:00 GMT",
        }
    archives.update({
        2021: {
            "year": 2021,
            "error": None,
            "http_status": 200,
            "metadata_records": 3,
            "ptr_expected": 2,
            "ptr_doc_ids": ["8218519", "21000001"],
            "last_modified": "Mon, 01 Jan 2022 00:00:00 GMT",
        },
        2022: {
            "year": 2022,
            "error": None,
            "http_status": 200,
            "metadata_records": 3,
            "ptr_expected": 2,
            "ptr_doc_ids": ["22000001", "22000002"],
            "last_modified": "Mon, 01 Jan 2023 00:00:00 GMT",
        },
    })
    return archives


def _make_main_db(path, *, with_canary_metadata=True):
    """Old-schema main DB: metadata, pdf_parse_runs, transactions, prices."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE metadata ("
        "doc_id VARCHAR, first_name VARCHAR, last_name VARCHAR, "
        "filing_date TIMESTAMP, filing_type VARCHAR, fetched_at TIMESTAMP)"
    )
    con.execute(
        "CREATE TABLE pdf_parse_runs ("
        "doc_id VARCHAR, year INTEGER, parser_version VARCHAR, status VARCHAR, "
        "engines_attempted VARCHAR, raw_row_count INTEGER, "
        "transaction_count INTEGER, error_message VARCHAR, parsed_at TIMESTAMP)"
    )
    con.execute(
        "CREATE TABLE transactions ("
        "id INTEGER, doc_id VARCHAR, member VARCHAR, ticker VARCHAR, "
        "transaction_date DATE, disclosure_date DATE, transaction_type VARCHAR, "
        "created_at TIMESTAMP, owner_code VARCHAR, amount_raw VARCHAR, "
        "amount_midpoint DOUBLE, instrument_type VARCHAR, strike_price DOUBLE, "
        "expiry_date VARCHAR, asset_description VARCHAR, source VARCHAR)"
    )
    con.execute(
        "CREATE TABLE prices (ticker VARCHAR, date DATE, close DOUBLE)"
    )

    if with_canary_metadata:
        # 8218519: filed 2022-01-04 but belongs to the 2021 archive.
        con.execute(
            "INSERT INTO metadata VALUES (?, ?, ?, ?, ?, ?)",
            [
                "8218519",
                "Michael T.",
                "McCaul",
                datetime(2022, 1, 4),
                "P",
                datetime(2025, 11, 10),
            ],
        )
    con.execute(
        "INSERT INTO metadata VALUES (?, ?, ?, ?, ?, ?)",
        [
            "21000001",
            "Jane",
            "Doe",
            datetime(2021, 6, 1),
            "P",
            datetime(2025, 11, 10),
        ],
    )
    con.execute(
        "INSERT INTO metadata VALUES (?, ?, ?, ?, ?, ?)",
        [
            "22000001",
            "John",
            "Roe",
            datetime(2022, 3, 1),
            "P",
            datetime(2025, 11, 10),
        ],
    )
    con.execute(
        "INSERT INTO metadata VALUES (?, ?, ?, ?, ?, ?)",
        [
            "22000002",
            "Sam",
            "Spade",
            datetime(2022, 4, 1),
            "P",
            datetime(2025, 11, 10),
        ],
    )
    con.execute(
        "INSERT INTO metadata VALUES (?, ?, ?, ?, ?, ?)",
        [
            "99111111",
            "Ghost",
            "Orphan",
            datetime(2021, 7, 1),
            "X",
            datetime(2025, 11, 10),
        ],
    )

    con.execute(
        "INSERT INTO pdf_parse_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ["21000001", 2021, "v4-deterministic", "success", "pdfplumber", 3, 3, None, datetime(2026, 1, 1)],
    )
    con.execute(
        "INSERT INTO pdf_parse_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ["22000001", 2022, "v4-deterministic", "success", "pdfplumber", 2, 2, None, datetime(2026, 1, 1)],
    )
    con.execute(
        "INSERT INTO pdf_parse_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ["22000002", 2022, "v4-deterministic", "zero_rows", "pdftotext", 0, 0, None, datetime(2026, 1, 1)],
    )

    for ticker, tx_date, src in [
        ("AAPL", date(2024, 2, 1), None),
        ("AAPL", date(2024, 2, 5), None),
        ("ZZZZ", date(2024, 2, 1), "capitol_trades"),
        ("NOPE", date(2024, 2, 1), None),
        ("BRK", date(2024, 2, 1), None),
    ]:
        con.execute(
            "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                None,
                "22000001",
                "John Roe",
                ticker,
                tx_date,
                tx_date,
                "Purchase",
                datetime(2026, 1, 1),
                "",
                "",
                None,
                "stock",
                None,
                None,
                None,
                src,
            ],
        )

    sessions = pd.bdate_range("2024-01-01", "2024-02-29")
    for t in ("AAPL", "BRK-B"):
        for day in sessions:
            con.execute(
                "INSERT INTO prices VALUES (?, ?, ?)",
                [t, day.date(), 100.0],
            )
    con.close()
    return path


def _make_senate_db(path, *, with_canaries=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE transactions ("
        "id INTEGER, doc_id VARCHAR, member VARCHAR, ticker VARCHAR, "
        "transaction_date DATE, disclosure_date DATE, transaction_type VARCHAR, "
        "created_at TIMESTAMP, owner_code VARCHAR, amount_raw VARCHAR, "
        "amount_midpoint DOUBLE, instrument_type VARCHAR, strike_price DOUBLE, "
        "expiry_date VARCHAR, asset_description VARCHAR, source VARCHAR)"
    )
    con.execute(
        "CREATE TABLE prices (ticker VARCHAR, date DATE, close DOUBLE)"
    )
    doc_rows = [
        ("aaaaaaaa-0000-0000-0000-000000000001", "Alice Alpha"),
        ("bbbbbbbb-0000-0000-0000-000000000002", "Bob Beta"),
    ]
    if with_canaries:
        doc_rows += [
            ("37900303-65bf-467d-962b-76555d510b28", "KATIE BRITT"),
            ("d20def77-73a7-44e0-8be0-b9b05492deed", "RICK SCOTT"),
        ]
    for doc_id, member in doc_rows:
        con.execute(
            "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                None,
                doc_id,
                member,
                "AAPL",
                date(2026, 1, 15),
                date(2026, 1, 15),
                "Purchase",
                datetime(2026, 1, 15),
                "",
                "",
                None,
                "stock",
                None,
                None,
                None,
                "senate_efd",
            ],
        )
    con.close()
    return path


def _staged_inventory(tmp_path, records):
    root = tmp_path / "staging" / "senate" / "gen-live-20260809"
    root.mkdir(parents=True)
    with (root / "report_inventory.jsonl").open("w") as handle:
        for rec in records:
            handle.write(json.dumps(rec, sort_keys=True) + "\n")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "generation": "gen-live-20260809",
                "window": {"start_date": "2025-08-10", "end_date": "2026-08-10"},
            }
        )
    )
    return tmp_path / "staging"


def test_house_delta_missing_metadata_and_artifacts(tmp_path):
    db_path = _make_main_db(tmp_path / "congress.duckdb")
    con = duckdb.connect(str(db_path), read_only=True)
    db_sets = audit_delta.read_house_db_sets(con)
    con.close()

    delta = audit_delta.build_house_delta(
        _canned_archives(), db_sets, {}
    )
    by_year = {row["year"]: row for row in delta["years"]}

    # 2015: entirely absent (pinned canary count 728).
    assert by_year[2015]["expected"] == 728
    assert by_year[2015]["current_metadata"] == 0
    assert by_year[2015]["missing_artifacts"] == 728
    assert by_year[2015]["missing_artifact_doc_ids"][0] == "201500001"
    assert len(by_year[2015]["missing_artifact_doc_ids"]) == 728

    # 2021: 8218519 is in metadata (filed 2022) but has no artifact.
    assert by_year[2021]["expected"] == 2
    assert by_year[2021]["current_metadata"] == 2
    assert by_year[2021]["missing_metadata"] == 0
    assert by_year[2021]["current_artifacts"] == 1
    assert by_year[2021]["missing_artifacts"] == 1
    assert by_year[2021]["missing_artifact_doc_ids"] == ["8218519"]

    # 2022: both docs in metadata, both parsed.
    assert by_year[2022]["missing_metadata"] == 0
    assert by_year[2022]["missing_artifacts"] == 0

    assert delta["summary"]["expected_total"] == 4544
    assert delta["summary"]["missing_artifacts_total"] == 4541
    assert delta["summary"]["missing_metadata_total"] == 4540
    # metadata doc 99111111 (X type, non-PTR) must not count as orphan.
    assert delta["orphans"]["metadata_doc_ids"] == []


def test_house_delta_orphan_pdfs_and_no_db_trace(tmp_path):
    db_path = _make_main_db(tmp_path / "congress.duckdb")
    con = duckdb.connect(str(db_path), read_only=True)
    db_sets = audit_delta.read_house_db_sets(con)
    con.close()

    pdf_inventory = {
        2021: {"21000001", "99999999"},  # 99999999 is not official anywhere
        2022: {"22000001", "22000002"},
    }
    delta = audit_delta.build_house_delta(
        _canned_archives(), db_sets, pdf_inventory
    )
    by_year = {row["year"]: row for row in delta["years"]}
    assert by_year[2021]["orphan_pdfs"] == 1
    assert by_year[2021]["orphan_pdf_doc_ids"] == ["99999999"]
    assert delta["orphans"]["pdf_doc_ids"] == ["99999999"]
    # All 4540 official 2015-2020 docs have no DB trace at all.
    assert len(delta["no_db_trace_doc_ids"]) == 4540
    assert "201500001" in delta["no_db_trace_doc_ids"]
    assert "202000733" in delta["no_db_trace_doc_ids"]


def test_metadata_attribution_uses_official_archive_year(tmp_path):
    """8218519 filed 2022-01-04 but must attribute to archive 2021."""
    db_path = _make_main_db(tmp_path / "congress.duckdb")
    con = duckdb.connect(str(db_path), read_only=True)
    db_sets = audit_delta.read_house_db_sets(con)
    con.close()
    attributed, unattributed = audit_delta.attribute_metadata_to_archives(
        db_sets["meta_p"], _canned_archives()
    )
    assert "8218519" in attributed[2021]
    assert "8218519" not in attributed[2022]
    assert unattributed == set()


def test_senate_delta_missing_and_outside_window(tmp_path):
    official = [
        {
            "source_record_id": "aaaaaaaa-0000-0000-0000-000000000001",
            "member": "Alice Alpha",
            "official_filing_date": "2026-01-15",
        },
        {
            "source_record_id": "cccccccc-0000-0000-0000-000000000003",
            "member": "Carol Gamma",
            "official_filing_date": "2026-02-01",
        },
    ]
    con = duckdb.connect(str(_make_senate_db(tmp_path / "senate.duckdb")), read_only=True)
    db_docs = audit_delta.read_senate_db_docs(con)
    con.close()

    delta = audit_delta.build_senate_delta(
        official, db_docs, {"legacy_senate_doc_ids": [], "legacy_senate_rows": 0}
    )
    assert delta["official_reports"] == 2
    assert delta["current_reports"] == 2
    assert delta["in_both"] == 1
    assert delta["missing_count"] == 1
    assert (
        delta["missing_in_window"][0]["source_record_id"]
        == "cccccccc-0000-0000-0000-000000000003"
    )
    assert delta["db_outside_window_count"] == 1
    assert (
        delta["db_outside_window"][0]
        == "bbbbbbbb-0000-0000-0000-000000000002"
    )


def test_senate_fetch_live_success_and_staged_fallback(tmp_path):
    official = [
        {
            "source_record_id": "cccccccc-0000-0000-0000-000000000003",
            "member": "Carol Gamma",
            "official_filing_date": "2026-02-01",
        }
    ]
    reports, provenance = audit_delta.fetch_senate_official(
        date(2025, 8, 10),
        date(2026, 8, 10),
        staging_root=tmp_path / "staging",
        staged_generation="gen-live-20260809",
        live_fetcher=lambda start, end: official,
    )
    assert provenance["source"] == "live_efdsearch"
    assert reports == official

    # Live blocked -> staged fallback, labeled, not silent.
    staged_root = _staged_inventory(
        tmp_path,
        [
            {
                "source_record_id": "dddddddd-0000-0000-0000-000000000004",
                "member": "Dan Delta",
                "official_filing_date": "2026-03-01T00:00:00",
                "outcome": "parsed",
            }
        ],
    )

    def blocked(start, end):
        raise RuntimeError("eFD blocked (HTTP 403)")

    reports, provenance = audit_delta.fetch_senate_official(
        date(2025, 8, 10),
        date(2026, 8, 10),
        staging_root=staged_root,
        staged_generation="gen-live-20260809",
        live_fetcher=blocked,
    )
    assert provenance["source"] == "staged:gen-live-20260809"
    assert "blocked" in provenance["live_error"]
    assert len(reports) == 1
    assert reports[0]["source_record_id"] == "dddddddd-0000-0000-0000-000000000004"


def test_senate_fetch_staged_missing_is_hard_error(tmp_path):
    with pytest.raises(audit_delta.AuditDeltaError):
        audit_delta.fetch_senate_official(
            date(2025, 8, 10),
            date(2026, 8, 10),
            staging_root=tmp_path / "no-such-staging",
            staged_generation="gen-live-20260809",
            live_fetcher=lambda start, end: (_ for _ in ()).throw(
                RuntimeError("blocked")
            ),
        )


def test_price_coverage_statuses_and_class_share_resolution(tmp_path):
    main_db = _make_main_db(tmp_path / "congress.duckdb")
    senate_db = _make_senate_db(tmp_path / "senate.duckdb")
    house_conn = duckdb.connect(str(main_db), read_only=True)
    senate_conn = duckdb.connect(str(senate_db), read_only=True)
    try:
        coverage = audit_delta.build_price_coverage(house_conn, senate_conn)
    finally:
        house_conn.close()
        senate_conn.close()

    house = coverage["house"]
    senate = coverage["senate"]
    # AAPL fully covered across the transaction span (house cache).
    assert house["details"]["AAPL"]["status"] == "full"
    # BRK resolves to BRK-B (class share) and is covered.
    assert house["details"]["BRK"]["price_symbol"] == "BRK-B"
    assert house["details"]["BRK"]["status"] == "full"
    # NOPE has no prices at all.
    assert house["details"]["NOPE"]["status"] == "none"
    # Capitol-trades rows are excluded from the house pool.
    assert "ZZZZ" not in house["details"]
    assert house["tickers_total"] == 3  # AAPL, BRK, NOPE
    assert house["tickers_with_no_price_rows"] == 1
    assert "NOPE" in house["no_price_tickers"]
    # The senate cache is empty in this fixture, so senate AAPL is uncovered.
    assert senate["details"]["AAPL"]["status"] == "none"
    assert coverage["summary"]["tickers_total"] == 4


def test_canaries_pass(tmp_path):
    archives = _canned_archives()
    db_path = _make_main_db(tmp_path / "congress.duckdb")
    con = duckdb.connect(str(db_path), read_only=True)
    house_db = audit_delta.read_house_db_sets(con)
    con.close()
    senate_path = _make_senate_db(tmp_path / "senate.duckdb", with_canaries=True)
    con = duckdb.connect(str(senate_path), read_only=True)
    senate_db = audit_delta.read_senate_db_docs(con)
    con.close()

    canaries = audit_delta.run_canaries(
        archives, house_db, {}, [], senate_db
    )
    assert canaries["passed"]
    assert canaries["house_ptr_counts_2015_2020"]["passed"]
    assert canaries["house_8218519_archive_year"]["passed"]
    assert canaries["senate_live_canary_filings_in_db"]["passed"]

    # Without the canary filings the senate canary must fail (it is gated).
    senate_path = _make_senate_db(tmp_path / "senate2.duckdb")
    con = duckdb.connect(str(senate_path), read_only=True)
    senate_db = audit_delta.read_senate_db_docs(con)
    con.close()
    canaries = audit_delta.run_canaries(archives, house_db, {}, [], senate_db)
    assert not canaries["senate_live_canary_filings_in_db"]["passed"]
    assert canaries["senate_live_canary_filings_in_db"]["missing_in_db"] == sorted(
        audit_delta.SENATE_CANARY_FILINGS
    )


def test_8218519_canary_detects_misattribution(tmp_path):
    archives = _canned_archives()
    # Move 8218519 into the 2022 archive: the pinned 2021 attribution breaks.
    archives[2021]["ptr_doc_ids"] = ["21000001"]
    archives[2022]["ptr_doc_ids"] = ["8218519", "22000001", "22000002"]
    archives[2022]["ptr_expected"] = 3
    db_path = _make_main_db(tmp_path / "congress.duckdb")
    con = duckdb.connect(str(db_path), read_only=True)
    house_db = audit_delta.read_house_db_sets(con)
    con.close()
    canaries = audit_delta.run_canaries(archives, house_db, {}, [], {"doc_ids": set(), "rows": 0})
    assert not canaries["house_8218519_archive_year"]["passed"]
    assert canaries["house_8218519_archive_year"]["actual_archive_years"] == [2022]


def test_main_end_to_end_writes_delta_json_and_exit_codes(tmp_path, monkeypatch):
    _make_main_db(tmp_path / "data" / "congress.duckdb")
    senate_db = _make_senate_db(
        tmp_path / "data" / "senate" / "congress.duckdb", with_canaries=True
    )
    pdf_dir = tmp_path / "data" / "2021" / "pdfs"
    pdf_dir.mkdir(parents=True)
    (pdf_dir / "21000001.pdf").write_bytes(b"%PDF")
    (pdf_dir / "99999999.pdf").write_bytes(b"%PDF")
    output = tmp_path / "out" / "delta.json"

    def fake_fetch_archives(first, last, **kwargs):
        return _canned_archives()

    def fake_senate(start, end, **kwargs):
        return (
            [
                {
                    "source_record_id": "aaaaaaaa-0000-0000-0000-000000000001",
                    "member": "Alice Alpha",
                    "official_filing_date": "2026-01-15",
                }
            ],
            {
                "source": "live_efdsearch",
                "window": {"start_date": str(start), "end_date": str(end)},
            },
        )

    monkeypatch.setattr(audit_delta, "fetch_house_archives", fake_fetch_archives)
    monkeypatch.setattr(audit_delta, "fetch_senate_official", fake_senate)

    before = (tmp_path / "data" / "congress.duckdb").read_bytes()
    exit_code = audit_delta.main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "--senate-db",
            str(senate_db),
            "--output",
            str(output),
        ]
    )
    after = (tmp_path / "data" / "congress.duckdb").read_bytes()
    assert before == after  # read-only: the real DB bytes never change

    assert exit_code == 0
    payload = json.loads(output.read_text())
    assert payload["audit"] == "congress_delta"
    assert payload["exit_code"] == 0
    assert payload["canaries"]["passed"]
    by_year = {row["year"]: row for row in payload["house"]["years"]}
    assert by_year[2021]["missing_artifact_doc_ids"] == ["8218519"]
    assert payload["house"]["orphans"]["pdf_doc_ids"] == ["99999999"]
    assert payload["senate"]["official_reports"] == 1
    assert payload["senate"]["missing_count"] == 0
    assert payload["sources"]["senate"]["source"] == "live_efdsearch"
    assert payload["price_coverage"]["summary"]["chambers"] == ["house", "senate"]
    assert "AAPL" in payload["price_coverage"]["house"]["details"]

    # A canary violation (2015 archive count drifts from the pinned 728)
    # flips the exit code to 1 but still writes the delta.
    def fake_drifting_archives(first, last, **kwargs):
        archives = _canned_archives()
        archives[2015]["ptr_doc_ids"] = archives[2015]["ptr_doc_ids"][:-1]
        archives[2015]["ptr_expected"] = 727
        return archives

    monkeypatch.setattr(audit_delta, "fetch_house_archives", fake_drifting_archives)
    exit_code = audit_delta.main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "--senate-db",
            str(senate_db),
            "--output",
            str(output),
        ]
    )
    payload = json.loads(output.read_text())
    assert exit_code == 1
    assert payload["canaries"]["passed"] is False
    assert not payload["canaries"]["house_ptr_counts_2015_2020"]["passed"]


def test_main_fails_closed_when_house_archive_errors(tmp_path, monkeypatch):
    _make_main_db(tmp_path / "data" / "congress.duckdb")

    def failing_archives(first, last, **kwargs):
        return {
            year: {
                "year": year,
                "error": "RuntimeError: network down",
                "http_status": None,
                "metadata_records": None,
                "ptr_expected": None,
                "ptr_doc_ids": [],
                "last_modified": None,
            }
            for year in range(first, last + 1)
        }

    monkeypatch.setattr(audit_delta, "fetch_house_archives", failing_archives)
    output = tmp_path / "delta.json"
    exit_code = audit_delta.main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "--output",
            str(output),
            "--senate-start",
            "2026-01-01",
            "--senate-end",
            "2026-01-31",
        ]
    )
    assert exit_code == 2
    payload = json.loads(output.read_text())
    assert payload["house"]["summary"]["years_failed"] == 12
