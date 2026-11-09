"""Tests for the read-only post-rebuild generation audit script.

The audit runs against a staged DuckDB database and must never modify it.
Every production check has a positive (clean fixture) test and a mutation
test proving the exact violation is reported and the process exits nonzero.
"""

import hashlib
import json
import os
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from analyzer.persistence.database import Database

from .conftest import put_prices

from scripts.audit_generation import (
    PINNED_CANARY_COUNTS,
    audit_database,
    check_house_generation_activation,
    check_source_row_ids,
)

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "scripts" / "audit_generation.py"


def _guarded_subprocess_env():
    env = {
        key: value
        for key, value in os.environ.items()
        if "API_KEY" not in key and "BASE_URL" not in key
    }
    env.update(
        {
            "PYTHONPATH": os.pathsep.join(
                part
                for part in (
                    os.environ.get("PYTHONPATH", ""),
                    str(ROOT / "src"),
                    str(ROOT),
                )
                if part
            ),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    return env


@pytest.mark.parametrize(
    "source", ["house_pdf", "gemini_ocr", "senate_efd", "form4", "13f"]
)
def test_c2_detects_null_identity_replays_without_changing_legacy_rows(tmp_path, source):
    db_path = tmp_path / "null-identity.duckdb"
    db = Database(db_path)
    row = pd.DataFrame([{
        "doc_id": "legacy",
        "member": "Fixture Member",
        "ticker": "TEST",
        "transaction_date": date(2026, 1, 1),
        "disclosure_date": date(2026, 1, 2),
        "transaction_type": "Purchase",
        "owner_code": "",
        "amount_raw": "",
        "chamber": "Senate" if source == "senate_efd" else "House",
        "source_record_id": "legacy",
        "source_row_id": None,
        "ingestion_generation": "legacy-generation",
    }])
    try:
        assert db.upsert_transactions(row, source=source) == 1
        if source in ("house_pdf", "gemini_ocr"):
            assert any(
                "blank source_row_id" in v
                for v in check_source_row_ids(db.conn).violations
            )
        # All other index components are populated. NULL alone bypasses both
        # the repository identity match and DuckDB's unique-index check.
        assert db.upsert_transactions(row, source=source) == 1
        assert db.conn.execute(
            "SELECT COUNT(*) FROM canonical_transactions"
        ).fetchone()[0] == 2
        from scripts.audit_generation import (
            check_duplicate_policy,
            check_source_identity_duplicates,
        )

        assert not any(
            "exact-identity replay not deduplicated" in violation
            for violation in check_duplicate_policy(db.conn).violations
        )
        assert any(
            "exact-identity replay not deduplicated" in violation
            for violation in check_source_identity_duplicates(
                db.conn, include_nulls=True, sample_limit=10
            ).violations
        )
        before = db.conn.execute("SELECT * FROM transactions ORDER BY id").fetchall()
    finally:
        db.close()

    digest = _sha(db_path)
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        result = check_source_row_ids(conn)
        assert not result.passed
        assert any(
            "row=None" in v and "2 rows share one source_row_id" in v
            for v in result.violations
        )
        assert conn.execute("SELECT * FROM transactions ORDER BY id").fetchall() == before
        assert conn.execute(
            "SELECT COUNT(*) FROM canonical_transactions"
        ).fetchone()[0] == 2
    finally:
        conn.close()
    assert _sha(db_path) == digest


# ── Fixture builder ───────────────────────────────────────────────────────────
DOCS = [
    ("20030977", 2026, "Alice", "Adams", "2026-03-01"),
    ("20033737", 2026, "Bob", "Baker", "2026-03-02"),
    ("20033921", 2026, "Carol", "Clark", "2026-03-03"),
    ("10000001", 2026, "Dan", "Davis", "2026-03-04"),
    ("10000002", 2025, "Eve", "Evans", "2025-06-01"),
    ("10000003", 2026, "Frank", "Fox", "2026-03-05"),  # scanned -> OCR
]

HOUSE_ROW_COUNTS = {
    "20030977": 224,
    "20033737": 16,
    "20033921": 15,
    "10000001": 3,
    "10000002": 2,
    "10000003": 0,
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _house_row(doc_id, member, n, tx_date, disc_date, ticker, artifact_sha):
    return {
        "doc_id": doc_id,
        "member": member,
        "ticker": ticker,
        "transaction_date": date.fromisoformat(tx_date),
        "disclosure_date": date.fromisoformat(disc_date),
        "transaction_type": "Purchase",
        "owner_code": "",
        "amount_raw": "$1,001 - $15,000",
        "amount_midpoint": 8000.0,
        "instrument_type": "stock",
        "asset_description": "Test Corp",
        "source": "house_pdf",
        "chamber": "house",
        "source_record_id": doc_id,
        "source_row_id": f"{doc_id}:r{n}",
        "official_filing_date": date.fromisoformat(disc_date),
        "ingestion_generation": "gen-2025-a" if disc_date.startswith("2025") else "gen-2026-b",
        "artifact_sha256": artifact_sha,
    }


def build_staged_db(db_path: Path) -> Database:
    """Create a complete, internally consistent staged rebuild database."""
    db = Database(db_path)
    conn = db.conn

    metadata = pd.DataFrame(
        [
            {
                "doc_id": doc_id,
                "archive_year": year,
                "first_name": first,
                "last_name": last,
                "filing_date": datetime.fromisoformat(filing),
                "filing_type": "P",
                "fetched_at": datetime.fromisoformat(filing),
            }
            for doc_id, year, first, last, filing in DOCS
        ]
    )
    db.upsert_metadata(metadata)

    generations = [
        # Older metadata-only state remains incomplete until its artifacts
        # and parse outcomes are materialized.
        (2026, "gen-2026-a", "incomplete", "2026-07-01 00:00:00"),
        (2026, "gen-2026-b", "complete", "2026-07-02 00:00:00"),
        (2025, "gen-2025-a", "complete", "2026-07-01 00:00:00"),
    ]
    for year, generation, status, promoted in generations:
        conn.execute(
            "INSERT INTO house_archive_generations ("
            "archive_year, generation_id, metadata_sha256, metadata_count, "
            "ptr_count, parse_status, promoted_at) VALUES (?, ?, 'm', 1, 1, ?, ?)",
            [year, generation, status, promoted],
        )
    for doc_id, year, first, last, filing in DOCS:
        generation = "gen-2025-a" if year == 2025 else "gen-2026-b"
        conn.execute(
            "INSERT INTO house_generation_metadata ("
            "archive_year, generation_id, doc_id, first_name, last_name, "
            "filing_date, filing_type, fetched_at) VALUES (?, ?, ?, ?, ?, ?, 'P', ?)",
            [year, generation, doc_id, first, last, filing, filing],
        )
        if year == 2026:
            conn.execute(
                "INSERT INTO house_generation_metadata ("
                "archive_year, generation_id, doc_id, first_name, last_name, "
                "filing_date, filing_type, fetched_at) "
                "VALUES (2026, 'gen-2026-a', ?, ?, ?, ?, 'P', ?)",
                [doc_id, first, last, filing, filing],
            )

    artifact_shas = {
        doc_id: f"{index:064x}" for index, (doc_id, *_rest) in enumerate(DOCS)
    }
    for doc_id, year, *_rest in DOCS:
        generation = "gen-2025-a" if year == 2025 else "gen-2026-b"
        conn.execute(
            "INSERT INTO house_pdf_artifacts ("
            "archive_year, doc_id, generation_id, artifact_sha256, http_status, "
            "etag, last_modified, content_length) VALUES (?, ?, ?, ?, 200, NULL, "
            "NULL, 100)",
            [year, doc_id, generation, artifact_shas[doc_id]],
        )

    rows = []
    for doc_id, member, ticker, tx_date, disc_date, count in [
        ("20030977", "Alice Adams", "TEST", "2026-02-01", "2026-03-01", 224),
        ("20033737", "Bob Baker", "TSTB", "2026-02-02", "2026-03-02", 16),
        ("20033921", "Carol Clark", "TSTC", "2026-02-03", "2026-03-03", 15),
        ("10000001", "Dan Davis", "TSTD", "2026-02-04", "2026-03-04", 3),
        ("10000002", "Eve Evans", "TSTE", "2025-05-01", "2025-06-01", 2),
    ]:
        for n in range(1, count + 1):
            rows.append(
                _house_row(doc_id, member, n, tx_date, disc_date, ticker,
                           artifact_shas[doc_id])
            )
    house_df = pd.DataFrame(rows)
    db.upsert_transactions(house_df, source="house_pdf")

    # Scanned doc: Gemini OCR rows with the OCR provenance contract.
    ocr_columns = [
        "doc_id", "member", "ticker", "transaction_date", "disclosure_date",
        "transaction_type", "owner_code", "amount_raw", "amount_midpoint",
        "instrument_type", "asset_description", "source", "chamber",
        "source_record_id", "source_row_id", "official_filing_date",
        "available_date", "notification_date", "ingestion_generation",
        "artifact_sha256",
    ]
    for n in (1, 2):
        conn.execute(
            f"INSERT INTO transactions ({', '.join(ocr_columns)}) VALUES ("
            + ", ".join("?" for _ in ocr_columns) + ")",
            [
                "10000003", "Frank Fox", "TSTF", date(2026, 2, 20),
                date(2026, 3, 5), "Sale", "", "B", 32500.0, "stock",
                "Fox Industries", "gemini_ocr", "House", "10000003",
                f"10000003:page:1:row:{n}", date(2026, 3, 5),
                date(2026, 3, 5), date(2026, 3, 1), "gen-2026-b",
                artifact_shas["10000003"],
            ],
        )

    # Keep the parsed Senate report internally reconciled as well.  The
    # source-report audit now checks accepted counts against persisted rows.
    for n in (1, 2, 3):
        conn.execute(
            """
            INSERT INTO transactions (
                doc_id, member, ticker, transaction_date, disclosure_date,
                transaction_type, owner_code, amount_raw, amount_midpoint,
                instrument_type, asset_description, source, chamber,
                source_record_id, source_row_id, official_filing_date,
                ingestion_generation, artifact_sha256
            ) VALUES (?, 'Senator One', ?, ?, '2026-08-01', 'Purchase', '',
                      '$1,001 - $15,000', 8000.0, 'stock', 'Senate Corp',
                      'senate_efd', 'Senate', 's1', ?, '2026-08-01',
                      'senate-gen-1', ?)
            """,
            [
                "s1",
                f"SEN{n}",
                date(2026, 7, n),
                f"s1:r{n}",
                "a" * 64,
            ],
        )

    for doc_id, count in HOUSE_ROW_COUNTS.items():
        year = 2025 if doc_id == "10000002" else 2026
        generation = "gen-2025-a" if year == 2025 else "gen-2026-b"
        if doc_id == "10000003":
            db.upsert_parse_run(
                doc_id=doc_id, year=year, parser_version="v5-gemini-validated",
                status="success", engines_attempted="gemini", raw_row_count=2,
                transaction_count=2, artifact_sha256=artifact_shas[doc_id],
                ingestion_generation=generation,
            )
        else:
            db.upsert_parse_run(
                doc_id=doc_id, year=year, parser_version="v4-deterministic",
                status="success", engines_attempted="pdfplumber",
                raw_row_count=count, transaction_count=count,
                artifact_sha256=artifact_shas[doc_id],
                ingestion_generation=generation,
            )

    reports = pd.DataFrame(
        [
            {
                "ingestion_generation": "senate-gen-1",
                "chamber": "Senate",
                "source_record_id": "s1",
                "report_path": "s1.pdf",
                "member": "Senator One",
                "official_filing_date": date(2026, 8, 1),
                "outcome": "parsed",
                "artifact_sha256": "a" * 64,
                "landing_sha256": "a" * 64,
                "paper_artifact_url": None,
                "paper_artifact_sha256": None,
                "error_message": None,
                "raw_row_count": 3,
                "accepted_row_count": 3,
                "rejected_row_count": 0,
            },
            {
                "ingestion_generation": "senate-gen-1",
                "chamber": "Senate",
                "source_record_id": "s2",
                "report_path": "s2.pdf",
                "member": "Senator Two",
                "official_filing_date": date(2026, 8, 1),
                "outcome": "paper_only",
                "artifact_sha256": "b" * 64,
                "landing_sha256": "b" * 64,
                "paper_artifact_url": (
                    "https://efdsearch.senate.gov/search/view/paper/xyz/"
                ),
                "paper_artifact_sha256": "c" * 64,
                "error_message": None,
                "raw_row_count": 0,
                "accepted_row_count": 0,
                "rejected_row_count": 0,
            },
        ]
    )
    db.source_reports.replace_generation("senate-gen-1", "senate_efd", "Senate", reports)

    def house_reports(generation, specs):
        return pd.DataFrame(
            [
                {
                    "ingestion_generation": generation,
                    "chamber": "house",
                    "source_record_id": doc_id,
                    "report_path": f"{year}/pdfs/{doc_id}.pdf",
                    "member": member,
                    "official_filing_date": date.fromisoformat(disc_date),
                    "outcome": "parsed",
                    "artifact_sha256": artifact_shas[doc_id],
                    "landing_sha256": artifact_shas[doc_id],
                    "paper_artifact_url": None,
                    "paper_artifact_sha256": None,
                    "error_message": None,
                    "raw_row_count": count,
                    "accepted_row_count": count,
                    "rejected_row_count": 0,
                }
                for doc_id, year, member, disc_date, count in specs
            ]
        )

    db.source_reports.replace_generation(
        "gen-2026-b",
        "house_pdf",
        "house",
        house_reports(
            "gen-2026-b",
            [
                ("20030977", 2026, "Alice Adams", "2026-03-01", 224),
                ("20033737", 2026, "Bob Baker", "2026-03-02", 16),
                ("20033921", 2026, "Carol Clark", "2026-03-03", 15),
                ("10000001", 2026, "Dan Davis", "2026-03-04", 3),
            ],
        ),
    )
    db.source_reports.replace_generation(
        "gen-2026-b",
        "gemini_ocr",
        "house",
        house_reports(
            "gen-2026-b",
            [("10000003", 2026, "Frank Fox", "2026-03-05", 2)],
        ),
    )
    db.source_reports.replace_generation(
        "gen-2025-a",
        "house_pdf",
        "house",
        house_reports(
            "gen-2025-a",
            [("10000002", 2025, "Eve Evans", "2025-06-01", 2)],
        ),
    )
    return db


def _audit(db_path: Path):
    return audit_database(db_path)


def _result(results, name):
    matches = [result for result in results if result.name == name]
    assert len(matches) == 1, name
    return matches[0]


def _mutate(db_path: Path, fn):
    conn = duckdb.connect(str(db_path))
    try:
        fn(conn)
    finally:
        conn.close()


# ── Positive path ─────────────────────────────────────────────────────────────
def test_clean_fixture_passes_all_checks(tmp_path):
    db = build_staged_db(tmp_path / "stage.duckdb")
    db.close()
    results = _audit(tmp_path / "stage.duckdb")
    assert len(results) == 9
    for result in results:
        assert result.passed, (result.name, result.violations)


def test_staged_verify_preserves_check_count_and_output(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from scripts import rebuild_staged

    staging = tmp_path / "staging"
    staging.mkdir()
    db = build_staged_db(staging / "congress.duckdb")
    db.conn.execute(
        "UPDATE house_archive_generations SET ptr_count = 5 "
        "WHERE archive_year = 2026 AND generation_id = 'gen-2026-b'"
    )
    db.conn.execute("UPDATE transactions SET chamber = 'senate' WHERE source = 'senate_efd'")
    db.conn.execute("UPDATE source_reports SET chamber = 'senate' WHERE source = 'senate_efd'")
    put_prices(db, pd.DataFrame({"SPY": [100.0]}, index=pd.to_datetime(["2026-07-01"])))
    db.close()

    price_fields = {
        "requested_tickers": 1,
        "resolved_tickers": 1,
        "price_rows": 1,
        "value_hash": "a" * 64,
    }
    (staging / "price_snapshot.json").write_text(
        json.dumps(
            {
                **price_fields,
                "coverage_by_ticker": {"SPY": {"rows": 1}},
                "unresolved_tickers": [],
            }
        )
    )
    manifest = {
        "scope": {
            "house_years": [2025, 2026],
            "senate_start": "2024-01-01",
            "price_start": "2014-01-01",
        },
        "house": {
            "2025": {"generation_id": "gen-2025-a", "parse_status": "complete"},
            "2026": {"generation_id": "gen-2026-b", "parse_status": "complete"},
        },
        "senate": {
            "status": "persisted",
            "generation": "senate-gen-1",
            "summary": {
                "found": 2,
                "parsed": 1,
                "paper_only": 1,
                "unavailable": 0,
                "failed": 0,
            },
        },
        "prices": {
            "status": "snapshotted",
            **price_fields,
            "unresolved_tickers": [],
            "start_date": "2026-07-01",
            "end_date": "2026-07-01",
        },
    }
    rebuild_staged._save_manifest(staging, manifest)
    monkeypatch.setattr(rebuild_staged, "required_house_years", lambda today: (2025, 2026))

    rebuild_staged.verify(SimpleNamespace(staging=str(staging)))

    assert capsys.readouterr().out == "verify: 31/31 checks passed\n"
    verification = json.loads((staging / "manifest.json").read_text())["verify"]
    assert verification["generation_complete"] is True
    assert len(verification["checks"]) == 31


def test_audit_never_modifies_the_database(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()
    before = _sha(db_path)
    results = _audit(db_path)
    assert all(result.passed for result in results)
    assert _sha(db_path) == before


def test_cli_exit_zero_with_json_output(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()
    output = tmp_path / "audit.json"
    env = _guarded_subprocess_env()
    completed = subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT), str(db_path), "--json", str(output)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    import json

    payload = json.loads(output.read_text())
    assert payload["passed"] is True
    assert {check["name"] for check in payload["checks"]} == {
        "parse_counts_match_persisted",
        "source_row_id_integrity",
        "no_transaction_after_disclosure",
        "duplicate_policy",
        "source_reports_equation",
        "completeness",
        "pinned_pdf_canaries",
        "house_generation_activation",
        "date_domain",
    }


def test_audit_parser_source_recognizes_validated_non_gemini_llm_backends():
    from scripts.audit_generation import _run_source_for_parser

    assert _run_source_for_parser(
        "v9-ling-3.0-flash-vl", "openrouter/inclusionai/ling-3.0-flash-vl:free"
    ) == "gemini_ocr"
    assert _run_source_for_parser("v7-gpt-5.6-sol", "gpt-5.6-sol") == "gemini_ocr"
    assert _run_source_for_parser("v4-deterministic", "pdfplumber") == "house_pdf"


def test_cli_missing_database_exits_two(tmp_path):
    env = _guarded_subprocess_env()
    completed = subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT), str(tmp_path / "nope.duckdb")],
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 2
    assert "database not found" in completed.stderr


def test_missing_tables_fail_closed(tmp_path):
    db_path = tmp_path / "empty.duckdb"
    duckdb.connect(str(db_path)).close()
    results = _audit(db_path)
    assert not _result(results, "parse_counts_match_persisted").passed
    assert not _result(results, "source_row_id_integrity").passed
    assert not _result(results, "duplicate_policy").passed
    assert not _result(results, "pinned_pdf_canaries").passed
    assert not _result(results, "date_domain").passed


# ── C1: parse counts == persisted rows ───────────────────────────────────────
def test_parse_count_mismatch_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE pdf_parse_runs SET transaction_count = 5 "
            "WHERE doc_id = '10000001' AND parser_version = 'v4-deterministic'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "parse_counts_match_persisted")
    assert any(
        "10000001" in v and "transaction_count=5 but persisted=3" in v
        for v in check.violations
    )


def test_failed_parse_never_leaves_rows(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE pdf_parse_runs SET status = 'error' "
            "WHERE doc_id = '10000001' AND parser_version = 'v4-deterministic'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "parse_counts_match_persisted")
    assert any("scans must fail closed" in v for v in check.violations)


def test_invalidated_parse_status_is_nonterminal_and_requires_zero_rows(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "DELETE FROM transactions WHERE doc_id = '10000001' AND source = 'house_pdf'"
        )
        conn.execute(
            "UPDATE pdf_parse_runs SET status = 'invalidated', transaction_count = 0 "
            "WHERE doc_id = '10000001' AND parser_version = 'v4-deterministic'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "parse_counts_match_persisted")
    assert not any("10000001" in violation for violation in check.violations)


def test_unknown_parse_status_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE pdf_parse_runs SET status = 'weird' "
            "WHERE doc_id = '10000001' AND parser_version = 'v4-deterministic'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "parse_counts_match_persisted")
    assert any("unknown parse status 'weird'" in v for v in check.violations)


# ── C2: source_row_id integrity ──────────────────────────────────────────────
def test_blank_source_row_id_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE transactions SET source_row_id = '' "
            "WHERE doc_id = '10000001' AND source_row_id = '10000001:r1'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "source_row_id_integrity")
    assert any("blank source_row_id" in v for v in check.violations)


def test_duplicate_source_row_id_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute("DROP INDEX idx_tx_source_row_unique")
        conn.execute(
            "UPDATE transactions SET source_row_id = '10000001:r1' "
            "WHERE doc_id = '10000001' AND source_row_id = '10000001:r2'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "source_row_id_integrity")
    assert any("2 rows share one source_row_id" in v for v in check.violations)


def test_missing_unique_index_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute("DROP INDEX idx_tx_source_row_unique")

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "source_row_id_integrity")
    assert any("idx_tx_source_row_unique missing" in v for v in check.violations)


# ── C3: no transaction after disclosure ──────────────────────────────────────
def test_transaction_after_disclosure_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE transactions SET transaction_date = '2026-03-05' "
            "WHERE doc_id = '10000001' AND source_row_id = '10000001:r1'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "no_transaction_after_disclosure")
    assert any(
        "10000001" in v and "2026-03-05" in v and "2026-03-04" in v
        for v in check.violations
    )


# ── C4: duplicate policy ─────────────────────────────────────────────────────
def test_exact_identity_replay_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute("DROP INDEX idx_tx_source_row_unique")
        conn.execute(
            """
            INSERT INTO transactions (
                doc_id, member, ticker, transaction_date, disclosure_date,
                transaction_type, owner_code, amount_raw, amount_midpoint,
                instrument_type, asset_description, source, chamber,
                source_record_id, source_row_id, official_filing_date,
                ingestion_generation, artifact_sha256
            )
            SELECT doc_id, member, ticker, transaction_date, disclosure_date,
                   transaction_type, owner_code, amount_raw, amount_midpoint,
                   instrument_type, asset_description, source, chamber,
                   source_record_id, source_row_id, official_filing_date,
                   ingestion_generation, artifact_sha256
            FROM transactions
            WHERE doc_id = '10000001' AND source_row_id = '10000001:r1'
            """
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "duplicate_policy")
    assert any(
        "exact-identity replay not deduplicated" in v for v in check.violations
    )
    assert any("replay dedup removed 1 row(s)" in v for v in check.violations)


def test_economic_duplicates_survive_and_are_flagged(tmp_path):
    # Two rows with an identical economic key but distinct exact identity must
    # both persist and both be flagged economic_duplicate_candidate.
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    stored = db.conn.execute(
        """
        SELECT COUNT(*) FROM transactions
        WHERE doc_id = '10000001' AND source_row_id IN ('10000001:r1', '10000001:r2')
        """
    ).fetchone()[0]
    db.close()
    assert stored == 2
    results = _audit(db_path)
    check = _result(results, "duplicate_policy")
    assert check.passed, check.violations


# ── C5: source_reports equation ──────────────────────────────────────────────
def test_source_report_row_reconciliation_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE source_reports SET raw_row_count = 5 "
            "WHERE source_record_id = 's1'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "source_reports_equation")
    assert any("outcome=parsed raw=5 accepted=3" in v for v in check.violations)


def test_paper_only_provenance_is_audited(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            """
            UPDATE source_reports
            SET paper_artifact_url = 'https://evil.test/paper.pdf',
                paper_artifact_sha256 = NULL
            WHERE source_record_id = 's2'
            """
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "source_reports_equation")
    assert any("invalid Senate paper provenance" in v for v in check.violations)


def test_incomplete_house_generation_does_not_require_final_source_reports(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE house_archive_generations SET parse_status = 'incomplete' "
            "WHERE archive_year = 2025 AND generation_id = 'gen-2025-a'"
        )
        conn.execute(
            "DELETE FROM source_reports "
            "WHERE ingestion_generation = 'gen-2025-a' "
            "AND source IN ('house_pdf', 'gemini_ocr')"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "source_reports_equation")
    assert check.passed, check.violations


def _convert_house_doc_to_no_txs(conn, doc_id="10000001"):
    conn.execute(
        "DELETE FROM transactions WHERE doc_id = ? AND source IN ('house_pdf', 'gemini_ocr')",
        [doc_id],
    )
    conn.execute(
        """
        UPDATE pdf_parse_runs
        SET status = 'no_txs', raw_row_count = 0, transaction_count = 0
        WHERE doc_id = ?
        """,
        [doc_id],
    )
    conn.execute(
        """
        UPDATE source_reports
        SET outcome = 'no_txs', raw_row_count = 0,
            accepted_row_count = 0, rejected_row_count = 0
        WHERE source = 'house_pdf' AND chamber = 'house'
          AND source_record_id = ?
        """,
        [doc_id],
    )


def test_house_no_txs_report_is_counted_and_passes(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    _mutate(db_path, _convert_house_doc_to_no_txs)
    results = _audit(db_path)
    assert all(result.passed for result in results), [
        (result.name, result.violations) for result in results if not result.passed
    ]
    check = _result(results, "source_reports_equation")
    assert check.passed


def test_missing_house_no_txs_report_is_reported_against_artifacts(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        _convert_house_doc_to_no_txs(conn)
        conn.execute(
            """
            DELETE FROM source_reports
            WHERE source = 'house_pdf' AND chamber = 'house'
              AND source_record_id = '10000001'
            """
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "house_generation_activation")
    assert any(
        "authoritative artifact(s) lack a matching House source report" in v
        for v in check.violations
    )


def test_house_report_must_preserve_gemini_transaction_source(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            """
            UPDATE source_reports
            SET source = 'house_pdf'
            WHERE source_record_id = '10000003'
              AND ingestion_generation = 'gen-2026-b'
            """
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "source_reports_equation")
    assert any(
        "10000003" in violation and "persisted=0" in violation
        for violation in check.violations
    )
    assert any("no matching source report" in violation for violation in check.violations)


def test_house_no_txs_report_must_match_terminal_parser_source(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            """
            DELETE FROM transactions
            WHERE doc_id = '10000003'
              AND source IN ('house_pdf', 'gemini_ocr')
            """
        )
        conn.execute(
            """
            UPDATE pdf_parse_runs
            SET status = 'no_txs', raw_row_count = 0, transaction_count = 0
            WHERE doc_id = '10000003'
              AND ingestion_generation = 'gen-2026-b'
            """
        )
        conn.execute(
            """
            UPDATE source_reports
            SET source = 'house_pdf', outcome = 'no_txs',
                raw_row_count = 0, accepted_row_count = 0,
                rejected_row_count = 0
            WHERE source_record_id = '10000003'
              AND ingestion_generation = 'gen-2026-b'
            """
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "house_generation_activation")
    assert any("parser/report binding mismatch" in v for v in check.violations)


def test_no_txs_report_with_rows_fails_closed(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        _convert_house_doc_to_no_txs(conn)
        conn.execute(
            """
            UPDATE source_reports
            SET raw_row_count = 1, accepted_row_count = 1
            WHERE source = 'house_pdf' AND chamber = 'house'
              AND source_record_id = '10000001'
            """
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "source_reports_equation")
    assert any("outcome=no_txs raw=1 accepted=1" in v for v in check.violations)


def test_no_txs_parse_run_requires_zero_raw_rows(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        _convert_house_doc_to_no_txs(conn)
        conn.execute(
            """
            UPDATE pdf_parse_runs
            SET raw_row_count = 1
            WHERE doc_id = '10000001'
              AND ingestion_generation = 'gen-2026-b'
            """
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "parse_counts_match_persisted")
    assert any("status='no_txs'" in v for v in check.violations)


def test_source_report_equation_violation_on_legacy_schema(tmp_path):
    # A pre-existing table without the outcome CHECK constraint can hold an
    # outcome outside the five-way partition; the audit must fail closed.
    db_path = tmp_path / "legacy.duckdb"
    conn = duckdb.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE source_reports (
            ingestion_generation VARCHAR NOT NULL,
            source VARCHAR NOT NULL,
            chamber VARCHAR NOT NULL,
            source_record_id VARCHAR NOT NULL,
            report_path VARCHAR,
            member VARCHAR,
            official_filing_date DATE,
            outcome VARCHAR,
            artifact_sha256 VARCHAR,
            landing_sha256 VARCHAR,
            paper_artifact_url VARCHAR,
            paper_artifact_sha256 VARCHAR,
            error_message VARCHAR,
            raw_row_count INTEGER NOT NULL,
            accepted_row_count INTEGER NOT NULL,
            rejected_row_count INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO source_reports VALUES ("
        "'senate-gen-1', 'senate_efd', 'Senate', 's1', 's1.pdf', "
        "'Senator One', '2026-08-01', 'mystery', NULL, NULL, NULL, NULL, NULL, "
        "1, 1, 0)"
    )
    conn.close()
    results = _audit(db_path)
    check = _result(results, "source_reports_equation")
    assert any("found=1 != parsed=0" in v for v in check.violations)


# ── C6: completeness ─────────────────────────────────────────────────────────
def test_completeness_requires_zero_failed_and_unavailable(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE source_reports SET outcome = 'unavailable' "
            "WHERE source_record_id = 's2'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "completeness")
    assert any(
        "gen=senate-gen-1 incomplete: failed=0, unavailable=1" in v
        for v in check.violations
    )


# ── C7: pinned canaries ──────────────────────────────────────────────────────
def test_canary_persisted_count_violation(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()
    assert PINNED_CANARY_COUNTS == {"20030977": 224, "20033737": 16, "20033921": 15}

    def fn(conn):
        conn.execute(
            "DELETE FROM transactions WHERE doc_id = '20033737' "
            "AND source_row_id = '20033737:r16'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "pinned_pdf_canaries")
    assert any(
        "canary 20033737: persisted 15 rows, pinned 16" in v
        for v in check.violations
    )


def test_canary_run_raw_count_violation(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE pdf_parse_runs SET raw_row_count = 10 "
            "WHERE doc_id = '20033921' AND parser_version = 'v4-deterministic'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "pinned_pdf_canaries")
    assert any(
        "canary 20033921: latest success run raw_row_count=10" in v
        for v in check.violations
    )


# ── C8: House generation activation / scans fail closed ──────────────────────
def test_complete_generation_with_unresolved_artifact_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "INSERT INTO house_pdf_artifacts ("
            "archive_year, doc_id, generation_id, artifact_sha256, http_status) "
            "VALUES (2026, '99999999', 'gen-2026-b', ?, 200)",
            ["f" * 64],
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "house_generation_activation")
    assert any(
        "gen-2026-b marked 'complete' but has 1 unresolved artifact(s)" in v
        for v in check.violations
    )


def test_incomplete_generation_is_informational_not_a_violation(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "INSERT INTO house_archive_generations ("
            "archive_year, generation_id, metadata_sha256, metadata_count, "
            "ptr_count, parse_status, promoted_at) "
            "VALUES (2026, 'gen-2026-c', 'm', 1, 1, 'incomplete', "
            "'2026-07-03 00:00:00')"
        )
        conn.execute(
            "INSERT INTO house_pdf_artifacts ("
            "archive_year, doc_id, generation_id, artifact_sha256, http_status) "
            "VALUES (2026, '99999999', 'gen-2026-c', ?, 200)",
            ["e" * 64],
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "house_generation_activation")
    assert check.passed, check.violations
    assert any(
        "correctly incomplete (1 unresolved artifact(s))" in info
        for info in check.info
    )


def test_audit_uses_latest_semantically_accepted_generation(tmp_path):
    db_path = tmp_path / "semantic-fallback.duckdb"
    db = Database(db_path)
    metadata = pd.DataFrame(
        [{
            "doc_id": "semantic-doc",
            "archive_year": 2024,
            "first_name": "Jane",
            "last_name": "Doe",
            "filing_date": datetime(2024, 1, 3),
            "filing_type": "P",
            "fetched_at": datetime(2024, 1, 4),
        }]
    )
    db.upsert_metadata(metadata)
    generations = [
        ("g1", "a" * 64, "2024-07-01 00:00:00", None),
        ("g2", "b" * 64, "2024-07-02 00:00:00", date(2024, 1, 1)),
    ]
    for generation, artifact_sha, promoted_at, notification_date in generations:
        db.conn.execute(
            """
            INSERT INTO house_archive_generations (
                archive_year, generation_id, metadata_sha256,
                metadata_count, ptr_count, parse_status, promoted_at
            ) VALUES (2024, ?, 'metadata', 1, 1, 'complete', ?)
            """,
            [generation, promoted_at],
        )
        db.conn.execute(
            """
            INSERT INTO house_generation_metadata (
                archive_year, generation_id, doc_id, first_name, last_name,
                filing_date, filing_type, fetched_at
            ) VALUES (2024, ?, 'semantic-doc', 'Jane', 'Doe',
                      '2024-01-03', 'P', '2024-01-04')
            """,
            [generation],
        )
        db.conn.execute(
            """
            INSERT INTO house_pdf_artifacts (
                archive_year, doc_id, generation_id, artifact_sha256
            ) VALUES (2024, 'semantic-doc', ?, ?)
            """,
            [generation, artifact_sha],
        )
        db.upsert_transactions(
            pd.DataFrame([{
                "doc_id": "semantic-doc",
                "member": "Jane Doe",
                "ticker": "OLD" if generation == "g1" else "NEW",
                "transaction_date": date(2024, 1, 2),
                "disclosure_date": date(2024, 1, 3),
                "notification_date": notification_date,
                "transaction_type": "Purchase",
                "chamber": "house",
                "source_record_id": "semantic-doc",
                "source_row_id": f"{generation}:r1",
                "official_filing_date": date(2024, 1, 3),
                "ingestion_generation": generation,
                "artifact_sha256": artifact_sha,
            }]),
            source="house_pdf",
        )
        db.upsert_parse_run(
            doc_id="semantic-doc",
            year=2024,
            parser_version="v4-deterministic",
            status="success",
            engines_attempted="pdfplumber",
            raw_row_count=1,
            transaction_count=1,
            artifact_sha256=artifact_sha,
            ingestion_generation=generation,
        )
        db.source_reports.replace_generation(
            generation,
            "house_pdf",
            "house",
            pd.DataFrame([{
                "ingestion_generation": generation,
                "chamber": "house",
                "source_record_id": "semantic-doc",
                "report_path": f"{generation}.pdf",
                "member": "Jane Doe",
                "official_filing_date": date(2024, 1, 3),
                "outcome": "parsed",
                "artifact_sha256": artifact_sha,
                "landing_sha256": artifact_sha,
                "paper_artifact_url": None,
                "paper_artifact_sha256": None,
                "error_message": None,
                "raw_row_count": 1,
                "accepted_row_count": 1,
                "rejected_row_count": 0,
            }]),
        )
    db.close()

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        check = check_house_generation_activation(conn)
    finally:
        conn.close()
    assert any(
        "g2 marked 'complete' but has 1 unresolved artifact(s): semantic-doc" in v
        for v in check.violations
    )
    assert not any("canonical rows bound to generation" in v for v in check.violations)


def test_unbound_persisted_house_row_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "INSERT INTO transactions ("
            "doc_id, member, ticker, transaction_date, disclosure_date, "
            "transaction_type, owner_code, amount_raw, asset_description, "
            "source, chamber, source_record_id, source_row_id, "
            "official_filing_date, ingestion_generation, artifact_sha256) "
            "VALUES ('10000001', 'Dan Davis', 'TSTD', '2026-02-04', "
            "'2026-03-04', 'Purchase', '', '$1,001 - $15,000', 'Test Corp', "
            "'house_pdf', 'house', '10000001', '10000001:r99', '2026-03-04', "
            "'gen-2026-b', ?)",
            ["z" * 64],
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "house_generation_activation")
    assert any(
        "persisted House/OCR row(s) are not artifact-bound" in v
        for v in check.violations
    )


# ── C9: chronology / date domain ─────────────────────────────────────────────
def test_date_out_of_domain_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE transactions SET transaction_date = '1899-12-31' "
            "WHERE doc_id = '10000001' AND source_row_id = '10000001:r1'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "date_domain")
    assert any("date out of domain" in v for v in check.violations)


def test_canonical_null_date_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE transactions SET disclosure_date = NULL "
            "WHERE doc_id = 's1' AND source_row_id = 's1:r1'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "date_domain")
    assert any("canonical row missing a date" in v for v in check.violations)


def test_notification_before_transaction_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE transactions SET notification_date = '2026-01-01' "
            "WHERE doc_id = '10000003'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "date_domain")
    assert any("chronology broken" in v for v in check.violations)


def test_disclosure_after_official_filing_is_reported(tmp_path):
    db_path = tmp_path / "stage.duckdb"
    db = build_staged_db(db_path)
    db.close()

    def fn(conn):
        conn.execute(
            "UPDATE transactions SET official_filing_date = '2026-02-01' "
            "WHERE doc_id = '10000001' AND source_row_id = '10000001:r1'"
        )

    _mutate(db_path, fn)
    check = _result(_audit(db_path), "date_domain")
    assert any("chronology broken" in v for v in check.violations)
