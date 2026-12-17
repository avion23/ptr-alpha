"""Comprehensive regression tests for Track 4 persistence, dedupe, overlay integrity, and generation hygiene."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytest

from analyzer.download import prepare_house_parse_batch
from analyzer.house_refresh import complete_house_refresh
from analyzer.ocr.contracts import ExtractionLane, WorkEnvelope, task_key
from analyzer.persistence.database import Database
from tests.conftest import make_text_pdf


def _seed_house_generation(
    db: Database,
    *,
    year: int = 2024,
    generation_id: str = "g1",
    docs: dict[str, str],
    promoted_at: str = "2024-05-01 00:00:00",
    first_name: str = "Jane",
    last_name: str = "Doe",
    filing_date: str = "2024-04-15",
) -> None:
    db.conn.execute(
        """
        INSERT INTO house_archive_generations (
            archive_year, generation_id, metadata_sha256,
            metadata_count, ptr_count, parse_status, promoted_at
        ) VALUES (?, ?, ?, ?, ?, 'incomplete', ?)
        """,
        [year, generation_id, f"meta-{generation_id}", len(docs), len(docs), promoted_at],
    )
    for doc_id, sha in docs.items():
        db.conn.execute(
            """
            INSERT INTO house_generation_metadata (
                archive_year, generation_id, doc_id, first_name, last_name,
                filing_date, filing_type, fetched_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'P', ?)
            """,
            [year, generation_id, doc_id, first_name, last_name, filing_date, promoted_at],
        )
        db.conn.execute(
            """
            INSERT INTO house_pdf_artifacts (
                archive_year, doc_id, generation_id, artifact_sha256
            ) VALUES (?, ?, ?, ?)
            """,
            [year, doc_id, generation_id, sha],
        )


def _insert_house_tx(
    db: Database,
    *,
    doc_id: str = "20010001",
    generation_id: str | None = "g1",
    artifact_sha256: str | None = "sha-1",
    source: str = "house_pdf",
    source_row_id: str = "pdftotext:r1",
    ticker: str | None = None,
    transaction_date: date = date(2024, 4, 2),
    disclosure_date: date = date(2024, 4, 15),
    notification_date: date | None = date(2024, 4, 5),
    official_filing_date: date | None = date(2024, 4, 15),
    asset_description: str = "Acme Corporation Common Stock",
    raw_asset_description: str | None = "ACME CORP",
    instrument_type: str = "stock",
) -> int:
    db.upsert_transactions(
        pd.DataFrame(
            [
                {
                    "doc_id": doc_id,
                    "member": "Jane Doe",
                    "ticker": ticker,
                    "transaction_date": transaction_date,
                    "disclosure_date": disclosure_date,
                    "notification_date": notification_date,
                    "transaction_type": "Purchase",
                    "chamber": "house",
                    "source_record_id": doc_id,
                    "source_row_id": source_row_id,
                    "official_filing_date": official_filing_date,
                    "asset_description": asset_description,
                    "raw_asset_description": raw_asset_description,
                    "instrument_type": instrument_type,
                    "ingestion_generation": generation_id,
                    "artifact_sha256": artifact_sha256,
                }
            ]
        ),
        source=source,
    )
    return int(
        db.conn.execute(
            """
            SELECT id FROM transactions
            WHERE doc_id = ? AND source = ? AND source_row_id = ?
              AND ingestion_generation IS NOT DISTINCT FROM ?
            """,
            [doc_id, source, source_row_id, generation_id],
        ).fetchone()[0]
    )


def _write_fill_manifest(
    path: Path,
    db: Database,
    tx_id: int,
    *,
    ticker: str = "ACME",
) -> None:
    cols = [
        "id",
        "doc_id",
        "source",
        "chamber",
        "source_record_id",
        "source_row_id",
        "ingestion_generation",
        "artifact_sha256",
        "transaction_date",
        "asset_description",
        "raw_asset_description",
        "instrument_type",
    ]
    row = db.conn.execute(
        f"SELECT {', '.join(cols)} FROM transactions WHERE id = ?",
        [tx_id],
    ).fetchone()
    fill = dict(zip(cols, row, strict=True))
    if fill["transaction_date"] is not None:
        fill["transaction_date"] = fill["transaction_date"].isoformat()
    fill.update(
        {
            "ticker": ticker,
            "resolution_reason": "exact_official_issuer",
            "resolution_support": 3,
        }
    )
    path.write_text(
        json.dumps(
            {
                "resolver": {
                    "method_version": "name-fill-v2",
                    "sec_sha256": "sec-sha",
                    "snapshot_path": "snapshot",
                },
                "fills": [fill],
            }
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. pdf_parse_runs uniqueness & carry-forward deduplication
# ---------------------------------------------------------------------------


def test_terminal_parse_run_upsert_archives_all_prior_parser_versions():
    with Database(":memory:") as db:
        for version in ("v4-deterministic", "v5-deterministic", "v6-deterministic"):
            db.parse_runs.upsert(
                doc_id="20010001",
                year=2024,
                parser_version=version,
                status="success",
                engines_attempted="pdftotext",
                raw_row_count=2,
                transaction_count=2,
                artifact_sha256="sha-1",
                ingestion_generation="g1",
            )
        # Other source family on the same doc/gen/sha must stay untouched.
        db.parse_runs.upsert(
            doc_id="20010001",
            year=2024,
            parser_version="v6-dual-validated",
            status="success",
            engines_attempted="gemini/v1",
            raw_row_count=2,
            transaction_count=2,
            artifact_sha256="sha-1",
            ingestion_generation="g1",
        )

        active = db.conn.execute(
            """
            SELECT source, parser_version, status
            FROM pdf_parse_runs
            WHERE doc_id = '20010001'
            ORDER BY source, parser_version
            """
        ).fetchall()
        archived = db.conn.execute(
            """
            SELECT source, parser_version, status
            FROM parse_run_versions
            WHERE doc_id = '20010001'
            ORDER BY parser_version
            """
        ).fetchall()
        assert active == [
            ("gemini_ocr", "v6-dual-validated", "success"),
            ("house_pdf", "v6-deterministic", "success"),
        ]
        assert archived == [
            ("house_pdf", "v4-deterministic", "success"),
            ("house_pdf", "v5-deterministic", "success"),
        ]

        # Writing terminal 'no_txs' or 'invalid' also supersedes prior terminal versions,
        # and works NULL-safely when ingestion_generation is NULL.
        db.parse_runs.upsert(
            doc_id="null-gen",
            year=2024,
            parser_version="v5-det",
            status="success",
            engines_attempted="pdftotext",
            raw_row_count=1,
            transaction_count=1,
            artifact_sha256=None,
            ingestion_generation=None,
        )
        db.parse_runs.upsert(
            doc_id="null-gen",
            year=2024,
            parser_version="v7-det",
            status="no_txs",
            engines_attempted="pdftotext",
            raw_row_count=0,
            transaction_count=0,
            artifact_sha256=None,
            ingestion_generation=None,
        )
        assert db.conn.execute(
            "SELECT parser_version, status FROM pdf_parse_runs WHERE doc_id = 'null-gen'"
        ).fetchall() == [("v7-det", "no_txs")]
        assert db.conn.execute(
            "SELECT parser_version, status FROM parse_run_versions WHERE doc_id = 'null-gen'"
        ).fetchall() == [("v5-det", "success")]


def test_non_terminal_parse_run_preserves_prior_terminal_and_gets_cleaned_on_terminal():
    with Database(":memory:") as db:
        db.parse_runs.upsert(
            doc_id="20010002",
            year=2024,
            parser_version="v6-det",
            status="success",
            engines_attempted="pdftotext",
            raw_row_count=1,
            transaction_count=1,
            artifact_sha256="sha-2",
            ingestion_generation="g1",
        )
        # Same version error does not erase terminal success.
        db.parse_runs.upsert(
            doc_id="20010002",
            year=2024,
            parser_version="v6-det",
            status="error",
            engines_attempted="pdftotext",
            raw_row_count=0,
            transaction_count=0,
            error_message="transient",
            artifact_sha256="sha-2",
            ingestion_generation="g1",
        )
        # New version error is recorded alongside v6 success, then both are replaced by v7 success.
        db.parse_runs.upsert(
            doc_id="20010002",
            year=2024,
            parser_version="v7-det",
            status="error",
            engines_attempted="pdftotext",
            raw_row_count=0,
            transaction_count=0,
            error_message="transient",
            artifact_sha256="sha-2",
            ingestion_generation="g1",
        )
        db.parse_runs.upsert(
            doc_id="20010002",
            year=2024,
            parser_version="v7-det",
            status="success",
            engines_attempted="pdftotext",
            raw_row_count=1,
            transaction_count=1,
            artifact_sha256="sha-2",
            ingestion_generation="g1",
        )
        assert db.conn.execute(
            "SELECT parser_version, status FROM pdf_parse_runs WHERE doc_id = '20010002'"
        ).fetchall() == [("v7-det", "success")]
        assert db.conn.execute(
            "SELECT COUNT(*) FROM parse_run_versions WHERE doc_id = '20010002'"
        ).fetchone()[0] == 2


def test_carry_forward_deduplicates_legacy_duplicate_success_runs():
    with Database(":memory:") as db:
        _seed_house_generation(db, year=2024, generation_id="g1", docs={"doc1": "sha-1"})
        _insert_house_tx(db, doc_id="doc1", generation_id="g1", artifact_sha256="sha-1")
        # Simulate legacy DB bloat: 3 duplicate status='success' rows across parser versions.
        db.conn.execute(
            """
            INSERT INTO pdf_parse_runs (
                doc_id, year, parser_version, status, engines_attempted,
                raw_row_count, transaction_count, artifact_sha256,
                ingestion_generation, parsed_at, source
            ) VALUES
                ('doc1', 2024, 'v4', 'success', 'pdfplumber', 1, 1, 'sha-1', 'g1', TIMESTAMP '2024-05-01', 'house_pdf'),
                ('doc1', 2024, 'v5', 'success', 'pdftotext', 1, 1, 'sha-1', 'g1', TIMESTAMP '2024-05-02', 'house_pdf'),
                ('doc1', 2024, 'v6', 'success', 'pdftotext', 1, 1, 'sha-1', 'g1', TIMESTAMP '2024-05-03', 'house_pdf')
            """
        )
        metadata_df = pd.DataFrame(
            [
                {
                    "doc_id": "doc1",
                    "first_name": "Jane",
                    "last_name": "Doe",
                    "filing_date": pd.Timestamp("2024-04-15"),
                    "filing_type": "P",
                    "fetched_at": pd.Timestamp("2024-05-10"),
                }
            ]
        )
        db.promote_house_archive(
            archive_year=2024,
            metadata_df=metadata_df,
            generation_id="g2",
            metadata_sha256="meta-g2",
            metadata_http_status=200,
            metadata_etag=None,
            metadata_last_modified=None,
            artifacts=[{"doc_id": "doc1", "artifact_sha256": "sha-1"}],
            quarantined_artifacts=[],
        )

        carried = db.conn.execute(
            """
            SELECT parser_version, status, transaction_count
            FROM pdf_parse_runs
            WHERE doc_id = 'doc1' AND ingestion_generation = 'g2'
            """
        ).fetchall()
        assert carried == [("v6", "success", 1)]


# ---------------------------------------------------------------------------
# 2. ticker_overlay referential integrity & view fix
# ---------------------------------------------------------------------------


def test_canonical_view_filters_overlay_identity_before_row_number():
    with Database(":memory:") as db:
        tx_id = _insert_house_tx(
            db,
            doc_id="sen-overlay",
            source="senate_efd",
            generation_id=None,
            artifact_sha256=None,
            ticker=None,
            instrument_type="stock",
        )
        # Override to senate_efd cleanly via direct insert/update so no house_pdf generation needed
        db.conn.execute("UPDATE transactions SET chamber = 'senate', created_at = TIMESTAMP '2025-12-31' WHERE id = ?", [tx_id])
        # Older valid matching overlay
        db.conn.execute(
            """
            INSERT INTO ticker_overlay (
                transaction_id, doc_id, source, chamber, source_record_id,
                source_row_id, ingestion_generation, artifact_sha256,
                transaction_date, asset_description, raw_asset_description,
                instrument_type, ticker, resolver_provenance, resolution_reason,
                resolution_support, applied_at
            )
            SELECT id, doc_id, source, chamber, source_record_id, source_row_id,
                   ingestion_generation, artifact_sha256, transaction_date,
                   asset_description, raw_asset_description, 'stock',
                   'AAPL', '{}', 'valid', 2, TIMESTAMP '2026-01-01 00:00:00'
            FROM transactions WHERE id = ?
            """,
            [tx_id],
        )
        # Newer stale/mismatched overlay (instrument_type='option' != 'stock')
        db.conn.execute(
            """
            INSERT INTO ticker_overlay (
                transaction_id, doc_id, source, chamber, source_record_id,
                source_row_id, ingestion_generation, artifact_sha256,
                transaction_date, asset_description, raw_asset_description,
                instrument_type, ticker, resolver_provenance, resolution_reason,
                resolution_support, applied_at
            )
            SELECT id, doc_id, source, chamber, source_record_id, source_row_id,
                   ingestion_generation, artifact_sha256, transaction_date,
                   asset_description, raw_asset_description, 'option',
                   'WRONG', '{}', 'stale', 1, TIMESTAMP '2026-01-05 00:00:00'
            FROM transactions WHERE id = ?
            """,
            [tx_id],
        )

        assert db.conn.execute(
            "SELECT ticker, ticker_origin FROM canonical_transactions WHERE id = ?",
            [tx_id],
        ).fetchone() == ("AAPL", "resolved_asset_name")
        with db.canonical_as_of(date(2026, 1, 10)):
            assert db.conn.execute(
                "SELECT ticker FROM canonical_transactions WHERE id = ?",
                [tx_id],
            ).fetchone() == ("AAPL",)


def test_replace_transactions_for_docs_deletes_orphan_overlays(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        _seed_house_generation(db, year=2024, generation_id="g1", docs={"doc1": "sha-1"})
        old_tx_id = _insert_house_tx(db, doc_id="doc1", generation_id="g1", artifact_sha256="sha-1")
        db.parse_runs.upsert(
            doc_id="doc1",
            year=2024,
            parser_version="v7",
            status="success",
            engines_attempted="pdftotext",
            raw_row_count=1,
            transaction_count=1,
            artifact_sha256="sha-1",
            ingestion_generation="g1",
        )
        _write_fill_manifest(manifest, db, old_tx_id, ticker="ACME")
        assert db.apply_ticker_fills(manifest, date.today())["applied"] == 1
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone()[0] == 1

        replacement_df = pd.DataFrame(
            [
                {
                    "doc_id": "doc1",
                    "member": "Jane Doe",
                    "ticker": "MSFT",
                    "transaction_date": date(2024, 4, 2),
                    "disclosure_date": date(2024, 4, 15),
                    "transaction_type": "Purchase",
                    "chamber": "house",
                    "source_record_id": "doc1",
                    "source_row_id": "pdftotext:r1-new",
                    "official_filing_date": date(2024, 4, 15),
                    "ingestion_generation": "g1",
                    "artifact_sha256": "sha-1",
                }
            ]
        )
        db.replace_transactions_for_docs(
            replacement_df,
            source="house_pdf",
            attempted_doc_ids=["doc1"],
            replacement_doc_ids=["doc1"],
            ingestion_generation="g1",
            parse_runs=[
                {
                    "doc_id": "doc1",
                    "year": 2024,
                    "parser_version": "v7",
                    "status": "success",
                    "engines_attempted": "pdftotext",
                    "raw_row_count": 1,
                    "transaction_count": 1,
                    "artifact_sha256": "sha-1",
                    "ingestion_generation": "g1",
                }
            ],
        )

        assert db.conn.execute(
            "SELECT COUNT(*) FROM ticker_overlay WHERE transaction_id = ?", [old_tx_id]
        ).fetchone()[0] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone()[0] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM transaction_versions").fetchone()[0] == 1


def test_mark_house_generation_parse_complete_deletes_quarantined_overlays(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        _seed_house_generation(
            db, year=2024, generation_id="g1", docs={"keep": "sha-k", "drop": "sha-d"}
        )
        keep_id = _insert_house_tx(db, doc_id="keep", generation_id="g1", artifact_sha256="sha-k", ticker="AAPL")
        drop_id = _insert_house_tx(db, doc_id="drop", generation_id="g1", artifact_sha256="sha-d", ticker=None)
        for doc_id, sha in (("keep", "sha-k"), ("drop", "sha-d")):
            db.parse_runs.upsert(
                doc_id=doc_id,
                year=2024,
                parser_version="v7",
                status="success",
                engines_attempted="pdftotext",
                raw_row_count=1,
                transaction_count=1,
                artifact_sha256=sha,
                ingestion_generation="g1",
            )
        db.upsert_metadata(
            pd.DataFrame(
                [
                    {
                        "doc_id": doc_id,
                        "archive_year": 2024,
                        "first_name": "Jane",
                        "last_name": "Doe",
                        "filing_date": datetime(2024, 4, 15),
                        "filing_type": "P",
                        "fetched_at": datetime(2024, 5, 1),
                    }
                    for doc_id in ("keep", "drop")
                ]
            )
        )
        _write_fill_manifest(manifest, db, drop_id, ticker="ACME")
        assert db.apply_ticker_fills(manifest, date.today())["applied"] == 1

        # Promote g2 without 'drop' so 'drop' enters house_archive_quarantine.
        db.promote_house_archive(
            archive_year=2024,
            metadata_df=pd.DataFrame(
                [
                    {
                        "doc_id": "keep",
                        "first_name": "Jane",
                        "last_name": "Doe",
                        "filing_date": datetime(2024, 4, 15),
                        "filing_type": "P",
                        "fetched_at": datetime(2024, 5, 2),
                    }
                ]
            ),
            generation_id="g2",
            metadata_sha256="meta-g2",
            metadata_http_status=200,
            metadata_etag=None,
            metadata_last_modified=None,
            artifacts=[{"doc_id": "keep", "artifact_sha256": "sha-k"}],
            quarantined_artifacts=[],
        )
        db.mark_house_generation_parse_complete(2024, "g2")

        assert db.conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE id = ?", [drop_id]
        ).fetchone()[0] == 0
        assert db.conn.execute(
            "SELECT COUNT(*) FROM ticker_overlay WHERE transaction_id = ?", [drop_id]
        ).fetchone()[0] == 0
        assert db.conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE id = ?", [keep_id]
        ).fetchone()[0] == 1


def test_transaction_upsert_update_deletes_stale_overlays(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        tx_id = _insert_house_tx(
            db,
            doc_id="sen-upsert",
            source="senate_efd",
            generation_id="g1",
            artifact_sha256="sha-1",
            ticker=None,
            raw_asset_description=None,
            instrument_type="stock",
        )
        db.conn.execute("UPDATE transactions SET chamber = 'senate' WHERE id = ?", [tx_id])
        _write_fill_manifest(manifest, db, tx_id, ticker="ACME")
        assert db.apply_ticker_fills(manifest, date.today())["applied"] == 1

        # Same identity upsert WITHOUT changing overlay-bound fields keeps overlay intact.
        db.upsert_transactions(
            pd.DataFrame(
                [
                    {
                        "doc_id": "sen-upsert",
                        "member": "Jane Doe",
                        "ticker": None,
                        "transaction_date": date(2024, 4, 2),
                        "disclosure_date": date(2024, 4, 15),
                        "transaction_type": "Purchase",
                        "chamber": "senate",
                        "source_record_id": "sen-upsert",
                        "source_row_id": "pdftotext:r1",
                        "asset_description": "Acme Corporation Common Stock",
                        "raw_asset_description": None,
                        "instrument_type": "stock",
                        "ingestion_generation": "g1",
                        "artifact_sha256": "sha-1",
                    }
                ]
            ),
            source="senate_efd",
        )
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone()[0] == 1

        # In-place UPDATE changing instrument_type deletes the now-stale overlay.
        db.upsert_transactions(
            pd.DataFrame(
                [
                    {
                        "doc_id": "sen-upsert",
                        "member": "Jane Doe",
                        "ticker": None,
                        "transaction_date": date(2024, 4, 2),
                        "disclosure_date": date(2024, 4, 15),
                        "transaction_type": "Purchase",
                        "chamber": "senate",
                        "source_record_id": "sen-upsert",
                        "source_row_id": "pdftotext:r1",
                        "asset_description": "Acme Corporation Common Stock",
                        "raw_asset_description": "ACME CORP OPTION",
                        "instrument_type": "option",
                        "ingestion_generation": "g1",
                        "artifact_sha256": "sha-1",
                    }
                ]
            ),
            source="senate_efd",
        )
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone()[0] == 0


def test_apply_ticker_fills_cleans_stale_mismatched_overlays(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        tx_id = _insert_house_tx(
            db,
            doc_id="sen-clean",
            source="senate_efd",
            generation_id="g1",
            artifact_sha256="sha-1",
            ticker=None,
            instrument_type="option",
        )
        db.conn.execute("UPDATE transactions SET chamber = 'senate' WHERE id = ?", [tx_id])
        # Pre-seed two stale mismatched overlay rows for tx_id.
        for old_inst in ("stock", "call"):
            db.conn.execute(
                """
                INSERT INTO ticker_overlay (
                    transaction_id, doc_id, source, chamber, source_record_id,
                    source_row_id, ingestion_generation, artifact_sha256,
                    transaction_date, asset_description, raw_asset_description,
                    instrument_type, ticker, resolver_provenance, resolution_reason,
                    resolution_support, applied_at
                )
                SELECT id, doc_id, source, chamber, source_record_id, source_row_id,
                       ingestion_generation, artifact_sha256, transaction_date,
                       asset_description, raw_asset_description, ?,
                       'OLD', '{}', 'stale', 1, TIMESTAMP '2026-01-01'
                FROM transactions WHERE id = ?
                """,
                [old_inst, tx_id],
            )
        _write_fill_manifest(manifest, db, tx_id, ticker="ACME")
        counts = db.apply_ticker_fills(manifest, date.today())
        assert counts["applied"] == 1
        assert db.conn.execute(
            "SELECT ticker, instrument_type FROM ticker_overlay WHERE transaction_id = ?",
            [tx_id],
        ).fetchall() == [("ACME", "option")]


# ---------------------------------------------------------------------------
# 3. Canonical view date/provenance hygiene
# ---------------------------------------------------------------------------


def test_prepare_house_parse_batch_rejects_impossible_dates_and_populates_member_keys():
    path = Path("20099999.pdf")
    lookup = {"20099999": {"First": "Hon. Nancy", "Last": "Pelosi", "FilingDate": "2024-05-01"}}
    rows = [
        {
            "ticker": "AAPL",
            "transaction_type": "Purchase",
            "transaction_date": "2009-12-31",
            "notification_date": "2024-04-02",
            "owner_code": "SP",
            "amount_raw": "$1,001 - $15,000",
            "amount_midpoint": 8000.5,
            "instrument_type": "stock",
            "asset_description": "Apple Inc.",
            "source_row_id": "r1",
        },
        {
            "ticker": "MSFT",
            "transaction_type": "Purchase",
            "transaction_date": "2024-04-01",
            "notification_date": "2204-04-05",
            "owner_code": "SP",
            "amount_raw": "$1,001 - $15,000",
            "amount_midpoint": 8000.5,
            "instrument_type": "stock",
            "asset_description": "Microsoft Corp.",
            "source_row_id": "r2",
        },
        {
            "ticker": "NVDA",
            "transaction_type": "Purchase",
            "transaction_date": "2024-04-01",
            "notification_date": "2024-04-05",
            "owner_code": "SP",
            "amount_raw": "$1,001 - $15,000",
            "amount_midpoint": 8000.5,
            "instrument_type": "stock",
            "asset_description": "NVIDIA Corp.",
            "source_row_id": "r3",
        },
    ]
    df, findings = prepare_house_parse_batch(
        {path: rows},
        lookup,
        "gen-1",
        {"20099999": "a" * 64},
    )
    assert df["ticker"].tolist() == ["NVDA"]
    assert df["member_key"].tolist() == ["NANCY PELOSI"]
    assert df["chamber_member_key"].tolist() == ["house:NANCY PELOSI"]
    assert "transaction date before 2010" in findings["20099999"]
    assert "notification date after 2030" in findings["20099999"]


def test_prepare_house_parse_batch_warns_nonblocking_on_weekend_holiday_and_cover_name(
    tmp_path, caplog, monkeypatch
):
    pdf = make_text_pdf(
        tmp_path / "20088888.pdf",
        ["PERIODIC TRANSACTION REPORT", "Name: Hon. Different Person", "State/District: CA11"],
    )
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    lookup = {"20088888": {"First": "Nancy", "Last": "Pelosi", "FilingDate": "2024-02-01"}}
    rows = [
        # 2024-01-13 is Saturday, 2024-01-15 is MLK Day (NYSE holiday).
        {
            "ticker": "AAPL",
            "transaction_type": "Purchase",
            "transaction_date": "2024-01-13",
            "notification_date": "2024-01-16",
            "owner_code": "SP",
            "amount_raw": "$1,001 - $15,000",
            "amount_midpoint": 8000.5,
            "instrument_type": "stock",
            "asset_description": "Apple Inc.",
            "source_row_id": "r1",
        },
        {
            "ticker": "MSFT",
            "transaction_type": "Purchase",
            "transaction_date": "2024-01-15",
            "notification_date": "2024-01-16",
            "owner_code": "SP",
            "amount_raw": "$1,001 - $15,000",
            "amount_midpoint": 8000.5,
            "instrument_type": "stock",
            "asset_description": "Microsoft Corp.",
            "source_row_id": "r2",
        },
    ]

    # Force pdftotext path cleanly (works even if pdftotext isn't installed or pdfplumber handles it).
    import analyzer.download as download_mod

    monkeypatch.setattr(
        download_mod.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=0,
            stdout="PERIODIC TRANSACTION REPORT\nName: Hon. Different Person\n",
            stderr="",
        ),
    )
    with caplog.at_level(logging.WARNING, logger="analyzer.download"):
        df, findings = prepare_house_parse_batch(
            {pdf: rows},
            lookup,
            "gen-1",
            {"20088888": sha},
        )
    assert len(df) == 2
    assert findings == {}
    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "cover-page Name" in messages
    assert "weekend or NYSE-holiday transaction_date" in messages


def test_carry_forward_excludes_impossible_date_rows(caplog):
    with Database(":memory:") as db:
        _seed_house_generation(
            db,
            year=2024,
            generation_id="g1",
            docs={"all-bad": "sha-bad", "mixed": "sha-mix"},
        )
        # Doc with only impossible-date row (notification_date > disclosure_date)
        _insert_house_tx(
            db,
            doc_id="all-bad",
            generation_id="g1",
            artifact_sha256="sha-bad",
            ticker="BAD",
            transaction_date=date(2024, 4, 2),
            disclosure_date=date(2024, 4, 15),
            notification_date=date(2024, 4, 20),
            source_row_id="r-bad",
        )
        # Doc with 1 valid row and 1 pre-2010 broken row
        _insert_house_tx(
            db,
            doc_id="mixed",
            generation_id="g1",
            artifact_sha256="sha-mix",
            ticker="GOOD",
            transaction_date=date(2024, 4, 2),
            disclosure_date=date(2024, 4, 15),
            notification_date=date(2024, 4, 5),
            source_row_id="r-good",
        )
        _insert_house_tx(
            db,
            doc_id="mixed",
            generation_id="g1",
            artifact_sha256="sha-mix",
            ticker="OLD",
            transaction_date=date(2008, 1, 1),
            disclosure_date=date(2024, 4, 15),
            notification_date=date(2024, 4, 5),
            source_row_id="r-old",
        )
        for doc_id, sha, count in (("all-bad", "sha-bad", 1), ("mixed", "sha-mix", 2)):
            db.parse_runs.upsert(
                doc_id=doc_id,
                year=2024,
                parser_version="v6",
                status="success",
                engines_attempted="pdftotext",
                raw_row_count=count,
                transaction_count=count,
                artifact_sha256=sha,
                ingestion_generation="g1",
            )

        metadata_df = pd.DataFrame(
            [
                {
                    "doc_id": doc_id,
                    "first_name": "Jane",
                    "last_name": "Doe",
                    "filing_date": pd.Timestamp("2024-04-15"),
                    "filing_type": "P",
                    "fetched_at": pd.Timestamp("2024-05-10"),
                }
                for doc_id in ("all-bad", "mixed")
            ]
        )
        with caplog.at_level(logging.WARNING, logger="analyzer.persistence.database"):
            db.promote_house_archive(
                archive_year=2024,
                metadata_df=metadata_df,
                generation_id="g2",
                metadata_sha256="meta-g2",
                metadata_http_status=200,
                metadata_etag=None,
                metadata_last_modified=None,
                artifacts=[
                    {"doc_id": "all-bad", "artifact_sha256": "sha-bad"},
                    {"doc_id": "mixed", "artifact_sha256": "sha-mix"},
                ],
                quarantined_artifacts=[],
            )

        assert db.get_unresolved_house_doc_ids(2024, "g2") == ["all-bad"]
        assert db.conn.execute(
            "SELECT ticker FROM transactions WHERE doc_id = 'mixed' AND ingestion_generation = 'g2'"
        ).fetchall() == [("GOOD",)]
        assert db.conn.execute(
            "SELECT transaction_count FROM pdf_parse_runs WHERE doc_id = 'mixed' AND ingestion_generation = 'g2'"
        ).fetchone() == (1,)
        assert any("impossible dates" in rec.getMessage() for rec in caplog.records)


def test_canonical_view_guards_impossible_dates_and_null_provenance_ocr_leak():
    with Database(":memory:") as db:
        _seed_house_generation(db, year=2024, generation_id="g1", docs={"active-doc": "sha-act"})
        # Rogue NULL-provenance gemini_ocr row for a doc that has active generation artifacts.
        _insert_house_tx(
            db,
            doc_id="active-doc",
            generation_id=None,
            artifact_sha256=None,
            source="gemini_ocr",
            official_filing_date=None,
            ticker="LEAK",
            source_row_id="rogue-1",
        )
        # Valid senate rows vs impossible date rows (pre-2010 tx date, post-2030 notif date).
        _insert_house_tx(
            db,
            doc_id="sen-valid",
            source="senate_efd",
            generation_id=None,
            artifact_sha256=None,
            ticker="OK",
            transaction_date=date(2024, 4, 2),
            notification_date=date(2024, 4, 5),
            source_row_id="s1",
        )
        _insert_house_tx(
            db,
            doc_id="sen-typo-notif",
            source="senate_efd",
            generation_id=None,
            artifact_sha256=None,
            ticker="TYPO1",
            transaction_date=date(2024, 4, 2),
            notification_date=date(2204, 4, 5),
            source_row_id="s2",
        )
        _insert_house_tx(
            db,
            doc_id="sen-pre2010",
            source="senate_efd",
            generation_id=None,
            artifact_sha256=None,
            ticker="TYPO2",
            transaction_date=date(2009, 12, 31),
            notification_date=date(2024, 4, 5),
            source_row_id="s3",
        )

        db.conn.execute("UPDATE transactions SET created_at = TIMESTAMP '2024-04-16'")
        assert db.conn.execute("SELECT ticker FROM canonical_transactions").fetchall() == [("OK",)]
        with db.canonical_as_of(date(2024, 5, 2)):
            db.conn.execute("UPDATE transactions SET created_at = TIMESTAMP '2024-04-16'")
        assert db.conn.execute("SELECT ticker FROM canonical_transactions").fetchall() == [("OK",)]


# ---------------------------------------------------------------------------
# 4. Canonical terminal disposition for permanently source-defective PTRs
# ---------------------------------------------------------------------------


def test_mark_house_doc_invalid_resolves_doc_and_activates_generation(tmp_path):
    manifest = tmp_path / "fills.json"
    sha_good = "a" * 64
    sha_bad = "b" * 64
    with Database(":memory:") as db:
        _seed_house_generation(
            db,
            year=2024,
            generation_id="g1",
            docs={"good-doc": sha_good, "8221334": sha_bad},
        )
        _insert_house_tx(
            db,
            doc_id="good-doc",
            generation_id="g1",
            artifact_sha256=sha_good,
            ticker="AAPL",
            source_row_id="good-1",
        )
        db.parse_runs.upsert(
            doc_id="good-doc",
            year=2024,
            parser_version="v7",
            status="success",
            engines_attempted="pdftotext",
            raw_row_count=1,
            transaction_count=1,
            artifact_sha256=sha_good,
            ingestion_generation="g1",
        )
        # Defective doc currently has a partial/bad row, an overlay, a failed OCR run, and queued work.
        bad_tx_id = _insert_house_tx(
            db,
            doc_id="8221334",
            generation_id="g1",
            artifact_sha256=sha_bad,
            source="gemini_ocr",
            ticker=None,
            source_row_id="bad-1",
        )
        _write_fill_manifest(manifest, db, bad_tx_id, ticker="ACME")
        # Give bad-doc a temporary success run so apply_ticker_fills can attach an overlay first.
        db.parse_runs.upsert(
            doc_id="8221334",
            year=2024,
            parser_version="gemini-v1",
            status="success",
            engines_attempted="gemini/v1",
            raw_row_count=1,
            transaction_count=1,
            artifact_sha256=sha_bad,
            ingestion_generation="g1",
        )
        assert db.apply_ticker_fills(manifest, date.today())["applied"] == 1

        work = WorkEnvelope(
            task_id=task_key("8221334", 2024, "g1", sha_bad, "r1", ExtractionLane.GLM),
            attempt_id=str(uuid4()),
            doc_id="8221334",
            archive_year=2024,
            generation_id="g1",
            artifact_sha256=sha_bad,
            artifact_path="2024/pdfs/8221334.pdf",
            member="Jane Doe",
            filing_date="2024-04-15",
            page_count=1,
            extraction_recipe="r1",
            lane=ExtractionLane.GLM,
        )
        db.work.register(work)

        summary = db.mark_house_doc_invalid(
            "8221334",
            2024,
            "Source PDF prints '$1,0001 - $15,000' malformed band",
        )
        assert summary == {
            "doc_id": "8221334",
            "archive_year": 2024,
            "generation_id": "g1",
            "archived_transactions": 1,
            "superseded_work_items": 1,
        }

        assert db.conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE doc_id = '8221334'"
        ).fetchone()[0] == 0
        assert db.conn.execute(
            "SELECT COUNT(*) FROM transaction_versions WHERE doc_id = '8221334'"
        ).fetchone()[0] == 1
        assert db.conn.execute(
            "SELECT COUNT(*) FROM ticker_overlay WHERE transaction_id = ?", [bad_tx_id]
        ).fetchone()[0] == 0
        assert db.conn.execute(
            "SELECT status, error_message FROM pdf_parse_runs WHERE doc_id = '8221334'"
        ).fetchall() == [("invalid", "Source PDF prints '$1,0001 - $15,000' malformed band")]
        assert db.conn.execute(
            "SELECT status FROM extraction_work WHERE task_id = ?", [work.task_id]
        ).fetchone() == ("superseded",)
        assert db.get_unresolved_house_doc_ids(2024, "g1") == []

        outcomes, _ = complete_house_refresh(SimpleNamespace(db=db), [2024])
        assert outcomes == {2024: ("g1", [])}
        assert db.conn.execute(
            "SELECT parse_status FROM house_archive_generations WHERE generation_id = 'g1'"
        ).fetchone() == ("complete",)

        # Subsequent promotion carries the 'invalid' terminal status forward cleanly.
        metadata_df = pd.DataFrame(
            [
                {
                    "doc_id": doc_id,
                    "first_name": "Jane",
                    "last_name": "Doe",
                    "filing_date": pd.Timestamp("2024-04-15"),
                    "filing_type": "P",
                    "fetched_at": pd.Timestamp("2024-05-10"),
                }
                for doc_id in ("good-doc", "8221334")
            ]
        )
        db.promote_house_archive(
            archive_year=2024,
            metadata_df=metadata_df,
            generation_id="g2",
            metadata_sha256="meta-g2",
            metadata_http_status=200,
            metadata_etag=None,
            metadata_last_modified=None,
            artifacts=[
                {"doc_id": "good-doc", "artifact_sha256": sha_good},
                {"doc_id": "8221334", "artifact_sha256": sha_bad},
            ],
            quarantined_artifacts=[],
        )
        assert db.get_unresolved_house_doc_ids(2024, "g2") == []
        assert db.conn.execute(
            "SELECT status FROM pdf_parse_runs WHERE doc_id = '8221334' AND ingestion_generation = 'g2'"
        ).fetchone() == ("invalid",)
