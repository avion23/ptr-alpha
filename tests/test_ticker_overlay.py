import csv
from datetime import date

import pandas as pd
import pytest

from analyzer.persistence.database import Database


_MANIFEST_COLUMNS = [
    "id",
    "doc_id",
    "source",
    "chamber",
    "source_record_id",
    "source_row_id",
    "ingestion_generation",
    "artifact_sha256",
    "trade_date",
    "description",
    "raw_description",
    "ticker",
]


def _seed_row(db, *, ticker=None, nullable_identity=False):
    row = {
        "doc_id": "senate-1",
        "member": "Jane Doe",
        "ticker": ticker,
        "transaction_date": date(2024, 6, 4),
        "disclosure_date": date(2024, 6, 12),
        "transaction_type": "Purchase",
        "chamber": "senate",
        "source_record_id": "senate-1",
        "source_row_id": "row-1",
        "ingestion_generation": None if nullable_identity else "g1",
        "artifact_sha256": None if nullable_identity else "a" * 64,
        "asset_description": "Acme Corporation Common Stock",
        "raw_asset_description": "ACME CORP COMMON",
        "ticker_origin": "source_parser",
        "raw_ticker": "FILED-RAW",
    }
    db.upsert_transactions(pd.DataFrame([row]), source="senate_efd")
    row["id"] = db.conn.execute(
        "SELECT id FROM transactions WHERE doc_id = 'senate-1'"
    ).fetchone()[0]
    row["source"] = "senate_efd"
    return row


def _write_manifest(path, row, *, ticker="ACME"):
    values = {
        "id": row["id"],
        "doc_id": row["doc_id"],
        "source": row["source"],
        "chamber": row["chamber"],
        "source_record_id": row["source_record_id"],
        "source_row_id": row["source_row_id"],
        "ingestion_generation": row["ingestion_generation"],
        "artifact_sha256": row["artifact_sha256"],
        "trade_date": row["transaction_date"],
        "description": row["asset_description"],
        "raw_description": row["raw_asset_description"],
        "ticker": ticker,
    }
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=_MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerow({key: value.isoformat() if hasattr(value, "isoformat") else value or ""
                         for key, value in values.items()})


def test_fill_is_overlay_only_and_idempotent(tmp_path):
    manifest = tmp_path / "fills.csv"
    with Database(":memory:") as db:
        row = _seed_row(db)
        _write_manifest(manifest, row)

        assert db.apply_ticker_fills(manifest) == {
            "manifest_rows": 1,
            "applied": 1,
            "already_applied": 0,
            "existing_ticker": 0,
            "stale": 0,
            "conflict": 0,
        }
        assert db.apply_ticker_fills(manifest)["already_applied"] == 1
        assert db.conn.execute(
            "SELECT ticker, ticker_origin FROM canonical_transactions WHERE id = ?",
            [row["id"]],
        ).fetchone() == ("ACME", "resolved_asset_name")
        assert db.conn.execute(
            "SELECT ticker, ticker_origin, raw_ticker FROM transactions WHERE id = ?",
            [row["id"]],
        ).fetchone() == (None, "source_parser", "FILED-RAW")
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone() == (1,)


def test_existing_canonical_ticker_is_never_replaced(tmp_path):
    manifest = tmp_path / "fills.csv"
    with Database(":memory:") as db:
        row = _seed_row(db, ticker="ORIG")
        _write_manifest(manifest, row, ticker="OTHER")

        counts = db.apply_ticker_fills(manifest)

        assert counts["existing_ticker"] == 1
        assert counts["applied"] == 0
        assert db.conn.execute(
            "SELECT ticker, ticker_origin FROM canonical_transactions WHERE id = ?",
            [row["id"]],
        ).fetchone() == ("ORIG", "source_parser")
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone() == (0,)


def test_stale_manifest_rejects_the_whole_batch(tmp_path):
    manifest = tmp_path / "fills.csv"
    with Database(":memory:") as db:
        row = _seed_row(db)
        _write_manifest(manifest, row)
        db.conn.execute("UPDATE transactions SET artifact_sha256 = 'new-artifact' WHERE id = ?", [row["id"]])

        counts = db.apply_ticker_fills(manifest)

        assert counts["stale"] == 1
        assert counts["applied"] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone() == (0,)


def test_manifest_identity_comparison_is_null_safe(tmp_path):
    manifest = tmp_path / "fills.csv"
    with Database(":memory:") as db:
        row = _seed_row(db, nullable_identity=True)
        _write_manifest(manifest, row)

        counts = db.apply_ticker_fills(manifest)

        assert counts["stale"] == 0
        assert counts["applied"] == 1
        assert db.conn.execute(
            "SELECT ticker FROM canonical_transactions WHERE id = ?", [row["id"]]
        ).fetchone() == ("ACME",)


def test_overlay_is_visible_only_after_knowledge_time(tmp_path):
    manifest = tmp_path / "fills.csv"
    with Database(":memory:") as db:
        row = _seed_row(db)
        db.conn.execute("UPDATE transactions SET created_at = '2024-01-01' WHERE id = ?", [row["id"]])
        _write_manifest(manifest, row)
        db.apply_ticker_fills(manifest)
        db.conn.execute("UPDATE ticker_overlay SET applied_at = '2025-01-02' WHERE transaction_id = ?", [row["id"]])

        with db.canonical_as_of(date(2025, 1, 1)):
            assert db.conn.execute(
                "SELECT ticker, ticker_origin FROM canonical_transactions WHERE id = ?", [row["id"]]
            ).fetchone() == (None, "source_parser")
        with db.canonical_as_of(date(2025, 1, 2)):
            assert db.conn.execute(
                "SELECT ticker, ticker_origin FROM canonical_transactions WHERE id = ?", [row["id"]]
            ).fetchone() == ("ACME", "resolved_asset_name")


def test_snapshot_without_overlay_table_builds_canonical_view():
    with Database(":memory:") as db:
        row = _seed_row(db)
        db.conn.execute("DROP VIEW canonical_transactions")
        db.conn.execute("DROP TABLE ticker_overlay")
        db.conn.execute("DROP SEQUENCE ticker_overlay_id_seq")
        db._read_only = True

        db._init_canonical_transactions_view()

        assert db.conn.execute(
            "SELECT ticker FROM canonical_transactions WHERE id = ?", [row["id"]]
        ).fetchone() == (None,)


def test_manifest_must_include_source_identity(tmp_path):
    manifest = tmp_path / "fills.csv"
    manifest.write_text("id,doc_id,ticker\n1,doc,F\n", encoding="utf-8")
    with Database(":memory:") as db, pytest.raises(ValueError, match="identity columns"):
        db.apply_ticker_fills(manifest)
