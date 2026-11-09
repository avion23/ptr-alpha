import json
from datetime import date

import pandas as pd
import pytest

from analyzer.persistence.canonical_view import create_canonical_view
from analyzer.persistence.database import Database


def _seed_row(
    db,
    *,
    doc_id="senate-1",
    ticker=None,
    nullable_identity=False,
    raw_asset_description="ACME CORP COMMON",
    instrument_type="stock",
):
    row = {
        "doc_id": doc_id,
        "member": "Jane Doe",
        "ticker": ticker,
        "transaction_date": date(2024, 6, 4),
        "disclosure_date": date(2024, 6, 12),
        "transaction_type": "Purchase",
        "chamber": "senate",
        "source_record_id": doc_id,
        "source_row_id": f"row-{doc_id}",
        "ingestion_generation": None if nullable_identity else "g1",
        "artifact_sha256": None if nullable_identity else "a" * 64,
        "asset_description": "Acme Corporation Common Stock",
        "raw_asset_description": raw_asset_description,
        "instrument_type": instrument_type,
        "ticker_origin": "source_parser",
        "raw_ticker": "FILED-RAW",
    }
    db.upsert_transactions(pd.DataFrame([row]), source="senate_efd")
    row["id"] = db.conn.execute(
        "SELECT id FROM transactions WHERE doc_id = ?", [doc_id]
    ).fetchone()[0]
    row["source"] = "senate_efd"
    return row


def _resolver_provenance():
    return {
        "method_version": "name-fill-v2",
        "sec_sha256": "sec-sha",
        "snapshot_path": "snapshot-path",
    }


def _write_manifest(path, *rows, ticker="ACME"):
    fills = []
    for row in rows:
        fills.append({
            "id": row["id"],
            "doc_id": row["doc_id"],
            "source": row["source"],
            "chamber": row["chamber"],
            "source_record_id": row["source_record_id"],
            "source_row_id": row["source_row_id"],
            "ingestion_generation": row["ingestion_generation"],
            "artifact_sha256": row["artifact_sha256"],
            "transaction_date": (
                row["transaction_date"].isoformat()
                if row["transaction_date"] is not None else None
            ),
            "asset_description": row["asset_description"],
            "raw_asset_description": row["raw_asset_description"],
            "instrument_type": row["instrument_type"],
            "ticker": ticker,
            "resolution_reason": "exact_official_issuer",
            "resolution_support": 4,
        })
    path.write_text(
        json.dumps({"resolver": _resolver_provenance(), "fills": fills}),
        encoding="utf-8",
    )


def test_fill_is_overlay_only_idempotent_and_keeps_resolver_provenance(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        row = _seed_row(db)
        _write_manifest(manifest, row)

        assert db.apply_ticker_fills(manifest, date.today()) == {
            "manifest_rows": 1,
            "applied": 1,
            "already_applied": 0,
            "existing_ticker": 0,
            "stale": 0,
            "conflict": 0,
        }
        assert db.apply_ticker_fills(manifest, date.today())["already_applied"] == 1
        assert db.conn.execute(
            "SELECT ticker, ticker_origin FROM canonical_transactions WHERE id = ?",
            [row["id"]],
        ).fetchone() == ("ACME", "resolved_asset_name")
        assert db.conn.execute(
            "SELECT ticker, ticker_origin, raw_ticker FROM transactions WHERE id = ?",
            [row["id"]],
        ).fetchone() == (None, "source_parser", "FILED-RAW")
        stored = db.conn.execute("""
            SELECT resolver_provenance::VARCHAR, resolution_reason, resolution_support,
                   instrument_type
            FROM ticker_overlay
        """).fetchone()
        assert json.loads(stored[0]) == _resolver_provenance()
        assert stored[1:] == ("exact_official_issuer", 4, "stock")


def test_existing_canonical_ticker_is_never_replaced(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        row = _seed_row(db, ticker="ORIG")
        _write_manifest(manifest, row, ticker="OTHER")

        counts = db.apply_ticker_fills(manifest, date.today())

        assert counts["existing_ticker"] == 1
        assert counts["applied"] == 0
        assert db.conn.execute(
            "SELECT ticker, ticker_origin FROM canonical_transactions WHERE id = ?",
            [row["id"]],
        ).fetchone() == ("ORIG", "source_parser")
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone() == (0,)


def test_stale_manifest_rejects_the_whole_batch(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        row = _seed_row(db)
        _write_manifest(manifest, row)
        db.conn.execute("UPDATE transactions SET artifact_sha256 = 'new-artifact' WHERE id = ?", [row["id"]])

        counts = db.apply_ticker_fills(manifest, date.today())

        assert counts["stale"] == 1
        assert counts["applied"] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone() == (0,)


def test_null_and_empty_strings_remain_distinct_identity_values(tmp_path):
    empty_manifest = tmp_path / "empty.json"
    null_manifest = tmp_path / "null.json"
    with Database(":memory:") as db:
        empty_row = _seed_row(db, raw_asset_description="")
        null_row = _seed_row(db, doc_id="senate-2", raw_asset_description=None)
        _write_manifest(empty_manifest, empty_row)
        _write_manifest(null_manifest, null_row)
        payload = json.loads(null_manifest.read_text(encoding="utf-8"))
        payload["fills"][0]["raw_asset_description"] = ""
        null_manifest.write_text(json.dumps(payload), encoding="utf-8")

        assert db.apply_ticker_fills(empty_manifest, date.today())["applied"] == 1
        counts = db.apply_ticker_fills(null_manifest, date.today())

        assert counts["stale"] == 1
        assert counts["applied"] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone() == (1,)


def test_instrument_change_makes_manifest_stale(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        row = _seed_row(db)
        _write_manifest(manifest, row)
        db.conn.execute("UPDATE transactions SET instrument_type = 'option' WHERE id = ?", [row["id"]])

        counts = db.apply_ticker_fills(manifest, date.today())

        assert counts["stale"] == 1
        assert counts["applied"] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone() == (0,)


def test_one_stale_row_rolls_back_all_fills_in_batch(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        valid = _seed_row(db)
        stale = _seed_row(db, doc_id="senate-2")
        _write_manifest(manifest, valid, stale)
        db.conn.execute("UPDATE transactions SET artifact_sha256 = 'new-artifact' WHERE id = ?", [stale["id"]])

        counts = db.apply_ticker_fills(manifest, date.today())

        assert counts["manifest_rows"] == 2
        assert counts["stale"] == 1
        assert counts["applied"] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone() == (0,)


def test_manifest_identity_comparison_is_null_safe(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        row = _seed_row(db, nullable_identity=True)
        _write_manifest(manifest, row)

        counts = db.apply_ticker_fills(manifest, date.today())

        assert counts["stale"] == 0
        assert counts["applied"] == 1
        assert db.conn.execute(
            "SELECT ticker FROM canonical_transactions WHERE id = ?", [row["id"]]
        ).fetchone() == ("ACME",)


def test_overlay_is_visible_only_after_knowledge_time(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        row = _seed_row(db)
        db.conn.execute("UPDATE transactions SET created_at = '2024-01-01' WHERE id = ?", [row["id"]])
        _write_manifest(manifest, row)
        db.apply_ticker_fills(manifest, date.today())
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

        create_canonical_view(db.conn, temporary=True)

        assert db.conn.execute(
            "SELECT ticker FROM canonical_transactions WHERE id = ?", [row["id"]]
        ).fetchone() == (None,)


def test_manifest_requires_identity_and_frozen_resolver_provenance(tmp_path):
    manifest = tmp_path / "fills.json"
    with Database(":memory:") as db:
        row = _seed_row(db)
        _write_manifest(manifest, row)
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        del payload["fills"][0]["source_row_id"]
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="missing identity/result fields"):
            db.apply_ticker_fills(manifest, date.today())

        _write_manifest(manifest, row)
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        del payload["resolver"]["sec_sha256"]
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="Resolver provenance is missing"):
            db.apply_ticker_fills(manifest, date.today())
