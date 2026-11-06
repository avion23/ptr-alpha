from datetime import date

import pandas as pd

from analyzer.persistence.database import Database


def test_reopening_file_preserves_null_rows_and_parse_run_history(tmp_path):
    path = tmp_path / "canonical.duckdb"
    doc_id = "20001234"
    artifact = "b" * 64
    with Database(path) as db:
        db.conn.execute("""
            INSERT INTO house_archive_generations
                (archive_year, generation_id, parse_status, promoted_at)
            VALUES (2024, 'generation-1', 'complete', '2024-01-01')
        """)
        db.conn.execute("""
            INSERT INTO house_generation_metadata
                (archive_year, generation_id, doc_id, filing_type)
            VALUES (2024, 'generation-1', ?, 'P')
        """, [doc_id])
        db.conn.execute("""
            INSERT INTO house_pdf_artifacts
                (archive_year, generation_id, doc_id, artifact_sha256)
            VALUES (2024, 'generation-1', ?, ?)
        """, [doc_id, artifact])
        db.upsert_transactions(pd.DataFrame([{
            "doc_id": doc_id,
            "member": "Jane Doe",
            "ticker": None,
            "transaction_date": date(2024, 1, 2),
            "disclosure_date": date(2024, 1, 3),
            "official_filing_date": date(2024, 1, 3),
            "transaction_type": "Purchase",
            "owner_code": "SP",
            "amount_raw": "$1,001-$15,000",
            "chamber": "house",
            "source_record_id": doc_id,
            "source_row_id": "line-1",
            "ingestion_generation": "generation-1",
            "artifact_sha256": artifact,
        }]), source="house_pdf")
        db.parse_runs.upsert(
            doc_id=doc_id,
            year=2024,
            parser_version="pdftotext",
            status="success",
            engines_attempted="pdftotext",
            raw_row_count=1,
            transaction_count=1,
            artifact_sha256=artifact,
            ingestion_generation="generation-1",
        )
        db.conn.execute("""
            UPDATE transactions
            SET owner_code = NULL, amount_raw = NULL, created_at = '2024-01-02'
            WHERE doc_id = ?
        """, [doc_id])
        db.conn.execute("""
            UPDATE pdf_parse_runs
            SET parsed_at = '2024-01-03', rowset_created_at = '2024-01-02'
            WHERE doc_id = ?
        """, [doc_id])
        transaction_id = db.conn.execute(
            "SELECT id FROM transactions WHERE doc_id = ?", [doc_id]
        ).fetchone()[0]

        before = _open_preservation_state(db, transaction_id)

    with Database(path) as db:
        after = _open_preservation_state(db, transaction_id)

    assert before[0][:2] == (None, None)
    assert before[0][2].date() == date(2024, 1, 2)
    assert before[1][0].date() == date(2024, 1, 3)
    assert before[1][1].date() == date(2024, 1, 2)
    assert before[1][2] == 1
    assert before[2] == (0, 0)
    assert before[3] == before[0]
    assert after == before


def _open_preservation_state(db, transaction_id):
    raw = db.conn.execute("""
        SELECT owner_code, amount_raw, created_at
        FROM transactions WHERE id = ?
    """, [transaction_id]).fetchone()
    parse_run = db.conn.execute("""
        SELECT parsed_at, rowset_created_at, transaction_count
        FROM pdf_parse_runs WHERE doc_id = '20001234'
    """).fetchone()
    histories = db.conn.execute("""
        SELECT (SELECT COUNT(*) FROM transaction_versions),
               (SELECT COUNT(*) FROM parse_run_versions)
    """).fetchone()
    with db.canonical_as_of(date(2024, 1, 3)):
        canonical = db.conn.execute("""
            SELECT owner_code, amount_raw, created_at
            FROM canonical_transactions WHERE id = ?
        """, [transaction_id]).fetchone()
    return raw, parse_run, histories, canonical
