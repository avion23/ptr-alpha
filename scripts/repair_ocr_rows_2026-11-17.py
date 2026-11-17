#!/usr/bin/env python3
"""Idempotent repair of causes the 2026-11-17 transcription audit found in stored OCR rows.

Only rows whose correct value follows deterministically from the stored row:
1. Placeholder rows ("Please see the attached", "SEE SCHEDULES ATTACHED"): not
   transactions; archived to transaction_versions and removed.
2. Reader copies (parse-run counts of touched filings are re-counted): rows with unreadable asset text ("unknown...") that repeat the
   same (doc, date, type, amount, owner) of another such row; the lowest id is
   kept, the copies are archived and removed.
3. Tickers "THE"/"NEW" (captured from "(THE)"/"(NEW)" in asset names; not tickers): ticker and
   its provenance are cleared (resolver may assign the real one later).
Usage: repair_ocr_rows_2026-11-17.py --db PATH
"""

import argparse
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyzer.ocr.common import _PLACEHOLDER_ASSET  # noqa: E402
from analyzer.row_history import archive_rows  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    args = parser.parse_args()
    conn = duckdb.connect(args.db)
    conn.execute("BEGIN TRANSACTION")
    rows = conn.execute(
        "SELECT id, asset_description FROM transactions WHERE source = 'gemini_ocr' "
        "AND asset_description IS NOT NULL").fetchall()
    placeholder_ids = [i for i, asset in rows
                       if _PLACEHOLDER_ASSET.search(" ".join(asset.casefold().split()).rstrip("."))]
    conn.execute("CREATE TEMP TABLE doomed (id INTEGER)")
    for i in placeholder_ids:
        conn.execute("INSERT INTO doomed VALUES (?)", [i])
    conn.execute("""
        INSERT INTO doomed
        SELECT id FROM (
          SELECT id, ROW_NUMBER() OVER (
                   PARTITION BY doc_id, ingestion_generation, transaction_date, transaction_type,
                                amount_raw, owner_code ORDER BY id) AS n
          FROM transactions
          WHERE source = 'gemini_ocr' AND lower(asset_description) LIKE 'unknown%'
            AND id NOT IN (SELECT id FROM doomed))
        WHERE n > 1""")
    # The canonical view admits a rowset only when its parse run's transaction_count
    # equals the live row count, so the runs of every touched filing are re-counted.
    conn.execute("""CREATE TEMP TABLE touched AS SELECT DISTINCT doc_id, ingestion_generation AS g
                    FROM transactions WHERE id IN (SELECT id FROM doomed)""")
    archive_rows(conn, "transactions", "id IN (SELECT id FROM doomed)", [])
    conn.execute("DELETE FROM transactions WHERE id IN (SELECT id FROM doomed)")
    run_filter = """source = 'gemini_ocr' AND status = 'success'
        AND (doc_id, ingestion_generation) IN (SELECT doc_id, g FROM touched)"""
    archive_rows(conn, "pdf_parse_runs", run_filter, [])
    conn.execute(f"""UPDATE pdf_parse_runs SET transaction_count = (
        SELECT count(*) FROM transactions t WHERE t.doc_id = pdf_parse_runs.doc_id
          AND t.ingestion_generation IS NOT DISTINCT FROM pdf_parse_runs.ingestion_generation
          AND t.source = 'gemini_ocr') WHERE {run_filter}""")
    deleted = conn.execute("SELECT count(*) FROM doomed").fetchone()[0]
    cleared = conn.execute("""
        UPDATE transactions SET ticker = NULL, raw_ticker = NULL, ticker_candidate = NULL,
                                ticker_origin = CASE WHEN ticker_origin IS NULL THEN NULL ELSE 'not_reported' END
        WHERE source IN ('gemini_ocr', 'house_pdf') AND ticker IN ('THE', 'NEW')
        RETURNING id""").fetchall()
    conn.execute("COMMIT")
    print("rows removed (placeholders + unknown-asset copies):", deleted,
          "placeholders:", len(placeholder_ids))
    print("tickers cleared:", len(cleared))
    conn.close()


if __name__ == "__main__":
    main()
