#!/usr/bin/env python3
"""Idempotent repair of existing OCR rows (2026-11-17).

1. ``transactions.read_lane``: add the column if missing and backfill it for
   source='gemini_ocr' rows from the successful parse run of the same
   (doc_id, ingestion_generation): ``visionb/`` -> glm, ``gemini/`` or
   ``gemini-llm`` -> gemini, any other engine (a human/model transcription) -> manual.
   Rows with no generation are the 2026-06-22 legacy Gemini rows -> gemini
   when the doc has any Gemini parse run (``gemini/...`` or ``gemini-llm``). Anything else stays NULL
   and is reported.
2. Amounts, with the one rule of ``analyzer.ocr.normalization.normalize_amount``:
   * a bare band letter A-K in amount_raw becomes the printed legend range and
     its midpoint (closed -> midpoint of bounds);
   * an open band ("Over $X", "Spouse/DC Over $X") with NULL midpoint gets its
     lower bound;
   * a truncated "$X -" whose X is a printed band's lower bound becomes that band.
Nothing else is touched. Usage: repair_ocr_amounts_lane_2026-11-17.py --db PATH
"""

import argparse
import re
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyzer.ocr.common import AMOUNT_BAND_TEXT  # noqa: E402
from analyzer.ocr.normalization import normalize_amount  # noqa: E402

LANE_SQL = """
CASE WHEN engines_attempted LIKE 'visionb/%' THEN 'glm'
     WHEN engines_attempted LIKE 'gemini/%' OR engines_attempted = 'gemini-llm' THEN 'gemini'
     ELSE 'manual' END
"""
BAND_BY_LOWER = {
    normalize_amount(text)["amount_lower"]: text
    for letter, text in AMOUNT_BAND_TEXT.items()
}
TRUNCATED = re.compile(r"\$?\s*(\d{1,3}(?:,\d{3})*)\s*-?\s*")


def ensure_column(conn):
    for table in ("transactions", "transaction_versions"):
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info('{table}')").fetchall()}
        if table == "transaction_versions" and not columns:
            continue
        if "read_lane" in columns:
            continue
        conn.execute(f"ALTER TABLE {table} ADD COLUMN read_lane VARCHAR")
        if table == "transaction_versions":  # archives use SELECT *: retired_at stays last
            conn.execute("CREATE OR REPLACE TABLE transaction_versions AS "
                         "SELECT * EXCLUDE (retired_at), retired_at FROM transaction_versions")


def backfill_lane(conn):
    conn.execute(f"""
        UPDATE transactions t SET read_lane = r.lane
        FROM (SELECT doc_id, ingestion_generation AS g,
                     min({LANE_SQL}) AS lane, count(DISTINCT {LANE_SQL}) AS k
              FROM pdf_parse_runs WHERE status = 'success' AND source = 'gemini_ocr'
              GROUP BY 1, 2) r
        WHERE t.source = 'gemini_ocr' AND t.read_lane IS NULL AND r.k = 1
          AND t.doc_id = r.doc_id AND t.ingestion_generation = r.g
    """)
    conn.execute("""
        UPDATE transactions t SET read_lane = 'gemini'
        WHERE t.source = 'gemini_ocr' AND t.read_lane IS NULL AND t.ingestion_generation IS NULL
          AND EXISTS (SELECT 1 FROM pdf_parse_runs p WHERE p.doc_id = t.doc_id
                      AND p.source = 'gemini_ocr'
                      AND (p.engines_attempted LIKE 'gemini/%' OR p.engines_attempted = 'gemini-llm'))
    """)


def repair_amounts(conn):
    rows = conn.execute("""
        SELECT DISTINCT source, amount_raw, amount_midpoint FROM transactions
        WHERE source IN ('gemini_ocr', 'house_pdf') AND amount_raw IS NOT NULL
    """).fetchall()
    changes = []
    for source, raw, midpoint in rows:
        new_raw = new_mid = None
        if raw.strip().upper() in AMOUNT_BAND_TEXT:
            parsed = normalize_amount(raw)
            new_raw, new_mid = parsed["amount_raw"], parsed["amount_midpoint"]
        elif midpoint is None:
            parsed = normalize_amount(raw)
            if parsed["amount_kind"] == "open":
                new_raw, new_mid = raw, parsed["amount_midpoint"]
            elif source == "house_pdf" and (m := TRUNCATED.fullmatch(raw.strip())):
                band = BAND_BY_LOWER.get(m.group(1).replace(",", ""))
                if band:
                    parsed = normalize_amount(band)
                    new_raw, new_mid = parsed["amount_raw"], parsed["amount_midpoint"]
        if new_mid is None or (new_raw == raw and new_mid == midpoint):
            continue
        changes.append((source, raw, new_raw, new_mid))
    for source, raw, new_raw, new_mid in changes:
        conn.execute(
            "UPDATE transactions SET amount_raw = ?, amount_midpoint = ? "
            "WHERE source = ? AND amount_raw = ?",
            [new_raw, new_mid, source, raw],
        )
    return changes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    args = parser.parse_args()
    conn = duckdb.connect(args.db)
    conn.execute("BEGIN TRANSACTION")
    ensure_column(conn)
    backfill_lane(conn)
    changes = repair_amounts(conn)
    conn.execute("COMMIT")
    print("amount value changes:", len(changes))
    for change in changes[:60]:
        print("  ", change)
    print("read_lane:", conn.execute(
        "SELECT read_lane, count(*) FROM transactions WHERE source = 'gemini_ocr' "
        "GROUP BY 1 ORDER BY 2 DESC").fetchall())
    conn.close()


if __name__ == "__main__":
    main()
