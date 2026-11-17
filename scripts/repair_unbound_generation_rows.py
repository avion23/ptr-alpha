"""Give each latest-generation OCR/PDF parse run the rows it counts.

A carried-forward parse run (status success, transaction_count N > 0) whose generation holds no rows
for (doc, artifact, source) leaves the filing unresolved in that generation: the canonical view serves
its rows only through a fallback to an older generation. Cause (persistence/database.py, generation
promotion): the source generation is the latest generation with parse_status 'complete'. Every generation
since 2026-10-23 is 'incomplete', so the parse runs copied are stale successes of that old generation
while the rows live in a later incomplete one (measured: 70 filings, 6,084 rows, latest 2026 generation). This script copies the rows (new ids, the generation's id, the same artifact) from the
latest other generation whose row count for (doc, artifact, source) equals the run's count, and
clones their ticker_overlay rows onto the new ids. Idempotent: after it, no run qualifies.

Usage: python scripts/repair_unbound_generation_rows.py DATA_DIR [--apply]
Without --apply it only lists what it would copy. Takes the writer lock when applying.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzer.persistence.database import Database  # noqa: E402
from analyzer.persistence.ownership import resolve_read_path  # noqa: E402

AFFECTED = """
WITH latest AS (SELECT archive_year, generation_id FROM house_archive_generations
    QUALIFY row_number() OVER (PARTITION BY archive_year ORDER BY promoted_at DESC, generation_id DESC) = 1)
SELECT DISTINCT r.doc_id, r.ingestion_generation, r.artifact_sha256, r.source, r.transaction_count
FROM pdf_parse_runs r JOIN latest g ON g.generation_id = r.ingestion_generation
WHERE r.status = 'success' AND r.transaction_count > 0 AND r.source IN ('house_pdf', 'gemini_ocr')
  AND NOT EXISTS (SELECT 1 FROM transactions t WHERE t.doc_id = r.doc_id
        AND t.artifact_sha256 IS NOT DISTINCT FROM r.artifact_sha256
        AND t.ingestion_generation = r.ingestion_generation AND t.source = r.source)
"""

SOURCE_GENERATION = """
SELECT ingestion_generation FROM transactions
WHERE doc_id = ? AND artifact_sha256 = ? AND source = ? AND ingestion_generation <> ?
GROUP BY ingestion_generation HAVING COUNT(*) = ?
ORDER BY MAX(created_at) DESC, ingestion_generation DESC LIMIT 1
"""


def repair(db: Database, apply: bool) -> tuple[int, int, list[tuple]]:
    conn = db.conn
    todo = conn.execute(AFFECTED).fetchall()
    copied_rows = 0
    unmatched = []
    if apply:
        conn.execute("BEGIN TRANSACTION")
    try:
        for doc, generation, sha, source, count in todo:
            found = conn.execute(SOURCE_GENERATION, [doc, sha, source, generation, count]).fetchone()
            if found is None:
                unmatched.append((doc, generation, source, count))
                continue
            copied_rows += count
            if not apply:
                continue
            conn.execute("DROP TABLE IF EXISTS carried_ids")
            conn.execute("CREATE TEMP TABLE carried_ids (old_id BIGINT, new_id BIGINT)")
            conn.execute("""INSERT INTO carried_ids SELECT id, nextval('tx_id_seq') FROM transactions
                WHERE doc_id = ? AND artifact_sha256 = ? AND source = ? AND ingestion_generation = ?""",
                         [doc, sha, source, found[0]])
            conn.execute("""INSERT INTO transactions BY NAME
                SELECT t.* EXCLUDE (id, ingestion_generation), c.new_id AS id, ? AS ingestion_generation
                FROM transactions t JOIN carried_ids c ON c.old_id = t.id""", [generation])
            conn.execute("""INSERT INTO ticker_overlay BY NAME
                SELECT o.* EXCLUDE (overlay_id, transaction_id, ingestion_generation),
                       nextval('ticker_overlay_id_seq') AS overlay_id, c.new_id AS transaction_id,
                       ? AS ingestion_generation
                FROM ticker_overlay o JOIN carried_ids c ON c.old_id = o.transaction_id""", [generation])
            conn.execute("DROP TABLE carried_ids")
        if apply:
            conn.execute("COMMIT")
    except Exception:
        if apply:
            conn.execute("ROLLBACK")
        raise
    return len(todo), copied_rows, unmatched


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    data = Path(argv[1])
    apply = "--apply" in argv
    if apply:
        with Database(data / "congress.duckdb") as db:
            runs, rows, unmatched = repair(db, True)
            remaining = db.conn.execute(AFFECTED).fetchall()
    else:
        with Database(resolve_read_path(data / "congress.duckdb"), read_only=True) as db:
            runs, rows, unmatched = repair(db, False)
            remaining = None
    print(f"affected runs {runs}, rows {'copied' if apply else 'to copy'} {rows}, no source generation: {unmatched}")
    if remaining is not None:
        print("affected runs after repair:", len(remaining))
    return 1 if unmatched else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
