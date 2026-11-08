"""Print the House PTR document IDs that need a fresh vision read, one per line.

Targets, over the latest generation of every year (PTR filings only):
  * unresolved filings (no terminal parse run for the current artifact), except
    filings whose canonical rows are generation-bound: a fresh read would be
    refused by the stored-result blocker, so the paid read is skipped;
  * filings with no canonical row at all (needs_review, verified_empty, ...);
  * filings whose canonical rows are legacy first-generation OCR rows with a
    blank asset description (unscoreable; a fresh validated read replaces them).

Usage: python scripts/reread_targets.py DATA_DIR
Reads the published snapshot named by DATA_DIR/congress.duckdb.published.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzer.persistence.database import Database  # noqa: E402
from analyzer.persistence.ownership import resolve_read_path  # noqa: E402

LATEST = """
    SELECT archive_year, generation_id FROM house_archive_generations
    QUALIFY row_number() OVER (PARTITION BY archive_year
        ORDER BY promoted_at DESC, generation_id DESC) = 1
"""


def reread_targets(db: Database) -> list[str]:
    q = lambda sql, *args: db.conn.execute(sql, *args).fetchall()  # noqa: E731
    scope = {d for (d,) in q(f"""
        WITH latest AS ({LATEST})
        SELECT m.doc_id FROM house_generation_metadata m JOIN latest USING (archive_year, generation_id)
        WHERE m.filing_type = 'P'""")}
    unresolved: set[str] = set()
    for year, generation in q(LATEST):
        unresolved |= set(db.get_unresolved_house_doc_ids(year, generation))
    canonical = {d for (d,) in q(
        "SELECT DISTINCT doc_id FROM canonical_transactions WHERE source IN ('house_pdf', 'gemini_ocr')")}
    generation_bound = {d for (d,) in q("""
        SELECT doc_id FROM canonical_transactions
        WHERE source IN ('house_pdf', 'gemini_ocr')
        GROUP BY doc_id
        HAVING NOT bool_and(ingestion_generation IS NULL AND chamber IS NULL)""")}
    blank_asset = {d for (d,) in q("""
        SELECT DISTINCT doc_id FROM canonical_transactions
        WHERE source = 'gemini_ocr' AND (asset_description IS NULL OR TRIM(asset_description) = '')""")}
    targets = (unresolved - generation_bound) | (scope - canonical) | blank_asset
    return sorted(targets & scope)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = resolve_read_path(Path(argv[1]) / "congress.duckdb")
    with Database(path, read_only=True) as db:
        for doc_id in reread_targets(db):
            print(doc_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
