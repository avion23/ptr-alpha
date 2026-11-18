#!/usr/bin/env python3
"""Read electronic House filings with the deterministic parser where only vision rows are canonical.

Electronic filings (doc id starts ``20``) have a text layer; the deterministic
parser reads them exactly (hand audit 2026-11-17: 5 of 5 filings), the vision
lane got about half of the rows wrong in some field. The canonical view prefers
a deterministic rowset over a vision rowset of the same artifact, so this run
only has to produce the deterministic rowset. It drives the normal local lane
(``analyzer.ocr.coordinator.run_pipeline``) for the named filings with local
workers only: no Gemini or Z.AI slot is enabled, so no model is ever called.

Targets: electronic filings whose canonical rows all come from ``gemini_ocr``.
Dry-run (print the targets) unless ``--run``. One snapshot is published when the
run ends (``run_pipeline`` does that; nothing else publishes).

    python scripts/reparse_electronic_2026-11-18.py --data-dir <dir> [--limit N] [--doc-id ID ...] [--run]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT / "src"))


def vision_only_electronic(database: Path) -> list[str]:
    conn = duckdb.connect(str(database), read_only=True)
    try:
        return [d for (d,) in conn.execute("""
            SELECT doc_id FROM canonical_transactions
            WHERE doc_id LIKE '20%' AND source IN ('house_pdf', 'gemini_ocr')
            GROUP BY doc_id HAVING bool_and(source = 'gemini_ocr') ORDER BY doc_id
        """).fetchall()]
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--doc-id", action="append", help="restrict to these filings (repeatable)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    targets = vision_only_electronic(args.data_dir / "congress.duckdb")
    if args.doc_id:
        targets = [d for d in targets if d in set(args.doc_id)]
    if args.limit:
        targets = targets[: args.limit]
    print(f"{len(targets)} electronic filings with only vision rows canonical")
    if not args.run:
        return
    from analyzer.ocr.coordinator import run_pipeline

    result = run_pipeline(
        args.data_dir, local_workers=args.workers, gemini_workers=0, glm_workers=0,
        doc_ids=targets, refresh_recipe=True,
    )
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
