#!/usr/bin/env python3
"""Rewrite MM/DD/YYYY ``expiry_date`` values of stored transactions as ISO dates.

The deterministic parser wrote ``MM/DD/YYYY`` (``analyzer.parsing.cells``, now ISO);
vision rows and every other writer use ISO. Only ``transactions.expiry_date``
changes; replaced rows are archived in ``transaction_versions``. Dry-run unless
``--apply``; a second run changes nothing.

    python scripts/normalize_expiry_dates_2026-11-18.py --db-path <db> [--apply] [--publish]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from analyzer.persistence.database import Database
from analyzer.persistence.ownership import resolve_read_path
from analyzer.row_history import preserve_repair_history

_MDY = r"^\d{2}/\d{2}/\d{4}$"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=Path("data/congress.duckdb"))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    db = Database(args.db_path if args.apply else resolve_read_path(args.db_path), read_only=not args.apply)
    try:
        conn = db.conn
        stored = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE regexp_matches(expiry_date, ?)", [_MDY]
        ).fetchone()[0]
        invalid = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE expiry_date IS NOT NULL "
            "AND NOT regexp_matches(expiry_date, ?) AND TRY_CAST(expiry_date AS DATE) IS NULL", [_MDY]
        ).fetchone()[0]
        print(f"MM/DD/YYYY expiry dates: {stored}; neither MM/DD/YYYY nor ISO: {invalid}")
        if not args.apply or not stored:
            return
        with preserve_repair_history(conn):
            conn.execute(
                "UPDATE transactions SET expiry_date = strftime(strptime(expiry_date, '%m/%d/%Y'), '%Y-%m-%d') "
                "WHERE regexp_matches(expiry_date, ?)", [_MDY]
            )
        remaining = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE regexp_matches(expiry_date, ?)", [_MDY]
        ).fetchone()[0]
        print(f"rewritten: {stored - remaining}; remaining MM/DD/YYYY: {remaining}")
        if args.publish:
            print("snapshot", db.publish_snapshot()["version"])
    finally:
        db.close()


if __name__ == "__main__":
    main()
