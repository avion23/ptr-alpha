"""Backfill uniquely resolved company tickers; dry-run unless --apply is set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
        if _entry not in sys.path:
            sys.path.insert(0, _entry)

from analyzer.asset_ticker_map import resolve_asset_ticker
from analyzer.row_history import accept_corrections
from analyzer.persistence.database import Database
from analyzer.persistence.ownership import database_owner, resolve_read_path


def backfill_tickers(
    db_path: str | Path = "data/congress.duckdb", *, apply: bool = False
) -> tuple[int, int]:
    """Return (resolved, unresolved); version ticker corrections before writing.

    ``apply`` writes the working store; publishing the reader snapshot is the
    caller's job (``main`` does it for the canonical database).
    """
    if apply:
        with database_owner(db_path, purpose="ticker backfill maintenance"):
            return _backfill_owned(db_path, apply=True)
    return _backfill_owned(resolve_read_path(db_path), apply=False)


def _backfill_owned(db_path, *, apply):
    connection = duckdb.connect(str(db_path), read_only=not apply)
    try:
        rows = connection.execute(
            """
            SELECT id, asset_description
            FROM transactions
            WHERE ticker IS NULL
              AND asset_description IS NOT NULL
              AND trim(asset_description) <> ''
            """
        ).fetchall()
        resolved = [
            (row_id, ticker)
            for row_id, description in rows
            if (ticker := resolve_asset_ticker(description)) is not None
        ]
        unresolved = len(rows) - len(resolved)

        if apply and resolved:
            connection.execute("BEGIN TRANSACTION")
            try:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS transaction_versions AS "
                    "SELECT *, CURRENT_TIMESTAMP AS retired_at FROM transactions WHERE FALSE"
                )
                connection.executemany(
                    "INSERT INTO transaction_versions SELECT *, CURRENT_TIMESTAMP "
                    "FROM transactions WHERE id = ? AND ticker IS NULL",
                    [(row_id,) for row_id, _ in resolved],
                )
                has_created_at = any(
                    row[1] == "created_at"
                    for row in connection.execute("PRAGMA table_info('transactions')").fetchall()
                )
                version_time = ", created_at = CURRENT_TIMESTAMP" if has_created_at else ""
                connection.executemany(
                    f"""
                    UPDATE transactions
                    SET ticker = ?, ticker_origin = 'resolved_asset_name'{version_time}
                    WHERE id = ? AND ticker IS NULL
                    """,
                    [(ticker, row_id) for row_id, ticker in resolved],
                )
                accept_corrections(connection)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        return len(resolved), unresolved
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default="data/congress.duckdb")
    parser.add_argument(
        "--apply", action="store_true", help="write resolved tickers (default: dry-run)"
    )
    args = parser.parse_args()
    resolved, unresolved = backfill_tickers(args.db_path, apply=args.apply)
    if args.apply and resolved:
        # Corrections only reach readers through the published pointer;
        # mutating the working file in place left them stale indefinitely.
        with Database(args.db_path) as database:
            database.publish_snapshot()
        print("Published reader snapshot")
    print("Mode: apply" if args.apply else "Mode: dry-run")
    print(f"Resolved: {resolved}")
    print(f"Unresolved: {unresolved}")


if __name__ == "__main__":
    main()
