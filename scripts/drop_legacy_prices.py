#!/usr/bin/env python3
"""One-time migration: drop the retired ``prices`` table, then publish one snapshot.

Run explicitly, never from cron or on database open. Idempotent: a database
without the table is left unchanged and no snapshot is published. Rehearse on a
reflink copy first (``cp --reflink=always``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for _entry in (str(REPO_ROOT), str(REPO_ROOT / "src")):
        if _entry not in sys.path:
            sys.path.insert(0, _entry)

from analyzer.persistence.database import Database
from analyzer.persistence.price_repository import drop_legacy_prices_table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    args = parser.parse_args(argv)
    db = Database(args.database, read_only=False)
    try:
        rows = drop_legacy_prices_table(db.conn)
        if rows is None:
            print("no prices table; nothing to do")
            return 0
        print(f"dropped prices table ({rows} rows)")
        db.publish_snapshot()
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
