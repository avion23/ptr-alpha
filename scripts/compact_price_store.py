#!/usr/bin/env python3
"""Remove price rows nothing reads, then publish one snapshot.

1. Drops the retired ``prices`` table (the generation tables are the price store).
2. Deletes every ``(ticker, generation)`` in ``price_generation_values`` and
   ``price_generations`` not referenced as ``served_generation`` or
   ``alternate_generation`` in ``price_generation_state``.

Run explicitly while no other writer is active; never from cron or on database
open. Idempotent: a second run removes nothing and publishes nothing.
Rehearse on a reflink copy first (``cp --reflink=always``).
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
    parser.add_argument("--no-publish", action="store_true",
                        help="leave publication to the caller (rehearsal on a copy)")
    parser.add_argument(
        "--purge-invalid-unknown",
        action="store_true",
        help=(
            "also delete UNKNOWN served generations that are structurally "
            "uncertifiable (<2 sessions or NULL/invalid adjustment_factor)"
        ),
    )
    args = parser.parse_args(argv)
    db = Database(args.database, read_only=False)
    try:
        legacy_rows = drop_legacy_prices_table(db.conn)
        generations, value_rows = db.prices.prune_unserved_price_generations()
        purged_tickers, purged_rows = (
            db.prices.purge_invalid_unknown_generations()
            if args.purge_invalid_unknown
            else (0, 0)
        )
        print(f"legacy prices table: {'absent' if legacy_rows is None else f'dropped ({legacy_rows} rows)'}")
        print(f"unserved price generations: {generations} removed ({value_rows} value rows)")
        if args.purge_invalid_unknown:
            print(
                f"invalid unknown generations: {purged_tickers} ticker(s) purged "
                f"({purged_rows} value rows)"
            )
        if (
            legacy_rows is None
            and not generations
            and not value_rows
            and not purged_tickers
            and not purged_rows
        ):
            return 0
        db.conn.execute("CHECKPOINT")
        if not args.no_publish:
            print(f"published snapshot {db.publish_snapshot()['version']}")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
