"""The merge's read-back tripwire: a writer may only exit 0 when canonical
verifiably contains what was refreshed (the 2026-10-18 gap was a merge step
that silently did not exist)."""

import io
import tempfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest import TestCase

import pandas as pd

from analyzer.persistence.database import Database
from analyzer.price_source import (
    ensure_price_generation_schema,
    merge_price_database,
    unmerged_keys,
)
from scripts.refresh_prices import _verify_consumed_keys

from .conftest import put_prices


def _make_temp(path: Path) -> None:
    with Database(path) as db:
        days = pd.DatetimeIndex(["2026-10-14", "2026-10-15"])
        put_prices(db, pd.DataFrame({"AAPL": [1.0, 2.0]}, index=days))
        put_prices(db, pd.DataFrame({"MSFT": [3.0]}, index=days[1:]))
        db.conn.execute("INSERT INTO dividends VALUES ('AAPL', '2026-10-01', 0.25)")


class VerifyConsumptionTest(TestCase):
    def test_recorded_unknown_rejection_warns_without_failure(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = _verify_consumed_keys(
                self.temp_db,
                self.canonical_db,
                ["AAPL"],
                {"price_conflict_reasons": {}, "price_unknown_reasons": {"AAPL": "insufficient overlap"}},
            )
        self.assertEqual(0, result)
        self.assertIn("rejected unknown tickers (1): AAPL", stderr.getvalue())

    def test_unexplained_missing_keys_still_fail(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = _verify_consumed_keys(
                self.temp_db,
                self.canonical_db,
                ["AAPL"],
                {"price_conflict_reasons": {}, "price_unknown_reasons": {}},
            )
        self.assertEqual(1, result)
        self.assertIn("without a recorded merge rejection", stderr.getvalue())

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="verify-consumed-"))
        self.temp_db = self.tmp / "prices.duckdb"
        _make_temp(self.temp_db)
        self.canonical_db = self.tmp / "congress.duckdb"
        with Database(self.canonical_db) as db:
            ensure_price_generation_schema(db)
            db.publish_snapshot()

    def test_merge_satisfies_verification(self):
        stats = merge_price_database(self.temp_db, self.canonical_db, ["AAPL"])
        self.assertEqual(2, stats["prices_added"])
        self.assertEqual(1, stats["dividends_added"])
        self.assertEqual(0, unmerged_keys(self.temp_db, self.canonical_db, ["AAPL"]))

    def test_verification_detects_unmerged_keys(self):
        # AAPL: 2 missing price keys + 1 missing dividend key.
        self.assertEqual(3, unmerged_keys(self.temp_db, self.canonical_db, ["AAPL"]))

    def test_verification_scopes_to_eligible_universe(self):
        merge_price_database(self.temp_db, self.canonical_db, ["AAPL"])
        # MSFT was refreshed but not eligible: its absence is not a gap.
        self.assertEqual(0, unmerged_keys(self.temp_db, self.canonical_db, ["AAPL"]))
        # ...until it is declared eligible (1 missing MSFT price key).
        self.assertEqual(
            1, unmerged_keys(self.temp_db, self.canonical_db, ["MSFT", "AAPL"])
        )

    def test_canonical_row_loss_is_caught_after_merge(self):
        merge_price_database(self.temp_db, self.canonical_db, ["AAPL"])
        with Database(self.canonical_db) as owner:
            owner.conn.execute(
                "DELETE FROM price_generation_values WHERE date = '2026-10-15'"
            )
            owner.publish_snapshot()
        self.assertEqual(1, unmerged_keys(self.temp_db, self.canonical_db, ["AAPL"]))

    def test_rejected_alternate_does_not_count_as_served(self):
        with Database(self.canonical_db) as owner:
            # Canonical served generation has only 2026-10-14..2026-10-15 at divergent shape.
            days = pd.DatetimeIndex(["2026-10-13", "2026-10-14"])
            put_prices(owner, pd.DataFrame({"AAPL": [10.0, 20.0]}, index=days))
            owner.publish_snapshot()
        # Refreshed temp_db has 2026-10-14..2026-10-15 (diverges >2% vs canonical's served).
        with Database(self.temp_db) as tmp_db:
            days = pd.DatetimeIndex(["2026-10-13", "2026-10-14", "2026-10-15"])
            put_prices(tmp_db, pd.DataFrame({"AAPL": [10.0, 10.5, 11.0]}, index=days))

        stats = merge_price_database(self.temp_db, self.canonical_db, ["AAPL"])
        self.assertEqual(1, stats["price_conflict_tickers"])
        # 2026-10-15 is in alternate_generation only, NOT served_generation.
        self.assertEqual(1, unmerged_keys(self.temp_db, self.canonical_db, ["AAPL"]))
