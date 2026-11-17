import json
import shutil
import tempfile
import unittest
from dataclasses import asdict
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from analyzer.persistence.database import Database
from analyzer.price_snapshot import PriceSnapshot, create_snapshot, save_snapshot

from .conftest import put_prices


@pytest.mark.parametrize("value", [float("inf"), -float("inf"), 0.0, -1.0])
def test_supplied_snapshot_prices_reject_invalid_observations(value):
    prices = pd.DataFrame({"AAPL": [value]}, index=pd.DatetimeIndex(["2024-01-02"]))
    with pytest.raises(ValueError, match="finite and positive"):
        create_snapshot(
            None, ["AAPL"], date(2024, 1, 2), date(2024, 1, 2), prices=prices
        )


class TestPriceSnapshot(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.tmp_dir) / "test.duckdb"
        self.db = Database(self.db_path)

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.tmp_dir)

    def _seed_prices(self):
        dates = pd.bdate_range("2024-01-01", "2024-01-10")
        prices = pd.DataFrame(
            {
                "AAPL": [180.0 + i for i in range(len(dates))],
                "MSFT": [370.0 + i for i in range(len(dates))],
            },
            index=dates,
        )
        put_prices(self.db, prices)

    def test_create_snapshot_returns_valid_snapshot(self):
        self._seed_prices()
        tickers = ["AAPL", "MSFT"]
        snap = create_snapshot(self.db, tickers, date(2024, 1, 1), date(2024, 1, 15))

        self.assertIsInstance(snap, PriceSnapshot)
        self.assertTrue(snap.snapshot_id)
        self.assertTrue(snap.created_at)
        self.assertTrue(snap.git_sha)
        self.assertTrue(snap.python_version)
        self.assertEqual(snap.requested_tickers, 2)
        self.assertEqual(snap.resolved_tickers, 2)
        self.assertEqual(snap.unresolved_tickers, ())
        self.assertEqual(snap.price_rows, 16)
        self.assertEqual(len(snap.value_hash), 64)
        self.assertEqual(snap.first_date, "2024-01-01")
        self.assertEqual(snap.last_date, "2024-01-10")
        self.assertIn("AAPL", snap.coverage_by_ticker)
        self.assertIn("MSFT", snap.coverage_by_ticker)

    def test_create_snapshot_counts_unresolved_tickers(self):
        self._seed_prices()
        tickers = ["AAPL", "MSFT", "GOOG"]
        snap = create_snapshot(self.db, tickers, date(2024, 1, 1), date(2024, 1, 15))

        self.assertEqual(snap.resolved_tickers, 2)
        self.assertEqual(snap.unresolved_tickers, ("GOOG",))
        self.assertEqual(snap.requested_tickers, 3)

    def test_create_snapshot_empty_db(self):
        snap = create_snapshot(self.db, ["AAPL"], date(2024, 1, 1), date(2024, 1, 15))

        self.assertEqual(snap.resolved_tickers, 0)
        self.assertEqual(snap.unresolved_tickers, ("AAPL",))
        self.assertEqual(snap.price_rows, 0)
        self.assertEqual(snap.first_date, "")
        self.assertEqual(snap.last_date, "")

    def test_saved_json_holds_every_field(self):
        self._seed_prices()
        snap = create_snapshot(
            self.db, ["AAPL", "MSFT"], date(2024, 1, 1), date(2024, 1, 15)
        )
        path = Path(self.tmp_dir) / "snapshot.json"
        save_snapshot(snap, str(path))

        self.assertEqual(json.loads(path.read_text()), json.loads(json.dumps(asdict(snap))))

    def test_save_creates_parent_directory(self):
        snap = PriceSnapshot(
            snapshot_id="test-id",
            created_at="2024-01-01T00:00:00",
            git_sha="abc123",
            yfinance_version="0.2.0",
            python_version="3.11.0",
            requested_tickers=1,
            resolved_tickers=1,
            unresolved_tickers=(),
            price_rows=1,
            first_date="2024-01-01",
            last_date="2024-01-01",
            coverage_by_ticker={
                "A": {"first": "2024-01-01", "last": "2024-01-01", "days": 1, "gaps": 0}
            },
        )
        nested_path = Path(self.tmp_dir) / "sub" / "dir" / "snapshot.json"
        save_snapshot(snap, str(nested_path))
        self.assertTrue(nested_path.exists())

    def test_snapshot_captures_git_sha(self):
        self._seed_prices()
        snap = create_snapshot(self.db, ["AAPL"], date(2024, 1, 1), date(2024, 1, 10))
        # git SHA should be a 40-char hex string or "unknown"
        self.assertTrue(
            len(snap.git_sha) == 40 or snap.git_sha == "unknown",
            f"Unexpected git SHA: {snap.git_sha}",
        )

    def test_snapshot_captures_versions(self):
        import sys

        self._seed_prices()
        snap = create_snapshot(self.db, ["AAPL"], date(2024, 1, 1), date(2024, 1, 10))
        expected_py = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        self.assertEqual(snap.python_version, expected_py)
        self.assertTrue(snap.yfinance_version)

    def test_snapshot_hashes_supplied_post_acquisition_values(self):
        self._seed_prices()
        dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
        acquired = pd.DataFrame(
            {"AAPL": [900.0, 901.0], "MSFT": [800.0, None]}, index=dates
        )

        first = create_snapshot(
            self.db,
            ["AAPL", "MSFT"],
            date(2024, 1, 1),
            date(2024, 1, 2),
            prices=acquired,
        )
        changed = acquired.copy()
        changed.loc[pd.Timestamp("2024-01-02"), "AAPL"] = 902.0
        second = create_snapshot(
            self.db,
            ["AAPL", "MSFT"],
            date(2024, 1, 1),
            date(2024, 1, 2),
            prices=changed,
        )

        self.assertEqual(first.price_rows, 3)
        self.assertEqual(first.coverage_by_ticker["AAPL"]["days"], 2)
        self.assertNotEqual(first.value_hash, second.value_hash)

    def test_snapshot_normalizes_timezone_aware_daily_index(self):
        prices = pd.DataFrame(
            {"AAPL": [100.0, 101.0]},
            index=pd.bdate_range("2025-01-02", periods=2, tz="America/New_York"),
        )

        snapshot = create_snapshot(
            self.db,
            ["AAPL"],
            date(2025, 1, 2),
            date(2025, 1, 3),
            prices=prices,
        )

        self.assertEqual(snapshot.first_date, "2025-01-02")
        self.assertEqual(snapshot.last_date, "2025-01-03")
        self.assertEqual(snapshot.price_rows, 2)

    def test_coverage_detects_gaps(self):
        dates = pd.bdate_range("2024-01-01", "2024-01-05")
        # Only prices on Jan 1 and Jan 5, missing Jan 2-4
        prices = pd.DataFrame(
            {"AAPL": [100.0, None, None, None, 105.0]},
            index=dates,
        )
        put_prices(self.db, prices)
        # Only the non-null closes are stored: Jan 1 and Jan 5.
        snap = create_snapshot(self.db, ["AAPL"], date(2024, 1, 1), date(2024, 1, 5))
        self.assertIn("AAPL", snap.coverage_by_ticker)
        cov = snap.coverage_by_ticker["AAPL"]
        self.assertEqual(cov["first"], "2024-01-01")
        self.assertEqual(cov["last"], "2024-01-05")
        self.assertEqual(cov["days"], 2)
        self.assertGreater(cov["gaps"], 0)


if __name__ == "__main__":
    unittest.main()
