"""Focused tests for the price refresh + value-hashed snapshot pipeline.

Covers the enforced contracts: exact NYSE sessions, nonpositive quarantine,
ticker/asset eligibility, stale=unavailable, latest completed market session,
value-hashed manifest (data/code/config), and read-only operation against
temp databases (the canonical DB is never touched).
"""

import hashlib
import shutil
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from analyzer.persistence.database import Database
from analyzer.price_snapshot import load_snapshot
from analyzer.price_source import YFinancePriceSource

from scripts import refresh_prices, snapshot_prices


def _nyse_dates(start: str, end: str):
    from analyzer.persistence.price_repository import nyse_sessions

    return nyse_sessions(date.fromisoformat(start), date.fromisoformat(end))


def _value_snapshot_hash(*frames: pd.DataFrame) -> str:
    """Hash frame columns, index labels, and cell values for run comparison."""
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(str(list(frame.columns)).encode())
        digest.update(frame.to_csv().encode())
    return digest.hexdigest()


def _fake_download(frame: pd.DataFrame):
    """Return a _download_yfinance stand-in yielding the canned Close frame."""

    def fake(self, fetch_resolved, start, end):
        return frame

    return fake


class EligibilityTests(unittest.TestCase):
    def test_excludes_invalid_syntax_and_reserved_tokens(self):
        eligible, excluded = refresh_prices.select_eligible_assets(
            ["AAPL", "123", "ABC.DEF.GH", "BOND", "STOCK", "TICKER", "COUPON", "NOTES"]
        )
        self.assertNotIn("123", eligible)
        self.assertNotIn("ABC.DEF.GH", eligible)
        for reserved in ("BOND", "STOCK", "TICKER", "COUPON", "NOTES"):
            self.assertNotIn(reserved, eligible)
        self.assertIn("AAPL", eligible)
        self.assertIn("invalid_syntax", excluded)
        self.assertIn("reserved_non_equity", excluded)

    def test_excludes_quarantined_and_suspicious_tokens(self):
        eligible, excluded = refresh_prices.select_eligible_assets(
            ["SP", "ALLI", "MATT", "THE", "NEW", "MARY", "CITI", "MSFT"]
        )
        for bad in ("SP", "ALLI", "MATT", "THE", "NEW", "MARY", "CITI"):
            self.assertNotIn(bad, eligible)
        self.assertIn("MSFT", eligible)
        self.assertIn("quarantined_or_suspicious", excluded)

    def test_keeps_class_shares_and_normalizes_case(self):
        eligible, _ = refresh_prices.select_eligible_assets(
            ["brk.b", "BRK", "BRK.A", "googl", "aapl"]
        )
        self.assertIn("BRK.B", eligible)
        self.assertIn("BRK.A", eligible)
        self.assertIn("GOOGL", eligible)
        self.assertIn("AAPL", eligible)

    def test_deduplicates_and_adds_benchmark(self):
        eligible, _ = refresh_prices.select_eligible_assets(["AAPL", "aapl", "AAPL"])
        self.assertEqual(eligible, ["AAPL", "SPY"])

    def test_empty_input_still_requests_benchmark(self):
        eligible, _ = refresh_prices.select_eligible_assets([])
        self.assertEqual(eligible, ["SPY"])

    def test_renamed_symbol_stays_eligible_under_filed_spelling(self):
        # The price source maps BK to the BNY provider symbol and stores
        # BOTH columns; substituting here would freeze the BK column.
        eligible, excluded = refresh_prices.select_eligible_assets(["BK", "MSFT"])
        self.assertIn("BK", eligible)
        self.assertIn("MSFT", eligible)
        self.assertIn("BK->BNY", excluded.get("renamed_resolves_via_successor", []))

    def test_historically_retired_symbol_stays_eligible_for_history(self):
        eligible, excluded = refresh_prices.select_eligible_assets(["EA", "MSFT"])
        self.assertIn("EA", eligible)
        self.assertIn("MSFT", eligible)
        self.assertNotIn("retired_no_successor", excluded)


class EndDateTests(unittest.TestCase):
    def test_weekend_rolls_back_to_friday(self):
        self.assertEqual(
            refresh_prices.refresh_end_date(date(2026, 8, 9)),
            date(2026, 8, 7),
        )
        self.assertEqual(
            refresh_prices.refresh_end_date(date(2026, 8, 8)),
            date(2026, 8, 7),
        )

    def test_holiday_rolls_back_to_previous_session(self):
        # 2026-01-01 is New Year's Day (holiday); 2025-12-31 is a session.
        self.assertEqual(
            refresh_prices.refresh_end_date(date(2026, 1, 1)),
            date(2025, 12, 31),
        )

    def test_session_day_rolls_back_to_latest_completed_session(self):
        self.assertEqual(
            refresh_prices.refresh_end_date(date(2026, 8, 7)),
            date(2026, 8, 6),
        )

    def test_snapshot_default_rolls_back_across_calendar_boundaries(self):
        cases = (
            # Friday NYSE session: do not include the in-progress session.
            (date(2026, 8, 7), date(2026, 8, 6)),
            # Weekend: use the prior Friday session.
            (date(2026, 8, 9), date(2026, 8, 7)),
            # New Year's Day holiday: use the prior year's final session.
            (date(2026, 1, 1), date(2025, 12, 31)),
        )
        for today, expected in cases:
            with self.subTest(today=today):
                with patch.object(snapshot_prices, "date") as mocked_date:
                    mocked_date.today.return_value = today
                    self.assertEqual(
                        snapshot_prices._snapshot_end_date(None), expected
                    )

    def test_snapshot_explicit_end_is_unchanged(self):
        explicit = date(2026, 8, 7)
        self.assertEqual(snapshot_prices._snapshot_end_date(explicit), explicit)


class RefreshPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.source_db = self.tmp / "source.duckdb"
        self.temp_db = self.tmp / "refresh.duckdb"
        self.db = Database(self.source_db)

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.tmp)

    def _seed_transactions(self, tickers):
        for t in tickers:
            self.db.conn.execute("INSERT INTO transactions (ticker) VALUES (?)", [t])

    def _run(self, frame, start="2024-01-02", end="2024-01-05", **kwargs):
        self.db.close()
        original = YFinancePriceSource._download_yfinance
        YFinancePriceSource._download_yfinance = _fake_download(frame)
        try:
            return refresh_prices.refresh_prices(
                self.source_db,
                self.temp_db,
                start=date.fromisoformat(start),
                end=date.fromisoformat(end),
                **kwargs,
            )
        finally:
            YFinancePriceSource._download_yfinance = original

    def _frame(self, tickers, start="2024-01-02", end="2024-01-05"):
        dates = _nyse_dates(start, end)
        tickers = list(dict.fromkeys([*tickers, "SPY"]))
        return pd.DataFrame(
            {
                (field, ticker): [100.0 + i for i in range(len(dates))]
                for field in ("Close", "Adj Close")
                for ticker in tickers
            },
            index=dates,
        )

    def test_refresh_filters_eligibility_and_quarantines_nonpositive(self):
        self._seed_transactions(
            ["AAPL", "MSFT", "MARY", "BOND", "SP", "123", "zzz"]
        )
        dates = _nyse_dates("2024-01-02", "2024-01-05")
        frame = pd.DataFrame(
            {
                ("Close", "AAPL"): [100.0, 101.0, 102.0, 103.0],
                ("Close", "MSFT"): [200.0, 0.0, np.nan, 205.0],
                ("Close", "SPY"): [400.0, 401.0, 402.0, 403.0],
                ("Close", "ZZZ"): [10.0, 11.0, 12.0, 13.0],
                ("Adj Close", "AAPL"): [100.0, 101.0, 102.0, 103.0],
                ("Adj Close", "MSFT"): [200.0, 0.0, np.nan, 205.0],
                ("Adj Close", "SPY"): [400.0, 401.0, 402.0, 403.0],
                ("Adj Close", "ZZZ"): [10.0, 11.0, 12.0, 13.0],
            },
            index=dates,
        )
        report = self._run(frame)
        self.assertIn("AAPL", report.eligible_assets)
        self.assertIn("MSFT", report.eligible_assets)
        self.assertIn("SPY", report.eligible_assets)
        # ZZZ is syntactically valid, so it is requested (unresolved at fetch time).
        self.assertIn("ZZZ", report.eligible_assets)
        self.assertNotIn("ZZZ", report.unresolved_tickers)
        for bad in ("MARY", "BOND", "SP", "123"):
            self.assertNotIn(bad, report.eligible_assets)
        self.assertIn("invalid_syntax", report.excluded_assets)
        self.assertIn("reserved_non_equity", report.excluded_assets)
        self.assertIn("quarantined_or_suspicious", report.excluded_assets)
        self.assertEqual(report.rejected_observations, 0)

        # Nonpositive and NaN observations never persisted.
        check = Database(self.temp_db, read_only=True)
        try:
            rows = check.conn.execute(
                "SELECT COUNT(*) FROM prices WHERE close <= 0 OR NOT isfinite(close)"
            ).fetchone()[0]
            msft = check.conn.execute(
                "SELECT COUNT(*) FROM prices WHERE ticker = 'MSFT'"
            ).fetchone()[0]
        finally:
            check.close()
        self.assertEqual(rows, 0)
        self.assertEqual(msft, 2)  # 0.0 and NaN quarantined; 2 valid rows remain

    def test_rename_alias_materializes_both_columns(self):
        # BK is fetched via the BNY provider symbol; the temp DB must hold
        # the series under BOTH spellings so pre-rename history stays
        # evaluable under the contemporaneous symbol.
        self._seed_transactions(["BK"])
        dates = _nyse_dates("2024-01-02", "2024-01-05")
        frame = pd.DataFrame(
            {
                ("Close", "BNY"): [50.0, 51.0, 52.0, 53.0],
                ("Close", "SPY"): [400.0, 401.0, 402.0, 403.0],
                ("Adj Close", "BNY"): [50.0, 51.0, 52.0, 53.0],
                ("Adj Close", "SPY"): [400.0, 401.0, 402.0, 403.0],
            },
            index=dates,
        )
        report = self._run(frame)
        self.assertIn("BK", report.eligible_assets)
        self.assertIn(
            "BK->BNY", report.excluded_assets.get("renamed_resolves_via_successor", [])
        )
        check = Database(self.temp_db, read_only=True)
        try:
            bk = check.conn.execute(
                "SELECT close FROM prices WHERE ticker = 'BK' ORDER BY date"
            ).fetchall()
            bny = check.conn.execute(
                "SELECT close FROM prices WHERE ticker = 'BNY' ORDER BY date"
            ).fetchall()
        finally:
            check.close()
        self.assertEqual([row[0] for row in bk], [50.0, 51.0, 52.0, 53.0])
        self.assertEqual([row[0] for row in bny], [50.0, 51.0, 52.0, 53.0])

    def test_refresh_never_touches_canonical_db(self):
        self._seed_transactions(["AAPL"])
        canonical = self.tmp / "data" / "congress.duckdb"
        report = self._run(self._frame(["AAPL"]))
        self.assertTrue(self.temp_db.exists())
        self.assertFalse(canonical.exists())
        self.assertNotEqual(str(report.temp_db), str(canonical))

    def test_refresh_rejects_non_session_end(self):
        self._seed_transactions(["AAPL"])
        with self.assertRaises(ValueError):
            self._run(
                self._frame(["AAPL"]), start="2024-01-02", end="2024-01-06"
            )  # Saturday

    def test_refresh_rejects_end_before_start(self):
        self._seed_transactions(["AAPL"])
        with self.assertRaises(ValueError):
            self._run(self._frame(["AAPL"]), start="2024-01-05", end="2024-01-02")

    def test_refresh_refuses_existing_temp_db(self):
        self._seed_transactions(["AAPL"])
        self.temp_db.write_bytes(b"")
        with self.assertRaises(FileExistsError):
            self._run(self._frame(["AAPL"]))
        self.temp_db.unlink()
        self._run(self._frame(["AAPL"]), force=True)

    def test_refresh_marks_stale_tickers_unavailable(self):
        self._seed_transactions(["AAPL", "MSFT"])
        end = "2024-02-02"
        dates = _nyse_dates("2024-01-02", end)
        frame = pd.DataFrame(
            {
                # MSFT stops trading 61 calendar days before end -> stale.
                ("Close", "AAPL"): [100.0 + i for i in range(len(dates))],
                ("Close", "MSFT"): [
                    200.0 if d < pd.Timestamp("2024-01-02") + pd.Timedelta(days=1) else np.nan
                    for d in dates
                ],
                ("Close", "SPY"): [400.0 + i for i in range(len(dates))],
                ("Adj Close", "AAPL"): [100.0 + i for i in range(len(dates))],
                ("Adj Close", "MSFT"): [
                    200.0 if d < pd.Timestamp("2024-01-02") + pd.Timedelta(days=1) else np.nan
                    for d in dates
                ],
                ("Adj Close", "SPY"): [400.0 + i for i in range(len(dates))],
            },
            index=dates,
        )
        report = self._run(frame, start="2024-01-02", end=end)
        self.assertIn("MSFT", report.stale_tickers)
        self.assertNotIn("AAPL", report.stale_tickers)


    def test_refresh_retries_partial_batch_and_records_unavailable(self):
        # Monolithic batch covers only AAPL+SPY. Explicit per-ticker recovery
        # then prices MSFT and records ZZZ as unavailable (no price history in
        # the window), without relying on a batch success-rate exception.
        self._seed_transactions(["AAPL", "MSFT", "ZZZ"])
        dates = _nyse_dates("2024-01-02", "2024-01-05")

        def call_dependent(self_, fetch_resolved, start, end):
            if fetch_resolved == ["MSFT"]:
                return pd.DataFrame(
                    {
                        ("Close", "MSFT"): [200.0, 201.0, 202.0, 203.0],
                        ("Adj Close", "MSFT"): [200.0, 201.0, 202.0, 203.0],
                    },
                    index=dates,
                )
            if fetch_resolved == ["ZZZ"]:
                return pd.DataFrame()  # genuinely no data
            return pd.DataFrame(
                {
                    ("Close", "AAPL"): [100.0, 101.0, 102.0, 103.0],
                    ("Close", "SPY"): [400.0, 401.0, 402.0, 403.0],
                    ("Adj Close", "AAPL"): [100.0, 101.0, 102.0, 103.0],
                    ("Adj Close", "SPY"): [400.0, 401.0, 402.0, 403.0],
                },
                index=dates,
            )

        original = YFinancePriceSource._download_yfinance
        YFinancePriceSource._download_yfinance = call_dependent
        self.db.close()
        try:
            report = refresh_prices.refresh_prices(
                self.source_db,
                self.temp_db,
                start=date(2024, 1, 2),
                end=date(2024, 1, 5),
            )
        finally:
            YFinancePriceSource._download_yfinance = original
        self.assertEqual(report.resolved_tickers, 3)  # AAPL, MSFT, SPY
        self.assertIn("AAPL", report.eligible_assets)
        self.assertIn("MSFT", report.eligible_assets)
        self.assertIn("ZZZ", report.unavailable_tickers)
        self.assertIn("no usable price rows", report.unavailable_reasons["ZZZ"])
        self.assertIn("ZZZ", report.unresolved_tickers)
        check = Database(self.temp_db, read_only=True)
        try:
            count = check.conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
            tickers = {
                row[0]
                for row in check.conn.execute("SELECT DISTINCT ticker FROM prices").fetchall()
            }
        finally:
            check.close()
        self.assertEqual(count, 12)  # AAPL(4) + MSFT(4) + SPY(4)
        self.assertEqual(tickers, {"AAPL", "MSFT", "SPY"})

    def test_refresh_reports_individual_provider_error(self):
        self._seed_transactions(["ZZZ"])
        report = self._run(pd.DataFrame())
        self.assertIn("ZZZ", report.unavailable_tickers)
        self.assertIn(
            "No price data could be fetched from yfinance",
            report.unavailable_reasons["ZZZ"],
        )


class CanonicalMergeTests(unittest.TestCase):
    BASIS = "yfinance-adjusted-close-v1"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.canonical_path = self.tmp / "canonical.duckdb"
        self.source_path = self.tmp / "source.duckdb"

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _seed_generation(self, path, ticker, prices, factors):
        from analyzer.price_source import (
            _set_generation_state,
            _generation_id,
            _store_generation,
            ensure_price_generation_schema,
        )

        generation = _generation_id(ticker, prices, factors, self.BASIS)
        db = Database(path)
        try:
            db.upsert_prices(pd.DataFrame({ticker: prices}))
            ensure_price_generation_schema(db)
            _store_generation(db, ticker, generation, prices, factors, self.BASIS)
            _set_generation_state(db, ticker, generation, "comparable")
        finally:
            db.close()
        return generation

    def _merge(self):
        return refresh_prices.merge_temp_into_canonical(
            self.source_path, self.canonical_path, ["COST"]
        )

    def test_scale_only_overlap_promotes_without_rewriting_existing_prices(self):
        dates = pd.to_datetime(
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        )
        old = pd.Series([100.0, 110.0, 121.0, 133.1], index=dates)
        old_factors = pd.Series(0.5, index=dates)
        source_dates = pd.to_datetime(
            ["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
        )
        source = pd.Series([220.0, 242.0, 266.2, 292.82], index=source_dates)
        source_factors = pd.Series(1.000001, index=source_dates)
        self._seed_generation(
            self.canonical_path, "COST", old, old_factors
        )
        source_generation = self._seed_generation(
            self.source_path, "COST", source, source_factors
        )

        stats = self._merge()
        self.assertEqual(stats["price_conflict_tickers"], 0)
        self.assertEqual(stats["price_unknown_tickers"], 0)
        self.assertEqual(stats["prices_added"], 1)

        db = Database(self.canonical_path, read_only=True)
        try:
            values = db.conn.execute(
                "SELECT date,close FROM prices WHERE ticker='COST' ORDER BY date"
            ).fetchall()
            state = db.conn.execute(
                "SELECT served_generation,comparability,alternate_generation "
                "FROM price_generation_state WHERE ticker='COST'"
            ).fetchone()
            factor_rows = db.conn.execute(
                "SELECT date,adjustment_factor FROM price_generation_values "
                "WHERE ticker='COST' AND generation=? ORDER BY date",
                [state[0]],
            ).fetchall()
            generation_hash = db.conn.execute(
                "SELECT value_hash FROM price_generations "
                "WHERE ticker='COST' AND generation=?",
                [state[0]],
            ).fetchone()[0]
        finally:
            db.close()

        merged = pd.Series([row[1] for row in values], index=pd.to_datetime([row[0] for row in values]))
        merged_factors = pd.Series(
            [row[1] for row in factor_rows],
            index=pd.to_datetime([row[0] for row in factor_rows]),
        )
        self.assertEqual(merged.loc[dates].tolist(), old.tolist())
        self.assertEqual(merged.loc[pd.Timestamp("2024-01-08")], 146.41)
        self.assertEqual(merged_factors.loc[dates].tolist(), old_factors.tolist())
        price_scale = old.iloc[-1] / source.loc[pd.Timestamp("2024-01-05")]
        factor_scale = old_factors.iloc[-1] / source_factors.loc[pd.Timestamp("2024-01-05")]
        self.assertLess(abs(factor_scale / price_scale - 1.0), 2e-6)
        self.assertEqual(
            merged_factors.loc[pd.Timestamp("2024-01-08")],
            source_factors.iloc[-1] * price_scale,
        )
        self.assertNotEqual(
            merged_factors.loc[pd.Timestamp("2024-01-08")],
            source_factors.iloc[-1] * factor_scale,
        )
        old_returns = [round(old.iloc[i] / old.iloc[i - 1] - 1, 4) for i in range(1, len(old))]
        merged_old_returns = [
            round(merged.loc[dates[i]] / merged.loc[dates[i - 1]] - 1, 4)
            for i in range(1, len(old))
        ]
        self.assertEqual(merged_old_returns, old_returns)
        self.assertEqual(state[1:], ("comparable", None))
        self.assertTrue(state[0].startswith("yahoo:"))
        self.assertNotEqual(state[0], source_generation)
        from analyzer.price_source import _generation_id, canonical_price_hash

        self.assertEqual(
            generation_hash,
            canonical_price_hash("COST", merged, self.BASIS, state[0]),
        )
        self.assertEqual(
            state[0],
            _generation_id("COST", merged, merged_factors, self.BASIS),
        )

    def test_divergent_return_path_preserves_served_state_and_records_alternate(self):
        old_dates = pd.to_datetime(
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        )
        old = pd.Series([100.0, 110.0, 121.0, 133.1], index=old_dates)
        old_generation = self._seed_generation(
            self.canonical_path,
            "COST",
            old,
            pd.Series(0.5, index=old_dates),
        )
        source_dates = pd.to_datetime(
            ["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
        )
        source = pd.Series([220.0, 242.0, 300.0, 310.0], index=source_dates)
        source_generation = self._seed_generation(
            self.source_path,
            "COST",
            source,
            pd.Series(1.0, index=source_dates),
        )

        stats = self._merge()
        self.assertEqual(stats["price_conflict_tickers"], 1)
        self.assertEqual(stats["prices_added"], 0)
        self.assertEqual(
            refresh_prices.verify_consumption(
                self.source_path, self.canonical_path, ["COST"]
            ),
            0,
        )
        db = Database(self.canonical_path)
        try:
            db.conn.execute(
                "DELETE FROM prices WHERE ticker='COST' AND date=DATE '2024-01-04'"
            )
            db.publish_snapshot()
        finally:
            db.close()
        self.assertEqual(
            refresh_prices.verify_consumption(
                self.source_path, self.canonical_path, ["COST"]
            ),
            1,
        )
        db = Database(self.canonical_path, read_only=True)
        try:
            rows = db.conn.execute(
                "SELECT date,close FROM prices WHERE ticker='COST' ORDER BY date"
            ).fetchall()
            state = db.conn.execute(
                "SELECT served_generation,comparability,alternate_generation,reason "
                "FROM price_generation_state WHERE ticker='COST'"
            ).fetchone()
        finally:
            db.close()
        self.assertEqual([row[1] for row in rows], [100.0, 110.0, 133.1])
        self.assertEqual(state[0], old_generation)
        self.assertEqual(state[1], "comparable")
        self.assertEqual(state[2], source_generation)
        self.assertIn("price comparability unknown", state[3])

    def test_legacy_source_metadata_is_not_assumed_comparable(self):
        old_dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        old = pd.Series([100.0, 110.0, 121.0], index=old_dates)
        old_generation = self._seed_generation(
            self.canonical_path,
            "COST",
            old,
            pd.Series(0.5, index=old_dates),
        )
        source = pd.Series(
            [220.0, 242.0, 266.2],
            index=pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-05"]),
        )
        source_db = Database(self.source_path)
        try:
            source_db.upsert_prices(pd.DataFrame({"COST": source}))
        finally:
            source_db.close()

        stats = self._merge()
        self.assertEqual(stats["price_unknown_tickers"], 1)
        self.assertEqual(stats["prices_added"], 0)
        db = Database(self.canonical_path, read_only=True)
        try:
            state = db.conn.execute(
                "SELECT served_generation,comparability,alternate_generation,reason "
                "FROM price_generation_state WHERE ticker='COST'"
            ).fetchone()
        finally:
            db.close()
        self.assertEqual(state[0], old_generation)
        self.assertEqual(state[1], "comparable")
        self.assertTrue(state[2].startswith("refresh-unverified:"))
        self.assertIn("metadata is missing", state[3])

    def test_unknown_served_state_remains_unknown_on_rejected_alternate(self):
        from analyzer.price_source import _set_generation_state

        old_dates = pd.to_datetime(
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        )
        old = pd.Series([100.0, 110.0, 121.0, 133.1], index=old_dates)
        old_generation = self._seed_generation(
            self.canonical_path, "COST", old, pd.Series(0.5, index=old_dates)
        )
        db = Database(self.canonical_path)
        try:
            _set_generation_state(
                db, "COST", old_generation, "unknown", "prior-alternate", "prior finding"
            )
        finally:
            db.close()

        source_dates = pd.to_datetime(
            ["2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
        )
        source = pd.Series([220.0, 242.0, 300.0, 310.0], index=source_dates)
        source_generation = self._seed_generation(
            self.source_path, "COST", source, pd.Series(1.0, index=source_dates)
        )

        stats = self._merge()
        self.assertEqual(stats["price_unknown_tickers"], 1)
        db = Database(self.canonical_path, read_only=True)
        try:
            state = db.conn.execute(
                "SELECT served_generation,comparability,alternate_generation "
                "FROM price_generation_state WHERE ticker='COST'"
            ).fetchone()
        finally:
            db.close()
        self.assertEqual(state, (old_generation, "unknown", source_generation))

    def test_consumption_still_detects_missing_accepted_candidate_rows(self):
        canonical_path = self.tmp / "accepted-canonical.duckdb"
        source_path = self.tmp / "accepted-source.duckdb"
        old_dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
        old = pd.Series([100.0, 110.0], index=old_dates)
        old_factors = pd.Series(0.5, index=old_dates)
        source_dates = pd.to_datetime(
            ["2024-01-02", "2024-01-03", "2024-01-04"]
        )
        source = pd.Series([100.0, 110.0, 120.0], index=source_dates)
        source_factors = pd.Series(0.5, index=source_dates)
        self._seed_generation(canonical_path, "AAA", old, old_factors)
        self._seed_generation(source_path, "AAA", source, source_factors)

        refresh_prices.merge_temp_into_canonical(source_path, canonical_path, ["AAA"])
        db = Database(canonical_path)
        try:
            db.conn.execute(
                "DELETE FROM prices WHERE ticker='AAA' AND date=DATE '2024-01-04'"
            )
            db.publish_snapshot()
        finally:
            db.close()

        self.assertEqual(
            refresh_prices.verify_consumption(source_path, canonical_path, ["AAA"]),
            1,
        )


class SnapshotManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "prices.duckdb"
        self.out = self.tmp / "staged"
        self.db = Database(self.db_path)

    def tearDown(self):
        self.db.close()
        shutil.rmtree(self.tmp)

    def _seed(self, values=None):
        self._ensure_open()
        dates = _nyse_dates("2024-01-02", "2024-01-05")
        prices = pd.DataFrame(
            {
                "AAPL": values if values is not None else [100.0, 101.0, 102.0, 103.0],
                "MSFT": [200.0, 201.0, 202.0, 203.0],
            },
            index=dates,
        )
        self.db.upsert_prices(prices)

    def _ensure_open(self):
        try:
            self.db.conn.execute("SELECT 1")
        except Exception:
            self.db = Database(self.db_path)

    def _close_db(self):
        try:
            self.db.conn.execute("SELECT 1")
            self.db.close()
        except Exception:
            pass

    def _manifest(self, **kwargs):
        self._close_db()
        defaults = dict(
            start=date(2024, 1, 2),
            end=date(2024, 1, 5),
            generation="gen-test-20240105",
            out_dir=self.out,
        )
        defaults.update(kwargs)
        return snapshot_prices.build_manifest(self.db_path, **defaults)

    def test_manifest_binds_data_code_and_config_hashes(self):
        self._seed()
        manifest = self._manifest()
        self.assertEqual(len(manifest["data_hash"]), 64)
        self.assertEqual(manifest["data_hash"], manifest["value_hash"])
        self.assertEqual(len(manifest["code_hash"]), 64)
        self.assertEqual(len(manifest["config_hash"]), 64)
        self.assertEqual(manifest["generation"], "gen-test-20240105")
        self.assertEqual(manifest["window"]["end"], "2024-01-05")
        self.assertEqual(manifest["tickers"]["resolved"], 2)
        self.assertEqual(manifest["price_rows"], 8)

    def test_manifest_artifacts_written(self):
        self._seed()
        manifest = self._manifest()
        self.assertTrue((self.out / "manifest.json").is_file())
        self.assertTrue((self.out / "snapshot.json").is_file())
        self.assertTrue((self.out / "prices.parquet").is_file())
        loaded = load_snapshot(str(self.out / "snapshot.json"))
        self.assertEqual(loaded.value_hash, manifest["data_hash"])
        parquet = pd.read_parquet(self.out / "prices.parquet")
        self.assertEqual(len(parquet), 8)
        self.assertEqual(set(parquet.columns), {"ticker", "date", "close"})

    def test_snapshot_reports_missing_parquet_engine(self):
        self._seed()
        self._close_db()
        with patch.object(
            pd.DataFrame,
            "to_parquet",
            side_effect=ImportError("pyarrow is unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "pyarrow Parquet engine"):
                self._manifest()
        self.assertFalse(self.out.exists())
        retry = self._manifest()
        self.assertEqual(retry["generation"], "gen-test-20240105")
        self.assertTrue((self.out / "manifest.json").is_file())

    def test_data_hash_changes_when_prices_change(self):
        first = self._manifest()
        self._seed(values=[100.0, 101.0, 999.0, 103.0])
        second = self._manifest(
            generation="gen-test-20240105-r2", out_dir=self.tmp / "staged-r2"
        )
        self.assertNotEqual(first["data_hash"], second["data_hash"])

    def test_completed_bundle_is_immutable_and_retry_uses_new_identity(self):
        first = self._manifest()
        names = ("prices.parquet", "snapshot.json", "manifest.json")
        original = {name: (self.out / name).read_bytes() for name in names}

        self._seed(values=[100.0, 101.0, 999.0, 103.0])
        with self.assertRaisesRegex(
            FileExistsError, "fresh output directory and generation id"
        ):
            self._manifest(generation="gen-test-20240105-r2")
        self.assertEqual(
            original, {name: (self.out / name).read_bytes() for name in names}
        )

        retry = self._manifest(
            generation="gen-test-20240105-r2", out_dir=self.tmp / "staged-r2"
        )
        self.assertNotEqual(first["value_hash"], retry["value_hash"])
        self.assertEqual(
            original, {name: (self.out / name).read_bytes() for name in names}
        )

    def test_data_hash_is_deterministic(self):
        first = self._manifest(out_dir=self.tmp / "same-values-1")
        second = self._manifest(out_dir=self.tmp / "same-values-2")
        self.assertEqual(first["data_hash"], second["data_hash"])

    def test_code_hash_tracks_pipeline_code(self, monkeypatch=None):
        import scripts.snapshot_prices as mod

        self._seed()
        self.db.close()
        code_dir = self.tmp / "code"
        code_dir.mkdir()
        f1 = code_dir / "price_source.py"
        f2 = code_dir / "price_repository.py"
        f1.write_text("V1")
        f2.write_text("V1")
        original_root = mod.REPO_ROOT
        mod.REPO_ROOT = code_dir
        try:
            manifest = snapshot_prices.build_manifest(
                self.db_path,
                start=date(2024, 1, 2),
                end=date(2024, 1, 5),
                generation="g-next",
                out_dir=self.tmp / "code-changed",
                code_files=["price_source.py", "price_repository.py"],
                config_files=["pyproject.toml"],
            )
            first_hash = manifest["code_hash"]
            f1.write_text("V2")
            manifest2 = snapshot_prices.build_manifest(
                self.db_path,
                start=date(2024, 1, 2),
                end=date(2024, 1, 5),
                generation="g",
                out_dir=self.out,
                code_files=["price_source.py", "price_repository.py"],
                config_files=["pyproject.toml"],
            )
            self.assertNotEqual(first_hash, manifest2["code_hash"])
            self.assertEqual(manifest["code_files"]["price_repository.py"], hashlib.sha256(b"V1").hexdigest())
        finally:
            mod.REPO_ROOT = original_root

    def test_default_code_hash_tracks_price_index_normalization(self):
        self._seed()
        self._close_db()
        code_root = self.tmp / "repo"
        normalization_owner = "src/analyzer/price_index.py"
        self.assertIn(normalization_owner, snapshot_prices.CODE_FILES)
        for rel in snapshot_prices.CODE_FILES + snapshot_prices.CONFIG_FILES:
            path = code_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("before")

        with patch.object(snapshot_prices, "REPO_ROOT", code_root):
            first = self._manifest(out_dir=self.tmp / "normalization-v1")
            owner_path = code_root / normalization_owner
            self.assertEqual(
                first["code_files"][normalization_owner],
                hashlib.sha256(owner_path.read_bytes()).hexdigest(),
            )
            owner_path.write_text("normalization semantic change")
            second = self._manifest(
                generation="gen-test-20240105-r2",
                out_dir=self.tmp / "normalization-v2",
            )

        self.assertNotEqual(first["code_hash"], second["code_hash"])
        self.assertEqual(first["data_hash"], second["data_hash"])
        self.assertEqual(first["value_hash"], second["value_hash"])

    def test_snapshot_opens_db_read_only(self):
        self._seed()
        self._close_db()
        def _snapshot_rows():
            ro = Database(self.db_path, read_only=True)
            try:
                return ro.conn.execute(
                    "SELECT ticker, date, close FROM prices ORDER BY ticker, date"
                ).fetchdf()
            finally:
                ro.close()

        before = _snapshot_rows()
        manifest = self._manifest()
        after = _snapshot_rows()
        # The snapshot never changes price data.
        pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))
        # A read-only handle must reject writes outright.
        ro = Database(self.db_path, read_only=True)
        try:
            with self.assertRaises(Exception):
                ro.conn.execute("INSERT INTO prices VALUES ('X', DATE '2024-01-02', 1.0)")
        finally:
            ro.close()
        self.assertTrue(manifest)

    def test_snapshot_marks_stale_tickers(self):
        self._ensure_open()
        dates = _nyse_dates("2024-01-02", "2024-03-01")
        prices = pd.DataFrame(
            {
                "AAPL": [100.0 + i for i in range(len(dates))],
                "MSFT": [200.0] + [np.nan] * (len(dates) - 1),
            },
            index=dates,
        )
        self.db.upsert_prices(prices)
        manifest = self._manifest(start=date(2024, 1, 2), end=date(2024, 3, 1))
        self.assertIn("MSFT", manifest["tickers"]["stale"])
        self.assertNotIn("AAPL", manifest["tickers"]["stale"])

    def test_snapshot_rejects_non_session_end(self):
        self._seed()
        with self.assertRaises(ValueError):
            self._manifest(end=date(2024, 1, 6))  # Saturday

    def test_coverage_uses_exact_nyse_sessions(self):
        # 2024-01-15 (MLK Day) is not a session; it must not count as a gap.
        dates = _nyse_dates("2024-01-02", "2024-01-16")
        prices = pd.DataFrame(
            {"AAPL": [float(i + 1) for i in range(len(dates))]}, index=dates
        )
        self.db.upsert_prices(prices)
        self._manifest(start=date(2024, 1, 2), end=date(2024, 1, 16))
        snap = load_snapshot(str(self.out / "snapshot.json"))
        self.assertEqual(snap.coverage_by_ticker["AAPL"]["gaps"], 0)

    def test_cli_exit_codes(self):
        self._seed()
        self.db.close()
        rc = snapshot_prices.main(
            [
                "--db", str(self.db_path),
                "--start", "2024-01-02",
                "--end", "2024-01-05",
                "--generation", "gen-test-20240105",
                "--out", str(self.out),
            ]
        )
        self.assertEqual(rc, 0)
        rc_existing = snapshot_prices.main(
            [
                "--db", str(self.db_path),
                "--start", "2024-01-02",
                "--end", "2024-01-05",
                "--generation", "gen-test-20240105-retry",
                "--out", str(self.out),
            ]
        )
        self.assertEqual(rc_existing, 1)
        rc_bad = snapshot_prices.main(
            [
                "--db", str(self.db_path),
                "--start", "2024-01-02",
                "--end", "2024-01-06",
                "--generation", "gen-test-20240105",
                "--out", str(self.out / "other"),
            ]
        )
        self.assertEqual(rc_bad, 1)

class DeterminismCanaryTests(unittest.TestCase):
    """value_snapshot_sha256 must be reproducible run-to-run: the entry-price,
    price, and transaction reads all carry deterministic ORDER BYs so row order
    (and the hash over it) cannot flip between runs."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.db_path = self.tmp / "canary.duckdb"
        self.db = Database(self.db_path)

    def tearDown(self):
        try:
            self.db.conn.execute("SELECT 1")
            self.db.close()
        except Exception:
            pass
        shutil.rmtree(self.tmp)

    def _seed(self):
        # Same-ticker/same-disclosure-date ties stress the tie-breaker ORDER BY.
        rows = [
            ("doc-a", "Jane Doe", "AAPL", date(2024, 1, 3), date(2024, 1, 5),
             "Purchase", "DC", "$1,001 - $15,000", 8000.5, "stock"),
            ("doc-b", "Jane Doe", "AAPL", date(2024, 1, 3), date(2024, 1, 5),
             "Purchase", "DC", "$1,001 - $15,000", 8000.5, "stock"),
            ("doc-c", "John Doe", "MSFT", date(2024, 1, 2), date(2024, 1, 4),
             "Sale", "SP", "$50,001 - $100,000", 75000.0, "stock"),
        ]
        for doc, member, ticker, td, dd, tt, owner, amt_raw, mid, inst in rows:
            self.db.conn.execute(
                "INSERT INTO transactions (doc_id, member, ticker, transaction_date, "
                "disclosure_date, transaction_type, owner_code, amount_raw, "
                "amount_midpoint, instrument_type, source) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [doc, member, ticker, td, dd, tt, owner, amt_raw, mid, inst, "house_pdf"],
            )
        dates = _nyse_dates("2024-01-01", "2024-01-10")
        prices = pd.DataFrame(
            {
                "AAPL": [150.0 + i for i in range(len(dates))],
                "MSFT": [300.0 + i for i in range(len(dates))],
                "SPY": [400.0 + i for i in range(len(dates))],
            },
            index=dates,
        )
        self.db.upsert_prices(prices)

    def _value_snapshot(self):
        db = Database(self.db_path, read_only=True)
        try:
            all_tx = db.get_transactions_by_date_range(date(2024, 1, 1), date(2024, 1, 31))
            tickers = sorted(set(all_tx["ticker"].dropna().astype(str)) | {"SPY"})
            prices = db.get_prices(tickers, date(2024, 1, 1), date(2024, 1, 31))
            entry_prices = db.prices.get_entry_prices(tickers, date(2024, 1, 1), date(2024, 1, 31))
            return _value_snapshot_hash(all_tx, prices, entry_prices), (
                all_tx,
                prices,
                entry_prices,
            )
        finally:
            db.close()

    def test_value_snapshot_hash_identical_across_runs(self):
        self._seed()
        self.db.close()
        first_hash, first_frames = self._value_snapshot()
        second_hash, second_frames = self._value_snapshot()
        self.assertEqual(first_hash, second_hash)
        self.assertEqual(len(first_hash), 64)
        for name, first, second in zip(
            ("all_tx", "prices", "entry_prices"), first_frames, second_frames
        ):
            pd.testing.assert_frame_equal(first, second, obj=name)
        # Same-date ties must come out in id order, not insertion/scan order.
        entry = first_frames[2]
        self.assertEqual(list(entry["ticker"]), ["AAPL", "AAPL", "MSFT"])

    def test_price_snapshot_manifest_hash_identical_across_runs(self):
        self._seed()
        self.db.close()
        first = snapshot_prices.build_manifest(
            self.db_path,
            start=date(2024, 1, 2),
            end=date(2024, 1, 5),
            generation="gen-canary",
            out_dir=self.tmp / "out1",
        )
        second = snapshot_prices.build_manifest(
            self.db_path,
            start=date(2024, 1, 2),
            end=date(2024, 1, 5),
            generation="gen-canary",
            out_dir=self.tmp / "out2",
        )
        self.assertEqual(first["data_hash"], second["data_hash"])
        self.assertEqual(first["value_hash"], second["value_hash"])
        self.assertEqual(
            (self.tmp / "out1" / "prices.parquet").read_bytes(),
            (self.tmp / "out2" / "prices.parquet").read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()
