"""Regression tests for the 8 verified data-layer bug fixes.

Each test class corresponds to one numbered finding.
All tests use temp DuckDB files — never the production data/congress.duckdb.
"""

import unittest
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd

from analyzer.persistence.price_repository import nyse_sessions
from analyzer.price_source import YFinancePriceSource
from analyzer.settings import Settings

from .conftest import DatabaseTestCase


# ---------------------------------------------------------------------------
# Fix 1 – Dedup key collapses distinct trades
# ---------------------------------------------------------------------------
class TestDedupKeyFix(DatabaseTestCase):
    """Lots survive unless an exact source record and row identity proves replay.

    Economic equality without artifact identity is exposed as ambiguous rather
    than used to erase a potentially repeated lot.
    """

    def _base_tx(self, **overrides):
        row = {
            "doc_id": "D1",
            "member": "John Doe",
            "ticker": "AAPL",
            "transaction_date": date(2024, 3, 10),
            "disclosure_date": date(2024, 3, 15),
            "transaction_type": "Purchase",
            "owner_code": None,
            "amount_raw": None,
        }
        row.update(overrides)
        return row

    def test_two_lots_different_amount_raw_both_survive(self):
        df = pd.DataFrame(
            [
                self._base_tx(amount_raw="$1,001 - $15,000"),
                self._base_tx(amount_raw="$15,001 - $50,000"),
            ]
        )
        self.db.upsert_transactions(df, source="house_pdf")
        result = self.db.get_transactions(2024)
        self.assertEqual(len(result), 2, "Two distinct lots must not be collapsed")

    def test_reinserting_without_artifact_identity_remains_visible(self):
        row = self._base_tx(amount_raw="$1,001 - $15,000")
        df = pd.DataFrame([row])
        self.db.upsert_transactions(df, source="house_pdf")
        self.db.upsert_transactions(df, source="house_pdf")
        result = self.db.get_transactions(2024)
        self.assertEqual(len(result), 2)
        self.assertTrue(result["economic_duplicate_candidate"].all())

    def test_sp_vs_jt_owner_code_both_survive(self):
        """SP-owned and JT-owned trades on the same day must be kept separate."""
        df = pd.DataFrame(
            [
                self._base_tx(owner_code="SP", amount_raw="$1,001 - $15,000"),
                self._base_tx(owner_code="J", amount_raw="$1,001 - $15,000"),
            ]
        )
        self.db.upsert_transactions(df, source="house_pdf")
        result = self.db.get_transactions(2024)
        self.assertEqual(len(result), 2, "SP and JT trades must not collapse")

    def test_null_amount_raw_normalised_to_empty_string(self):
        """NULL amount_raw must be stored as '' so re-parses can still dedupe."""
        df = pd.DataFrame([self._base_tx(amount_raw=None)])
        self.db.upsert_transactions(df, source="house_pdf")
        raw = self.db.conn.execute(
            "SELECT amount_raw FROM transactions WHERE ticker='AAPL'"
        ).fetchone()[0]
        self.assertEqual(raw, "", "NULL amount_raw must be normalised to ''")


# ---------------------------------------------------------------------------
# Fix 3 – Entry price join misses when price is cached under raw ticker
# ---------------------------------------------------------------------------
class TestEntryPriceRawTickerFallback(DatabaseTestCase):
    """BRK.B transaction + BRK.B prices → non-empty entry price.

    TickerResolver maps BRK.B → BRK-B, but YFinance stores prices under 'BRK.B'.
    The ASOF join must fall back to the raw ticker when the resolved one has no row.
    """

    def test_brk_b_raw_ticker_price_lookup(self):
        # Insert prices under the RAW symbol 'BRK.B'
        dates = pd.bdate_range("2024-01-01", "2024-01-05")
        prices = pd.DataFrame(
            {"BRK.B": [350.0 + i for i in range(len(dates))]}, index=dates
        )
        self.db.upsert_prices(prices)

        # Insert transaction with raw ticker 'BRK.B'
        tx = pd.DataFrame(
            [
                {
                    "doc_id": "brk-test",
                    "member": "Pelosi",
                    "ticker": "BRK.B",
                    "transaction_date": date(2024, 1, 3),
                    "disclosure_date": date(2024, 1, 3),
                    "transaction_type": "Purchase",
                }
            ]
        )
        self.db.upsert_transactions(tx, source="house_pdf")

        result = self.db.prices.get_entry_prices(["BRK.B"], date(2024, 1, 1), date(2024, 1, 5))
        self.assertFalse(
            result.empty, "Entry price must be found via raw ticker fallback"
        )
        self.assertIsNotNone(result.iloc[0]["entry_price"])
        self.assertGreater(result.iloc[0]["entry_price"], 0)

    def test_standard_ticker_unaffected(self):
        """Non-remapped tickers (AAPL) still return correct price."""
        dates = pd.bdate_range("2024-01-01", "2024-01-05")
        prices = pd.DataFrame(
            {"AAPL": [180.0 + i for i in range(len(dates))]}, index=dates
        )
        self.db.upsert_prices(prices)

        tx = pd.DataFrame(
            [
                {
                    "doc_id": "aapl-test",
                    "member": "Smith",
                    "ticker": "AAPL",
                    "transaction_date": date(2024, 1, 2),
                    "disclosure_date": date(2024, 1, 2),
                    "transaction_type": "Purchase",
                }
            ]
        )
        self.db.upsert_transactions(tx, source="house_pdf")

        result = self.db.prices.get_entry_prices(["AAPL"], date(2024, 1, 1), date(2024, 1, 5))
        self.assertFalse(result.empty)
        # Executable entry is next NYSE session: Jan2->Jan3 = 182.0.
        self.assertAlmostEqual(result.iloc[0]["entry_price"], 182.0)


# ---------------------------------------------------------------------------
# Fix 4 – Price cache completeness (per-ticker gaps)
# ---------------------------------------------------------------------------
class TestMissingPriceDataPerTicker(DatabaseTestCase):
    def test_ticker_with_gap_appears_in_missing_tickers(self):
        """Ticker missing some dates must appear in missing_tickers, not just missing_dates."""
        # AAPL has Jan 1-2, MSFT has all dates Jan 1-5
        aapl_dates = pd.bdate_range("2024-01-01", "2024-01-02")
        msft_dates = pd.bdate_range("2024-01-01", "2024-01-05")
        self.db.upsert_prices(
            pd.DataFrame({"AAPL": range(len(aapl_dates))}, index=aapl_dates)
        )
        self.db.upsert_prices(
            pd.DataFrame({"MSFT": range(len(msft_dates))}, index=msft_dates)
        )

        missing_tickers, missing_dates = self.db.get_missing_price_data(
            ["AAPL", "MSFT"], date(2024, 1, 1), date(2024, 1, 5)
        )
        self.assertIn(
            "AAPL",
            missing_tickers,
            "AAPL has a per-ticker gap and must appear in missing_tickers",
        )
        self.assertNotIn(
            "MSFT",
            missing_tickers,
            "MSFT has complete coverage and must not appear in missing_tickers",
        )
        self.assertTrue(len(missing_dates) > 0)

    def test_both_tickers_complete_returns_empty(self):
        """No gaps → both lists empty."""
        dates = pd.bdate_range("2024-01-01", "2024-01-05")
        self.db.upsert_prices(
            pd.DataFrame(
                {"AAPL": range(len(dates)), "MSFT": range(len(dates))}, index=dates
            )
        )
        missing_tickers, missing_dates = self.db.get_missing_price_data(
            ["AAPL", "MSFT"], date(2024, 1, 1), date(2024, 1, 5)
        )
        self.assertEqual(missing_tickers, [])
        self.assertEqual(len(missing_dates), 0)

    def test_complete_ticker_not_in_missing_when_sibling_has_gap(self):
        """MSFT complete → must NOT be in missing_tickers even when AAPL has gaps."""
        aapl_dates = pd.bdate_range("2024-01-01", "2024-01-01")  # only 1 day
        msft_dates = pd.bdate_range("2024-01-01", "2024-01-05")  # all days
        self.db.upsert_prices(pd.DataFrame({"AAPL": [100.0]}, index=aapl_dates))
        self.db.upsert_prices(
            pd.DataFrame({"MSFT": range(len(msft_dates))}, index=msft_dates)
        )

        missing_tickers, _ = self.db.get_missing_price_data(
            ["AAPL", "MSFT"], date(2024, 1, 1), date(2024, 1, 5)
        )
        self.assertNotIn("MSFT", missing_tickers)


# ---------------------------------------------------------------------------
# Fix 5 – Continuation rows lose amount/owner
# ---------------------------------------------------------------------------
class TestContinuationRowAmountOwner(unittest.TestCase):
    def test_amount_from_next_row_in_continuation(self):
        """Amount lives in next_row when asset name spans two rows."""
        from analyzer.parsing.rows import parse_pdf_table

        table = [
            ["Asset Name", "Owner", "Transaction Type", "Transaction Date", "Amount"],
            # Row 1: asset name is split — no ticker here
            ["Apple Inc. Common", None, None, None, None],
            # Row 2: completion of asset + transaction data including amount
            ["Stock (AAPL)", "Self", "P", "03/10/2024", "$1,001 - $15,000"],
        ]
        txs = parse_pdf_table(table)
        self.assertEqual(len(txs), 1)
        tx = txs[0]
        self.assertEqual(tx["ticker"], "AAPL")
        # Fix 5: amount must now come from next_row
        self.assertEqual(
            tx["amount_raw"],
            "$1,001 - $15,000",
            "amount_raw must be populated from the continuation row",
        )
        self.assertIsNotNone(
            tx["amount_midpoint"],
            "amount_midpoint must be parsed from continuation row amount",
        )

    def test_non_continuation_row_amount_unaffected(self):
        """Normal (non-continuation) rows still extract amount from the same row."""
        from analyzer.parsing.rows import parse_pdf_table

        table = [
            ["Asset Name", "Transaction Type", "Transaction Date", "Amount"],
            ["Apple Inc. (AAPL)", "P", "03/10/2024", "$50,001 - $100,000"],
        ]
        txs = parse_pdf_table(table)
        self.assertEqual(len(txs), 1)
        self.assertAlmostEqual(txs[0]["amount_midpoint"], 75000.5)


# ---------------------------------------------------------------------------
# Fix 7 – Member name splits → canonical key
# ---------------------------------------------------------------------------
class TestCanonicalMemberKey(unittest.TestCase):
    def test_mccaul_variants_map_to_same_key(self):
        from analyzer.member_names import canonical_member_key

        k1 = canonical_member_key("MICHAEL T. MCCAUL")
        k2 = canonical_member_key("MICHAEL MCCAUL")
        k3 = canonical_member_key("Michael T. McCaul")
        self.assertNotEqual(k1, k2)
        self.assertEqual(k1, k3)

    def test_harshbarger_variants_map_to_same_key(self):
        from analyzer.member_names import canonical_member_key

        k1 = canonical_member_key("Diana Harshbarger")
        k2 = canonical_member_key("Diana Lynn Harshbarger")
        self.assertNotEqual(k1, k2)

    def test_two_different_members_do_not_collide(self):
        from analyzer.member_names import canonical_member_key

        k1 = canonical_member_key("Michael McCaul")
        k2 = canonical_member_key("Nancy Pelosi")
        self.assertNotEqual(k1, k2, "Different members must not share a canonical key")

    def test_honorifics_stripped(self):
        from analyzer.member_names import canonical_member_key

        self.assertEqual(canonical_member_key("Dr. John Smith"), "JOHN SMITH")
        self.assertEqual(canonical_member_key("John Smith Jr."), "JOHN SMITH")
        self.assertEqual(canonical_member_key("John Smith III"), "JOHN SMITH")
        self.assertEqual(canonical_member_key("Hon. John Smith"), "JOHN SMITH")

    def test_empty_name_returns_empty(self):
        from analyzer.member_names import canonical_member_key

        self.assertEqual(canonical_member_key(""), "")
        self.assertEqual(canonical_member_key(None), "")

    def test_single_name_token_returned_as_is(self):
        from analyzer.member_names import canonical_member_key

        self.assertEqual(canonical_member_key("PELOSI"), "PELOSI")

    def test_canonical_key_is_uppercase(self):
        from analyzer.member_names import canonical_member_key

        key = canonical_member_key("john doe")
        self.assertEqual(key, key.upper())

    def test_credential_suffixes_stripped(self):
        from analyzer.member_names import canonical_member_key

        # One person (Rep. Neal Dunn) filed under credentialed + plain variants.
        self.assertEqual(canonical_member_key("Neal Patrick Dunn MD, FACS"), "NEAL PATRICK DUNN")
        self.assertEqual(canonical_member_key("Neal Patrick Dunn, MD, FACS"), "NEAL PATRICK DUNN")
        self.assertEqual(canonical_member_key("Neal Patrick MD, Facs Dunn"), "NEAL PATRICK DUNN")
        self.assertEqual(canonical_member_key("Neal P. Dunn"), "NEAL P DUNN")
        # Guards: leading initials used as first names and surnames that merely
        # contain credential letters as substrings must survive.
        self.assertEqual(canonical_member_key("JD Vance"), "JD VANCE")
        self.assertEqual(canonical_member_key("John Moody"), "JOHN MOODY")


# ---------------------------------------------------------------------------
# Fix 8 – Negative lag (transaction_date > disclosure_date)
# ---------------------------------------------------------------------------
class TestNegativeLagFilter(DatabaseTestCase):
    def _insert_negative_lag_tx(self):
        """Insert one valid + one impossible (tx_date > disclosure_date) row."""
        df = pd.DataFrame(
            [
                {
                    "doc_id": "good",
                    "member": "Alice",
                    "ticker": "AAPL",
                    "transaction_date": date(2024, 1, 10),
                    "disclosure_date": date(2024, 1, 15),
                    "transaction_type": "Purchase",
                },
                {
                    "doc_id": "bad",
                    "member": "Bob",
                    "ticker": "MSFT",
                    # OCR date swap: tx_date is AFTER disclosure_date
                    "transaction_date": date(2024, 3, 15),
                    "disclosure_date": date(2024, 1, 15),
                    "transaction_type": "Purchase",
                },
            ]
        )
        self.db.upsert_transactions(df, source="house_pdf")

    def test_get_transactions_excludes_negative_lag(self):
        self._insert_negative_lag_tx()
        result = self.db.get_transactions(2024)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["ticker"], "AAPL")

    def test_get_transactions_by_date_range_excludes_negative_lag(self):
        self._insert_negative_lag_tx()
        result = self.db.get_transactions_by_date_range(
            date(2024, 1, 1), date(2024, 12, 31)
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["ticker"], "AAPL")

    def test_row_with_null_transaction_date_not_excluded(self):
        """Rows with NULL transaction_date must not be filtered out."""
        df = pd.DataFrame(
            [
                {
                    "doc_id": "null-date",
                    "member": "Carol",
                    "ticker": "GOOG",
                    "transaction_date": None,
                    "disclosure_date": date(2024, 6, 1),
                    "transaction_type": "Purchase",
                }
            ]
        )
        self.db.upsert_transactions(df, source="house_pdf")
        result = self.db.get_transactions(2024)
        self.assertEqual(len(result), 1)

    def test_valid_row_where_dates_equal_not_excluded(self):
        """transaction_date == disclosure_date is valid and must be kept."""
        df = pd.DataFrame(
            [
                {
                    "doc_id": "same-date",
                    "member": "Dave",
                    "ticker": "TSLA",
                    "transaction_date": date(2024, 5, 1),
                    "disclosure_date": date(2024, 5, 1),
                    "transaction_type": "Sale",
                }
            ]
        )
        self.db.upsert_transactions(df, source="house_pdf")
        result = self.db.get_transactions(2024)
        self.assertEqual(len(result), 1)


if __name__ == "__main__":
    unittest.main()


class TestPriceAcquisitionCorrectness(DatabaseTestCase):
    def test_requested_end_is_inclusive_and_one_symbol_frame_is_supported(self):
        source = YFinancePriceSource(Settings(), db=self.db)
        captured = {}
        columns = pd.MultiIndex.from_product([["Close", "Adj Close"], ["SPY"]])
        response = pd.DataFrame(
            [[400.0, 400.0], [401.0, 401.0]],
            index=pd.DatetimeIndex(["2025-01-02", "2025-01-03"]),
            columns=columns,
        )

        def download(symbols, start, end, **kwargs):
            captured["symbols"] = symbols
            captured["end"] = pd.Timestamp(end)
            return response

        with patch("analyzer.price_source.yf.download", side_effect=download):
            result = source.get_prices(
                ["NOT_VALID"], date(2025, 1, 2), date(2025, 1, 3)
            )

        self.assertEqual(captured["symbols"], ["SPY"])
        self.assertEqual(captured["end"], pd.Timestamp("2025-01-04"))
        self.assertEqual(result.index.max(), pd.Timestamp("2025-01-03"))
        self.assertEqual(result.loc[pd.Timestamp("2025-01-03"), "SPY"], 401.0)

    def test_rename_alias_materializes_historical_symbol_from_provider_series(self):
        # Yahoo retains the full FB/META history under META only. Fetch one
        # provider series, then expose it under both market-symbol aliases so
        # disclosure-time resolution can select FB before the rename and META
        # afterward without pretending the provider still serves FB.
        source = YFinancePriceSource(Settings(), db=self.db)
        captured = {}
        columns = pd.MultiIndex.from_product([["Close", "Adj Close"], ["META", "SPY"]])
        response = pd.DataFrame(
            [[200.0, 400.0, 200.0, 400.0], [201.0, 401.0, 201.0, 401.0]],
            index=pd.DatetimeIndex(["2022-05-02", "2022-05-03"]),
            columns=columns,
        )

        def download(symbols, start, end, **kwargs):
            captured["symbols"] = list(symbols)
            return response

        with patch("analyzer.price_source.yf.download", side_effect=download):
            result = source.get_prices(["FB"], date(2022, 5, 1), date(2022, 5, 3))

        self.assertNotIn("FB", captured["symbols"])
        self.assertIn("META", captured["symbols"])
        self.assertIn("FB", result.columns)
        self.assertIn("META", result.columns)
        self.assertIn("SPY", result.columns)
        pd.testing.assert_series_equal(
            result["FB"], result["META"], check_names=False
        )

    def test_repository_quarantines_nonfinite_and_nonpositive_prices(self):
        dates = pd.DatetimeIndex(["2025-01-02", "2025-01-03", "2025-01-06"])
        self.db.upsert_prices(
            pd.DataFrame({"AAPL": [100.0, -1.0, np.inf]}, index=dates)
        )

        result = self.db.get_prices(
            ["AAPL"], date(2025, 1, 2), date(2025, 1, 6)
        )
        missing_tickers, missing_dates = self.db.get_missing_price_data(
            ["AAPL"], date(2025, 1, 2), date(2025, 1, 6)
        )

        self.assertEqual(result["AAPL"].dropna().tolist(), [100.0])
        self.assertEqual(missing_tickers, ["AAPL"])
        self.assertEqual(
            [d.date() for d in missing_dates],
            [date(2025, 1, 3), date(2025, 1, 6)],
        )

        self.db.upsert_transactions(
            pd.DataFrame(
                {
                    "doc_id": ["bad-price"],
                    "member": ["Alice"],
                    "ticker": ["BAD"],
                    "transaction_date": [date(2025, 1, 2)],
                    "disclosure_date": [date(2025, 1, 2)],
                    "transaction_type": ["Purchase"],
                }
            ),
            source="house_pdf",
        )
        self.db.conn.execute(
            "INSERT INTO prices VALUES ('BAD', DATE '2025-01-02', -10.0)"
        )
        entries = self.db.prices.get_entry_prices(
            ["BAD"], date(2025, 1, 2), date(2025, 1, 2)
        )
        self.assertTrue(entries.empty)

    def test_bush_market_closure_is_not_reported_missing(self):
        dates = pd.DatetimeIndex(["2018-12-04", "2018-12-06"])
        self.db.upsert_prices(pd.DataFrame({"SPY": [275.0, 276.0]}, index=dates))

        missing_tickers, missing_dates = self.db.get_missing_price_data(
            ["SPY"], date(2018, 12, 4), date(2018, 12, 6)
        )

        self.assertEqual(missing_tickers, [])
        self.assertEqual(missing_dates, [])

    def test_carter_market_closure_is_not_reported_missing(self):
        dates = pd.DatetimeIndex(["2025-01-08", "2025-01-10"])
        self.db.upsert_prices(pd.DataFrame({"SPY": [500.0, 501.0]}, index=dates))

        missing_tickers, missing_dates = self.db.get_missing_price_data(
            ["SPY"], date(2025, 1, 8), date(2025, 1, 10)
        )

        self.assertEqual(missing_tickers, [])
        self.assertEqual(missing_dates, [])


    def test_new_year_2022_does_not_close_2021_12_31(self):
        sessions = nyse_sessions(date(2021, 12, 31), date(2022, 1, 3))

        self.assertEqual(
            [session.date() for session in sessions],
            [date(2021, 12, 31), date(2022, 1, 3)],
        )
