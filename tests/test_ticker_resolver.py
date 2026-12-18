import unittest
from datetime import date

import pandas as pd

from analyzer.ticker_resolver import TickerResolver


class TestTickerResolver(unittest.TestCase):
    def setUp(self):
        self.resolver = TickerResolver()

    def test_class_share_canaries(self):
        expected = {
            "BRK": "BRK-B",
            "BRKB": "BRK-B",
            "BRK.B": "BRK-B",
            "BRK.A": "BRK-A",
            "BF.B": "BF-B",
            "BF.A": "BF-A",
        }
        for raw, symbol in expected.items():
            with self.subTest(raw=raw):
                result = self.resolver.resolve(raw)
                self.assertEqual(result.price_symbol, symbol)
                self.assertEqual(result.status, "class_share")
                self.assertEqual(result.confidence, 1.0)

    def test_alias_requires_trade_date(self):
        result = self.resolver.resolve("FB")
        self.assertEqual(result.price_symbol, "FB")
        self.assertEqual(result.status, "unverified")
        self.assertFalse(self.resolver.is_strategy_eligible("FB"))

    def test_nat_reference_date_is_treated_as_missing(self):
        for ticker, expected_status in (
            ("FB", "unverified"),
            ("ATVI", "date_required"),
            ("SPCX", "date_required"),
        ):
            with self.subTest(ticker=ticker):
                result = self.resolver.resolve(ticker, pd.NaT)
                self.assertEqual(result.status, expected_status)

    def test_fb_uses_contemporaneous_symbol(self):
        before = self.resolver.resolve("FB", date(2022, 6, 8))
        after = self.resolver.resolve("FB", date(2022, 6, 9))
        self.assertEqual((before.price_symbol, before.status), ("FB", "pre_rename"))
        self.assertEqual((after.price_symbol, after.status), ("META", "renamed"))

    def test_sq_uses_ticker_change_date(self):
        before = self.resolver.resolve("SQ", date(2025, 1, 20))
        after = self.resolver.resolve("SQ", date(2025, 1, 21))
        self.assertEqual(before.price_symbol, "SQ")
        self.assertEqual(after.price_symbol, "XYZ")

    def test_bll_uses_ticker_change_date(self):
        before = self.resolver.resolve("BLL", date(2022, 10, 31))
        after = self.resolver.resolve("BLL", date(2022, 11, 1))
        self.assertEqual(before.price_symbol, "BLL")
        self.assertEqual(after.price_symbol, "BALL")

    def test_bk_uses_ticker_change_date(self):
        before = self.resolver.resolve("BK", date(2026, 4, 9))
        after = self.resolver.resolve("BK", date(2026, 4, 10))
        self.assertEqual((before.price_symbol, before.status), ("BK", "pre_rename"))
        self.assertEqual((after.price_symbol, after.status), ("BNY", "renamed"))

    def test_tcbi_uses_ticker_change_date(self):
        before = self.resolver.resolve("TCBI", date(2026, 11, 8))
        on_effective_date = self.resolver.resolve("TCBI", date(2026, 11, 9))

        self.assertEqual((before.price_symbol, before.status), ("TCBI", "pre_rename"))
        self.assertEqual(
            (on_effective_date.price_symbol, on_effective_date.status),
            ("TXCP", "renamed"),
        )

    def test_unknown_symbol_is_not_claimed_verified(self):
        for ticker in ("AAPL", "ZZZZZ"):
            result = self.resolver.resolve(ticker)
            self.assertEqual(result.price_symbol, ticker)
            self.assertEqual(result.status, "unverified")
            self.assertEqual(result.confidence, 0.0)

    def test_reused_spcx_symbol_is_listing_date_aware(self):
        missing = self.resolver.resolve("SPCX")
        before = self.resolver.resolve("SPCX", date(2026, 6, 11))
        listed = self.resolver.resolve("SPCX", date(2026, 6, 12))

        self.assertEqual(missing.status, "date_required")
        self.assertEqual(before.status, "pre_listing")
        self.assertEqual(listed.status, "listed_from_date")
        self.assertFalse(self.resolver.is_strategy_eligible("SPCX"))
        self.assertFalse(self.resolver.is_strategy_eligible("SPCX", date(2026, 6, 11)))
        self.assertTrue(self.resolver.is_strategy_eligible("SPCX", date(2026, 6, 12)))

    def test_acquisition_is_date_aware_and_never_maps_acquirer(self):
        missing_date = self.resolver.resolve("ATVI")
        before = self.resolver.resolve("ATVI", date(2023, 10, 12))
        after = self.resolver.resolve("ATVI", date(2023, 10, 14))
        self.assertEqual(missing_date.status, "date_required")
        self.assertEqual(before.status, "pre_acquisition")
        self.assertEqual(after.status, "acquired")
        self.assertEqual(
            {missing_date.price_symbol, before.price_symbol, after.price_symbol},
            {"ATVI"},
        )
        self.assertFalse(self.resolver.is_strategy_eligible("ATVI", date(2023, 10, 14)))

    def test_unverified_syntax_is_never_strategy_eligible(self):
        for ticker in ("AAPL", "NOTREAL", "VFINX"):
            with self.subTest(ticker=ticker):
                self.assertEqual(self.resolver.resolve(ticker).status, "unverified")
                self.assertFalse(self.resolver.is_strategy_eligible(ticker))

    def test_valid_symbols_are_not_hard_quarantined(self):
        for ticker in ("TECH", "UNIT", "WEST"):
            with self.subTest(ticker=ticker):
                self.assertEqual(self.resolver.resolve(ticker).status, "unverified")

    def test_unified_rename_map_dates_and_shared_issuer_map(self):
        from analyzer.issuer_resolution import RENAMES

        self.assertIs(RENAMES, TickerResolver.RENAME_MAP)
        cases = [
            ("ANTM", "ELV", date(2022, 6, 27), date(2022, 6, 28)),
            ("MMC", "MRSH", date(2026, 1, 13), date(2026, 1, 14)),
            ("WLTW", "WTW", date(2022, 1, 9), date(2022, 1, 10)),
            ("CNHI", "CNH", date(2024, 5, 19), date(2024, 5, 20)),
            ("ABC", "COR", date(2023, 8, 29), date(2023, 8, 30)),
        ]
        for old, new, before_day, on_day in cases:
            with self.subTest(old=old, new=new):
                before = self.resolver.resolve(old, before_day)
                after = self.resolver.resolve(old, on_day)
                self.assertEqual((before.price_symbol, before.status), (old, "pre_rename"))
                self.assertEqual((after.price_symbol, after.status), (new, "renamed"))

    def test_real_pdf_pseudo_canaries_are_quarantined(self):
        # 20034095/20034670: ALLI was stale parse text for ARLP.
        # 20030630: MATT was a Matthews International mutual fund, not Mattel.
        for ticker in ("ALLI", "MATT", "THE", "NORT", "SOUT", "MICH", "WISC", "MARY", "CITI", "BANK", "BERK", "KING", "TIPS"):
            with self.subTest(ticker=ticker):
                result = self.resolver.resolve(ticker)
                self.assertEqual(result.price_symbol, ticker)
                self.assertEqual(result.status, "quarantined")
                self.assertFalse(
                    self.resolver.is_strategy_eligible(ticker, date(2025, 1, 1))
                )

    def test_real_listed_contextual_tokens_quarantine_only_on_parser_artifacts(self):
        for ticker in ("DEL", "SP", "EAST", "FUND", "AMER", "LAKE", "NEW", "PORT"):
            with self.subTest(bare=ticker):
                self.assertEqual(self.resolver.resolve(ticker).status, "unverified")
        self.assertEqual(
            self.resolver.resolve("DEL", asset_description="Deltic Timber Corporation (DEL)").status,
            "unverified",
        )
        self.assertEqual(
            self.resolver.resolve("DEL", asset_description="A.O. SMITH CORP (DEL) CMN").status,
            "quarantined",
        )
        self.assertEqual(
            self.resolver.resolve("SP", asset_description="SP Plus Corporation (SP)").status,
            "unverified",
        )
        self.assertEqual(
            self.resolver.resolve("SP", asset_description="SP").status,
            "quarantined",
        )
        self.assertEqual(
            self.resolver.resolve("NEW", asset_description="MUNI BOND FILING STATUS: New").status,
            "quarantined",
        )

    def test_verified_roblox_parser_artifact(self):
        result = self.resolver.resolve("ROBL")
        self.assertEqual(result.price_symbol, "RBLX")
        self.assertEqual(result.status, "pseudo_ticker")

    def test_get_yfinance_tickers_deduplicates_without_temporal_guess(self):
        tickers = self.resolver.get_yfinance_tickers(["BRK.B", "BRK.B", "AAPL", "FB"])
        self.assertEqual(tickers, ["AAPL", "BRK-B", "FB"])

    def test_case_insensitive(self):
        self.assertEqual(self.resolver.resolve("brk.b").price_symbol, "BRK-B")

    def test_resolution_notes_provide_context(self):
        resolution = self.resolver.resolve("BRK.B")
        self.assertIn("BRK.B", resolution.notes)
        self.assertIn("BRK-B", resolution.notes)


if __name__ == "__main__":
    unittest.main()
