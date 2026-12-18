"""End-product freshness checks: the surface the 2026-10-18 cron incident
showed was measured nowhere (writers exited 0 while canonical starved)."""

import duckdb
from datetime import date, datetime, timedelta
from types import SimpleNamespace

from unittest import TestCase

from analyzer.freshness import (
    end_to_end_checks,
    monitoring_checks,
    price_freshness,
    house_ingestion_freshness,
)
from analyzer.persistence.price_repository import PRICE_BASIS, previous_nyse_session

from .conftest import seed_price


def _fresh_session() -> date:
    return previous_nyse_session(date.today() - timedelta(days=1)).date()


def _conn_with_prices(max_date) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    if max_date is not None:
        seed_price(con, "AAPL", max_date)
    return con


def _add_frozen_ticker(con, ticker: str, served_day: date, alt_day: date) -> None:
    seed_price(con, ticker, served_day)
    con.execute(
        "INSERT INTO price_generations(ticker, generation, basis, value_hash) "
        "VALUES (?, 'alt', ?, 'h')",
        [ticker, PRICE_BASIS],
    )
    con.execute(
        "INSERT INTO price_generation_values "
        "(ticker, generation, date, close, adjustment_factor, basis) "
        "VALUES (?, 'alt', ?, 2.0, 1.0, ?)",
        [ticker, alt_day, PRICE_BASIS],
    )
    con.execute(
        "UPDATE price_generation_state SET alternate_generation = 'alt' WHERE ticker = ?",
        [ticker],
    )


class PriceFreshnessTest(TestCase):
    def test_future_prices_do_not_pass_as_fresh(self):
        con = _conn_with_prices(date(2027, 1, 4))
        try:
            self.assertFalse(price_freshness(con, date(2026, 11, 17)).ok)
        finally:
            con.close()

    def test_same_day_prices_on_trading_day_fail_as_incomplete_session(self):
        # 2026-12-17 is a Thursday trading day; expected is 2026-12-16 so same-day
        # bars (which may lack retroactive ex-dividend Adj Close updates) fail.
        con = _conn_with_prices(date(2026, 12, 17))
        try:
            self.assertFalse(price_freshness(con, date(2026, 12, 17)).ok)
        finally:
            con.close()

    def test_good_friday_does_not_consume_session_allowance(self):
        con = _conn_with_prices(date(2024, 3, 28))
        try:
            check = price_freshness(con, today=date(2024, 4, 2), max_lag=1)
            self.assertTrue(check.ok, check.detail)
            self.assertIn("(1 sessions back, limit 1)", check.detail)
            self.assertFalse(price_freshness(con, today=date(2024, 4, 3), max_lag=1).ok)
        finally:
            con.close()

    def test_current_prices_pass(self):
        con = _conn_with_prices(_fresh_session())
        check = price_freshness(con, date.today())
        self.assertTrue(check.ok, check.detail)
        self.assertIn("0/1 comparable stale", check.detail)

    def test_stale_prices_fail(self):
        con = _conn_with_prices(_fresh_session() - timedelta(days=30))
        check = price_freshness(con, date.today())
        self.assertFalse(check.ok)
        self.assertIn("sessions back", check.detail)

    def test_empty_prices_fail_closed(self):
        con = _conn_with_prices(None)
        self.assertFalse(price_freshness(con, date.today()).ok)

    def test_frozen_comparable_tickers_behind_fresh_alternate_fail_over_10_percent(self):
        today = date(2026, 11, 17)
        fresh = previous_nyse_session(today - timedelta(days=1)).date()
        stale = fresh - timedelta(days=45)
        con = _conn_with_prices(fresh)
        try:
            _add_frozen_ticker(con, "OTIS", stale, fresh)
            _add_frozen_ticker(con, "LLY", stale, fresh)
            check = price_freshness(con, today)
            self.assertFalse(check.ok, check.detail)
            self.assertIn("2/3 comparable stale", check.detail)
            self.assertIn("2/3 active frozen behind alternate", check.detail)
        finally:
            con.close()

    def test_frozen_fraction_within_10_percent_passes_and_reports_counts(self):
        today = date(2026, 11, 17)
        fresh = previous_nyse_session(today - timedelta(days=1)).date()
        stale = fresh - timedelta(days=45)
        con = duckdb.connect(":memory:")
        try:
            for idx in range(10):
                seed_price(con, f"T{idx}", fresh)
            _add_frozen_ticker(con, "OTIS", stale, fresh)
            check = price_freshness(con, today)
            self.assertTrue(check.ok, check.detail)
            self.assertIn("1/11 comparable stale", check.detail)
            self.assertIn("1/11 active frozen behind alternate", check.detail)
        finally:
            con.close()

    def test_delisted_stale_tickers_without_fresh_alternate_do_not_fail(self):
        today = date(2026, 11, 17)
        fresh = previous_nyse_session(today - timedelta(days=1)).date()
        delisted = date(2022, 6, 1)
        con = _conn_with_prices(fresh)
        try:
            for ticker in ("OLD1", "OLD2", "OLD3", "OLD4"):
                seed_price(con, ticker, delisted)
            check = price_freshness(con, today)
            self.assertTrue(check.ok, check.detail)
            self.assertIn("4/5 comparable stale", check.detail)
            self.assertIn("0/1 active frozen behind alternate", check.detail)
        finally:
            con.close()


class EndToEndChecksTest(TestCase):
    def test_house_timestamp_normalizes_to_date_and_future_fails(self):
        class Connection:
            newest = datetime(2026, 11, 16)

            def execute(self, _query):
                return SimpleNamespace(fetchone=lambda: (self.newest,))

        conn = Connection()
        self.assertTrue(house_ingestion_freshness(conn, date(2026, 11, 17)).ok)
        conn.newest = datetime(2026, 11, 17)
        self.assertTrue(house_ingestion_freshness(conn, date(2026, 11, 17)).ok)
        conn.newest = datetime(2026, 11, 18)
        self.assertFalse(house_ingestion_freshness(conn, date(2026, 11, 17)).ok)

    def test_never_raises_on_unexpected_schema(self):
        con = duckdb.connect(":memory:")  # no tables at all
        checks = end_to_end_checks(con, date.today())
        self.assertEqual(["prices.freshness"], [c.name for c in checks])
        self.assertTrue(all(not c.ok for c in checks))
        self.assertTrue(all("unavailable" in c.detail or c.detail for c in checks))

    def test_fed_pipeline_passes_every_check(self):
        con = duckdb.connect(":memory:")
        seed_price(con, "AAPL", _fresh_session())
        checks = {c.name: c for c in end_to_end_checks(con, date.today())}
        self.assertTrue(all(c.ok for c in checks.values()), dict(checks))
        self.assertNotIn("dividends.populated", checks)
