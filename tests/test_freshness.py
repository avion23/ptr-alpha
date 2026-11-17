"""End-product freshness checks: the surface the 2026-10-18 cron incident
showed was measured nowhere (writers exited 0 while canonical starved)."""

import duckdb
from datetime import date, datetime, timedelta
from types import SimpleNamespace

from unittest import TestCase

from analyzer.freshness import (
    end_to_end_checks,
    dividends_populated,
    monitoring_checks,
    price_freshness,
    house_ingestion_freshness,
)
from analyzer.persistence.price_repository import previous_nyse_session

from .conftest import seed_price


def _fresh_session() -> date:
    return previous_nyse_session(date.today() - timedelta(days=1)).date()


def _conn_with_prices(max_date) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    if max_date is not None:
        seed_price(con, "AAPL", max_date)
    return con


class PriceFreshnessTest(TestCase):
    def test_future_prices_do_not_pass_as_fresh(self):
        con = _conn_with_prices(date(2027, 1, 4))
        try:
            self.assertFalse(price_freshness(con, date(2026, 11, 17)).ok)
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

    def test_stale_prices_fail(self):
        con = _conn_with_prices(_fresh_session() - timedelta(days=30))
        check = price_freshness(con, date.today())
        self.assertFalse(check.ok)
        self.assertIn("sessions back", check.detail)

    def test_empty_prices_fail_closed(self):
        con = _conn_with_prices(None)
        self.assertFalse(price_freshness(con, date.today()).ok)


class DividendsPopulatedTest(TestCase):
    def test_zero_rows_fail(self):
        con = duckdb.connect(":memory:")
        con.execute(
            "CREATE TABLE dividends (ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)"
        )
        check = dividends_populated(con)
        self.assertFalse(check.ok)
        self.assertEqual("dividends rows: 0", check.detail)

    def test_populated_pass(self):
        con = duckdb.connect(":memory:")
        con.execute(
            "CREATE TABLE dividends (ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)"
        )
        con.execute("INSERT INTO dividends VALUES ('AAPL', '2026-10-01', 0.5)")
        self.assertTrue(dividends_populated(con).ok)

    def test_old_population_does_not_prove_current_coverage(self):
        con = duckdb.connect(":memory:")
        con.execute(
            "CREATE TABLE dividends (ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)"
        )
        con.execute("INSERT INTO dividends VALUES ('AAPL', '2010-01-01', 0.5)")

        checks = {check.name: check for check in monitoring_checks(con, date.today())}
        self.assertTrue(checks["dividends.populated"].ok)
        self.assertEqual("dividends rows: 1", checks["dividends.populated"].detail)

    def test_dividend_query_exception_is_unknown(self):
        class BrokenDividendQuery:
            def execute(self, query):
                if "duckdb_tables()" in query:
                    return SimpleNamespace(fetchone=lambda: (1,))
                raise RuntimeError("query unavailable")

        checks = end_to_end_checks(BrokenDividendQuery(), date.today())
        population = next(c for c in checks if c.name == "dividends.populated")
        self.assertEqual("UNKNOWN", population.mark)
        self.assertFalse(population.ok)
        self.assertEqual(2, len(checks), "other end-product checks still run")

    def test_absent_table_fails_closed(self):
        con = duckdb.connect(":memory:")
        check = dividends_populated(con)
        self.assertFalse(check.ok)
        self.assertIn("table absent", check.detail)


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
        self.assertEqual(
            ["prices.freshness", "dividends.populated"],
            [c.name for c in checks],
        )
        self.assertTrue(all(not c.ok for c in checks))
        self.assertTrue(all("unavailable" in c.detail or c.detail for c in checks))

    def test_fed_pipeline_passes_every_check(self):
        con = duckdb.connect(":memory:")
        seed_price(con, "AAPL", _fresh_session())
        con.execute(
            "CREATE TABLE dividends (ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)"
        )
        con.execute("INSERT INTO dividends VALUES ('AAPL', '2026-10-01', 0.5)")
        checks = {c.name: c for c in end_to_end_checks(con, date.today())}
        self.assertTrue(all(c.ok for c in checks.values()), dict(checks))
