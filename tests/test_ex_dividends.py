"""Dividend storage and provider parsing. No network: provider responses are stubbed."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd


def test_dividends_table_created_writable_only(tmp_path):
    from analyzer.persistence.database import Database

    path = tmp_path / "d.duckdb"
    db = Database(path, read_only=False)
    cols = {
        row[1] for row in db.conn.execute("PRAGMA table_info(dividends)").fetchall()
    }
    assert {"ticker", "ex_date", "cash_amount"} <= cols
    db.close()
    # Read-only open of the migrated file: no schema change attempted.
    before = path.read_bytes()
    db = Database(path, read_only=True)
    db.conn.execute("SELECT COUNT(*) FROM dividends").fetchone()
    db.close()
    assert path.read_bytes() == before


def test_upsert_dividends_is_idempotent(tmp_path):
    from analyzer.persistence.database import Database
    from analyzer.price_source import upsert_dividends

    db = Database(tmp_path / "d.duckdb", read_only=False)
    try:
        frame = pd.DataFrame(
            [
                {"ticker": "abt", "ex_date": date(2026, 10, 15), "cash_amount": 0.59},
                {"ticker": "ABT", "ex_date": date(2026, 10, 15), "cash_amount": 0.59},
            ]
        )
        assert upsert_dividends(db, frame) == 1
        assert upsert_dividends(db, frame) == 1  # no duplicates
        assert upsert_dividends(db, pd.DataFrame()) == 0
    finally:
        db.close()


def test_fetch_dividend_events_parses_actions_without_network():
    from analyzer.price_source import fetch_dividend_events

    actions = pd.DataFrame(
        {"Dividends": [0.0, 0.59], "Stock Splits": [0.0, 0.0]},
        index=pd.to_datetime(["2026-07-15", "2026-10-15"]),
    )
    ticker = SimpleNamespace(actions=actions)
    empty = SimpleNamespace(actions=pd.DataFrame())

    def fake_ticker(symbol):
        return ticker if symbol == "ABT" else empty

    with patch("analyzer.price_source.yf.Ticker", side_effect=fake_ticker):
        with patch("analyzer.price_source.time.sleep", return_value=None):
            events = fetch_dividend_events(["ABT", "ZZZ"], sleep_s=0)
    assert len(events) == 1
    assert events.iloc[0]["ticker"] == "ABT"
    assert events.iloc[0]["ex_date"] == date(2026, 10, 15)
    assert events.iloc[0]["cash_amount"] == 0.59
