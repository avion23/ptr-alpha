from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from analyzer.persistence.database import Database
from analyzer.price_source import (
    YFinancePriceSource,
    _expand_rename_aliases,
    _resolve_tickers,
    fetch_dividend_events,
    price_generation_basis,
    price_generation_state,
    upsert_dividends,
)


def test_verified_provider_aliases_materialize_prices_and_factors():
    db = Database(":memory:")
    source = YFinancePriceSource(
        SimpleNamespace(data=SimpleNamespace(data_dir=".")), db=db
    )
    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    columns = pd.MultiIndex.from_tuples(
        [
            ("Close", "ELV"),
            ("Close", "WTW"),
            ("Close", "MRSH"),
            ("Close", "SPY"),
            ("Adj Close", "ELV"),
            ("Adj Close", "WTW"),
            ("Adj Close", "MRSH"),
            ("Adj Close", "SPY"),
        ]
    )
    response = pd.DataFrame(
        [
            [100.0, 200.0, 300.0, 400.0, 98.0, 196.0, 294.0, 400.0],
            [101.0, 202.0, 303.0, 404.0, 98.98, 197.96, 296.94, 404.0],
        ],
        index=dates,
        columns=columns,
    )
    requested = {}

    def download(symbols, start, end):
        requested["symbols"] = symbols
        return response

    source._download_yfinance = download
    try:
        prices = source.get_prices(
            ["ANTM", "WLTW", "MMC"], dates[0].date(), dates[-1].date()
        )

        assert requested["symbols"] == ["ELV", "MRSH", "SPY", "WTW"]
        for alias, provider in (("ANTM", "ELV"), ("WLTW", "WTW"), ("MMC", "MRSH")):
            pd.testing.assert_series_equal(
                prices[alias], prices[provider], check_names=False
            )
            state = price_generation_state(db, alias)
            provider_state = price_generation_state(db, provider)
            assert state["comparability_status"] == "comparable"
            assert provider_state["comparability_status"] == "comparable"
            assert price_generation_basis(db, alias, state["generation_id"]) == (
                "yfinance-adjusted-close-v1"
            )
            assert price_generation_basis(
                db, provider, provider_state["generation_id"]
            ) == "yfinance-adjusted-close-v1"
            factors = db.conn.execute(
                "SELECT adjustment_factor FROM price_generation_values "
                "WHERE ticker=? AND generation=? ORDER BY date",
                [alias, state["generation_id"]],
            ).fetchall()
            provider_factors = db.conn.execute(
                "SELECT adjustment_factor FROM price_generation_values "
                "WHERE ticker=? AND generation=? ORDER BY date",
                [provider, provider_state["generation_id"]],
            ).fetchall()
            assert factors == provider_factors
            assert [row[0] for row in factors] == pytest.approx([0.98, 0.98])
            assert db.conn.execute(
                "SELECT basis FROM price_generations WHERE ticker=? AND generation=?",
                [alias, state["generation_id"]],
            ).fetchone() == ("yfinance-adjusted-close-v1",)
    finally:
        db.close()


def test_provider_alias_scope_excludes_acquirers_and_reused_symbols():
    assert _expand_rename_aliases(["ANTM", "WLTW"]) == {
        "ANTM", "ELV", "WLTW", "WTW"
    }
    assert _expand_rename_aliases(["UTX", "CBS"]) == {"UTX", "CBS"}

    raw_to_provider, _ = _resolve_tickers(
        ["ANTM", "WLTW", "UTX", "CBS"]
    )
    assert raw_to_provider["ANTM"] == "ELV"
    assert raw_to_provider["WLTW"] == "WTW"
    assert raw_to_provider["UTX"] == "UTX"
    assert raw_to_provider["CBS"] == "CBS"


def test_dividend_actions_fetch_provider_symbols_and_materialize_alias_rows():
    calls = []
    amounts = {"ELV": 0.30, "META": 0.20, "WTW": 0.50}
    ex_date = pd.Timestamp("2024-01-03")

    def ticker(provider):
        calls.append(provider)
        actions = pd.DataFrame(
            {"Dividends": [amounts[provider]]}, index=[ex_date]
        )
        return SimpleNamespace(actions=actions)

    with patch("analyzer.price_source.yf.Ticker", side_effect=ticker):
        events = fetch_dividend_events(
            ["ANTM", "ELV", "WLTW", "WTW", "FB", "META"], sleep_s=0
        )

    assert calls == ["ELV", "META", "WTW"]
    by_alias = {
        row.ticker: row.cash_amount for row in events.itertuples(index=False)
    }
    assert by_alias == {
        "ANTM": 0.30,
        "ELV": 0.30,
        "FB": 0.20,
        "META": 0.20,
        "WLTW": 0.50,
        "WTW": 0.50,
    }
    assert set(events.ex_date) == {date(2024, 1, 3)}

    db = Database(":memory:")
    try:
        upsert_dividends(db, events)
        persisted = db.conn.execute(
            "SELECT ticker, cash_amount FROM dividends ORDER BY ticker"
        ).fetchall()
        assert persisted == [
            ("ANTM", 0.3),
            ("ELV", 0.3),
            ("FB", 0.2),
            ("META", 0.2),
            ("WLTW", 0.5),
            ("WTW", 0.5),
        ]
    finally:
        db.close()
