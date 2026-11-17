"""Regression vectors for the scoring stage's admission and price boundaries."""

from contextlib import contextmanager
from datetime import date

import pandas as pd
import pytest

from analyzer.excess_return import endpoint_closes
from analyzer.member_score_data import load_priced_episodes, load_sale_episodes
from analyzer.models import TransactionType
from analyzer.persistence.price_repository import PRICE_BASIS
from analyzer.trade_eligibility import prepare_trades


def _trades():
    return pd.DataFrame(
        [{
            "transaction_type": "Sale",
            "transaction_date": date(2024, 1, 2),
            "disclosure_date": date(2024, 1, 3),
            "source": "house_pdf",
            "amount_midpoint": 500.0,
            "member": "Robert Smith",
            "ticker": "AAPL",
            "chamber": "house",
        }]
    )


def test_sales_are_not_filtered_by_the_purchase_floor():
    trades = _trades()
    sales = prepare_trades(trades, transaction_type=TransactionType.SALE)
    assert sales["_resolved_symbol"].tolist() == ["AAPL"]
    purchases = prepare_trades(trades.assign(transaction_type="Purchase"))
    assert purchases.empty


@pytest.mark.parametrize("case", ["no_rows", "no_sales", "invalid_dates"])
def test_no_eligible_sales_returns_an_empty_episode_frame(case):
    trades = _trades()
    if case == "no_rows":
        trades = trades.iloc[:0]
    elif case == "no_sales":
        trades = trades.assign(transaction_type="Purchase")
    else:
        trades = trades.assign(disclosure_date=date(2024, 1, 1))

    class Database:
        @contextmanager
        def canonical_as_of(self, _):
            yield

        def get_transactions_by_date_range(self, *args, **kwargs):
            return trades.copy()

    episodes, funnel = load_sale_episodes(Database(), [], date(2024, 1, 3))
    assert episodes.empty
    assert {"person_id", "ticker", "disclosure_date", "option"} <= set(episodes)
    assert funnel["episodes"] == 0


def test_no_purchase_rows_returns_an_empty_priced_frame():
    import duckdb

    class Database:
        conn = duckdb.connect(":memory:")

        @contextmanager
        def canonical_as_of(self, _):
            yield

        def get_transactions_by_date_range(self, *args, **kwargs):
            return _trades()

    episodes, _, funnel = load_priced_episodes(Database(), [], date(2024, 1, 3))
    assert episodes.empty
    assert {"q1", "q1_status", "q1_exit", "q1_entry_close"} <= set(episodes)
    assert funnel["purchase_rows"] == funnel["eligible_rows"] == 0
    assert funnel["row_quality"]["all"] == {
        "rows": 0, "usable": 0, "no_person_id": 0, "no_ticker": 0, "no_price_series": 0
    }


def test_endpoint_index_normalizes_tickers_before_grouping_and_keeps_last():
    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-03"])
    prices = pd.DataFrame({
        "ticker": ["aaa", "AAA", " AAA "],
        "date": days,
        "close": [100.0, 101.0, 102.0],
        "price_generation_id": "g",
        "comparability_status": "comparable",
        "price_generation_basis": PRICE_BASIS,
    })
    closes = endpoint_closes(prices, {("AAA", day) for day in days})
    assert closes[("AAA", days[0].value)][0] == 100.0
    assert closes[("AAA", days[1].value)][0] == 102.0
