from datetime import UTC, date, datetime
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from analyzer import jurisdiction_data
from analyzer.excess_return import (
    StartRule,
    comparable_price_rows,
    endpoint_closes,
    excess_return,
    return_window,
)
from analyzer.persistence.price_repository import nyse_sessions
from analyzer.price_source import _PRICE_BASIS


class _Classifier:
    def __init__(self):
        self.calls = []

    def classify(self, person_id, ticker, transaction_date):
        self.calls.append((person_id, ticker, transaction_date))
        if ticker == "BBB":
            return SimpleNamespace(
                state="UNKNOWN",
                reason="assignment_missing",
                issuer_id="CIK-B",
                sic2=36,
                source_version="fixture-v1",
            )
        if ticker == "CCC":
            return SimpleNamespace(
                state="OUTSIDE",
                reason="complete_no_coverage",
                issuer_id="CIK-C",
                sic2="36",
                source_version="fixture-v1",
            )
        return SimpleNamespace(
            state="WITHIN",
            reason=None,
            issuer_id="CIK-A",
            sic2="36",
            source_version="fixture-v1",
        )


def _db():
    conn = duckdb.connect(":memory:")
    conn.execute(
        "CREATE TABLE canonical_transactions ("
        "id BIGINT, doc_id VARCHAR, source VARCHAR, member VARCHAR, member_key VARCHAR, "
        "chamber_member_key VARCHAR, chamber VARCHAR, ticker VARCHAR, raw_ticker VARCHAR, "
        "ticker_origin VARCHAR, transaction_date DATE, disclosure_date DATE, "
        "transaction_type VARCHAR, owner_code VARCHAR, amount_midpoint DOUBLE, "
        "raw_asset_class VARCHAR, asset_description VARCHAR, raw_asset_description VARCHAR, "
        "instrument_type VARCHAR)"
    )
    conn.execute(
        "CREATE TABLE price_generations "
        "(ticker VARCHAR, generation VARCHAR, basis VARCHAR, created_at TIMESTAMP)"
    )
    conn.execute(
        "CREATE TABLE price_generation_values "
        "(ticker VARCHAR, generation VARCHAR, date DATE, close DOUBLE, basis VARCHAR)"
    )
    conn.execute(
        "CREATE TABLE price_generation_state "
        "(ticker VARCHAR, served_generation VARCHAR, comparability VARCHAR)"
    )
    return conn


def _trade(
    row_id,
    ticker,
    direction,
    amount,
    *,
    doc_id,
    owner="SP",
    ticker_origin="disclosed",
    transaction_date=date(2024, 1, 2),
    disclosure_date=date(2024, 1, 10),
    source="house_pdf",
    member="Jane Doe",
    member_key="legacy-jane",
    chamber="house",
):
    return (
        row_id,
        doc_id,
        source,
        member,
        member_key,
        f"{chamber}:{member_key}",
        chamber,
        ticker,
        ticker,
        ticker_origin,
        transaction_date,
        disclosure_date,
        direction,
        owner,
        amount,
        None,
        None,
        None,
        None,
    )


def _insert_rows(conn, rows):
    conn.executemany(
        "INSERT INTO canonical_transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        rows,
    )


def _add_prices(conn, ticker, base, step):
    sessions = list(nyse_sessions(date(2024, 1, 2), date(2024, 4, 1)).date)
    conn.execute(
        "INSERT INTO price_generations VALUES (?, 'g1', ?, ?)",
        [ticker, _PRICE_BASIS, datetime(2024, 1, 1, tzinfo=UTC)],
    )
    conn.execute(
        "INSERT INTO price_generation_state VALUES (?, 'g1', 'comparable')", [ticker]
    )
    conn.executemany(
        "INSERT INTO price_generation_values VALUES (?, 'g1', ?, ?, ?)",
        [
            (ticker, day, base + index * step, _PRICE_BASIS)
            for index, day in enumerate(sessions)
        ],
    )


def _people():
    return [
        {
            "id": "A000001",
            "name": {"first": "Jane", "last": "Doe", "official_full": "Jane Doe"},
            "terms": [{"type": "rep", "start": "2019-01-03", "end": "2030-01-03"}],
        },
        {
            "id": "A000002",
            "name": {"first": "John", "last": "Smith", "official_full": "John Smith"},
            "terms": [{"type": "sen", "start": "2019-01-03", "end": "2030-01-03"}],
        },
    ]


def test_unknown_j_stays_priced_and_sales_remain_signed_separate_episodes(monkeypatch):
    conn = _db()
    try:
        _insert_rows(
            conn,
            [
                _trade(1, "AAA", "Purchase", 50, doc_id="purchase-low", owner="SP"),
                _trade(2, "AAA", "Purchase", 500, doc_id="purchase-high", owner="J"),
                _trade(3, "AAA", "Sale", 150, doc_id="sale-z", owner="SP"),
                _trade(4, "AAA", "Sale", 150, doc_id="sale-a", owner="J"),
                _trade(5, "BBB", "Purchase", 100, doc_id="unknown-j"),
                _trade(6, "AAA", "Purchase", 5000, doc_id="rejected", ticker_origin="invalid"),
                _trade(
                    7,
                    "CCC",
                    "Purchase",
                    25,
                    doc_id="senate-outside",
                    source="senate_efd",
                    member="John Smith",
                    member_key="legacy-senator",
                    chamber="senate",
                ),
                _trade(
                    8,
                    "AAA",
                    "Purchase",
                    5000,
                    doc_id="after-cohort",
                    transaction_date=date(2026, 8, 9),
                    disclosure_date=date(2026, 8, 9),
                ),
            ],
        )
        for ticker, base, step in (
            ("AAA", 100.0, 0.6),
            ("BBB", 80.0, 0.25),
            ("CCC", 70.0, 0.4),
            ("SPY", 300.0, 1.0),
        ):
            _add_prices(conn, ticker, base, step)
        db = SimpleNamespace(conn=conn)
        classifier = _Classifier()
        price_calls = []
        price_episodes = jurisdiction_data.price_episodes

        def counted_price_episodes(db_arg, episodes, terminal_events=None):
            price_calls.append((episodes.copy(), terminal_events))
            return price_episodes(db_arg, episodes, terminal_events)

        monkeypatch.setattr(jurisdiction_data, "price_episodes", counted_price_episodes)
        priced, funnel = jurisdiction_data.load_read_only_jurisdiction_episodes(
            db, _people(), date(2026, 11, 6), classifier
        )

        assert len(priced) == 4
        assert len(price_calls) == 1
        assert price_calls[0][1] is None
        assert len(price_calls[0][0]) == 4
        assert int(price_calls[0][0]["J"].isna().sum()) == 1
        assert funnel["source_rows"] == 7
        assert funnel["purchase_rows"] == 5
        assert funnel["sale_rows"] == 2
        assert funnel["eligible_source_rows"] == 6
        assert funnel["refilings_collapsed"] == 2
        assert funnel["excluded_by_reason"] == {"rejected_ticker_origin": 1}
        assert funnel["unknown_j_retained_for_pricing"] == 1
        assert funnel["classification_state_counts"] == {
            "WITHIN": 4,
            "UNKNOWN": 1,
            "OUTSIDE": 1,
        }
        assert set(priced["q1_status"]) == {"ok"}

        purchase = priced.loc[(priced.ticker == "AAA") & (priced.direction == "purchase")].iloc[0]
        assert purchase["amount_midpoint"] == 500
        assert purchase["doc_id"] == "purchase-high"
        assert purchase["original_ticker"] == "AAA"
        assert purchase["sign"] == 1
        assert purchase["J"] == 1
        sale = priced.loc[(priced.ticker == "AAA") & (priced.direction == "sale")].iloc[0]
        assert sale["amount_midpoint"] == 150
        assert sale["doc_id"] == "sale-a"  # stable tie-break, not database row order
        assert sale["direction"] == "sale"
        assert sale["sign"] == -1
        assert sale["J"] == 1
        unknown = priced.loc[priced.ticker == "BBB"].iloc[0]
        assert pd.isna(unknown["J"])
        assert unknown["jurisdiction_reason"] == "assignment_missing"
        assert unknown["q1_status"] == "ok"  # unknown J was not dropped before pricing
        assert unknown["issuer_id"] == "CIK-B"
        assert unknown["sic2"] == "36"
        assert unknown["jurisdiction_source_version"] == "fixture-v1"
        outside = priced.loc[priced.ticker == "CCC"].iloc[0]
        assert outside["person_id"] == "A000002"
        assert outside["source"] == "senate_efd"
        assert outside["J"] == 0
        assert outside["sign"] == 1

        entry, exit_date = return_window(date(2024, 1, 2), StartRule.ON_OR_AFTER)
        price_rows = comparable_price_rows(
            db, ["AAA", "SPY"], entry.date(), (exit_date + pd.Timedelta(days=1)).date()
        )
        expected, status = excess_return(
            endpoint_closes(
                price_rows,
                {(ticker, day) for ticker in ("AAA", "SPY") for day in (entry, exit_date)},
            ),
            "AAA",
            date(2024, 1, 2),
            StartRule.ON_OR_AFTER,
        )
        assert status.value == "ok"
        assert purchase["q1"] == pytest.approx(expected)
        assert sale["q1"] == pytest.approx(expected)
    finally:
        conn.close()


def test_original_cor_identity_keeps_historical_price_guard():
    conn = _db()
    try:
        _insert_rows(
            conn,
            [
                _trade(
                    1,
                    "COR",
                    "Purchase",
                    50,
                    doc_id="legacy-cor",
                    transaction_date=date(2021, 7, 1),
                    disclosure_date=date(2021, 8, 1),
                )
            ],
        )
        sessions = list(nyse_sessions(date(2021, 7, 1), date(2021, 10, 1)).date)
        for ticker, base, step in (("COR", 80.0, 0.5), ("SPY", 300.0, 1.0)):
            conn.execute(
                "INSERT INTO price_generations VALUES (?, 'g1', ?, ?)",
                [ticker, _PRICE_BASIS, datetime(2024, 1, 1, tzinfo=UTC)],
            )
            conn.execute(
                "INSERT INTO price_generation_state VALUES (?, 'g1', 'comparable')", [ticker]
            )
            conn.executemany(
                "INSERT INTO price_generation_values VALUES (?, 'g1', ?, ?, ?)",
                [
                    (ticker, day, base + index * step, _PRICE_BASIS)
                    for index, day in enumerate(sessions)
                ],
            )
        priced, _ = jurisdiction_data.load_read_only_jurisdiction_episodes(
            SimpleNamespace(conn=conn), _people(), date(2026, 11, 6), _Classifier()
        )

        assert len(priced) == 1
        assert priced.loc[0, "ticker"] == "COR"
        assert priced.loc[0, "original_ticker"] == "COR"
        assert priced.loc[0, "transaction_date"] == pd.Timestamp("2021-07-01")
        assert priced.loc[0, "q1_status"] == "noncomparable"
        assert priced.loc[0, "q1_exclusion_reason"] == "legacy_COR_issuer_history_unavailable"
    finally:
        conn.close()


@pytest.mark.parametrize("reverse_input", [False, True])
def test_largest_amount_row_keeps_its_classification_deterministically(reverse_input):
    rows = [
        {
            "id": 1,
            "doc_id": "largest-within",
            "person_id": "A000001",
            "issuer_id": "CIK-A",
            "sic2": "36",
            "transaction_date": pd.Timestamp("2024-01-02"),
            "direction": "purchase",
            "ticker": "AAA",
            "amount_midpoint": 500.0,
            "jurisdiction_state": "WITHIN",
            "jurisdiction_reason": None,
            "J": 1,
        },
        {
            "id": 2,
            "doc_id": "smaller-unknown",
            "person_id": "A000001",
            "issuer_id": "CIK-A",
            "sic2": "36",
            "transaction_date": pd.Timestamp("2024-01-02"),
            "direction": "purchase",
            "ticker": "AAA",
            "amount_midpoint": 50.0,
            "jurisdiction_state": "UNKNOWN",
            "jurisdiction_reason": "assignment_missing",
            "J": pd.NA,
        },
    ]
    if reverse_input:
        rows.reverse()

    episodes, collapsed = jurisdiction_data._collapse_refilings(pd.DataFrame(rows))

    assert collapsed == 1
    assert len(episodes) == 1
    assert episodes.loc[0, "amount_midpoint"] == 500.0
    assert episodes.loc[0, "doc_id"] == "largest-within"
    assert episodes.loc[0, "jurisdiction_state"] == "WITHIN"
    assert episodes.loc[0, "J"] == 1
    assert episodes.loc[0, "sic2"] == "36"


def test_empty_canonical_input_returns_explicit_priced_frame():
    conn = _db()
    try:
        priced, funnel = jurisdiction_data.load_read_only_jurisdiction_episodes(
            SimpleNamespace(conn=conn), _people(), date(2026, 11, 6), _Classifier()
        )

        assert priced.empty
        assert {
            "person_id", "ticker", "transaction_date", "disclosure_date", "direction",
            "sign", "issuer_id", "sic2", "J", "q1", "q1_status", "q1_exit",
        }.issubset(priced.columns)
        assert str(priced["J"].dtype) == "Int64"
        assert funnel["source_rows"] == 0
        assert funnel["episodes"] == 0
    finally:
        conn.close()
