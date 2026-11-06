from datetime import UTC, date, datetime

import duckdb
import pandas as pd
import pytest

from analyzer import oldtool_data
from analyzer.excess_return import StartRule, excess_return, return_window
from analyzer.persistence.price_repository import PriceRepository, nyse_sessions
from analyzer.price_source import _PRICE_BASIS


def _connection():
    conn = duckdb.connect(":memory:")
    conn.execute(
        "CREATE TABLE price_generations "
        "(ticker VARCHAR, generation VARCHAR, basis VARCHAR, created_at TIMESTAMP)"
    )
    conn.execute(
        "CREATE TABLE price_generation_values "
        "(ticker VARCHAR, generation VARCHAR, date DATE, close DOUBLE, "
        "adjustment_factor DOUBLE, basis VARCHAR)"
    )
    conn.execute(
        "CREATE TABLE price_generation_state "
        "(ticker VARCHAR, served_generation VARCHAR, comparability VARCHAR, "
        "alternate_generation VARCHAR, reason VARCHAR)"
    )
    conn.execute("CREATE TABLE dividends (ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)")
    conn.execute("CREATE TABLE prices (ticker VARCHAR, date DATE, close DOUBLE)")
    return conn


def _add_security_fixed(conn, ticker, start, end, *, status="comparable", alternate=False,
                        raw_base=40.0, raw_step=0.25, global_base=100.0, global_step=0.5):
    """Store one generation (or a scaled pair) with matching endpoint paths."""
    sessions = list(nyse_sessions(start, end).date)
    for generation, factor in (("g1", 1.0), ("g2", 7.0)) if alternate else (("g1", 1.0),):
        conn.execute(
            "INSERT INTO price_generations VALUES (?, ?, ?, ?)",
            [ticker, generation, _PRICE_BASIS, datetime(2024, 1, 1, tzinfo=UTC)],
        )
        conn.executemany(
            "INSERT INTO price_generation_values VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    ticker,
                    generation,
                    day,
                    (global_base + index * global_step) * factor,
                    factor,
                    _PRICE_BASIS,
                )
                for index, day in enumerate(sessions)
            ],
        )
    conn.execute(
        "INSERT INTO price_generation_state VALUES (?, ?, ?, NULL, NULL)",
        [ticker, "g2" if alternate else "g1", status],
    )
    conn.executemany(
        "INSERT INTO prices VALUES (?, ?, ?)",
        [
            (ticker, day, raw_base + index * raw_step)
            for index, day in enumerate(sessions)
        ],
    )


class _DB:
    def __init__(self, conn, trades):
        self.conn = conn
        self.trades = trades.copy()
        self.entry_query_bounds = []
        self.transaction_query_bounds = []

    def get_transactions_by_date_range(self, start, end, *, sources):
        self.transaction_query_bounds.append((start, end, tuple(sources)))
        return self.trades.copy()

    def get_prices(self, tickers, start, end):
        self.entry_query_bounds.append((tuple(tickers), start, end))
        rows = self.conn.execute(
            "SELECT date,ticker,close FROM prices "
            "WHERE ticker IN (SELECT UNNEST(?)) AND date BETWEEN ? AND ? "
            "ORDER BY date,ticker",
            [tickers, start, end],
        ).fetchdf()
        if rows.empty:
            return pd.DataFrame()
        return rows.pivot(index="date", columns="ticker", values="close")


def _trade(
    ticker="AAA",
    *,
    transaction="2024-01-02",
    disclosure="2024-01-06",
    member="Jane Doe",
    member_key="legacy-jane-key",
    amount=5000.0,
    owner="SP",
    source="house_pdf",
    ticker_origin="disclosed",
):
    return {
        "doc_id": f"doc-{ticker}-{transaction}-{disclosure}",
        "member": member,
        "member_key": member_key,
        "chamber_member_key": "house:legacy-jane-key",
        "chamber": "house",
        "ticker": ticker,
        "raw_ticker": ticker,
        "ticker_origin": ticker_origin,
        "transaction_date": pd.Timestamp(transaction),
        "disclosure_date": pd.Timestamp(disclosure),
        "transaction_type": "Purchase",
        "owner_code": owner,
        "amount_midpoint": amount,
        "source": source,
        "instrument_type": None,
        "raw_asset_class": None,
        "asset_description": None,
        "raw_asset_description": None,
    }


def _people():
    return [
        {
            "id": "A000001",
            "name": {"first": "Jane", "last": "Doe", "official_full": "Jane Doe"},
            "terms": [{"type": "rep", "start": "2019-01-03", "end": "2030-01-03"}],
        }
    ]


def test_july_partial_uses_on_or_after_label_and_prior_close_entry(monkeypatch):
    conn = _connection()
    try:
        _add_security_fixed(
            conn, "AAA", date(2024, 1, 1), date(2024, 1, 25),
            status="unknown", alternate=True,
        )
        _add_security_fixed(
            conn, "SPY", date(2024, 1, 1), date(2024, 1, 25),
            global_base=300.0, global_step=1.0,
        )
        future = _trade(transaction="2024-01-10", disclosure="2024-01-21")
        trades = pd.DataFrame(
            [
                _trade(transaction="2024-01-02", disclosure="2024-01-06"),
                _trade(transaction="2024-01-04", disclosure="2024-01-10", member_key="second-key"),
                future,
                _trade(ticker="BOND", ticker_origin="invalid"),
                _trade(ticker="BBB", amount=500.0),
            ]
        )
        db = _DB(conn, trades)
        as_of = pd.Timestamp("2024-01-20")
        query_ends = []
        original_query = oldtool_data.comparable_price_rows

        def bounded_query(db_arg, tickers, start, end_exclusive):
            query_ends.append(end_exclusive)
            assert end_exclusive <= (as_of + pd.Timedelta(days=1)).date()
            return original_query(db_arg, tickers, start, end_exclusive)

        monkeypatch.setattr(oldtool_data, "comparable_price_rows", bounded_query)
        prepare_calls = 0
        original_prepare = PriceRepository.prepare_comparable_windows

        def counted_prepare(self, *args, **kwargs):
            nonlocal prepare_calls
            prepare_calls += 1
            return original_prepare(self, *args, **kwargs)

        monkeypatch.setattr(PriceRepository, "prepare_comparable_windows", counted_prepare)

        purchases, track, metadata = oldtool_data.load_oldtool_inputs(
            db, _people(), date(2024, 1, 20), as_of, "july"
        )

        assert len(purchases) == len(track) == 2  # no 14-day aggregation
        assert purchases["person_id"].tolist() == ["A000001", "A000001"]
        assert purchases["member_key"].tolist() == ["legacy-jane-key", "second-key"]
        assert purchases["owner_code"].tolist() == ["SP", "SP"]
        assert track.loc[0, "entry_price"] == pytest.approx(40.75)  # Jan 5, before Saturday disclosure
        assert track.loc[0, "entry_price_date"] == pd.Timestamp("2024-01-05")
        assert track.loc[0, "outcome_available_date"] == pd.Timestamp("2024-01-19")
        assert not bool(track.loc[0, "window_complete"])
        assert track.loc[0, "outcome_status"] == "ok"
        assert track.loc[0, "window_status"] == "certified_window"
        entry, exit_date = return_window("2024-01-06", StartRule.ON_OR_AFTER, 14)
        assert (entry, exit_date) == (pd.Timestamp("2024-01-08"), pd.Timestamp("2024-01-19"))
        expected_closes = {}
        for ticker, generation in (("AAA", "g2"), ("SPY", "g1")):
            for day in (entry, exit_date):
                close = conn.execute(
                    "SELECT close FROM price_generation_values "
                    "WHERE ticker=? AND generation=? AND date=?",
                    [ticker, generation, day.date()],
                ).fetchone()[0]
                expected_closes[ticker, day.value] = (
                    close, generation, "comparable", _PRICE_BASIS
                )
        expected, status = excess_return(
            expected_closes, "AAA", "2024-01-06", StartRule.ON_OR_AFTER, 14
        )
        assert status.value == "ok"
        assert track.loc[0, "outcome"] == pytest.approx(expected)
        assert prepare_calls == 1
        assert query_ends and all(
            end <= (as_of + pd.Timedelta(days=1)).date() for end in query_ends
        )
        assert all(end <= as_of.date() for _, _, end in db.entry_query_bounds)
        assert metadata["counts"]["unaggregated_purchase_rows"] == 2
        assert metadata["counts"]["excluded_common_reasons"]["rejected_ticker_origin"] == 1
        assert metadata["counts"]["excluded_below_floor"] == 1
        assert metadata["identity_policy"]["member_key_parity_assumed"] is False
        assert metadata["identity_policy"]["july_port_adaptation"]
        assert "not exact legacy source parity" in metadata["eligibility_policy"]
    finally:
        conn.close()


def test_august_requires_full_window_strictly_before_as_of():
    conn = _connection()
    try:
        _add_security_fixed(conn, "AAA", date(2024, 1, 1), date(2024, 4, 5))
        _add_security_fixed(
            conn, "SPY", date(2024, 1, 1), date(2024, 4, 5),
            global_base=300.0, global_step=1.0,
        )
        db = _DB(conn, pd.DataFrame([_trade(transaction="2024-01-02", disclosure="2024-01-03")]))

        _, on_exit, _ = oldtool_data.load_oldtool_inputs(
            db, _people(), date(2024, 4, 2), date(2024, 4, 2), "august"
        )
        assert not bool(on_exit.loc[0, "window_complete"])
        assert on_exit.loc[0, "outcome_status"] == "not_matured"
        assert pd.isna(on_exit.loc[0, "outcome"])
        assert pd.isna(on_exit.loc[0, "outcome_available_date"])

        _, after_exit, _ = oldtool_data.load_oldtool_inputs(
            db, _people(), date(2024, 4, 3), date(2024, 4, 3), "august"
        )
        assert bool(after_exit.loc[0, "window_complete"])
        assert after_exit.loc[0, "outcome_status"] == "ok"
        assert after_exit.loc[0, "outcome_available_date"] == pd.Timestamp("2024-04-02")
    finally:
        conn.close()


def test_cor_guard_uses_original_transaction_date_even_when_q2_passes_rename():
    conn = _connection()
    try:
        _add_security_fixed(conn, "COR", date(2021, 6, 1), date(2023, 10, 1))
        _add_security_fixed(
            conn, "SPY", date(2021, 6, 1), date(2023, 10, 1),
            global_base=300.0, global_step=1.0,
        )
        db = _DB(
            conn,
            pd.DataFrame(
                [_trade("COR", transaction="2021-07-01", disclosure="2023-09-01")]
            ),
        )

        purchases, track, metadata = oldtool_data.load_oldtool_inputs(
            db, _people(), date(2023, 10, 1), date(2023, 10, 1), "july"
        )

        assert purchases.loc[0, "ticker"] == "COR"
        assert track.loc[0, "historical_price_exclusion"] == "legacy_COR_issuer_history_unavailable"
        assert track.loc[0, "outcome_status"] == "noncomparable"
        assert pd.isna(track.loc[0, "outcome"])
        assert pd.isna(track.loc[0, "entry_price"])
        assert metadata["counts"]["historical_price_exclusions"] == 1
        assert all("COR" not in tickers for tickers, _, _ in db.entry_query_bounds)
    finally:
        conn.close()


def test_true_rename_uses_disclosure_symbol_without_replacing_original_fields():
    conn = _connection()
    try:
        _add_security_fixed(
            conn, "FB", date(2022, 6, 1), date(2022, 7, 1),
            global_base=100.0, global_step=0.25,
        )
        _add_security_fixed(
            conn, "META", date(2022, 6, 1), date(2022, 7, 1),
            global_base=500.0, global_step=5.0,
        )
        _add_security_fixed(
            conn, "SPY", date(2022, 6, 1), date(2022, 7, 1),
            global_base=300.0, global_step=1.0,
        )
        db = _DB(
            conn,
            pd.DataFrame([_trade("FB", transaction="2022-06-08", disclosure="2022-06-10")]),
        )

        purchases, track, _ = oldtool_data.load_oldtool_inputs(
            db, _people(), date(2022, 6, 20), date(2022, 6, 20), "july"
        )

        assert purchases.loc[0, "ticker"] == "META"
        assert purchases.loc[0, "original_ticker"] == "FB"
        assert purchases.loc[0, "transaction_date"] == pd.Timestamp("2022-06-08")
        assert track.loc[0, "outcome_status"] == "ok"
        assert track.loc[0, "entry_price"] == pytest.approx(
            db.get_prices(["META"], date(2022, 5, 11), date(2022, 6, 10)).loc[
                pd.Timestamp("2022-06-10"), "META"
            ]
        )
    finally:
        conn.close()


def test_unknown_variant_is_rejected_without_silent_default():
    conn = _connection()
    try:
        db = _DB(conn, pd.DataFrame([_trade()]))
        with pytest.raises(ValueError, match="variant must be one of"):
            oldtool_data.load_oldtool_inputs(db, _people(), date(2024, 1, 20), date(2024, 1, 20), "q1")
    finally:
        conn.close()


def test_january_july_window_does_not_reuse_prior_calendar_year_rows():
    conn = _connection()
    try:
        as_of = date(2024, 1, 2)
        db = _DB(
            conn,
            pd.DataFrame(
                [
                    _trade(transaction="2023-12-29", disclosure="2023-12-31"),
                    _trade(transaction="2023-12-20", disclosure="2023-12-22", member_key="older"),
                ]
            ),
        )

        purchases, track, metadata = oldtool_data.load_oldtool_inputs(
            db, _people(), as_of, as_of, "july"
        )

        assert purchases.empty and track.empty
        assert db.transaction_query_bounds == [(date(2024, 1, 1), as_of, ("house_pdf", "gemini_ocr", "senate_efd"))]
        assert metadata["training_start"] == "2024-01-01"
        assert metadata["counts"]["before_training_start"] == 2
        assert metadata["counts"]["dated_purchases"] == 0
        assert not db.entry_query_bounds
    finally:
        conn.close()


def test_august_training_start_includes_exact_1095_day_boundary_only():
    conn = _connection()
    try:
        as_of = date(2024, 12, 31)
        training_start = (pd.Timestamp(as_of) - pd.Timedelta(days=1095)).date()
        before = training_start - pd.Timedelta(days=1)
        db = _DB(
            conn,
            pd.DataFrame(
                [
                    _trade(transaction=training_start.isoformat(), disclosure=training_start.isoformat()),
                    _trade(
                        transaction=before.isoformat(),
                        disclosure=before.isoformat(),
                        member_key="before-boundary",
                    ),
                ]
            ),
        )

        purchases, track, metadata = oldtool_data.load_oldtool_inputs(
            db, _people(), as_of, as_of, "august"
        )

        assert len(purchases) == len(track) == 1
        assert purchases.loc[0, "disclosure_date"] == pd.Timestamp(training_start)
        assert db.transaction_query_bounds == [
            (training_start, as_of, ("house_pdf", "gemini_ocr", "senate_efd"))
        ]
        assert metadata["training_start"] == training_start.isoformat()
        assert metadata["counts"]["before_training_start"] == 1
        assert metadata["eligibility_policy"] == (
            "modern prepare_consensus_purchases port; not exact legacy source parity"
        )
    finally:
        conn.close()
