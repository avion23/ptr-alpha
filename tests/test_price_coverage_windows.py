from datetime import UTC, date, datetime

import duckdb
import pandas as pd
import pytest

from analyzer import price_source
from analyzer.persistence.price_repository import (
    ComparablePriceWindow,
    ComparableWindowEvidence,
    PriceRepository,
    WindowUnavailable,
    WindowUnavailableReason,
    nyse_sessions,
)

BASIS = "yfinance-adjusted-close-v1"
ENTRY = date(2024, 1, 2)
EXIT = date(2024, 1, 5)


@pytest.fixture
def connection():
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
    conn.execute(
        "CREATE TABLE dividends (ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)"
    )
    yield conn
    conn.close()


def _generation(
    conn,
    ticker,
    generation,
    days,
    closes,
    factors,
    *,
    basis=BASIS,
    row_basis=None,
    created_at=datetime(2024, 1, 1, tzinfo=UTC),
):
    conn.execute(
        "INSERT INTO price_generations VALUES (?, ?, ?, ?)",
        [ticker, generation, basis, created_at],
    )
    conn.executemany(
        "INSERT INTO price_generation_values VALUES (?, ?, ?, ?, ?, ?)",
        [
            (ticker, generation, day, close, factor, row_basis or basis)
            for day, close, factor in zip(days, closes, factors)
        ],
    )


def _state(conn, ticker, generation, status="unknown"):
    conn.execute(
        "INSERT INTO price_generation_state VALUES (?, ?, ?, NULL, NULL)",
        [ticker, generation, status],
    )


def _window(conn, ticker="AAA", *, entry_date=ENTRY, exit_date=EXIT):
    return PriceRepository(conn).get_comparable_window(
        ticker, entry_date=entry_date, exit_date=exit_date
    )


class _CountingConnection:
    def __init__(self, connection):
        self.connection = connection
        self.execute_count = 0

    def execute(self, *args, **kwargs):
        self.execute_count += 1
        return self.connection.execute(*args, **kwargs)


def _add_scaled_pair(
    conn,
    ticker="AAA",
    *,
    days=(ENTRY, date(2024, 1, 3), date(2024, 1, 4), EXIT),
    closes=(100.0, 101.0, 103.0, 104.0),
    factors=(1.0, 1.0, 1.0, 1.0),
    served="g2",
    status="unknown",
):
    _generation(conn, ticker, "g1", days, closes, factors)
    _generation(
        conn,
        ticker,
        "g2",
        days,
        [value * 5 for value in closes],
        [value * 5 for value in factors],
        created_at=datetime(2024, 2, 1, tzinfo=UTC),
    )
    _state(conn, ticker, served, status)


def _add_generation_selection_case(conn, case):
    days = (ENTRY, date(2024, 1, 3), date(2024, 1, 4), EXIT)
    base_closes = [100.0, 101.0, 103.0, 104.0]
    if case == "all_uncertified":
        curves = {
            "g0": [100.0, 101.0, 103.0, 104.0],
            "g1": [100.0, 102.0, 103.0, 106.0],
            "g2": [100.0, 99.0, 105.0, 110.0],
            "g3": [100.0, 104.0, 108.0, 115.0],
        }
    else:
        curves = {f"g{i}": [value * (i + 1) for value in base_closes] for i in range(4)}
        if case == "dirty_served_fallback":
            curves["g0"] = [100.0, 130.0, 101.0, 104.0]

    same_time = datetime(2024, 1, 1, tzinfo=UTC)
    for index, generation in enumerate(sorted(curves)):
        created = (
            same_time
            if case == "tied_recency"
            else datetime(2024, index + 1, 1, tzinfo=UTC)
        )
        scale = index + 1
        _generation(
            conn,
            "AAA",
            generation,
            days,
            curves[generation],
            [float(scale)] * len(days),
            created_at=created,
        )
    served = (
        "not-stored"
        if case == "nonserved_newer"
        else "g1"
        if case == "tied_recency"
        else "g0"
    )
    _state(conn, "AAA", served, "unknown")
    return tuple(sorted(curves))


def test_outside_window_shape_and_dividend_do_not_block_local_window(connection):
    outside = date(2023, 12, 29)
    days = (outside, ENTRY, date(2024, 1, 3), date(2024, 1, 4), EXIT)
    _generation(
        connection,
        "AAA",
        "g1",
        days,
        [100.0, 100.0, 101.0, 103.0, 104.0],
        [1.0] * 5,
    )
    _generation(
        connection,
        "AAA",
        "g2",
        days,
        [100.0, 500.0, 505.0, 515.0, 520.0],
        [1.0, 5.0, 5.0, 5.0, 5.0],
        created_at=datetime(2024, 2, 1, tzinfo=UTC),
    )
    _state(connection, "AAA", "g2", "unknown")
    connection.execute("INSERT INTO dividends VALUES ('AAA', ?, 1.0)", [outside])
    before = connection.execute(
        "SELECT served_generation, comparability FROM price_generation_state"
    ).fetchall()

    result = _window(connection)

    assert isinstance(result, ComparablePriceWindow)
    assert (result.entry_date, result.exit_date) == (ENTRY, EXIT)
    assert (result.entry_close, result.exit_close) == (500.0, 520.0)
    assert result.generation_id == "g2"
    assert result.basis == BASIS
    assert result.comparability_status == "comparable"
    assert result.evidence["scope"] == "requested_window"
    assert result.evidence["window_corporate_actions"] == ()
    assert result.evidence["served_global_comparability"] == "unknown"
    assert connection.execute(
        "SELECT served_generation, comparability FROM price_generation_state"
    ).fetchall() == before


def test_prepared_batch_matches_uncached_window_and_is_reused(connection):
    _add_scaled_pair(connection)
    _generation(
        connection,
        "BBB",
        "b1",
        (ENTRY, date(2024, 1, 3), date(2024, 1, 4), EXIT),
        [20.0, 21.0, 23.0, 24.0],
        [1.0] * 4,
    )
    _generation(
        connection,
        "BBB",
        "b2",
        (ENTRY, date(2024, 1, 3), date(2024, 1, 4), EXIT),
        [40.0, 42.0, 46.0, 48.0],
        [2.0] * 4,
    )
    _state(connection, "BBB", "b2", "unknown")
    counted = _CountingConnection(connection)
    repo = PriceRepository(counted)
    before = connection.execute(
        "SELECT ticker, served_generation, comparability "
        "FROM price_generation_state ORDER BY ticker"
    ).fetchall()

    prepared = repo.prepare_comparable_windows(
        ["AAA", "BBB", "AAA"], ENTRY, EXIT
    )

    assert isinstance(prepared, ComparableWindowEvidence)
    assert prepared.tickers == ("AAA", "BBB")
    query_count = counted.execute_count
    for ticker in prepared.tickers:
        cached = repo.get_comparable_window(
            ticker, entry_date=ENTRY, exit_date=EXIT, evidence=prepared
        )
        assert isinstance(cached, ComparablePriceWindow)
    assert counted.execute_count == query_count
    for ticker in prepared.tickers:
        uncached = PriceRepository(connection).get_comparable_window(
            ticker, entry_date=ENTRY, exit_date=EXIT
        )
        cached = repo.get_comparable_window(
            ticker, entry_date=ENTRY, exit_date=EXIT, evidence=prepared
        )
        assert cached == uncached
    assert connection.execute(
        "SELECT ticker, served_generation, comparability "
        "FROM price_generation_state ORDER BY ticker"
    ).fetchall() == before


def test_other_fetch_shape_does_not_block_one_valid_generation(connection):
    days = (ENTRY, date(2024, 1, 3), EXIT)
    _generation(connection, "AAA", "g1", days, [100.0, 110.0, 120.0], [1.0] * 3)
    _generation(connection, "AAA", "g2", days, [100.0, 115.0, 120.0], [1.0] * 3)

    result = _window(connection, exit_date=EXIT)

    assert isinstance(result, ComparablePriceWindow)
    assert result.generation_id == "g2"


def test_prepared_batch_preserves_unavailable_reason(connection):
    days = (ENTRY, date(2024, 1, 3), EXIT)
    _generation(connection, "AAA", "g1", days, [100.0, 110.0, 120.0], [1.0, 2.0, 2.0])
    _generation(connection, "AAA", "g2", days, [100.0, 115.0, 120.0], [1.0, 2.0, 2.0])
    repo = PriceRepository(connection)
    prepared = repo.prepare_comparable_windows(["AAA"], ENTRY, EXIT)
    assert isinstance(prepared, ComparableWindowEvidence)

    uncached = repo.get_comparable_window("AAA", entry_date=ENTRY, exit_date=EXIT)
    cached = repo.get_comparable_window(
        "AAA", entry_date=ENTRY, exit_date=EXIT, evidence=prepared
    )

    assert isinstance(cached, WindowUnavailable)
    assert cached == uncached
    assert cached.reason is WindowUnavailableReason.WINDOW_NOT_COMPARABLE


def test_prepared_evidence_rejects_ticker_or_dates_outside_its_scope(connection):
    _add_scaled_pair(connection)
    repo = PriceRepository(connection)
    prepared = repo.prepare_comparable_windows(["AAA"], ENTRY, EXIT)
    assert isinstance(prepared, ComparableWindowEvidence)

    wrong_ticker = repo.get_comparable_window(
        "BBB", entry_date=ENTRY, exit_date=EXIT, evidence=prepared
    )
    wrong_dates = repo.get_comparable_window(
        "AAA",
        entry_date=date(2023, 12, 29),
        exit_date=EXIT,
        evidence=prepared,
    )

    assert isinstance(wrong_ticker, WindowUnavailable)
    assert wrong_ticker.reason is WindowUnavailableReason.EVIDENCE_OUT_OF_SCOPE
    assert isinstance(wrong_dates, WindowUnavailable)
    assert wrong_dates.reason is WindowUnavailableReason.EVIDENCE_OUT_OF_SCOPE


def test_invalid_alternate_dividend_factors_do_not_block_valid_fetch(connection):
    ex_date = date(2024, 1, 3)
    days = (ENTRY, ex_date, EXIT)
    _generation(
        connection,
        "AAA",
        "g1",
        days,
        [99.0, 100.0, 101.0],
        [0.99, 1.0, 1.0],
    )
    _generation(
        connection,
        "AAA",
        "g2",
        days,
        [99.0, 100.0, 101.0],
        [1.0, 1.0, 1.0],
    )
    connection.execute("INSERT INTO dividends VALUES ('AAA', ?, 1.0)", [ex_date])

    result = _window(connection, exit_date=EXIT)

    assert isinstance(result, ComparablePriceWindow)
    assert result.generation_id == "g1"


def test_rename_uses_provider_symbol_for_window_dividend_actions(connection):
    ex_date = date(2024, 1, 3)
    days = (ENTRY, ex_date, EXIT)
    _generation(
        connection,
        "FB",
        "fb1",
        days,
        [99.0, 100.0, 101.0],
        [0.99, 1.0, 1.0],
    )
    _generation(
        connection,
        "FB",
        "fb2",
        days,
        [198.0, 200.0, 202.0],
        [1.98, 2.0, 2.0],
    )
    connection.execute("INSERT INTO dividends VALUES ('META', ?, 1.0)", [ex_date])
    connection.execute("INSERT INTO dividends VALUES ('FB', ?, 20.0)", [ex_date])

    result = _window(connection, "FB", exit_date=EXIT)

    assert isinstance(result, ComparablePriceWindow)
    assert result.evidence["action_ticker"] == "META"
    assert result.evidence["window_corporate_actions"] == (("2024-01-03", 1.0),)


def test_acquisition_ticker_does_not_borrow_acquirer_dividend_actions(connection):
    days = (ENTRY, date(2024, 1, 3), date(2024, 1, 4), EXIT)
    _generation(connection, "ATVI", "atvi1", days, [10, 11, 12, 13], [1] * 4)
    _generation(connection, "ATVI", "atvi2", days, [20, 22, 24, 26], [2] * 4)
    connection.execute(
        "INSERT INTO dividends VALUES ('MSFT', '2024-01-03', 5.0)"
    )

    result = _window(connection, "ATVI")

    assert isinstance(result, ComparablePriceWindow)
    assert result.evidence["action_ticker"] == "ATVI"
    assert result.evidence["window_corporate_actions"] == ()


def test_missing_adjustment_factors_are_not_repaired(connection):
    days = (ENTRY, date(2024, 1, 3), EXIT)
    _generation(connection, "AAA", "g1", days, [100.0, 101.0, 102.0], [None] * 3)
    _generation(connection, "AAA", "g2", days, [200.0, 202.0, 204.0], [None] * 3)

    result = _window(connection, exit_date=EXIT)

    assert isinstance(result, WindowUnavailable)
    assert result.reason is WindowUnavailableReason.INVALID_GENERATION_EVIDENCE


def test_large_one_day_move_without_factor_step_is_a_genuine_move(connection):
    days = (ENTRY, date(2024, 1, 3), EXIT)
    _generation(connection, "AAA", "g1", days, [100.0, 50.0, 51.0], [1.0] * 3)
    _generation(connection, "AAA", "g2", days, [200.0, 100.0, 102.0], [2.0] * 3)

    result = _window(connection, exit_date=EXIT)

    assert isinstance(result, ComparablePriceWindow)


def test_one_valid_stored_generation_certifies(connection):
    days = (ENTRY, date(2024, 1, 3), EXIT)
    _generation(connection, "AAA", "only", days, [100.0, 101.0, 102.0], [1.0] * 3)

    result = _window(connection, exit_date=EXIT)

    assert isinstance(result, ComparablePriceWindow)
    assert result.generation_id == "only"
    assert result.entry_close == pytest.approx(100.0)
    assert result.exit_close == pytest.approx(102.0)


def test_latest_valid_generation_is_selected_when_served_generation_is_absent(connection):
    days = (ENTRY, date(2024, 1, 3), EXIT)
    closes = [100.0, 101.0, 102.0]
    factors = [1.0, 1.0, 1.0]
    for generation, multiplier, created_at in (
        ("g1", 1, datetime(2024, 1, 1, tzinfo=UTC)),
        ("g2", 2, datetime(2024, 2, 1, tzinfo=UTC)),
        ("g3", 3, datetime(2024, 3, 1, tzinfo=UTC)),
    ):
        _generation(
            connection,
            "AAA",
            generation,
            days,
            [value * multiplier for value in closes],
            [value * multiplier for value in factors],
            created_at=created_at,
        )
    _state(connection, "AAA", "not-stored", "unknown")

    result = _window(connection, exit_date=EXIT)

    assert isinstance(result, ComparablePriceWindow)
    assert result.evidence["generation_pair"] == ("g3",)
    assert result.generation_id == "g3"
    assert result.entry_close == 300.0


def test_generations_without_both_exact_endpoints_are_unavailable(connection):
    days = (ENTRY, date(2024, 1, 3))
    _generation(connection, "AAA", "g1", days, [100.0, 101.0], [1.0, 1.0])
    _generation(connection, "AAA", "g2", days, [200.0, 202.0], [2.0, 2.0])

    result = _window(connection, exit_date=EXIT)

    assert isinstance(result, WindowUnavailable)
    assert result.reason is WindowUnavailableReason.ENDPOINTS_UNAVAILABLE


def test_single_session_window_uses_one_valid_fetch(connection):
    days = (ENTRY,)
    _generation(connection, "AAA", "g1", days, [100.0], [1.0])
    _generation(connection, "AAA", "g2", days, [200.0], [2.0])

    result = _window(connection, exit_date=ENTRY)

    assert isinstance(result, ComparablePriceWindow)
    assert result.entry_close == result.exit_close


@pytest.mark.parametrize(
    ("case", "expected_generation"),
    [
        ("served_priority", "g0"),
        ("nonserved_newer", "g3"),
        ("dirty_served_fallback", "g0"),
        ("tied_recency", "g1"),
        ("all_uncertified", "g0"),
    ],
)
def test_one_fetch_selection_prefers_served_then_recency(
    connection, monkeypatch, case, expected_generation
):
    _add_generation_selection_case(connection, case)
    repo = PriceRepository(connection)
    evidence = repo.prepare_comparable_windows(["AAA"], ENTRY, EXIT)
    assert isinstance(evidence, ComparableWindowEvidence)

    original = price_source.certify_adjusted_price_generations
    pair_calls = []

    def counted(generations, actions):
        pair_calls.append(tuple(generations))
        return original(generations, actions)

    monkeypatch.setattr(price_source, "certify_adjusted_price_generations", counted)
    actual = repo.get_comparable_window(
        "AAA", entry_date=ENTRY, exit_date=EXIT, evidence=evidence
    )

    assert isinstance(actual, ComparablePriceWindow)
    assert actual.generation_id == expected_generation
    assert pair_calls == [(expected_generation,)]
    assert actual.entry_date == ENTRY
    assert actual.exit_date == EXIT
    assert actual.evidence["scope"] == "requested_window"
    assert actual.evidence["served_global_comparability"] == "unknown"


def test_four_generation_50_windows_certify_one_fetch_per_window(
    connection, monkeypatch
):
    days = tuple(ts.date() for ts in nyse_sessions(ENTRY, date(2024, 5, 1)))
    for index, generation in enumerate(("g0", "g1", "g2", "g3")):
        scale = float(index + 1)
        _generation(
            connection,
            "AAA",
            generation,
            days,
            [(100.0 + day_index) * scale for day_index in range(len(days))],
            [scale] * len(days),
            created_at=datetime(2024, index + 1, 1, tzinfo=UTC),
        )
    _state(connection, "AAA", "g0", "unknown")
    repo = PriceRepository(connection)
    evidence = repo.prepare_comparable_windows(["AAA"], days[0], days[-1])
    assert isinstance(evidence, ComparableWindowEvidence)
    windows = [(days[index], days[index + 3]) for index in range(50)]

    original = price_source.certify_adjusted_price_generations
    pair_calls = []

    def counted(generations, actions):
        pair_calls.append(tuple(generations))
        return original(generations, actions)

    monkeypatch.setattr(price_source, "certify_adjusted_price_generations", counted)
    actual = [
        repo.get_comparable_window(
            "AAA", entry_date=entry, exit_date=exit_day, evidence=evidence
        )
        for entry, exit_day in windows
    ]

    assert len(pair_calls) == 50
    assert pair_calls == [("g0",)] * 50
    assert all(isinstance(result, ComparablePriceWindow) for result in actual)
    assert all(result.evidence["generation_pair"] == ("g0",) for result in actual)
    for result, (entry, exit_day) in zip(actual, windows):
        assert result.entry_date == entry
        assert result.exit_date == exit_day
        assert result.entry_close == pytest.approx(100.0 + days.index(entry))
        assert result.exit_close == pytest.approx(100.0 + days.index(exit_day))


def test_prepare_comparable_windows_ignores_dead_historical_generations(connection):
    days = (ENTRY, date(2024, 1, 3), date(2024, 1, 4), EXIT)
    _generation(connection, "AAA", "served", days, [100.0, 101.0, 103.0, 104.0], [1.0] * 4)
    _generation(connection, "AAA", "alt", days, [200.0, 202.0, 206.0, 208.0], [2.0] * 4)
    for i in range(10):
        _generation(
            connection,
            "AAA",
            f"dead-{i}",
            days,
            [100.0 + i, 101.0 + i, 103.0 + i, 104.0 + i],
            [1.0] * 4,
            created_at=datetime(2024, 3, 1 + i, tzinfo=UTC),
        )
    connection.execute(
        "INSERT INTO price_generation_state VALUES ('AAA', 'served', 'comparable', 'alt', NULL)"
    )

    evidence = PriceRepository(connection).prepare_comparable_windows(["AAA"], ENTRY, EXIT)

    assert isinstance(evidence, ComparableWindowEvidence)
    loaded_generations = set(evidence._price_rows["generation"].astype(str))
    assert loaded_generations == {"served", "alt"}
    result = PriceRepository(connection).get_comparable_window(
        "AAA", entry_date=ENTRY, exit_date=EXIT, evidence=evidence
    )
    assert isinstance(result, ComparablePriceWindow)
    assert result.generation_id == "served"
