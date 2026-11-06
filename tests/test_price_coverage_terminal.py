from datetime import date

import duckdb
import pytest

from analyzer.persistence.price_repository import (
    PriceRepository,
    TerminalClose,
    TerminalCloseUnavailable,
    TerminalEventEvidence,
    TerminalEventKind,
)

BASIS = "yfinance-adjusted-close-v1"


@pytest.fixture
def connection():
    conn = duckdb.connect(":memory:")
    conn.execute(
        "CREATE TABLE price_generations "
        "(ticker VARCHAR, generation VARCHAR, basis VARCHAR)"
    )
    conn.execute(
        "CREATE TABLE price_generation_values "
        "(ticker VARCHAR, generation VARCHAR, date DATE, close DOUBLE, basis VARCHAR)"
    )
    conn.execute(
        "CREATE TABLE price_generation_state "
        "(ticker VARCHAR, served_generation VARCHAR, comparability VARCHAR)"
    )
    yield conn
    conn.close()


def _generation(conn, ticker="OLD", *, status="comparable", basis=BASIS, rows=()):
    generation = f"{ticker}-generation"
    conn.execute(
        "INSERT INTO price_generations VALUES (?, ?, ?)", [ticker, generation, basis]
    )
    conn.execute(
        "INSERT INTO price_generation_state VALUES (?, ?, ?)",
        [ticker, generation, status],
    )
    conn.executemany(
        "INSERT INTO price_generation_values VALUES (?, ?, ?, ?, ?)",
        [(ticker, generation, day, close, basis) for day, close in rows],
    )
    return generation


def _evidence(
    *,
    kind,
    event_date,
    last_trade_date,
    evidence_available_date,
    source,
    reference,
):
    return TerminalEventEvidence(
        kind=kind,
        event_date=event_date,
        last_trade_date=last_trade_date,
        evidence_available_date=evidence_available_date,
        source=source,
        reference=reference,
    )


def _lookup(
    conn,
    evidence=None,
    *,
    entry_date=date(2024, 1, 2),
    horizon_end=date(2024, 3, 31),
):
    return PriceRepository(conn).get_terminal_close(
        "OLD",
        entry_date=entry_date,
        horizon_end=horizon_end,
        event_evidence=(
            _evidence(
                kind=TerminalEventKind.ACQUISITION,
                event_date=date(2024, 2, 15),
                last_trade_date=date(2024, 2, 14),
                evidence_available_date=date(2024, 2, 15),
                source="test-source",
                reference="event-123",
            )
            if evidence is None
            else evidence
        ),
    )


@pytest.mark.parametrize(
    "kind", [TerminalEventKind.ACQUISITION, TerminalEventKind.DELISTING]
)
def test_terminal_close_requires_and_returns_exact_observed_adjusted_bar(
    connection, kind
):
    generation = _generation(
        connection,
        rows=[(date(2024, 1, 2), 100.0), (date(2024, 2, 14), 111.0)],
    )
    # An acquirer quote cannot substitute for the disclosed security.
    _generation(connection, "BUYER", rows=[(date(2024, 2, 14), 250.0)])

    result = _lookup(
        connection,
        _evidence(
            kind=kind,
            event_date=date(2024, 2, 15),
            last_trade_date=date(2024, 2, 14),
            evidence_available_date=date(2024, 2, 15),
            source="test-source",
            reference="event-123",
        ),
    )

    assert result == TerminalClose(
        ticker="OLD",
        exit_date=date(2024, 2, 14),
        close=111.0,
        generation_id=generation,
        basis=BASIS,
        comparability_status="comparable",
        reason="terminal",
        event_kind=kind,
        event_date=date(2024, 2, 15),
        evidence_available_date=date(2024, 2, 15),
        evidence_source="test-source",
        evidence_reference="event-123",
    )


def test_missing_exact_last_trade_bar_is_not_replaced_by_an_older_close(connection):
    _generation(connection, rows=[(date(2024, 1, 2), 100.0)])

    assert _lookup(connection) is TerminalCloseUnavailable.NO_OBSERVED_CLOSE


def test_terminal_event_on_entry_session_allows_zero_duration_close(connection):
    generation = _generation(
        connection, rows=[(date(2024, 1, 2), 100.0)]
    )
    evidence = _evidence(
        kind=TerminalEventKind.ACQUISITION,
        event_date=date(2024, 1, 2),
        last_trade_date=date(2024, 1, 2),
        evidence_available_date=date(2024, 1, 2),
        source="test-source",
        reference="event-123",
    )

    result = _lookup(
        connection,
        evidence,
        entry_date=date(2024, 1, 2),
        horizon_end=date(2024, 1, 2),
    )

    assert isinstance(result, TerminalClose)
    assert result.exit_date == date(2024, 1, 2)
    assert result.close == 100.0
    assert result.generation_id == generation
    assert result.reason == "terminal"


@pytest.mark.parametrize(
    ("entry_date", "last_trade_date", "event_date"),
    [
        (date(2024, 2, 15), date(2024, 2, 17), date(2024, 2, 18)),
        (date(2024, 1, 12), date(2024, 1, 15), date(2024, 1, 16)),
    ],
)
def test_weekend_or_holiday_last_trade_date_is_rejected(
    connection, entry_date, last_trade_date, event_date
):
    _generation(connection, rows=[(last_trade_date, 100.0)])
    evidence = _evidence(
        kind=TerminalEventKind.ACQUISITION,
        event_date=event_date,
        last_trade_date=last_trade_date,
        evidence_available_date=event_date,
        source="test-source",
        reference="event-123",
    )

    assert _lookup(connection, evidence, entry_date=entry_date) is (
        TerminalCloseUnavailable.LAST_TRADE_NOT_SESSION
    )


def test_noncomparable_generation_is_unavailable(connection):
    _generation(connection, status="unknown", rows=[(date(2024, 2, 14), 111.0)])

    assert _lookup(connection) is TerminalCloseUnavailable.NONCOMPARABLE_GENERATION


def test_non_adjusted_generation_is_unavailable(connection):
    _generation(
        connection,
        basis="raw-close",
        rows=[(date(2024, 2, 14), 111.0)],
    )

    assert _lookup(connection) is TerminalCloseUnavailable.NOT_ADJUSTED_BASIS


def test_event_after_horizon_is_not_a_terminal_exit(connection):
    _generation(connection, rows=[(date(2024, 2, 14), 111.0)])
    evidence = _evidence(
        kind=TerminalEventKind.ACQUISITION,
        event_date=date(2024, 4, 1),
        last_trade_date=date(2024, 3, 29),
        evidence_available_date=date(2024, 4, 1),
        source="test-source",
        reference="event-123",
    )

    assert _lookup(connection, evidence, horizon_end=date(2024, 3, 31)) is (
        TerminalCloseUnavailable.EVENT_OUTSIDE_WINDOW
    )


@pytest.mark.parametrize(
    ("entry_date", "horizon_end"),
    [
        ("not-a-date", date(2024, 3, 31)),
        (date(2024, 4, 1), date(2024, 3, 31)),
    ],
)
def test_invalid_or_empty_window_dates_are_rejected(
    connection, entry_date, horizon_end
):
    assert _lookup(connection, entry_date=entry_date, horizon_end=horizon_end) is (
        TerminalCloseUnavailable.INVALID_DATES
    )


def test_event_evidence_must_be_explicit_and_complete(connection):
    _generation(connection, rows=[(date(2024, 2, 14), 111.0)])

    with pytest.raises(TypeError):
        TerminalEventEvidence(
            kind=TerminalEventKind.ACQUISITION,
            event_date=date(2024, 2, 15),
            last_trade_date=date(2024, 2, 14),
            source="test-source",
            reference="event-123",
        )
    assert PriceRepository(connection).get_terminal_close(
        "OLD",
        entry_date=date(2024, 1, 2),
        horizon_end=date(2024, 3, 31),
        event_evidence=None,
    ) is TerminalCloseUnavailable.INVALID_EVENT_EVIDENCE
    assert _lookup(
        connection,
        _evidence(
            kind=TerminalEventKind.ACQUISITION,
            event_date=date(2024, 2, 15),
            last_trade_date=date(2024, 2, 14),
            evidence_available_date=date(2024, 2, 15),
            source="test-source",
            reference=" ",
        ),
    ) is (
        TerminalCloseUnavailable.INVALID_EVENT_EVIDENCE
    )


@pytest.mark.parametrize(
    "evidence",
    [
        _evidence(
            kind=TerminalEventKind.ACQUISITION, event_date="not-a-date",
            last_trade_date=date(2024, 2, 14), evidence_available_date=date(2024, 2, 15),
            source="test-source", reference="event-123",
        ),
        _evidence(
            kind=TerminalEventKind.ACQUISITION, event_date=date(2024, 2, 15),
            last_trade_date="not-a-date", evidence_available_date=date(2024, 2, 15),
            source="test-source", reference="event-123",
        ),
        _evidence(
            kind=TerminalEventKind.ACQUISITION, event_date=date(2024, 2, 15),
            last_trade_date=date(2024, 2, 14), evidence_available_date="not-a-date",
            source="test-source", reference="event-123",
        ),
        _evidence(
            kind=TerminalEventKind.ACQUISITION, event_date=date(2024, 2, 15),
            last_trade_date=date(2024, 2, 14), evidence_available_date=None,
            source="test-source", reference="event-123",
        ),
        _evidence(
            kind=TerminalEventKind.ACQUISITION, event_date=date(2024, 2, 15),
            last_trade_date=date(2024, 2, 16), evidence_available_date=date(2024, 2, 15),
            source="test-source", reference="event-123",
        ),
    ],
)
def test_invalid_event_dates_are_rejected(connection, evidence):
    assert _lookup(connection, evidence) is (
        TerminalCloseUnavailable.INVALID_EVENT_EVIDENCE
    )


def test_post_terminal_quote_conflicts_with_last_trade_evidence(connection):
    _generation(
        connection,
        rows=[
            (date(2024, 2, 14), 111.0),
            (date(2024, 2, 16), 112.0),
        ],
    )

    assert _lookup(connection) is (
        TerminalCloseUnavailable.EVENT_EVIDENCE_CONFLICTS_WITH_PRICES
    )


def test_missing_generation_metadata_is_not_treated_as_comparable():
    conn = duckdb.connect(":memory:")
    try:
        assert _lookup(conn) is TerminalCloseUnavailable.GENERATION_METADATA_UNAVAILABLE
    finally:
        conn.close()
