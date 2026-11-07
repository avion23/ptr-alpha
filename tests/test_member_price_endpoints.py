from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, date, datetime

import duckdb
import pandas as pd
import pytest

from analyzer import member_score, member_score_data
from analyzer.excess_return import (
    ReturnStatus,
    StartRule,
    endpoint_closes,
    excess_return,
    return_window,
)
from analyzer.member_score import add_returns, episode_counts, matured_units
from analyzer.models import TransactionType
from analyzer.persistence.price_repository import (
    PriceRepository,
    TerminalEventEvidence,
    TerminalEventKind,
    nyse_sessions,
)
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
    return conn


def _add_generation(conn, ticker, generation, days, *, scale=1.0, state=None):
    conn.execute(
        "INSERT INTO price_generations VALUES (?, ?, ?, ?)",
        [ticker, generation, _PRICE_BASIS, datetime(2024, 1, 1, tzinfo=UTC)],
    )
    conn.executemany(
        "INSERT INTO price_generation_values VALUES (?, ?, ?, ?, ?, ?)",
        [
            (ticker, generation, day, (100.0 + i) * scale, scale, _PRICE_BASIS)
            for i, day in enumerate(days)
        ],
    )
    if state is not None:
        conn.execute(
            "INSERT INTO price_generation_state VALUES (?, ?, ?, NULL, NULL)",
            [ticker, generation, state],
        )


def _fixture_prices(conn, ticker, end, *, status="unknown", terminal_day=None, later_day=None):
    start = date(2024, 1, 2)
    sessions = list(nyse_sessions(start, end).date)
    if terminal_day and terminal_day not in sessions:
        sessions.append(terminal_day)
        sessions.sort()
    if later_day and later_day not in sessions:
        sessions.append(later_day)
        sessions.sort()
    _add_generation(conn, ticker, "g1", sessions, scale=1.0)
    _add_generation(conn, ticker, "g2", sessions, scale=5.0, state=status)

    spy_sessions = list(nyse_sessions(start, end).date)
    if terminal_day and terminal_day not in spy_sessions:
        spy_sessions.append(terminal_day)
        spy_sessions.sort()
    _add_generation(conn, "SPY", "spy", spy_sessions, scale=10.0, state="comparable")


def _load_episodes(monkeypatch, conn, episodes, terminal_events=None):
    trades = pd.DataFrame(
        {
            "transaction_type": [TransactionType.PURCHASE.value] * len(episodes),
            "transaction_date": episodes["transaction_date"].to_numpy(),
            "disclosure_date": episodes["transaction_date"].to_numpy(),
            "source": ["house_pdf"] * len(episodes),
        }
    )

    class Database:
        def __init__(self):
            self.conn = conn

        def get_transactions_by_date_range(self, *args, **kwargs):
            return trades.copy()

    monkeypatch.setattr(
        member_score_data,
        "prepare_consensus_purchases",
        lambda frame, **kwargs: frame.assign(
            _ptr_floor_blocked_reason=None, _exclusion_reason=None
        ),
    )
    monkeypatch.setattr(member_score_data, "build_episodes", lambda *args: (episodes.copy(), {}))
    return member_score_data.load_priced_episodes(
        Database(), [], date(2026, 1, 1), terminal_events=terminal_events
    )[0]


def test_unpriced_global_windows_use_one_read_only_batch_proof(monkeypatch):
    conn = _connection()
    try:
        end = date(2024, 4, 2)
        _fixture_prices(conn, "AAA", end)
        before = conn.execute(
            "SELECT ticker, served_generation, comparability "
            "FROM price_generation_state ORDER BY ticker"
        ).fetchall()
        episodes = pd.DataFrame(
            {
                "ticker": ["AAA", "AAA"],
                "transaction_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            }
        )
        calls = 0
        prepare = PriceRepository.prepare_comparable_windows

        def counted(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            return prepare(self, *args, **kwargs)

        monkeypatch.setattr(PriceRepository, "prepare_comparable_windows", counted)
        result = _load_episodes(monkeypatch, conn, episodes)

        assert calls == 1
        assert result["q1_status"].tolist() == ["ok", "ok"]
        assert result["q1_window_status"].tolist() == ["certified", "certified"]
        assert result["q1_terminal_status"].tolist() == ["no_event_evidence"] * 2
        assert result["q1_exit"].tolist() == [pd.Timestamp("2024-04-01"), pd.Timestamp("2024-04-02")]
        assert result["q1_outcome_available_date"].tolist() == result["q1_exit"].tolist()
        assert conn.execute(
            "SELECT ticker, served_generation, comparability "
            "FROM price_generation_state ORDER BY ticker"
        ).fetchall() == before
    finally:
        conn.close()


def test_explicit_terminal_event_sets_actual_exit_and_uses_spy_same_session(monkeypatch):
    conn = _connection()
    try:
        last_trade = date(2024, 2, 14)
        _fixture_prices(conn, "OLD", last_trade, status="comparable", terminal_day=last_trade)
        episodes = pd.DataFrame(
            {"ticker": ["OLD"], "transaction_date": pd.to_datetime(["2024-01-02"])}
        )
        event = TerminalEventEvidence(
            kind=TerminalEventKind.ACQUISITION,
            event_date=date(2024, 2, 15),
            last_trade_date=last_trade,
            evidence_available_date=date(2024, 2, 15),
            source="issuer-test",
            reference="release-1",
        )

        result = _load_episodes(monkeypatch, conn, episodes, {"OLD": event})

        assert result.loc[0, "q1_status"] == "ok"
        assert result.loc[0, "q1_exit"] == pd.Timestamp(last_trade)
        assert result.loc[0, "q1_outcome_available_date"] == pd.Timestamp("2024-02-15")
        assert result.loc[0, "q1_terminal"]
        assert result.loc[0, "q1_terminal_status"] == "accepted"
        assert result.loc[0, "q1_terminal_kind"] == "acquisition"
        assert result.loc[0, "q1_terminal_source"] == "issuer-test"

        dates = [pd.Timestamp("2024-01-02"), pd.Timestamp(last_trade)]
        spy = conn.execute(
            "SELECT close FROM price_generation_values "
            "WHERE ticker='SPY' AND generation='spy' AND date=?",
            [last_trade],
        ).fetchone()[0]
        entry_spy = conn.execute(
            "SELECT close FROM price_generation_values "
            "WHERE ticker='SPY' AND generation='spy' AND date=?",
            [dates[0].date()],
        ).fetchone()[0]
        stock_entry = conn.execute(
            "SELECT close FROM price_generation_values "
            "WHERE ticker='OLD' AND generation='g2' AND date=?",
            [dates[0].date()],
        ).fetchone()[0]
        stock_exit = conn.execute(
            "SELECT close FROM price_generation_values "
            "WHERE ticker='OLD' AND generation='g2' AND date=?",
            [last_trade],
        ).fetchone()[0]
        expected = ((stock_exit / stock_entry - 1) - (spy / entry_spy - 1)) * 100
        assert result.loc[0, "q1"] == pytest.approx(expected)
    finally:
        conn.close()


def test_stale_post_event_price_does_not_create_a_terminal_exit(monkeypatch):
    conn = _connection()
    try:
        last_trade = date(2024, 2, 14)
        later_quote = date(2024, 2, 16)
        _fixture_prices(
            conn,
            "OLD",
            later_quote,
            status="comparable",
            terminal_day=last_trade,
            later_day=later_quote,
        )
        episodes = pd.DataFrame(
            {"ticker": ["OLD"], "transaction_date": pd.to_datetime(["2024-01-02"])}
        )
        event = TerminalEventEvidence(
            kind=TerminalEventKind.ACQUISITION,
            event_date=date(2024, 2, 15),
            last_trade_date=last_trade,
            evidence_available_date=date(2024, 2, 15),
            source="issuer-test",
            reference="release-1",
        )

        result = _load_episodes(monkeypatch, conn, episodes, {"OLD": event})

        assert result.loc[0, "q1_status"] == "missing_price"
        assert result.loc[0, "q1_exit"] == pd.Timestamp("2024-04-01")
        assert not result.loc[0, "q1_terminal"]
        assert result.loc[0, "q1_terminal_status"] == "event_evidence_conflicts_with_prices"
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("available_date", "expected_available", "too_early", "first_available"),
    [
        (date(2024, 2, 7), date(2024, 2, 9), date(2024, 2, 9), date(2024, 2, 10)),
        (date(2024, 2, 15), date(2024, 2, 15), date(2024, 2, 15), date(2024, 2, 16)),
        (date(2024, 2, 20), date(2024, 2, 20), date(2024, 2, 20), date(2024, 2, 21)),
    ],
)
def test_terminal_q1_waits_for_public_evidence_availability(
    monkeypatch, available_date, expected_available, too_early, first_available
):
    conn = _connection()
    try:
        last_trade = date(2024, 2, 9)
        event_date = date(2024, 2, 15)
        _fixture_prices(conn, "OLD", last_trade, status="comparable", terminal_day=last_trade)
        episodes = pd.DataFrame(
            {
                "person_id": ["p1"],
                "ticker": ["OLD"],
                "transaction_date": pd.to_datetime(["2024-01-02"]),
                "disclosure_date": pd.to_datetime(["2024-01-02"]),
            }
        )
        event = TerminalEventEvidence(
            kind=TerminalEventKind.ACQUISITION,
            event_date=event_date,
            last_trade_date=last_trade,
            evidence_available_date=available_date,
            source="issuer-test",
            reference="release-1",
        )

        result = _load_episodes(monkeypatch, conn, episodes, {"OLD": event})
        assert result.loc[0, "q1_status"] == "ok"
        assert result.loc[0, "q1_exit"] == pd.Timestamp(last_trade)
        assert result.loc[0, "q1_terminal_event_date"] == pd.Timestamp(event_date)
        assert result.loc[0, "q1_terminal_evidence_available_date"] == pd.Timestamp(
            available_date
        )
        assert result.loc[0, "q1_outcome_available_date"] == pd.Timestamp(expected_available)

        before_available = matured_units(result, pd.Timestamp(too_early))
        assert before_available.empty
        assert episode_counts(result, pd.Timestamp(too_early))["not_matured"] == 1
        assert episode_counts(result, pd.Timestamp(too_early))["usable"] == 0

        after_available = matured_units(result, pd.Timestamp(first_available))
        assert len(after_available) == 1
        assert episode_counts(result, pd.Timestamp(first_available))["usable"] == 1

        missing_date = result.copy()
        missing_date.loc[0, "q1_outcome_available_date"] = pd.NaT
        assert matured_units(missing_date, pd.Timestamp("2024-03-01")).empty
        assert episode_counts(missing_date, pd.Timestamp("2024-03-01"))["not_matured"] == 1

        missing_column = result.drop(columns="q1_outcome_available_date")
        with pytest.raises(KeyError, match="q1_outcome_available_date"):
            matured_units(missing_column, pd.Timestamp("2024-03-01"))
        with pytest.raises(KeyError, match="q1_outcome_available_date"):
            episode_counts(missing_column, pd.Timestamp("2024-03-01"))
    finally:
        conn.close()


def test_current_cor_generation_is_excluded_before_fast_global_return():
    tx = pd.Timestamp("2021-08-04")
    entry, exit_date = return_window(tx, StartRule.ON_OR_AFTER)
    records = []
    for ticker, closes in {
        "COR": (100.0, 110.0),
        "SPY": (400.0, 420.0),
    }.items():
        for day, close in zip((entry, exit_date), closes):
            records.append(
                {
                    "ticker": ticker,
                    "date": day,
                    "close": close,
                    "price_generation_id": "served",
                    "comparability_status": "comparable",
                    "price_generation_basis": _PRICE_BASIS,
                }
            )
    prices = pd.DataFrame(records)
    closes = endpoint_closes(
        prices,
        {(ticker, day) for ticker in ("COR", "SPY") for day in (entry, exit_date)},
    )
    episodes = pd.DataFrame(
        {"ticker": ["COR"], "transaction_date": pd.to_datetime([tx])}
    )

    result = add_returns(episodes, closes)

    assert result.loc[0, "q1_status"] == ReturnStatus.NONCOMPARABLE.value
    assert result.loc[0, "q1_exclusion_reason"] == "legacy_COR_issuer_history_unavailable"
    assert pd.isna(result.loc[0, "q1_entry_close"])
    assert pd.isna(result.loc[0, "q1_exit_close"])


def _union_add_returns_oracle(monkeypatch, episodes, closes, selections):
    """Run add_returns with the old per-row dict union as its test oracle."""
    with monkeypatch.context() as patch:
        patch.setattr(
            member_score, "ChainMap", lambda overrides, base: base | overrides
        )
        return add_returns(episodes, closes, selections)


def test_add_returns_chainmap_matches_union_oracle_without_copying_or_mutating_inputs(
    monkeypatch,
):
    class NoIterationMapping(Mapping):
        def __init__(self, values):
            self.values = values

        def __getitem__(self, key):
            return self.values[key]

        def __iter__(self):
            raise AssertionError("add_returns must not iterate/copy the closes mapping")

        def __len__(self):
            return len(self.values)

    episodes = pd.DataFrame(
        {
            "person_id": ["p1", "p2", "p3", "p4", "p5", "p6"],
            "ticker": ["AAA", "BBB", "CCC", "DDD", "EEE", "COR"],
            "transaction_date": pd.to_datetime(
                [
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-05",
                    "2024-01-08",
                    "2021-08-04",
                ]
            ),
            "disclosure_date": pd.to_datetime(
                [
                    "2024-01-10",
                    "2024-01-11",
                    "2024-01-12",
                    "2024-01-13",
                    "2024-01-16",
                    "2021-08-10",
                ]
            ),
            "n_filings": [1, 2, 1, 3, 1, 1],
        }
    )

    def close(value, generation="g1", status="comparable"):
        return float(value), generation, status, _PRICE_BASIS

    closes = {}
    windows = {}
    for index, row in episodes.iloc[:5].iterrows():
        entry, exit_date = return_window(row["transaction_date"], StartRule.ON_OR_AFTER)
        windows[index] = entry, exit_date
        closes[(row["ticker"], entry.value)] = close(100 + index)
        closes[(row["ticker"], exit_date.value)] = close(110 + index)
        closes[("SPY", entry.value)] = close(400)
        closes[("SPY", exit_date.value)] = close(420)

    terminal_date = pd.Timestamp("2024-02-14")
    closes[("SPY", terminal_date.value)] = close(405)
    selections = {
        0: {
            "endpoint_closes": {
                ("AAA", windows[0][0].value): close(90),
                ("AAA", windows[0][1].value): close(130),
            },
            "window_status": "certified",
        },
        1: {
            "entry_date": windows[1][0],
            "exit_date": terminal_date,
            "endpoint_closes": {
                ("BBB", windows[1][0].value): close(95),
                ("BBB", terminal_date.value): close(125),
            },
            "terminal": True,
            "terminal_status": "accepted",
            "window_status": "certified",
            "terminal_kind": "acquisition",
            "terminal_event_date": pd.Timestamp("2024-02-15"),
            "terminal_evidence_available_date": pd.Timestamp("2024-02-16"),
            "terminal_source": "issuer-test",
            "terminal_reference": "release-1",
        },
        2: {
            "endpoint_closes": {
                ("CCC", windows[2][0].value): close(101),
                ("CCC", windows[2][1].value): close(115),
            },
            "window_status": "certified",
        },
        3: {
            "endpoint_closes": {
                ("DDD", windows[3][0].value): close(100, "g2"),
                ("DDD", windows[3][1].value): close(115, "g3"),
            },
            "window_status": "certified",
        },
        5: {
            "window_status": "historical_issuer_unavailable",
            "terminal_status": "historical_issuer_unavailable",
        },
    }
    # Exercise the missing-benchmark path for CCC while leaving its stock closes available.
    closes.pop(("SPY", windows[2][1].value))

    episodes_before = episodes.copy(deep=True)
    closes_before = closes.copy()
    selections_before = deepcopy(selections)
    guarded_closes = NoIterationMapping(closes)
    guarded_selections = {
        index: {
            **selection,
            **(
                {"endpoint_closes": NoIterationMapping(selection["endpoint_closes"])}
                if selection.get("endpoint_closes")
                else {}
            ),
        }
        for index, selection in selections.items()
    }

    actual = add_returns(episodes, guarded_closes, guarded_selections)

    assert episodes.equals(episodes_before)
    assert closes == closes_before
    assert selections == selections_before
    expected = _union_add_returns_oracle(monkeypatch, episodes, closes, selections)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual["q1_status"].tolist() == [
        "ok",
        "ok",
        "missing_price",
        "noncomparable",
        "ok",
        "noncomparable",
    ]
    assert actual.loc[0, "q1_entry_close"] == 90.0
    assert actual.loc[0, "q1_exit_close"] == 130.0
    assert actual.loc[1, "q1_exit"] == terminal_date
    assert actual.loc[1, "q1_outcome_available_date"] == pd.Timestamp("2024-02-16")


def test_q2_after_disclosure_start_rule_is_unchanged():
    disclosed = pd.Timestamp("2024-01-03")
    entry, exit_date = return_window(disclosed, StartRule.AFTER)
    assert entry == pd.Timestamp("2024-01-04")
    prices = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "date": day,
                "close": close,
                "price_generation_id": "g1",
                "comparability_status": "comparable",
                "price_generation_basis": _PRICE_BASIS,
            }
            for ticker, day, close in [
                ("AAA", entry, 100.0),
                ("AAA", exit_date, 121.0),
                ("SPY", entry, 400.0),
                ("SPY", exit_date, 420.0),
            ]
        ]
    )
    closes = endpoint_closes(
        prices,
        {(ticker, day) for ticker in ("AAA", "SPY") for day in (entry, exit_date)},
    )

    value, status = excess_return(closes, "AAA", disclosed, StartRule.AFTER)

    assert status is ReturnStatus.OK
    assert value == pytest.approx(((121 / 100 - 1) - (420 / 400 - 1)) * 100)
