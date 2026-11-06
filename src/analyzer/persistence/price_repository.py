from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from functools import lru_cache
from itertools import combinations
from types import MappingProxyType
from typing import Final

import duckdb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
)
from pandas.tseries.offsets import CustomBusinessDay

from analyzer.ticker_resolver import TickerResolver
from analyzer.price_index import historical_price_exclusion

logger = logging.getLogger(__name__)


def ex_dividend_map(db, symbols: list[str], as_of_date) -> dict | None:
    """Known ex-dates per ticker inside the 7-day contamination window.

    Accept a database wrapper or connection. An unavailable dividends table
    is None, distinct from an available table with no matching ex-dates;
    receipts record that source state explicitly.
    """
    if not symbols:
        return {}
    try:
        connection = getattr(db, "conn", db)
        rows = connection.execute(
            "SELECT ticker, ex_date FROM dividends "
            "WHERE ticker = ANY(?) AND ex_date > ? AND ex_date <= ?",
            [symbols, as_of_date - timedelta(days=7), as_of_date],
        ).fetchall()
    except Exception:
        return None
    out: dict[str, list] = {}
    for ticker, ex_date in rows:
        out.setdefault(str(ticker).strip().upper(), []).append(ex_date)
    return out


def _nyse_new_year_observance(day: pd.Timestamp) -> pd.Timestamp | None:
    """NYSE does not observe a Saturday New Year on the preceding Friday."""
    if day.weekday() == 5:
        return None
    if day.weekday() == 6:
        return day + pd.Timedelta(days=1)
    return day


class _NYSEHolidayCalendar(AbstractHolidayCalendar):
    """NYSE trading-day closures.

    ``USFederalHolidayCalendar`` is wrong for equity prices: it includes
    Columbus Day and Veterans Day (regular NYSE trading days) and omits
    Good Friday (an NYSE closure). Building the calendar from the actual
    NYSE closure rules keeps ``get_missing`` honest about missing prices.
    """

    rules = [
        Holiday(
            "New Year's Day",
            month=1,
            day=1,
            observance=_nyse_new_year_observance,
        ),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday(
            "Juneteenth National Independence Day",
            month=6,
            day=19,
            start_date="2022-01-01",
            observance=nearest_workday,
        ),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
        # One-off full-session closures are not covered by recurring holiday
        # rules. Keep them explicit so a valid cache is not treated as missing
        # and entries do not target a day when the exchange was closed.
        Holiday(
            "National Day of Mourning for George H.W. Bush",
            month=12,
            day=5,
            start_date="2018-12-05",
            end_date="2018-12-05",
        ),
        Holiday(
            "National Day of Mourning for Jimmy Carter",
            month=1,
            day=9,
            start_date="2025-01-09",
            end_date="2025-01-09",
        ),
    ]


NYSE_HOLIDAYS: Final = _NYSEHolidayCalendar()
_NYSE_BUSINESS_DAY = CustomBusinessDay(calendar=NYSE_HOLIDAYS)


def _normalize_session_date(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tz is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp.normalize()


def nyse_sessions(start, end) -> pd.DatetimeIndex:
    """Return expected full NYSE sessions for an inclusive date range."""
    start_ts = _normalize_session_date(start)
    end_ts = _normalize_session_date(end)
    if end_ts < start_ts:
        return pd.DatetimeIndex([])
    weekdays = pd.bdate_range(start_ts, end_ts)
    holidays = NYSE_HOLIDAYS.holidays(start=start_ts, end=end_ts)
    return weekdays.difference(holidays)


@lru_cache(maxsize=8192)
def _next_nyse_session_ns(day_ns: int) -> int:
    day_ts = pd.Timestamp(day_ns)
    return pd.Timestamp(day_ts + _NYSE_BUSINESS_DAY).value


def next_nyse_session(day) -> pd.Timestamp:
    day_ts = _normalize_session_date(day)
    return pd.Timestamp(_next_nyse_session_ns(day_ts.value))


@lru_cache(maxsize=8192)
def _previous_nyse_session_ns(day_ns: int) -> int:
    day_ts = pd.Timestamp(day_ns)
    return pd.Timestamp(_NYSE_BUSINESS_DAY.rollback(day_ts)).value


def previous_nyse_session(day) -> pd.Timestamp:
    day_ts = _normalize_session_date(day)
    return pd.Timestamp(_previous_nyse_session_ns(day_ts.value))


class TerminalEventKind(str, Enum):
    ACQUISITION = "acquisition"
    DELISTING = "delisting"


@dataclass(frozen=True, slots=True)
class TerminalEventEvidence:
    """Caller-supplied event and last-trade evidence with public availability."""

    kind: TerminalEventKind
    event_date: date
    last_trade_date: date
    # Earliest date this evidence was publicly available; distinct from an
    # effective/event date, which may occur after the final trading session.
    evidence_available_date: date
    source: str
    reference: str


@dataclass(frozen=True, slots=True)
class TerminalClose:
    ticker: str
    exit_date: date
    close: float
    generation_id: str
    basis: str
    comparability_status: str
    reason: str
    event_kind: TerminalEventKind
    event_date: date
    evidence_available_date: date
    evidence_source: str
    evidence_reference: str


class TerminalCloseUnavailable(str, Enum):
    HISTORICAL_ISSUER_UNAVAILABLE = "historical_issuer_unavailable"
    INVALID_TICKER = "invalid_ticker"
    INVALID_DATES = "invalid_dates"
    INVALID_EVENT_EVIDENCE = "invalid_event_evidence"
    EVENT_OUTSIDE_WINDOW = "event_outside_window"
    LAST_TRADE_NOT_SESSION = "last_trade_not_session"
    GENERATION_METADATA_UNAVAILABLE = "generation_metadata_unavailable"
    GENERATION_UNAVAILABLE = "generation_unavailable"
    NONCOMPARABLE_GENERATION = "noncomparable_generation"
    NOT_ADJUSTED_BASIS = "not_adjusted_basis"
    NO_OBSERVED_CLOSE = "no_observed_close"
    EVENT_EVIDENCE_CONFLICTS_WITH_PRICES = "event_evidence_conflicts_with_prices"


class WindowUnavailableReason(str, Enum):
    HISTORICAL_ISSUER_UNAVAILABLE = "historical_issuer_unavailable"
    INVALID_TICKER = "invalid_ticker"
    INVALID_DATES = "invalid_dates"
    ENDPOINT_NOT_SESSION = "endpoint_not_session"
    GENERATION_METADATA_UNAVAILABLE = "generation_metadata_unavailable"
    CORPORATE_ACTIONS_UNAVAILABLE = "corporate_actions_unavailable"
    NO_GENERATION_DATA = "no_generation_data"
    NO_ADJUSTED_GENERATION = "no_adjusted_generation"
    ENDPOINTS_UNAVAILABLE = "endpoints_unavailable"
    INVALID_GENERATION_EVIDENCE = "invalid_generation_evidence"
    INSUFFICIENT_GENERATIONS = "insufficient_generations"
    INSUFFICIENT_WINDOW_OBSERVATIONS = "insufficient_window_observations"
    WINDOW_NOT_COMPARABLE = "window_not_comparable"
    INVALID_BATCH_EVIDENCE = "invalid_batch_evidence"
    EVIDENCE_OUT_OF_SCOPE = "evidence_out_of_scope"


@dataclass(frozen=True, slots=True)
class ComparablePriceWindow:
    ticker: str
    entry_date: date
    entry_close: float
    entry_adjustment_factor: float
    exit_date: date
    exit_close: float
    exit_adjustment_factor: float
    generation_id: str
    basis: str
    comparability_status: str
    evidence: dict


@dataclass(frozen=True, slots=True)
class WindowUnavailable:
    reason: WindowUnavailableReason
    detail: str
    evidence: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ComparableWindowEvidence:
    """Caller-owned, bounded read snapshot reused for requested price windows."""

    tickers: tuple[str, ...]
    start_date: date
    end_date: date
    _price_rows: pd.DataFrame = field(repr=False, compare=False)
    _states: Mapping[str, tuple[str | None, str | None]] = field(
        repr=False, compare=False
    )
    _dividends: pd.DataFrame = field(repr=False, compare=False)
    _price_slices: Mapping[str, tuple[int, int]] = field(repr=False, compare=False)
    _dividend_slices: Mapping[str, tuple[int, int]] = field(
        repr=False, compare=False
    )


def _terminal_date(value) -> date | None:
    try:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            return None
        if timestamp.tz is not None:
            timestamp = timestamp.tz_localize(None)
        return timestamp.normalize().date()
    except (TypeError, ValueError, OverflowError):
        return None


def _contiguous_group_slices(frame: pd.DataFrame, column: str) -> Mapping[str, tuple[int, int]]:
    return MappingProxyType(
        {
            str(key): (int(indices[0]), int(indices[-1]) + 1)
            for key, indices in frame.groupby(
                column, sort=False, observed=True
            ).indices.items()
            if len(indices)
        }
    )


class PriceRepository:
    def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
        self.conn = conn

    def get_terminal_close(
        self,
        ticker: str,
        *,
        entry_date,
        horizon_end,
        event_evidence: TerminalEventEvidence | None,
    ) -> TerminalClose | TerminalCloseUnavailable:
        """Return an evidenced, observed final adjusted close or why unavailable.

        ``last_trade_date`` is required evidence, not inferred from the last
        stored row: an incomplete or stale price series cannot manufacture a
        terminal exit. The exact ticker is queried, with no successor mapping.
        """
        symbol = str(ticker).strip().upper() if isinstance(ticker, str) else ""
        if not symbol:
            return TerminalCloseUnavailable.INVALID_TICKER

        entry = _terminal_date(entry_date)
        end = _terminal_date(horizon_end)
        if entry is None or end is None or entry > end:
            return TerminalCloseUnavailable.INVALID_DATES
        if historical_price_exclusion(symbol, entry):
            return TerminalCloseUnavailable.HISTORICAL_ISSUER_UNAVAILABLE

        if not isinstance(event_evidence, TerminalEventEvidence):
            return TerminalCloseUnavailable.INVALID_EVENT_EVIDENCE
        try:
            event_kind = TerminalEventKind(event_evidence.kind)
        except (TypeError, ValueError):
            return TerminalCloseUnavailable.INVALID_EVENT_EVIDENCE
        event_day = _terminal_date(event_evidence.event_date)
        last_trade_day = _terminal_date(event_evidence.last_trade_date)
        evidence_available_day = _terminal_date(event_evidence.evidence_available_date)
        if (
            event_day is None
            or last_trade_day is None
            or evidence_available_day is None
            or not isinstance(event_evidence.source, str)
            or not event_evidence.source.strip()
            or not isinstance(event_evidence.reference, str)
            or not event_evidence.reference.strip()
        ):
            return TerminalCloseUnavailable.INVALID_EVENT_EVIDENCE
        if not entry <= event_day <= end:
            return TerminalCloseUnavailable.EVENT_OUTSIDE_WINDOW
        if not entry <= last_trade_day <= event_day:
            return TerminalCloseUnavailable.INVALID_EVENT_EVIDENCE
        if pd.Timestamp(last_trade_day) not in nyse_sessions(
            last_trade_day, last_trade_day
        ):
            return TerminalCloseUnavailable.LAST_TRADE_NOT_SESSION

        schema_tables = {
            row[0]
            for row in self.conn.execute(
                "SELECT table_name FROM duckdb_tables() "
                "WHERE table_name IN (?, ?, ?)",
                [
                    "price_generation_state",
                    "price_generation_values",
                    "price_generations",
                ],
            ).fetchall()
        }
        if len(schema_tables) != 3:
            return TerminalCloseUnavailable.GENERATION_METADATA_UNAVAILABLE

        state = self.conn.execute(
            "SELECT served_generation, comparability "
            "FROM price_generation_state WHERE ticker=?",
            [symbol],
        ).fetchone()
        if state is None or not state[0] or not str(state[0]).strip():
            return TerminalCloseUnavailable.GENERATION_UNAVAILABLE
        generation, comparability = state
        if comparability != "comparable":
            return TerminalCloseUnavailable.NONCOMPARABLE_GENERATION

        # Local import avoids a module-level cycle through price_source/database.
        from analyzer.price_source import _PRICE_BASIS

        row = self.conn.execute(
            "SELECT v.date, v.close, v.generation, v.basis, g.basis, s.comparability "
            "FROM price_generation_values v "
            "JOIN price_generation_state s ON s.ticker=v.ticker "
            "AND s.served_generation=v.generation "
            "JOIN price_generations g ON g.ticker=v.ticker "
            "AND g.generation=v.generation "
            "WHERE v.ticker=? AND v.generation=? AND v.date=?",
            [symbol, generation, last_trade_day],
        ).fetchone()
        if row is None:
            return TerminalCloseUnavailable.NO_OBSERVED_CLOSE
        (
            price_date,
            close,
            row_generation,
            value_basis,
            generation_basis,
            row_status,
        ) = row
        if row_status != "comparable" or row_generation != generation:
            return TerminalCloseUnavailable.NONCOMPARABLE_GENERATION
        if value_basis != _PRICE_BASIS or generation_basis != _PRICE_BASIS:
            return TerminalCloseUnavailable.NOT_ADJUSTED_BASIS
        if close is None or not np.isfinite(float(close)) or float(close) <= 0:
            return TerminalCloseUnavailable.NO_OBSERVED_CLOSE

        later_row = self.conn.execute(
            "SELECT 1 FROM price_generation_values "
            "WHERE ticker=? AND generation=? AND date>? AND date<=? LIMIT 1",
            [symbol, generation, last_trade_day, end],
        ).fetchone()
        if later_row is not None:
            return TerminalCloseUnavailable.EVENT_EVIDENCE_CONFLICTS_WITH_PRICES

        return TerminalClose(
            ticker=symbol,
            exit_date=pd.Timestamp(price_date).date(),
            close=float(close),
            generation_id=str(generation),
            basis=str(generation_basis),
            comparability_status=str(row_status),
            reason="terminal",
            event_kind=event_kind,
            event_date=event_day,
            evidence_available_date=evidence_available_day,
            evidence_source=event_evidence.source.strip(),
            evidence_reference=event_evidence.reference.strip(),
        )

    def prepare_comparable_windows(
        self, tickers: list[str], start_date, end_date
    ) -> ComparableWindowEvidence | WindowUnavailable:
        """Load bounded generation, state, and action evidence for reuse.

        The returned frozen context belongs to the caller and this repository
        snapshot. Its compact categorical frames contain only requested tickers
        and the inclusive date range; no module-level cache is retained.
        """
        try:
            requested = list(tickers)
        except TypeError:
            return WindowUnavailable(
                WindowUnavailableReason.INVALID_TICKER,
                "tickers must be an iterable of non-empty symbols",
            )
        if any(not isinstance(ticker, str) or not ticker.strip() for ticker in requested):
            return WindowUnavailable(
                WindowUnavailableReason.INVALID_TICKER,
                "tickers must contain only non-empty symbols",
            )
        symbols = tuple(sorted({ticker.strip().upper() for ticker in requested}))
        start = _terminal_date(start_date)
        end = _terminal_date(end_date)
        if start is None or end is None or start > end:
            return WindowUnavailable(
                WindowUnavailableReason.INVALID_DATES,
                "start_date and end_date must be valid and ordered",
            )

        empty_prices = pd.DataFrame(
            columns=[
                "ticker", "generation", "date", "close", "adjustment_factor",
                "value_basis", "generation_basis", "created_at",
            ]
        )
        empty_dividends = pd.DataFrame(columns=["ticker", "ex_date", "cash_amount"])
        if not symbols:
            return ComparableWindowEvidence(
                symbols,
                start,
                end,
                empty_prices,
                MappingProxyType({}),
                empty_dividends,
                MappingProxyType({}),
                MappingProxyType({}),
            )

        table_names = {
            row[0]
            for row in self.conn.execute(
                "SELECT table_name FROM duckdb_tables() "
                "WHERE table_name IN (?, ?, ?, ?)",
                [
                    "price_generation_state",
                    "price_generation_values",
                    "price_generations",
                    "dividends",
                ],
            ).fetchall()
        }
        required_columns = {
            "price_generation_state": {"ticker", "served_generation", "comparability"},
            "price_generation_values": {
                "ticker", "generation", "date", "close", "adjustment_factor", "basis"
            },
            "price_generations": {"ticker", "generation", "basis", "created_at"},
            "dividends": {"ticker", "ex_date", "cash_amount"},
        }
        missing_tables = set(required_columns) - table_names
        if missing_tables:
            is_action_table = missing_tables == {"dividends"}
            return WindowUnavailable(
                WindowUnavailableReason.CORPORATE_ACTIONS_UNAVAILABLE
                if is_action_table
                else WindowUnavailableReason.GENERATION_METADATA_UNAVAILABLE,
                "missing required tables: " + ", ".join(sorted(missing_tables)),
            )
        for table, required in required_columns.items():
            columns = {
                row[1]
                for row in self.conn.execute(f"PRAGMA table_info('{table}')").fetchall()
            }
            if not required.issubset(columns):
                reason = (
                    WindowUnavailableReason.CORPORATE_ACTIONS_UNAVAILABLE
                    if table == "dividends"
                    else WindowUnavailableReason.GENERATION_METADATA_UNAVAILABLE
                )
                return WindowUnavailable(
                    reason, f"{table} lacks required columns: {sorted(required - columns)}"
                )

        # Local import avoids a module-level cycle through price_source/database.
        from analyzer.price_source import _PRICE_BASIS

        symbols_list = list(symbols)
        action_tickers = sorted(
            set(symbols_list)
            | {
                TickerResolver.RENAME_MAP.get(symbol, (symbol, ""))[0]
                for symbol in symbols
            }
        )
        price_rows = self.conn.execute(
            "SELECT v.ticker, v.generation, v.date, v.close, "
            "v.adjustment_factor, v.basis AS value_basis, "
            "g.basis AS generation_basis, g.created_at "
            "FROM price_generation_values v "
            "JOIN price_generations g ON g.ticker=v.ticker "
            "AND g.generation=v.generation "
            "WHERE v.ticker IN (SELECT UNNEST(?)) "
            "AND v.date BETWEEN ? AND ? "
            "AND v.basis=? AND g.basis=? "
            "ORDER BY v.ticker, v.generation, v.date",
            [symbols_list, start, end, _PRICE_BASIS, _PRICE_BASIS],
        ).fetchdf()
        if price_rows.empty:
            price_rows = empty_prices
        else:
            price_rows["date"] = pd.to_datetime(
                price_rows["date"], errors="coerce"
            ).dt.normalize()
            for column in ("ticker", "generation", "value_basis", "generation_basis"):
                price_rows[column] = price_rows[column].astype("category")

        states_frame = self.conn.execute(
            "SELECT ticker, served_generation, comparability "
            "FROM price_generation_state "
            "WHERE ticker IN (SELECT UNNEST(?)) ORDER BY ticker",
            [symbols_list],
        ).fetchdf()
        states = MappingProxyType(
            {
                str(row.ticker): (
                    None if pd.isna(row.served_generation) else str(row.served_generation),
                    None if pd.isna(row.comparability) else str(row.comparability),
                )
                for row in states_frame.itertuples(index=False)
            }
        )

        dividends = self.conn.execute(
            "SELECT ticker, ex_date, cash_amount FROM dividends "
            "WHERE ticker IN (SELECT UNNEST(?)) AND ex_date BETWEEN ? AND ? "
            "ORDER BY ticker, ex_date",
            [action_tickers, start, end],
        ).fetchdf()
        if dividends.empty:
            dividends = empty_dividends
        else:
            dividends["ex_date"] = pd.to_datetime(
                dividends["ex_date"], errors="coerce"
            ).dt.normalize()
            dividends["ticker"] = dividends["ticker"].astype("category")

        return ComparableWindowEvidence(
            symbols,
            start,
            end,
            price_rows,
            states,
            dividends,
            _contiguous_group_slices(price_rows, "ticker"),
            _contiguous_group_slices(dividends, "ticker"),
        )

    def get_comparable_window(
        self,
        ticker: str,
        *,
        entry_date,
        exit_date,
        evidence: ComparableWindowEvidence | None = None,
    ) -> ComparablePriceWindow | WindowUnavailable:
        """Certify exact endpoint closes using only stored evidence in the window.

        ``comparability_status`` is window-local. This method does not publish
        or modify the ticker's global generation state.
        """
        symbol = str(ticker).strip().upper() if isinstance(ticker, str) else ""
        if not symbol:
            return WindowUnavailable(
                WindowUnavailableReason.INVALID_TICKER, "ticker is empty"
            )

        entry = _terminal_date(entry_date)
        exit_day = _terminal_date(exit_date)
        if entry is None or exit_day is None or entry > exit_day:
            return WindowUnavailable(
                WindowUnavailableReason.INVALID_DATES,
                "entry_date and exit_date must be valid and ordered",
            )
        identity_issue = historical_price_exclusion(symbol, entry)
        if identity_issue:
            return WindowUnavailable(WindowUnavailableReason.HISTORICAL_ISSUER_UNAVAILABLE, identity_issue)
        for endpoint in (entry, exit_day):
            if pd.Timestamp(endpoint) not in nyse_sessions(endpoint, endpoint):
                return WindowUnavailable(
                    WindowUnavailableReason.ENDPOINT_NOT_SESSION,
                    f"{endpoint.isoformat()} is not an NYSE session",
                )

        if evidence is None:
            evidence = self.prepare_comparable_windows([symbol], entry, exit_day)
            if isinstance(evidence, WindowUnavailable):
                return evidence
        elif not isinstance(evidence, ComparableWindowEvidence):
            return WindowUnavailable(
                WindowUnavailableReason.INVALID_BATCH_EVIDENCE,
                "evidence must be returned by prepare_comparable_windows",
            )
        if (
            symbol not in evidence.tickers
            or entry < evidence.start_date
            or exit_day > evidence.end_date
        ):
            return WindowUnavailable(
                WindowUnavailableReason.EVIDENCE_OUT_OF_SCOPE,
                "ticker or requested dates are outside the prepared evidence",
            )

        price_bounds = evidence._price_slices.get(symbol)
        stored = (
            evidence._price_rows.iloc[slice(*price_bounds)]
            if price_bounds is not None
            else evidence._price_rows.iloc[0:0]
        )
        if not stored.empty:
            stored = stored.loc[
                stored["date"].between(pd.Timestamp(entry), pd.Timestamp(exit_day))
            ].copy()
        if stored.empty:
            return WindowUnavailable(
                WindowUnavailableReason.NO_GENERATION_DATA,
                "no stored adjusted-generation rows overlap the requested window",
            )

        # Local imports avoid a module-level cycle through price_source/database.
        from analyzer.price_source import (
            _PRICE_BASIS,
            certify_adjusted_price_generations,
        )

        state = evidence._states.get(symbol)
        served_generation, served_status = state if state else (None, None)

        stored["date"] = pd.to_datetime(stored["date"], errors="coerce").dt.normalize()
        frames: dict[str, pd.DataFrame] = {}
        created_at: dict[str, int] = {}
        rejected_basis = 0
        rejected_endpoints = 0
        rejected_values = 0
        for generation, group in stored.groupby(
            "generation", sort=True, dropna=True, observed=True
        ):
            generation_id = str(generation)
            if (
                group["value_basis"].isna().any()
                or group["generation_basis"].isna().any()
                or not group["value_basis"].eq(_PRICE_BASIS).all()
                or not group["generation_basis"].eq(_PRICE_BASIS).all()
            ):
                rejected_basis += 1
                continue

            dates = pd.DatetimeIndex(group["date"])
            if dates.hasnans or dates.has_duplicates:
                rejected_values += 1
                continue
            if pd.Timestamp(entry) not in dates or pd.Timestamp(exit_day) not in dates:
                rejected_endpoints += 1
                continue

            closes = pd.to_numeric(group["close"], errors="coerce").to_numpy(
                dtype="float64"
            )
            factors = pd.to_numeric(
                group["adjustment_factor"], errors="coerce"
            ).to_numpy(dtype="float64")
            if (
                not np.isfinite(closes).all()
                or not np.isfinite(factors).all()
                or (closes <= 0).any()
                or (factors <= 0).any()
            ):
                rejected_values += 1
                continue

            frame = pd.DataFrame(
                {
                    "date": dates,
                    "close": closes,
                    "adjustment_factor": factors,
                }
            ).sort_values("date", ignore_index=True)
            frames[generation_id] = frame
            created = group["created_at"].iloc[0]
            created_at[generation_id] = (
                int(pd.Timestamp(created).value) if pd.notna(created) else -1
            )

        if len(frames) < 2:
            if not frames and rejected_values:
                reason = WindowUnavailableReason.INVALID_GENERATION_EVIDENCE
                detail = "stored window closes or adjustment factors are invalid"
            elif not frames and rejected_endpoints:
                reason = WindowUnavailableReason.ENDPOINTS_UNAVAILABLE
                detail = "no adjusted generation contains both exact endpoint dates"
            elif not frames and rejected_basis:
                reason = WindowUnavailableReason.NO_ADJUSTED_GENERATION
                detail = "no stored window generation uses the adjusted-close basis"
            else:
                reason = WindowUnavailableReason.INSUFFICIENT_GENERATIONS
                detail = (
                    f"{len(frames)} valid stored window generation(s); two distinct "
                    "stored generations are required for certification"
                )
            return WindowUnavailable(
                reason,
                detail,
                {
                    "valid_generations": tuple(sorted(frames)),
                    "rejected_basis": rejected_basis,
                    "rejected_endpoints": rejected_endpoints,
                    "rejected_values": rejected_values,
                },
            )

        # Dividend evidence follows the provider symbol for true renames only;
        # acquisitions remain the disclosed security and never borrow acquirer actions.
        action_ticker = TickerResolver.RENAME_MAP.get(symbol, (symbol, ""))[0]
        action_bounds = evidence._dividend_slices.get(action_ticker)
        action_rows = (
            evidence._dividends.iloc[slice(*action_bounds)]
            if action_bounds is not None
            else evidence._dividends.iloc[0:0]
        )
        if not action_rows.empty:
            actions = action_rows.loc[
                action_rows["ex_date"].between(
                    pd.Timestamp(entry), pd.Timestamp(exit_day)
                ),
                ["ex_date", "cash_amount"],
            ].copy()
        else:
            actions = pd.DataFrame(columns=["ex_date", "cash_amount"])
        if not actions.empty:
            action_dates = pd.to_datetime(actions["ex_date"], errors="coerce")
            amounts = pd.to_numeric(actions["cash_amount"], errors="coerce")
            if (
                action_dates.isna().any()
                or amounts.isna().any()
                or not np.isfinite(amounts.to_numpy(dtype="float64")).all()
                or amounts.le(0).any()
            ):
                return WindowUnavailable(
                    WindowUnavailableReason.CORPORATE_ACTIONS_UNAVAILABLE,
                    "window dividend evidence contains invalid dates or amounts",
                    {"action_ticker": action_ticker},
                )
            actions = pd.DataFrame(
                {"ex_date": action_dates.dt.normalize(), "cash_amount": amounts}
            )

        pair_results = []
        for pair in combinations(sorted(frames), 2):
            certification = certify_adjusted_price_generations(
                {generation: frames[generation] for generation in pair}, actions
            )
            pair_results.append((pair, certification))
        certified_pairs = [
            (pair, certification)
            for pair, certification in pair_results
            if certification.get("certified")
        ]
        if not certified_pairs:
            details = tuple(
                {
                    "generations": pair,
                    "reason": certification.get("reason", "uncertified"),
                    "stats": certification.get("stats", {}),
                }
                for pair, certification in pair_results
            )
            reason = (
                WindowUnavailableReason.INSUFFICIENT_WINDOW_OBSERVATIONS
                if entry == exit_day
                else WindowUnavailableReason.WINDOW_NOT_COMPARABLE
            )
            return WindowUnavailable(
                reason,
                "no stored generation pair certifies this exact window",
                {"pairs": details},
            )

        served_pairs = [
            item for item in certified_pairs if served_generation in item[0]
        ]
        selection_pool = served_pairs or certified_pairs

        def pair_recency(item):
            pair, _ = item
            return (
                tuple(sorted(created_at[generation] for generation in pair)),
                tuple(sorted(pair)),
            )

        selected_pair, certification = max(selection_pool, key=pair_recency)
        generation_id = (
            served_generation
            if served_generation in selected_pair
            else certification["generation_id"]
        )
        selected = frames[generation_id].set_index("date")
        entry_row = selected.loc[pd.Timestamp(entry)]
        exit_row = selected.loc[pd.Timestamp(exit_day)]
        action_evidence = tuple(
            (pd.Timestamp(day).date().isoformat(), float(amount))
            for day, amount in zip(actions["ex_date"], actions["cash_amount"])
        )
        evidence = {
            "scope": "requested_window",
            "generation_pair": tuple(selected_pair),
            "certification": certification,
            "served_generation": served_generation,
            "served_global_comparability": served_status,
            "selected_served_generation": generation_id == served_generation,
            "action_ticker": action_ticker,
            "window_corporate_actions": action_evidence,
        }
        return ComparablePriceWindow(
            ticker=symbol,
            entry_date=entry,
            entry_close=float(entry_row["close"]),
            entry_adjustment_factor=float(entry_row["adjustment_factor"]),
            exit_date=exit_day,
            exit_close=float(exit_row["close"]),
            exit_adjustment_factor=float(exit_row["adjustment_factor"]),
            generation_id=str(generation_id),
            basis=_PRICE_BASIS,
            comparability_status="comparable",
            evidence=evidence,
        )

    def get(self, tickers: list[str], start_date: date, end_date: date) -> pd.DataFrame:
        if not tickers:
            return pd.DataFrame()

        result = self.conn.execute(
            """
            SELECT date, ticker, close
            FROM prices
            WHERE ticker IN (SELECT UNNEST(?))
              AND date BETWEEN ? AND ?
              AND close > 0
              AND isfinite(close)
            ORDER BY date, ticker
        """,
            [tickers, start_date, end_date],
        ).fetchdf()

        if result.empty:
            return pd.DataFrame()

        pivot = result.pivot(index="date", columns="ticker", values="close")
        return pivot

    def upsert(self, df: pd.DataFrame) -> None:
        if df.empty:
            return

        normalized = df.copy()
        try:
            index = pd.DatetimeIndex(pd.to_datetime(normalized.index))
        except (TypeError, ValueError) as exc:
            raise ValueError("Price index must contain valid dates") from exc
        if index.tz is not None:
            index = index.tz_localize(None)
        index = index.normalize()
        if index.has_duplicates:
            raise ValueError("Price index contains duplicate calendar dates")
        normalized.index = index

        df_reset = normalized.reset_index().copy()
        index_col_name = df_reset.columns[0]
        prices_long = df_reset.melt(
            id_vars=[index_col_name], var_name="ticker", value_name="close"
        )
        prices_long = prices_long.rename(columns={index_col_name: "date"})
        prices_long["close"] = pd.to_numeric(prices_long["close"], errors="coerce")
        has_close = prices_long["close"].notna()
        valid_close = (
            has_close
            & np.isfinite(prices_long["close"])
            & (prices_long["close"] > 0)
        )
        rejected = int((has_close & ~valid_close).sum())
        if rejected:
            logger.warning("Rejected %d non-finite or non-positive price observations", rejected)
        prices_long = prices_long.loc[valid_close]
        if prices_long.empty:
            return

        self.conn.execute("""
            INSERT INTO prices (ticker, date, close)
            SELECT ticker, date, close
            FROM prices_long
            ON CONFLICT (ticker, date) DO UPDATE SET
                close = EXCLUDED.close
        """)

    def get_missing(
        self, tickers: list[str], start_date: date, end_date: date
    ) -> tuple[list[str], list[pd.Timestamp]]:
        if not tickers:
            return [], []

        required_dates = nyse_sessions(start_date, end_date)
        if required_dates.empty:
            return [], []

        existing = self.conn.execute(
            """
            SELECT DISTINCT ticker, date
            FROM prices
            WHERE ticker IN (SELECT UNNEST(?))
              AND date BETWEEN ? AND ?
              AND close > 0
              AND isfinite(close)
        """,
            [tickers, start_date, end_date],
        ).fetchdf()

        if existing.empty:
            return tickers, required_dates.to_list()

        existing_tickers = set(existing["ticker"].unique())
        missing_tickers = [t for t in tickers if t not in existing_tickers]

        existing["date"] = pd.to_datetime(existing["date"])
        required_dates_set = set(required_dates)
        per_ticker_dates = existing.groupby("ticker")["date"].apply(set)

        tickers_with_gaps = list(missing_tickers)
        gap_dates: set[pd.Timestamp] = set()
        for ticker in tickers:
            if ticker not in per_ticker_dates.index:
                gap_dates.update(required_dates_set)
                continue

            ticker_dates = per_ticker_dates[ticker]
            gaps = required_dates_set - ticker_dates
            if gaps:
                tickers_with_gaps.append(ticker)
                gap_dates.update(gaps)

        if tickers_with_gaps:
            missing_dates_list = sorted(gap_dates)
            logger.debug(
                "Per-ticker price gaps: %d tickers with missing dates (%d distinct dates)",
                len(tickers_with_gaps),
                len(missing_dates_list),
            )
            return tickers_with_gaps, missing_dates_list

        return [], []

    def get_entry_prices(
        self,
        tickers: list[str],
        start_date: date,
        end_date: date,
        resolver: TickerResolver | None = None,
    ) -> pd.DataFrame:
        if not tickers:
            return pd.DataFrame()

        if resolver is None:
            resolver = TickerResolver()

        # Entry identity is resolved at the public decision boundary. Rename
        # aliases therefore vary by disclosure date, not by the private
        # transaction date that was unavailable to the market at execution.
        pairs = self.conn.execute(
            """
            SELECT DISTINCT ticker, disclosure_date
            FROM canonical_transactions
            WHERE ticker IN (SELECT UNNEST(?))
              AND disclosure_date BETWEEN ? AND ?
            """,
            [tickers, start_date, end_date],
        ).fetchdf()

        if pairs.empty:
            return pd.DataFrame()

        alias_tickers = sorted(resolver.RENAME_MAP)
        map_raw: list[str] = []
        map_disclosure_date: list[object] = []
        map_resolved: list[str] = []
        expanded_tickers: list[str] = []
        seen: set[str] = set()
        for _, pair in pairs.iterrows():
            raw = pair["ticker"]
            disclosure_date = pair["disclosure_date"]
            resolution = resolver.resolve(raw, disclosure_date)
            if resolution.status in {"acquired", "date_required", "pre_listing"}:
                continue
            resolved = resolution.price_symbol
            map_raw.append(raw)
            map_disclosure_date.append(disclosure_date)
            map_resolved.append(resolved)
            for t in (raw, resolved):
                if t not in seen:
                    seen.add(t)
                    expanded_tickers.append(t)

        if not map_raw:
            return pd.DataFrame()

        result = self.conn.execute(
            """
            WITH ticker_map(raw, disclosure_date, resolved) AS (
                SELECT UNNEST(?), UNNEST(?), UNNEST(?)
            ),
            resolved_tickers AS (
                SELECT t.*, COALESCE(tm.resolved, t.ticker) AS resolved_ticker
                FROM canonical_transactions t
                JOIN ticker_map tm
                  ON t.ticker = tm.raw
                 AND t.disclosure_date IS NOT DISTINCT FROM tm.disclosure_date
            )
            SELECT r.member, r.ticker, r.resolved_ticker, r.transaction_date,
                   r.disclosure_date, r.transaction_type, r.owner_code,
                   r.amount_midpoint, r.instrument_type, r.strike_price,
                   r.expiry_date
            FROM resolved_tickers r
            WHERE r.disclosure_date BETWEEN ? AND ?
              AND (r.transaction_date IS NULL OR r.transaction_date <= r.disclosure_date)
            ORDER BY r.ticker, r.transaction_date, r.disclosure_date,
                     r.member, r.transaction_type, r.owner_code, r.id
        """,
            [
                map_raw,
                map_disclosure_date,
                map_resolved,
                start_date,
                end_date,
            ],
        ).fetchdf()

        if result.empty:
            return result.drop(
                columns=[c for c in ("resolved_ticker",) if c in result.columns]
            )

        return self._resolve_next_session_entries(
            result, expanded_tickers, alias_tickers
        )

    def _resolve_next_session_entries(
        self,
        result: pd.DataFrame,
        expanded_tickers: list[str],
        alias_tickers: list[str],
    ) -> pd.DataFrame:
        """Replace candidate rows with executable next-session entry prices.

        Outcomes enter on the next expected NYSE session after disclosure
        (see signals core). The entry price is the exact close on that
        session for the resolved ticker — never the last close on or before
        disclosure. Rows without an exact next-session quote have no
        executable entry and are dropped, matching _entry_prices_from_matrix.
        """
        if result.empty:
            return result.drop(
                columns=[
                    c
                    for c in ("resolved_ticker", "entry_price_date")
                    if c in result.columns
                ]
            )

        result = result.copy()
        result["disclosure_date"] = pd.to_datetime(result["disclosure_date"])
        result["entry_price_date"] = pd.to_datetime(
            [next_nyse_session(d) for d in result["disclosure_date"]]
        )

        min_entry = result["entry_price_date"].min()
        max_entry = result["entry_price_date"].max()
        price_rows = self.conn.execute(
            """
            SELECT ticker, date, close
            FROM prices
            WHERE ticker IN (SELECT UNNEST(?))
              AND date BETWEEN ? AND ?
              AND close > 0
              AND isfinite(close)
        """,
            [expanded_tickers, min_entry.date(), max_entry.date()],
        ).fetchdf()

        if price_rows.empty:
            empty = result.iloc[0:0].copy()
            empty["entry_price"] = pd.Series(dtype=float)
            return empty.drop(
                columns=[
                    c
                    for c in ("resolved_ticker", "entry_price_date")
                    if c in empty.columns
                ]
            )

        price_rows["date"] = pd.to_datetime(price_rows["date"]).dt.normalize()
        lookup = {
            (str(t), pd.Timestamp(d).normalize()): float(c)
            for t, d, c in zip(
                price_rows["ticker"], price_rows["date"], price_rows["close"]
            )
            if pd.notna(c)
        }

        alias_set = {str(t).strip().upper() for t in alias_tickers}
        entry_dates = pd.to_datetime(result["entry_price_date"]).dt.normalize()
        entry_prices: list[float | None] = []
        for (_, row), entry_date in zip(result.iterrows(), entry_dates):
            raw = row["ticker"]
            resolved = row["resolved_ticker"]
            if pd.isna(resolved):
                resolved = raw
            if str(raw).strip().upper() in alias_set:
                candidates = [resolved]
            elif str(resolved) == str(raw):
                candidates = [resolved]
            else:
                candidates = [resolved, raw]
            price: float | None = None
            entry_key = pd.Timestamp(entry_date).normalize()
            for cand in candidates:
                hit = lookup.get((str(cand), entry_key))
                if hit is not None:
                    price = hit
                    break
            entry_prices.append(price)

        result["entry_price"] = entry_prices
        result = result[result["entry_price"].notna()]
        if result.empty:
            return result.drop(
                columns=[
                    c
                    for c in ("resolved_ticker", "entry_price_date")
                    if c in result.columns
                ]
            )

        return result.drop(
            columns=[
                c
                for c in ("resolved_ticker", "entry_price_date")
                if c in result.columns
            ]
        )
