from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from functools import lru_cache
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

_ACTION_TICKER_RESOLVER = TickerResolver()


def _dividend_action_ticker(symbol: str) -> str:
    """Resolve provider symbol owning dividend history for renames and class shares."""
    rename = TickerResolver.RENAME_MAP.get(symbol)
    if rename is not None:
        return rename[0]
    resolution = _ACTION_TICKER_RESOLVER.resolve(symbol)
    if resolution.status == "class_share":
        return resolution.price_symbol
    return symbol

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
def _is_nyse_session_ns(day_ns: int) -> bool:
    """Cached single-day membership in ``nyse_sessions(day, day)``."""
    return len(nyse_sessions(day_ns, day_ns)) == 1


def is_nyse_session(day) -> bool:
    """Return True when ``day`` (normalized) is an NYSE session."""
    return _is_nyse_session_ns(_normalize_session_date(day).value)


@lru_cache(maxsize=8192)
def _previous_nyse_session_ns(day_ns: int) -> int:
    day_ts = pd.Timestamp(day_ns)
    return pd.Timestamp(_NYSE_BUSINESS_DAY.rollback(day_ts)).value


def previous_nyse_session(day) -> pd.Timestamp:
    day_ts = _normalize_session_date(day)
    return pd.Timestamp(_previous_nyse_session_ns(day_ts.value))


def is_nyse_trading_day(d: date) -> tuple[bool, str | None]:
    """Return ``(True, None)`` on an NYSE session, else ``(False, reason)``.

    ``reason`` is ``"weekend"`` or ``"nyse_holiday"`` using ``NYSE_HOLIDAYS``.
    """
    day_ts = _normalize_session_date(d)
    if day_ts.weekday() >= 5:
        return False, "weekend"
    if len(NYSE_HOLIDAYS.holidays(start=day_ts, end=day_ts)) > 0:
        return False, "nyse_holiday"
    return True, None


PRICE_BASIS: Final = "yfinance-adjusted-close-v1"

SERVED_CLOSE_COLUMNS: Final = (
    "ticker", "date", "close", "price_generation_id",
    "comparability_status", "price_generation_basis",
)

SERVED_OHLCV_COLUMNS: Final = (
    "ticker", "date", "open", "high", "low", "close", "volume",
    "price_generation_id", "comparability_status", "price_generation_basis",
)

_OHLCV_VALUE_COLUMNS: Final = ("open", "high", "low", "volume")


class Comparability(str, Enum):
    """Whether returns read from a ticker's served generation are certified."""

    COMPARABLE = "comparable"
    UNKNOWN = "unknown"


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
    comparability_status: Comparability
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
        state_columns: set[str] = set()
        for table, required in required_columns.items():
            columns = {
                row[1]
                for row in self.conn.execute(f"PRAGMA table_info('{table}')").fetchall()
            }
            if table == "price_generation_state":
                state_columns = columns
            if not required.issubset(columns):
                reason = (
                    WindowUnavailableReason.CORPORATE_ACTIONS_UNAVAILABLE
                    if table == "dividends"
                    else WindowUnavailableReason.GENERATION_METADATA_UNAVAILABLE
                )
                return WindowUnavailable(
                    reason, f"{table} lacks required columns: {sorted(required - columns)}"
                )

        symbols_list = list(symbols)
        action_tickers = sorted(
            set(symbols_list) | {_dividend_action_ticker(symbol) for symbol in symbols}
        )
        has_alternate = "alternate_generation" in state_columns
        alt_select = "s.alternate_generation" if has_alternate else "CAST(NULL AS VARCHAR)"
        states_frame = self.conn.execute(
            "SELECT s.ticker, s.served_generation, s.comparability, "
            f"{alt_select} AS alternate_generation, "
            "EXISTS (SELECT 1 FROM price_generations g "
            "WHERE g.ticker=s.ticker AND g.generation=s.served_generation) AS served_stored "
            "FROM price_generation_state s "
            "WHERE s.ticker IN (SELECT UNNEST(?)) ORDER BY s.ticker",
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
        state_tickers = [
            str(row.ticker)
            for row in states_frame.itertuples(index=False)
            if bool(row.served_stored)
        ]
        state_ticker_set = set(state_tickers)
        fallback_tickers = [
            symbol for symbol in symbols_list if symbol not in state_ticker_set
        ]

        # Only scan the served generation when state names a stored served
        # generation; never scan dead historical generations or fall back to
        # unmerged alternate_generation. Tickers without a state row fall back
        # to their stored non-alternate generations so window certification
        # still works on partial fixtures.
        frames_to_concat: list[pd.DataFrame] = []
        if state_tickers:
            served_rows = self.conn.execute(
                "SELECT v.ticker, v.generation, v.date, v.close, "
                "v.adjustment_factor, v.basis AS value_basis, "
                "g.basis AS generation_basis, g.created_at "
                "FROM price_generation_state s "
                "JOIN price_generation_values v ON v.ticker=s.ticker "
                "AND v.generation = s.served_generation "
                "JOIN price_generations g ON g.ticker=v.ticker "
                "AND g.generation=v.generation "
                "WHERE s.ticker IN (SELECT UNNEST(?)) "
                "AND v.date BETWEEN ? AND ? "
                "AND v.basis=? AND g.basis=? "
                "ORDER BY v.ticker, v.generation, v.date",
                [state_tickers, start, end, PRICE_BASIS, PRICE_BASIS],
            ).fetchdf()
            if not served_rows.empty:
                frames_to_concat.append(served_rows)
        if fallback_tickers:
            alt_exclude = (
                "AND NOT EXISTS ("
                "SELECT 1 FROM price_generation_state s "
                "WHERE s.ticker = v.ticker AND s.alternate_generation = v.generation"
                ") "
                if has_alternate
                else ""
            )
            fallback_rows = self.conn.execute(
                "SELECT v.ticker, v.generation, v.date, v.close, "
                "v.adjustment_factor, v.basis AS value_basis, "
                "g.basis AS generation_basis, g.created_at "
                "FROM price_generation_values v "
                "JOIN price_generations g ON g.ticker=v.ticker "
                "AND g.generation=v.generation "
                "WHERE v.ticker IN (SELECT UNNEST(?)) "
                "AND v.date BETWEEN ? AND ? "
                "AND v.basis=? AND g.basis=? "
                f"{alt_exclude}"
                "ORDER BY v.ticker, v.generation, v.date",
                [fallback_tickers, start, end, PRICE_BASIS, PRICE_BASIS],
            ).fetchdf()
            if not fallback_rows.empty:
                frames_to_concat.append(fallback_rows)

        if not frames_to_concat:
            price_rows = empty_prices
        else:
            price_rows = (
                frames_to_concat[0]
                if len(frames_to_concat) == 1
                else pd.concat(frames_to_concat, ignore_index=True).sort_values(
                    ["ticker", "generation", "date"], kind="mergesort", ignore_index=True
                )
            )
            price_rows["date"] = pd.to_datetime(
                price_rows["date"], errors="coerce"
            ).dt.normalize()
            for column in ("ticker", "generation", "value_basis", "generation_basis"):
                price_rows[column] = price_rows[column].astype("category")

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
            if not is_nyse_session(endpoint):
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

        # Most callers ask about tickers with no stored rows at all: answer
        # before touching pandas. The slice bounds cover the whole prepared
        # range, so an empty slice means no row can overlap the window.
        price_bounds = evidence._price_slices.get(symbol)
        if price_bounds is None or price_bounds[0] >= price_bounds[1]:
            return WindowUnavailable(
                WindowUnavailableReason.NO_GENERATION_DATA,
                "no stored adjusted-generation rows overlap the requested window",
            )
        stored = evidence._price_rows.iloc[slice(*price_bounds)]
        if not stored.empty:
            # Dates are normalized in prepare_comparable_windows and sorted
            # per ticker, so a contiguous row range selects the window.
            dates = stored["date"].to_numpy()
            lo = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(entry)), side="left"))
            # NaT rows compare False and stay excluded, as with ``between``.
            hi = lo + int(((dates[lo:] >= np.datetime64(pd.Timestamp(entry)))
                           & (dates[lo:] <= np.datetime64(pd.Timestamp(exit_day)))).sum())
            stored = stored.iloc[lo:hi]
        if stored.empty:
            return WindowUnavailable(
                WindowUnavailableReason.NO_GENERATION_DATA,
                "no stored adjusted-generation rows overlap the requested window",
            )

        # Local import: price_source imports the database, which imports this module.
        from analyzer.price_source import certify_adjusted_price_generations

        state = evidence._states.get(symbol)
        served_generation, served_status = state if state else (None, None)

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
                or not group["value_basis"].eq(PRICE_BASIS).all()
                or not group["generation_basis"].eq(PRICE_BASIS).all()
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

        if not frames:
            if rejected_values:
                reason = WindowUnavailableReason.INVALID_GENERATION_EVIDENCE
                detail = "stored window closes or adjustment factors are invalid"
            elif rejected_endpoints:
                reason = WindowUnavailableReason.ENDPOINTS_UNAVAILABLE
                detail = "no adjusted generation contains both exact endpoint dates"
            elif rejected_basis:
                reason = WindowUnavailableReason.NO_ADJUSTED_GENERATION
                detail = "no stored window generation uses the adjusted-close basis"
            else:
                reason = WindowUnavailableReason.NO_ADJUSTED_GENERATION
                detail = "no valid stored adjusted generation"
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

        # Dividend evidence follows the provider symbol for true renames and
        # class-share variants only; acquisitions remain the disclosed security
        # and never borrow acquirer actions.
        action_ticker = _dividend_action_ticker(symbol)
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

        # Single price authority: when state names a stored served generation,
        # certify ONLY that served generation (never fall back to unmerged
        # alternate_generation). When served_generation is absent (partial
        # test fixture), try newest stored non-alternate generation first.
        has_served_rows = bool(
            served_generation
            and (stored["generation"].astype(str) == served_generation).any()
        )
        if has_served_rows:
            ordered_generations = [served_generation] if served_generation in frames else []
        else:
            ordered_generations = sorted(
                frames,
                key=lambda generation: (
                    generation == served_generation, created_at[generation], generation
                ),
                reverse=True,
            )
        certifications = {}
        selected = None
        for generation in ordered_generations:
            certification = certify_adjusted_price_generations(
                {generation: frames[generation]}, actions
            )
            certifications[generation] = certification
            if certification["certified"]:
                selected = (generation, certification)
                break

        if selected is None:
            details = tuple(
                {
                    "generations": (generation,),
                    "reason": certification["reason"],
                    "stats": certification["stats"],
                }
                for generation, certification in certifications.items()
            )
            return WindowUnavailable(
                WindowUnavailableReason.WINDOW_NOT_COMPARABLE,
                "no valid stored generation certifies this exact window",
                {"pairs": details},
            )

        generation_id, certification = selected
        selected = frames[generation_id].set_index("date")
        entry_row = selected.loc[pd.Timestamp(entry)]
        exit_row = selected.loc[pd.Timestamp(exit_day)]
        action_evidence = tuple(
            (pd.Timestamp(day).date().isoformat(), float(amount))
            for day, amount in zip(actions["ex_date"], actions["cash_amount"])
        )
        evidence = {
            "scope": "requested_window",
            "generation_pair": (generation_id,),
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
            basis=PRICE_BASIS,
            comparability_status=Comparability.COMPARABLE,
            evidence=evidence,
        )

    def served_closes(self, tickers: list[str], start, end_exclusive) -> pd.DataFrame:
        """Closes of each ticker's served generation in [start, end), with provenance.

        The one reader of stored prices. Columns: ``SERVED_CLOSE_COLUMNS``.
        A database without the generation tables has no prices.
        """
        if not self.has_generation_store():
            return pd.DataFrame(columns=list(SERVED_CLOSE_COLUMNS))
        return self.conn.execute(
            "SELECT v.ticker, v.date, v.close, v.generation AS price_generation_id, "
            "s.comparability AS comparability_status, g.basis AS price_generation_basis "
            "FROM price_generation_values v "
            "JOIN price_generation_state s ON s.ticker=v.ticker "
            "AND s.served_generation=v.generation "
            "JOIN price_generations g ON g.ticker=v.ticker "
            "AND g.generation=v.generation AND g.basis=v.basis "
            "WHERE v.ticker = ANY(?) AND v.date >= ? AND v.date < ?",
            [tickers, start, end_exclusive],
        ).fetchdf()

    def served_ohlcv(self, tickers: list[str], start, end_exclusive) -> pd.DataFrame:
        """OHLCV rows of each ticker's served generation in [start, end), with provenance.

        Gracefully returns ``NaN`` for OHLCV columns absent on legacy read-only
        fixtures. Columns: ``SERVED_OHLCV_COLUMNS``.
        """
        if not self.has_generation_store() or not tickers:
            return pd.DataFrame(columns=list(SERVED_OHLCV_COLUMNS))
        existing_cols = {
            row[1]
            for row in self.conn.execute(
                "PRAGMA table_info('price_generation_values')"
            ).fetchall()
        }
        ohlcv_select = ", ".join(
            f"v.{col}" if col in existing_cols else f"CAST(NULL AS DOUBLE) AS {col}"
            for col in _OHLCV_VALUE_COLUMNS
        )
        open_expr, high_expr, low_expr, volume_expr = ohlcv_select.split(", ")
        return self.conn.execute(
            f"SELECT v.ticker, v.date, {open_expr}, {high_expr}, {low_expr}, "
            f"v.close, {volume_expr}, v.generation AS price_generation_id, "
            "s.comparability AS comparability_status, g.basis AS price_generation_basis "
            "FROM price_generation_values v "
            "JOIN price_generation_state s ON s.ticker=v.ticker "
            "AND s.served_generation=v.generation "
            "JOIN price_generations g ON g.ticker=v.ticker "
            "AND g.generation=v.generation AND g.basis=v.basis "
            "WHERE v.ticker = ANY(?) AND v.date >= ? AND v.date < ? "
            "ORDER BY v.ticker, v.date",
            [tickers, start, end_exclusive],
        ).fetchdf()

    def served_closes_for_pairs(self, pairs: list[tuple[str, date]]) -> pd.DataFrame:
        """Fetch only the requested ``(ticker, date)`` pairs from served generations.

        Returns exact ``SERVED_CLOSE_COLUMNS`` schema and provenance matching
        ``served_closes()``. Safe on read-only DuckDB connections.
        """
        if not self.has_generation_store() or not pairs:
            return pd.DataFrame(columns=list(SERVED_CLOSE_COLUMNS))
        clean_pairs: list[tuple[str, date]] = []
        seen: set[tuple[str, date]] = set()
        for ticker, day in pairs:
            if ticker is None:
                continue
            symbol = str(ticker)
            day_norm = _terminal_date(day)
            if not symbol or day_norm is None:
                continue
            key = (symbol, day_norm)
            if key not in seen:
                seen.add(key)
                clean_pairs.append(key)
        if not clean_pairs:
            return pd.DataFrame(columns=list(SERVED_CLOSE_COLUMNS))
        req_tickers = [t for t, _ in clean_pairs]
        req_dates = [d for _, d in clean_pairs]
        return self.conn.execute(
            "WITH req AS ("
            "    SELECT UNNEST(?::VARCHAR[]) AS ticker, UNNEST(?::DATE[]) AS date"
            ") "
            "SELECT v.ticker, v.date, v.close, v.generation AS price_generation_id, "
            "s.comparability AS comparability_status, g.basis AS price_generation_basis "
            "FROM req r "
            "JOIN price_generation_state s ON s.ticker = r.ticker "
            "JOIN price_generations g ON g.ticker = s.ticker "
            "AND g.generation = s.served_generation "
            "JOIN price_generation_values v ON v.ticker = s.ticker "
            "AND v.generation = s.served_generation "
            "AND v.date = r.date AND v.basis = g.basis "
            "ORDER BY v.ticker, v.date",
            [req_tickers, req_dates],
        ).fetchdf()

    def served_last_dates(
        self,
        tickers: list[str],
        start: date,
        end_exclusive: date,
        *,
        comparable_only: bool = False,
    ) -> dict[str, pd.Timestamp]:
        """Return ``MAX(v.date)`` per ticker with finite positive served closes in ``[start, end_exclusive)``."""
        if not self.has_generation_store() or not tickers:
            return {}
        params: list = [list(tickers), start, end_exclusive]
        comparable_sql = ""
        if comparable_only:
            comparable_sql = "AND s.comparability = ? AND g.basis = ? "
            params.extend([Comparability.COMPARABLE.value, PRICE_BASIS])
        rows = self.conn.execute(
            "SELECT v.ticker, MAX(v.date) "
            "FROM price_generation_values v "
            "JOIN price_generation_state s ON s.ticker=v.ticker "
            "AND s.served_generation=v.generation "
            "JOIN price_generations g ON g.ticker=v.ticker "
            "AND g.generation=v.generation AND g.basis=v.basis "
            "WHERE v.ticker = ANY(?) AND v.date >= ? AND v.date < ? "
            "AND v.close IS NOT NULL AND isfinite(v.close) AND v.close > 0 "
            f"{comparable_sql}"
            "GROUP BY v.ticker",
            params,
        ).fetchall()
        return {
            str(ticker): pd.Timestamp(max_date).normalize()
            for ticker, max_date in rows
            if max_date is not None
        }

    def close_matrix(self, tickers: list[str], start_date: date, end_date: date) -> pd.DataFrame:
        """Positive finite served closes as a date-by-ticker matrix, inclusive dates."""
        if not tickers:
            return pd.DataFrame()
        rows = self.served_closes(
            tickers, start_date, pd.Timestamp(end_date).date() + timedelta(days=1)
        )
        close = pd.to_numeric(rows["close"], errors="coerce")
        rows = rows.loc[np.isfinite(close) & (close > 0)]
        if rows.empty:
            return pd.DataFrame()
        return rows.pivot(index="date", columns="ticker", values="close").sort_index()

    def latest_date(self) -> date | None:
        """Newest session with a served close, or None when no price is stored."""
        if not self.has_generation_store():
            return None
        value = self.conn.execute(
            "SELECT MAX(v.date) FROM price_generation_values v "
            "JOIN price_generation_state s ON s.ticker=v.ticker "
            "AND s.served_generation=v.generation"
        ).fetchone()[0]
        return None if value is None else pd.Timestamp(value).date()

    def session_days(self) -> dict[str, list[int]]:
        """Per ticker, the sorted days since 1970-01-01 that have a positive served close."""
        if not self.has_generation_store():
            return {}
        return dict(
            self.conn.execute(
                "SELECT v.ticker, "
                "list(CAST(v.date - DATE '1970-01-01' AS INTEGER) ORDER BY v.date) "
                "FROM price_generation_values v "
                "JOIN price_generation_state s ON s.ticker=v.ticker "
                "AND s.served_generation=v.generation "
                "WHERE isfinite(v.close) AND v.close > 0 GROUP BY v.ticker"
            ).fetchall()
        )

    def session_bounds(self) -> dict[str, tuple[int, int]]:
        """Per ticker, ``(min_epoch_day, max_epoch_day)`` since 1970-01-01 for positive served closes."""
        if not self.has_generation_store():
            return {}
        rows = self.conn.execute(
            "SELECT v.ticker, "
            "CAST(MIN(v.date) - DATE '1970-01-01' AS INTEGER), "
            "CAST(MAX(v.date) - DATE '1970-01-01' AS INTEGER) "
            "FROM price_generation_values v "
            "JOIN price_generation_state s ON s.ticker=v.ticker "
            "AND s.served_generation=v.generation "
            "WHERE v.close IS NOT NULL AND isfinite(v.close) AND v.close > 0 "
            "GROUP BY v.ticker"
        ).fetchall()
        return {
            str(ticker): (int(first_day), int(last_day))
            for ticker, first_day, last_day in rows
        }

    def has_generation_store(self) -> bool:
        return (
            self.conn.execute(
                "SELECT COUNT(*) FROM duckdb_tables() "
                "WHERE table_name='price_generation_state'"
            ).fetchone()[0]
            > 0
        )

    def prune_unserved_price_generations(
        self,
        tickers: list[str] | None = None,
        *,
        _in_transaction: bool = False,
    ) -> tuple[int, int]:
        """Delete every ``(ticker, generation)`` not served or alternate in state.

        Removes rows from both ``price_generation_values`` and
        ``price_generations`` that are neither ``served_generation`` nor
        ``alternate_generation`` in ``price_generation_state``. When
        ``tickers`` is provided, only those tickers are pruned. Returns
        ``(generations_removed, value_rows_removed)``; idempotent.
        """
        if not self.has_generation_store():
            return (0, 0)
        if tickers is not None and not tickers:
            return (0, 0)
        scope_sql = (
            "AND all_gens.ticker IN (SELECT UNNEST(?)) "
            if tickers is not None
            else ""
        )
        params = [list(tickers)] if tickers is not None else []
        if not _in_transaction:
            self.conn.execute("BEGIN TRANSACTION")
        try:
            self.conn.execute(
                "CREATE OR REPLACE TEMP TABLE _unserved_price_generations AS "
                "SELECT all_gens.ticker, all_gens.generation "
                "FROM ("
                "    SELECT ticker, generation FROM price_generations "
                "    UNION "
                "    SELECT DISTINCT ticker, generation FROM price_generation_values"
                ") all_gens "
                "WHERE NOT EXISTS ("
                "    SELECT 1 FROM price_generation_state s "
                "    WHERE s.ticker = all_gens.ticker "
                "      AND ("
                "          s.served_generation = all_gens.generation "
                "          OR s.alternate_generation = all_gens.generation"
                "      )"
                ") "
                f"{scope_sql}",
                params,
            )
            generations_removed = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM _unserved_price_generations"
                ).fetchone()[0]
            )
            value_rows_removed = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM price_generation_values v "
                    "JOIN _unserved_price_generations u "
                    "  ON u.ticker = v.ticker AND u.generation = v.generation"
                ).fetchone()[0]
            )
            if generations_removed or value_rows_removed:
                if tickers is None and value_rows_removed > 100_000:
                    # Bulk table rebuild avoids slow row-by-row ART PK deletions on tens of millions of rows.
                    existing_cols = {
                        row[1]
                        for row in self.conn.execute(
                            "PRAGMA table_info('price_generation_values')"
                        ).fetchall()
                    }
                    ohlcv_select = ", ".join(
                        f"v.{col}"
                        if col in existing_cols
                        else f"CAST(NULL AS DOUBLE) AS {col}"
                        for col in _OHLCV_VALUE_COLUMNS
                    )
                    self.conn.execute(
                        "CREATE OR REPLACE TEMP TABLE _kept_price_values AS "
                        "SELECT v.ticker, v.generation, v.date, v.close, "
                        f"       v.adjustment_factor, v.basis, {ohlcv_select} "
                        "FROM price_generation_values v "
                        "JOIN price_generation_state s "
                        "  ON s.ticker = v.ticker "
                        " AND (s.served_generation = v.generation "
                        "      OR s.alternate_generation = v.generation)"
                    )
                    self.conn.execute("DROP TABLE price_generation_values")
                    self.conn.execute(
                        "CREATE TABLE price_generation_values ("
                        "    ticker VARCHAR, generation VARCHAR, date DATE, "
                        "    close DOUBLE, adjustment_factor DOUBLE, basis VARCHAR, "
                        "    open DOUBLE, high DOUBLE, low DOUBLE, volume DOUBLE, "
                        "    PRIMARY KEY (ticker, generation, date)"
                        ")"
                    )
                    self.conn.execute(
                        "INSERT INTO price_generation_values "
                        "(ticker, generation, date, close, adjustment_factor, basis, "
                        "open, high, low, volume) "
                        "SELECT ticker, generation, date, close, adjustment_factor, basis, "
                        "open, high, low, volume "
                        "FROM _kept_price_values"
                    )
                    self.conn.execute("DROP TABLE _kept_price_values")
                elif value_rows_removed:
                    self.conn.execute(
                        "DELETE FROM price_generation_values v "
                        "USING _unserved_price_generations u "
                        "WHERE v.ticker = u.ticker AND v.generation = u.generation"
                    )
                if generations_removed:
                    self.conn.execute(
                        "DELETE FROM price_generations g "
                        "USING _unserved_price_generations u "
                        "WHERE g.ticker = u.ticker AND g.generation = u.generation"
                    )
            self.conn.execute("DROP TABLE _unserved_price_generations")
            if not _in_transaction:
                self.conn.execute("COMMIT")
        except Exception:
            if not _in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        return (generations_removed, value_rows_removed)

    def invalid_unknown_tickers(self, tickers: list[str] | None = None) -> list[str]:
        """Return ``UNKNOWN`` tickers whose served generation is structurally uncertifiable.

        A served generation is structurally uncertifiable when ``comparability``
        is ``unknown``, ``alternate_generation`` is absent, and its served rows
        either have fewer than 2 sessions (1-day delisted stubs) or contain
        NULL/non-finite/non-positive ``close`` or ``adjustment_factor`` on
        ``PRICE_BASIS``. Multi-day valid-factor ``unknown`` generations are
        preserved so window-local certification can still evaluate clean spans.
        """
        if not self.has_generation_store():
            return []
        if tickers is not None and not tickers:
            return []
        state_cols = {
            row[1]
            for row in self.conn.execute(
                "PRAGMA table_info('price_generation_state')"
            ).fetchall()
        }
        alt_filter = (
            "AND s.alternate_generation IS NULL "
            if "alternate_generation" in state_cols
            else ""
        )
        scope_sql = (
            "AND s.ticker IN (SELECT UNNEST(?)) " if tickers is not None else ""
        )
        params: list = [Comparability.UNKNOWN.value]
        if tickers is not None:
            params.append(list(tickers))
        params.append(PRICE_BASIS)
        rows = self.conn.execute(
            "SELECT s.ticker "
            "FROM price_generation_state s "
            "LEFT JOIN price_generation_values v "
            "  ON v.ticker = s.ticker AND v.generation = s.served_generation "
            "WHERE s.comparability = ? "
            f"{alt_filter}"
            f"{scope_sql}"
            "GROUP BY s.ticker "
            "HAVING COUNT(v.date) < 2 "
            "   OR SUM(CASE WHEN v.basis = ? AND ("
            "          v.close IS NULL OR NOT isfinite(v.close) OR v.close <= 0 "
            "          OR v.adjustment_factor IS NULL "
            "          OR NOT isfinite(v.adjustment_factor) "
            "          OR v.adjustment_factor <= 0"
            "      ) THEN 1 ELSE 0 END) > 0 "
            "ORDER BY s.ticker",
            params,
        ).fetchall()
        return [str(row[0]) for row in rows]

    def purge_invalid_unknown_generations(
        self,
        tickers: list[str] | None = None,
        *,
        _in_transaction: bool = False,
    ) -> tuple[int, int]:
        """Remove state, headers, and values for structurally uncertifiable ``UNKNOWN`` tickers.

        Deletes only tickers returned by :meth:`invalid_unknown_tickers`
        (1-day stubs and NULL/invalid-factor ``PRICE_BASIS`` rows marked
        ``unknown``). Returns ``(tickers_removed, value_rows_removed)``.
        """
        targets = self.invalid_unknown_tickers(tickers)
        if not targets:
            return (0, 0)
        if not _in_transaction:
            self.conn.execute("BEGIN TRANSACTION")
        try:
            value_rows_removed = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM price_generation_values "
                    "WHERE ticker IN (SELECT UNNEST(?))",
                    [targets],
                ).fetchone()[0]
            )
            for table in (
                "price_generation_values",
                "price_generations",
                "price_generation_state",
            ):
                self.conn.execute(
                    f"DELETE FROM {table} WHERE ticker IN (SELECT UNNEST(?))",
                    [targets],
                )
            if not _in_transaction:
                self.conn.execute("COMMIT")
        except Exception:
            if not _in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        return (len(targets), value_rows_removed)


def drop_legacy_prices_table(conn: duckdb.DuckDBPyConnection) -> int | None:
    """Drop the retired ``prices`` table; return the rows it held, None if absent.

    Nothing reads or writes it: the generation tables are the price store.
    The caller owns the database lock and the snapshot publication.
    """
    exists = conn.execute(
        "SELECT COUNT(*) FROM duckdb_tables() WHERE table_name='prices'"
    ).fetchone()[0]
    if not exists:
        return None
    rows = int(conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0])
    conn.execute("DROP TABLE prices")
    return rows


def drop_price_generations_repeating_served(conn: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    """Delete the stored values of generations that only repeat the served one.

    Extending a served history stores the whole merged history under a new
    generation id, so every superseded generation stays behind as a copy.
    A generation is removed only when each of its rows is present in its
    ticker's served generation with the same close, adjustment factor and
    basis; the served and the alternate generation are never touched. The
    ``price_generations`` header stays, so an id in an old receipt still
    resolves. Returns (generations, value rows) removed; idempotent. The caller
    owns the database lock and the snapshot publication.
    """
    if not PriceRepository(conn).has_generation_store():
        return (0, 0)
    conn.execute("BEGIN TRANSACTION")
    try:
        conn.execute("""
            CREATE OR REPLACE TEMP TABLE repeated_price_generations AS
            SELECT v.ticker, v.generation, COUNT(*) AS value_rows
            FROM price_generation_values v
            JOIN price_generation_state s
              ON s.ticker = v.ticker
             AND s.served_generation <> v.generation
             AND s.alternate_generation IS DISTINCT FROM v.generation
            LEFT JOIN price_generation_values served
              ON served.ticker = v.ticker
             AND served.generation = s.served_generation
             AND served.date = v.date
             AND served.close = v.close
             AND served.adjustment_factor IS NOT DISTINCT FROM v.adjustment_factor
             AND served.basis IS NOT DISTINCT FROM v.basis
            GROUP BY v.ticker, v.generation
            HAVING COUNT(*) = COUNT(served.date)
        """)
        generations, rows = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(value_rows), 0) FROM repeated_price_generations"
        ).fetchone()
        conn.execute("""
            DELETE FROM price_generation_values v
            USING repeated_price_generations r
            WHERE v.ticker = r.ticker AND v.generation = r.generation
        """)
        conn.execute("DROP TABLE repeated_price_generations")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return (int(generations), int(rows))
