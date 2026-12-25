#!/usr/bin/env python3
"""Refresh price data for eligible congressional-disclosure assets.

Fetch closes from yfinance for every strategy-eligible asset referenced by a
source transactions database and persist them into a throwaway temp database.
The refresh itself writes only the explicit ``--db`` path (a fresh temp DB);
``--merge-into`` then merges that database into the canonical one.

Enforcements:
* exact NYSE sessions: the window end defaults to the latest completed NYSE
  session (``previous_nyse_session(today - timedelta(days=1))``) and an
  explicit ``--end`` must be a session in the NYSE calendar;
* nonpositive quarantine: non-finite, zero, and negative closes are rejected
  before persistence;
* ticker/asset eligibility: only syntax-valid, non-quarantined, non-suspicious,
  non-reserved equity identifiers are requested (SPY benchmark always added);
* stale = unavailable: a ticker whose last close predates the window end by
  more than ``--max-staleness-days`` is reported as stale, so downstream
  consumers treat it as unavailable for recent windows;
* the source DB is opened read-only and the refresh refuses to run against
  an existing output DB (use ``--force``);
* unavailable recovery: when the price source's fail-closed gate rejects a
  batch (e.g. a cluster of delisted assets without yfinance history), the
  already-persisted tickers are kept and only the missing ones are retried
  individually; assets that still yield no price data in the window are
  recorded as ``unavailable`` in the report instead of aborting the refresh.

The script writes a JSON report (``--report``) and nothing else; snapshot the
temp DB with ``scripts/snapshot_prices.py`` to produce a value-hashed manifest.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for _entry in (str(REPO_ROOT), str(REPO_ROOT / "src")):
        if _entry not in sys.path:
            sys.path.insert(0, _entry)

import pandas as pd

from analyzer.persistence.database import Database
from analyzer.persistence.ownership import database_owner, resolve_read_path
from analyzer.exceptions import DataSourceError
from analyzer.persistence.price_repository import (
    PriceRepository,
    nyse_sessions,
    previous_nyse_session,
)
from analyzer.price_source import (
    _VALID_TICKER_RE,
    YFinancePriceSource,
    certify_price_generations,
    fetch_dividend_events,
    merge_price_database,
    unmerged_keys,
    upsert_dividends,
)
from analyzer.settings import DataSettings, Settings
from analyzer.sectors import SECTOR_ETFS
from analyzer.ticker_resolver import TickerResolver

logger = logging.getLogger(__name__)

DEFAULT_PRICE_START = date(2014, 1, 1)
DEFAULT_MAX_STALENESS_DAYS = 30
DEFAULT_DOWNLOAD_BATCH_SIZE = 150
DIVIDEND_FETCH_WORKERS = 2

# Non-equity identifiers rejected by the canonical transaction validation
# matrix (source_refresh_validation.validate_ticker_origin_matrix) must not request prices.
RESERVED_NON_EQUITY_TOKENS = frozenset(
    {"COUPON", "BOND", "BONDS", "NOTE", "NOTES", "STOCK", "TICKER"}
)
BENCHMARK_TICKER = "SPY"
DIVIDEND_LOOKBACK_DAYS = 90


def _recent_active_tickers(source_db: Path, start: date, end: date) -> list[str]:
    """Tickers disclosed near the window: the bounded set whose dividends are fetched."""
    db = Database(source_db, read_only=True)
    try:
        rows = db.conn.execute(
            "SELECT DISTINCT ticker FROM canonical_transactions "
            "WHERE disclosure_date >= ? AND disclosure_date <= ? "
            "AND ticker IS NOT NULL",
            [start - timedelta(days=DIVIDEND_LOOKBACK_DAYS), end],
        ).fetchall()
    finally:
        db.close()
    return sorted({str(row[0]).strip().upper() for row in rows if row[0]})


def _shifted_or_new_dividend_tickers(
    temp_conn, ref_db: Path | None, candidates: list[str]
) -> list[str]:
    """Return candidates that are new or whose adjustment_factor shifted vs ``ref_db``."""
    clean = sorted({str(t).strip().upper() for t in candidates if str(t).strip()})
    if not clean or ref_db is None or not ref_db.exists():
        return clean
    if not PriceRepository(temp_conn).has_generation_store():
        return clean
    ref_path = resolve_read_path(ref_db)
    if not ref_path.exists():
        return clean
    ref = Database(ref_path, read_only=True)
    try:
        if not PriceRepository(ref.conn).has_generation_store():
            return clean
        ref_state = ref.conn.execute(
            "SELECT s.ticker, s.comparability, s.alternate_generation "
            "FROM price_generation_state s "
            "WHERE s.ticker IN (SELECT UNNEST(?))",
            [clean],
        ).fetchall()
        state_map = {str(t): (comp, alt) for t, comp, alt in ref_state}
        ref_factors = ref.conn.execute(
            """
            SELECT s.ticker,
                   arg_min(v.adjustment_factor, v.date) AS first_f,
                   arg_max(v.adjustment_factor, v.date) AS last_f,
                   MIN(v.date) AS min_d,
                   MAX(v.date) AS max_d
            FROM price_generation_state s
            JOIN price_generation_values v
              ON v.ticker = s.ticker AND v.generation = s.served_generation
            WHERE s.ticker IN (SELECT UNNEST(?))
              AND v.adjustment_factor IS NOT NULL
              AND isfinite(v.adjustment_factor)
              AND v.adjustment_factor > 0
            GROUP BY s.ticker
            """,
            [clean],
        ).fetchall()
        ref_f_map = {
            str(t): (float(ff), float(lf), min_d, max_d)
            for t, ff, lf, min_d, max_d in ref_factors
        }
        ref_has_divs = {
            str(r[0])
            for r in ref.conn.execute(
                "SELECT DISTINCT ticker FROM dividends WHERE ticker IN (SELECT UNNEST(?))",
                [clean],
            ).fetchall()
        }
    finally:
        ref.close()

    temp_factors = temp_conn.execute(
        """
        SELECT s.ticker,
               arg_min(v.adjustment_factor, v.date) AS first_f,
               arg_max(v.adjustment_factor, v.date) AS last_f,
               MIN(v.date) AS min_d,
               MAX(v.date) AS max_d
        FROM price_generation_state s
        JOIN price_generation_values v
          ON v.ticker = s.ticker AND v.generation = s.served_generation
        WHERE s.ticker IN (SELECT UNNEST(?))
          AND v.adjustment_factor IS NOT NULL
          AND isfinite(v.adjustment_factor)
          AND v.adjustment_factor > 0
        GROUP BY s.ticker
        """,
        [clean],
    ).fetchall()
    temp_f_map = {
        str(t): (float(ff), float(lf), min_d, max_d)
        for t, ff, lf, min_d, max_d in temp_factors
    }

    selected: list[str] = []
    for ticker in clean:
        state = state_map.get(ticker)
        rf = ref_f_map.get(ticker)
        tf = temp_f_map.get(ticker)
        if state is None or state[0] != "comparable" or state[1] is not None:
            selected.append(ticker)
            continue
        if rf is None or tf is None:
            selected.append(ticker)
            continue
        ref_span_ratio = rf[0] / rf[1]
        temp_span_ratio = tf[0] / tf[1]
        if (
            abs(ref_span_ratio / temp_span_ratio - 1.0) > 1e-6
            or abs(rf[1] - tf[1]) > 1e-6
            or (abs(temp_span_ratio - 1.0) > 1e-6 and ticker not in ref_has_divs)
        ):
            selected.append(ticker)
    return selected


def _load_ref_price_context(
    ref_db: Path | None, tickers: list[str], start: date, end: date
) -> tuple[dict[str, tuple[date, date]], set[str]]:
    """Return ``(served_bounds, spanned_dividend_tickers)`` from ``ref_db``.

    ``served_bounds`` maps each ticker with a stored served generation to
    ``(served_min, served_max)``. ``spanned_dividend_tickers`` lists tickers whose
    ``served_min < start`` and whose ``ref_db.dividends`` already has an
    ``ex_date`` in ``(served_max, end]``.
    """
    clean = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    if not clean or ref_db is None or not ref_db.exists():
        return {}, set()
    ref_path = resolve_read_path(ref_db)
    if not ref_path.exists():
        return {}, set()
    ref = Database(ref_path, read_only=True)
    try:
        if not PriceRepository(ref.conn).has_generation_store():
            return {}, set()
        rows = ref.conn.execute(
            """
            SELECT s.ticker, MIN(v.date), MAX(v.date)
            FROM price_generation_state s
            JOIN price_generation_values v
              ON v.ticker = s.ticker AND v.generation = s.served_generation
            WHERE s.ticker IN (SELECT UNNEST(?))
              AND TRY_CAST(v.close AS DOUBLE) IS NOT NULL
              AND isfinite(TRY_CAST(v.close AS DOUBLE))
              AND TRY_CAST(v.close AS DOUBLE) > 0
              AND TRY_CAST(v.adjustment_factor AS DOUBLE) IS NOT NULL
              AND isfinite(TRY_CAST(v.adjustment_factor AS DOUBLE))
              AND TRY_CAST(v.adjustment_factor AS DOUBLE) > 0
            GROUP BY s.ticker
            """,
            [clean],
        ).fetchall()
        served_bounds = {
            str(t): (pd.Timestamp(min_d).date(), pd.Timestamp(max_d).date())
            for t, min_d, max_d in rows
            if min_d is not None and max_d is not None
        }
        incremental_tickers = [
            t for t, (smin, _) in served_bounds.items() if smin < start
        ]
        if not incremental_tickers:
            return served_bounds, set()
        has_dividends = bool(
            ref.conn.execute(
                "SELECT COUNT(*) FROM duckdb_tables() "
                "WHERE database_name = current_database() AND table_name = 'dividends'"
            ).fetchone()[0]
        )
        if not has_dividends:
            return served_bounds, set()
        div_rows = ref.conn.execute(
            "SELECT ticker, MAX(ex_date) FROM dividends "
            "WHERE ticker IN (SELECT UNNEST(?)) AND ex_date <= ? "
            "GROUP BY ticker",
            [incremental_tickers, end],
        ).fetchall()
        spanned = {
            str(t)
            for t, max_ex in div_rows
            if max_ex is not None
            and pd.Timestamp(max_ex).date() > served_bounds[str(t)][1]
        }
        return served_bounds, spanned
    finally:
        ref.close()


def _reset_tickers_in_temp_db(db: Database, tickers: list[str]) -> None:
    """Remove partial generations for ``tickers`` in ``db`` before full re-fetch."""
    clean = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    if not clean or not PriceRepository(db.conn).has_generation_store():
        return
    for table in ("price_generation_state", "price_generations", "price_generation_values"):
        db.conn.execute(
            f"DELETE FROM {table} WHERE ticker IN (SELECT UNNEST(?))",
            [clean],
        )


def _fetch_tickers_into_temp_db(
    price_source: YFinancePriceSource,
    repository: PriceRepository,
    db: Database,
    tickers: list[str],
    fetch_start: date,
    end: date,
    *,
    batch_size: int,
    max_staleness_days: int,
    fetch_errors: dict[str, str],
) -> str | None:
    """Chunk-download ``tickers`` over ``[fetch_start, end]`` and retry <2/stale individually."""
    if not tickers:
        return None
    batch_error = None
    step = max(1, int(batch_size))
    for offset in range(0, len(tickers), step):
        chunk = tickers[offset : offset + step]
        try:
            price_source.get_prices(chunk, fetch_start, end)
        except DataSourceError as exc:
            batch_error = str(exc)

    row_counts: dict[str, int] = {}
    last_dates: dict[str, date] = {}
    if repository.has_generation_store():
        stats_rows = db.conn.execute(
            "SELECT s.ticker, COUNT(v.date), MAX(v.date) "
            "FROM price_generation_state s "
            "JOIN price_generation_values v "
            "  ON v.ticker = s.ticker AND v.generation = s.served_generation "
            "WHERE s.ticker IN (SELECT UNNEST(?)) "
            "  AND v.close IS NOT NULL AND isfinite(v.close) AND v.close > 0 "
            "  AND v.date BETWEEN ? AND ? "
            "GROUP BY s.ticker",
            [tickers, fetch_start, end],
        ).fetchall()
        for t, cnt, max_d in stats_rows:
            row_counts[str(t)] = int(cnt)
            if max_d is not None:
                last_dates[str(t)] = pd.Timestamp(max_d).date()

    retry_tickers = sorted(
        ticker
        for ticker in tickers
        if row_counts.get(ticker, 0) < 2
        or (
            ticker in last_dates
            and (end - last_dates[ticker]).days > max_staleness_days
        )
    )
    for ticker in retry_tickers:
        try:
            price_source.get_prices([ticker], fetch_start, end)
        except DataSourceError as exc:
            fetch_errors[ticker] = str(exc)
    return batch_error


def _fetch_grouped_full_history(
    price_source: YFinancePriceSource,
    repository: PriceRepository,
    db: Database,
    tickers: list[str],
    served_bounds: dict[str, tuple[date, date]],
    fallback_start: date,
    end: date,
    *,
    batch_size: int,
    max_staleness_days: int,
    fetch_errors: dict[str, str],
) -> str | None:
    """Fetch ``tickers`` grouped by their ``served_min`` in ``served_bounds``."""
    by_start: dict[date, list[str]] = {}
    for ticker in sorted(set(tickers)):
        full_start = served_bounds[ticker][0] if ticker in served_bounds else fallback_start
        by_start.setdefault(full_start, []).append(ticker)
    batch_error = None
    for full_start, group in sorted(by_start.items()):
        err = _fetch_tickers_into_temp_db(
            price_source,
            repository,
            db,
            group,
            full_start,
            end,
            batch_size=batch_size,
            max_staleness_days=max_staleness_days,
            fetch_errors=fetch_errors,
        )
        if err:
            batch_error = err
    return batch_error


@dataclass(frozen=True, slots=True)
class RefreshReport:
    generation: str
    created_at: str
    window_start: str
    window_end: str
    max_staleness_days: int
    requested_assets: int
    eligible_assets: list[str]
    excluded_assets: dict[str, list[str]]
    resolved_tickers: int
    unavailable_tickers: list[str]
    unavailable_reasons: dict[str, str]
    price_rows: int
    first_date: str
    last_date: str
    stale_tickers: list[str]
    source_db: str
    temp_db: str
    dividend_events: int = 0
    dividend_tickers_checked: int = 0
    escalated_full_refetch_tickers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "generation": self.generation,
            "created_at": self.created_at,
            "window": {"start": self.window_start, "end": self.window_end},
            "max_staleness_days": self.max_staleness_days,
            "requested_assets": self.requested_assets,
            "eligible_assets": self.eligible_assets,
            "excluded_assets": self.excluded_assets,
            "resolved_tickers": self.resolved_tickers,
            "unavailable_tickers": self.unavailable_tickers,
            "unavailable_reasons": self.unavailable_reasons,
            "price_rows": self.price_rows,
            "first_date": self.first_date,
            "last_date": self.last_date,
            "stale_tickers": self.stale_tickers,
            "source_db": self.source_db,
            "temp_db": self.temp_db,
            "dividend_events": self.dividend_events,
            "dividend_tickers_checked": self.dividend_tickers_checked,
            "escalated_full_refetch_tickers": self.escalated_full_refetch_tickers,
        }


def refresh_end_date(today: date) -> date:
    """Return the latest completed NYSE session before ``today``."""
    return previous_nyse_session(today - timedelta(days=1)).date()


def _clean_asset(value: object) -> str | None:
    asset = str(value).strip().upper() if value is not None else ""
    if not asset or asset == "NAN":
        return None
    return asset


def select_eligible_assets(
    tickers: list[str], *, include_benchmark: bool = True
) -> tuple[list[str], dict[str, list[str]]]:
    """Filter distinct raw tickers down to refresh-eligible equity assets.

    Eligibility is asset-level, not strategy-level: temporal rename/acquisition
    resolution needs a trade date and is delegated to the price source and to
    backtest-time callers. Here we only reject tokens that are provably not
    equity identities: syntax-invalid strings, reserved non-equity tokens, and
    TickerResolver-quarantined/suspicious parser artifacts. The SPY benchmark
    is always appended when ``include_benchmark`` is set.
    """
    resolver = TickerResolver()
    eligible: list[str] = []
    excluded: dict[str, list[str]] = {}
    seen: set[str] = set()
    for raw in tickers:
        token = _clean_asset(raw)
        if token is None or token in seen:
            continue
        seen.add(token)
        if _VALID_TICKER_RE.fullmatch(token) is None:
            excluded.setdefault("invalid_syntax", []).append(token)
            continue
        if token in RESERVED_NON_EQUITY_TOKENS:
            excluded.setdefault("reserved_non_equity", []).append(token)
            continue
        resolution = resolver.resolve(token)
        if resolution.status == "quarantined":
            excluded.setdefault("quarantined_or_suspicious", []).append(token)
            continue
        if token in TickerResolver.RENAME_MAP:
            # Report-only: the token stays eligible under its filed spelling.
            # The price source maps it to the successor provider symbol and
            # materializes BOTH columns, so pre-rename history remains
            # evaluable under the contemporaneous symbol. Also ensure the
            # successor symbol is in eligible so --merge-into merges and
            # certifies BOTH columns into canonical.
            successor = TickerResolver.RENAME_MAP[token][0]
            excluded.setdefault("renamed_resolves_via_successor", []).append(
                f"{token}->{successor}"
            )
            if successor not in seen:
                seen.add(successor)
                eligible.append(successor)
        elif (
            resolution.status == "class_share"
            and resolution.price_symbol != token
            and resolution.price_symbol not in seen
        ):
            # Include the hyphenated Yahoo/DoltHub class-share symbol alongside
            # the raw dot spelling so --merge-into promotes and certifies the
            # canonical resolved symbol read by prepare_trades/member_score.
            seen.add(resolution.price_symbol)
            eligible.append(resolution.price_symbol)
        eligible.append(token)
    if include_benchmark and BENCHMARK_TICKER not in eligible:
        eligible.append(BENCHMARK_TICKER)
    return sorted(eligible), {
        reason: sorted(tokens) for reason, tokens in excluded.items()
    }


def _stale_tickers(matrix: pd.DataFrame, end: date, max_staleness_days: int) -> list[str]:
    """Tickers whose last close predates the window end by more than the budget."""
    last = matrix.apply(pd.Series.last_valid_index)
    return sorted(
        str(ticker)
        for ticker, day in last.items()
        if day is not None and (end - pd.Timestamp(day).date()).days > max_staleness_days
    )


def _source_tickers(source_db: Path) -> list[str]:
    """Every ticker a trade can be scored under, plus the sector benchmarks.

    Canonical rows carry overlay-filled tickers; the raw table does not, so a
    ticker known only through a fill was never fetched.
    """
    db = Database(source_db, read_only=True)
    try:
        rows = db.conn.execute(
            "SELECT DISTINCT ticker FROM transactions WHERE ticker IS NOT NULL "
            "UNION SELECT DISTINCT ticker FROM canonical_transactions WHERE ticker IS NOT NULL"
        ).fetchall()
    finally:
        db.close()
    return sorted({str(row[0]) for row in rows} | set(SECTOR_ETFS))


def refresh_prices(
    source_db: Path,
    temp_db: Path,
    *,
    start: date,
    end: date,
    created_at: datetime,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
    force: bool = False,
    skip_dividends: bool = False,
    batch_size: int = DEFAULT_DOWNLOAD_BATCH_SIZE,
    merge_into: Path | None = None,
) -> RefreshReport:
    """Refresh eligible asset prices into a throwaway temp database.

    ``source_db`` is opened read-only; ``temp_db`` must not already exist
    unless ``force`` is set.
    """
    if end < start:
        raise ValueError(f"refresh end {end} precedes start {start}")
    expected_sessions = nyse_sessions(start, end)
    if expected_sessions.empty:
        raise ValueError(f"no NYSE sessions in window {start}..{end}")
    if pd.Timestamp(end) not in expected_sessions:
        raise ValueError(
            f"refresh end {end} is not a completed NYSE session; "
            f"latest completed session is {expected_sessions[-1].date()}"
        )
    if max_staleness_days < 0:
        raise ValueError("max_staleness_days must be non-negative")

    source_db = Path(source_db)
    temp_db = Path(temp_db)
    if not source_db.exists():
        raise FileNotFoundError(f"source database not found: {source_db}")
    if temp_db.exists() and temp_db.samefile(source_db):
        raise ValueError("source and output databases must be different files")
    if temp_db.exists() and not force:
        raise FileExistsError(
            f"temp database already exists: {temp_db} (use --force to overwrite)"
        )
    if resolve_read_path(temp_db).resolve() != temp_db.resolve():
        raise ValueError("output has a published read version; use a new attempt path")

    tickers = _source_tickers(source_db)
    eligible, excluded = select_eligible_assets(tickers)
    if not eligible:
        raise ValueError("no eligible assets found in the source database")

    temp_db.parent.mkdir(parents=True, exist_ok=True)
    with database_owner(temp_db, purpose="price attempt reset maintenance"):
        temp_db.unlink(missing_ok=True)
        Path(str(temp_db) + ".wal").unlink(missing_ok=True)

    ref_db = merge_into if merge_into is not None else source_db
    served_bounds, pre_escalated = _load_ref_price_context(ref_db, eligible, start, end)
    escalated_tickers: set[str] = set(pre_escalated)

    settings = Settings(data=DataSettings(data_dir=str(temp_db.parent)))
    db = Database(temp_db, read_only=False)
    try:
        price_source = YFinancePriceSource(settings, read_only=False, db=db)
        repository = PriceRepository(db.conn)

        def stored() -> pd.DataFrame:
            return repository.close_matrix(eligible, start, end)

        # Chunk downloads into bounded batches to avoid massive multi-thousand
        # ticker batch failures, then retry tickers with <2 rows or truncated
        # stale end dates individually. Any ticker whose served history starts
        # before ``start`` and spans a known dividend ex-date is escalated to a
        # full-history fetch directly.
        fetch_errors: dict[str, str] = {}
        regular_tickers = [t for t in eligible if t not in escalated_tickers]
        batch_error = _fetch_tickers_into_temp_db(
            price_source,
            repository,
            db,
            regular_tickers,
            start,
            end,
            batch_size=batch_size,
            max_staleness_days=max_staleness_days,
            fetch_errors=fetch_errors,
        )
        if escalated_tickers:
            logger.info(
                "Escalating %d ticker(s) with spanned dividends to full-history fetch",
                len(escalated_tickers),
            )
            esc_err = _fetch_grouped_full_history(
                price_source,
                repository,
                db,
                sorted(escalated_tickers),
                served_bounds,
                DEFAULT_PRICE_START,
                end,
                batch_size=batch_size,
                max_staleness_days=max_staleness_days,
                fetch_errors=fetch_errors,
            )
            if esc_err and not batch_error:
                batch_error = esc_err

        dividend_events = 0
        dividend_tickers: list[str] = []
        if not skip_dividends:
            incremental_candidates = [
                t for t, (smin, _) in served_bounds.items() if smin < start
            ]
            benchmarks = {BENCHMARK_TICKER} | set(SECTOR_ETFS)
            candidates = sorted(
                set(_recent_active_tickers(source_db, start, end))
                | set(incremental_candidates)
                | benchmarks
            )
            shifted_or_new = _shifted_or_new_dividend_tickers(
                db.conn, ref_db, candidates
            )
            # Fetch benchmark ETFs first so rate limits on tail symbols cannot starve benchmarks.
            dividend_tickers = sorted(benchmarks) + [
                t for t in shifted_or_new if t not in benchmarks
            ]
            if dividend_tickers:
                dividend_events = upsert_dividends(
                    db,
                    fetch_dividend_events(
                        dividend_tickers,
                        sleep_s=0.05,
                        max_workers=DIVIDEND_FETCH_WORKERS,
                    ),
                )
                logger.info(
                    "Dividends: %d shifted/new ticker(s) checked (of %d active)",
                    len(dividend_tickers),
                    len(candidates),
                )
                # Escalate any incremental ticker whose newly fetched dividend
                # ex-date falls after its canonical served_max.
                pending_incremental = [
                    t
                    for t in incremental_candidates
                    if t not in escalated_tickers
                ]
                if pending_incremental:
                    div_rows = db.conn.execute(
                        "SELECT ticker, MAX(ex_date) FROM dividends "
                        "WHERE ticker IN (SELECT UNNEST(?)) AND ex_date <= ? "
                        "GROUP BY ticker",
                        [pending_incremental, end],
                    ).fetchall()
                    post_escalated = sorted(
                        str(t)
                        for t, max_ex in div_rows
                        if max_ex is not None
                        and pd.Timestamp(max_ex).date() > served_bounds[str(t)][1]
                    )
                    if post_escalated:
                        logger.info(
                            "Escalating %d ticker(s) to full-history fetch after dividend refresh",
                            len(post_escalated),
                        )
                        _reset_tickers_in_temp_db(db, post_escalated)
                        esc_err = _fetch_grouped_full_history(
                            price_source,
                            repository,
                            db,
                            post_escalated,
                            served_bounds,
                            DEFAULT_PRICE_START,
                            end,
                            batch_size=batch_size,
                            max_staleness_days=max_staleness_days,
                            fetch_errors=fetch_errors,
                        )
                        if esc_err and not batch_error:
                            batch_error = esc_err
                        escalated_tickers.update(post_escalated)
        matrix = stored()
    finally:
        db.close()

    unavailable = sorted(set(eligible) - set(matrix.columns))
    unavailable_reasons = {
        ticker: fetch_errors.get(ticker)
        or (
            f"batch fetch failed ({batch_error}); individual retry returned no usable rows"
            if batch_error
            else f"yfinance returned no usable price rows for {ticker} in the requested window"
        )
        for ticker in unavailable
    }

    return RefreshReport(
        generation="",
        created_at=created_at.isoformat(),
        window_start=str(start),
        window_end=str(end),
        max_staleness_days=max_staleness_days,
        requested_assets=len(tickers),
        eligible_assets=eligible,
        excluded_assets=excluded,
        resolved_tickers=len(matrix.columns),
        unavailable_tickers=unavailable,
        unavailable_reasons=unavailable_reasons,
        price_rows=int(matrix.notna().sum().sum()),
        first_date=str(matrix.index.min().date()) if not matrix.empty else "",
        last_date=str(matrix.index.max().date()) if not matrix.empty else "",
        stale_tickers=_stale_tickers(matrix, end, max_staleness_days),
        source_db=str(source_db),
        temp_db=str(temp_db),
        dividend_events=dividend_events,
        dividend_tickers_checked=len(dividend_tickers),
        escalated_full_refetch_tickers=sorted(escalated_tickers),
    )


def _verify_consumed_keys(
    temp_db: Path,
    canonical_db: Path,
    eligible: list[str],
    merge_stats: dict,
) -> int:
    """Fail on unexplained missing keys; recorded rejects are a warning."""
    missing = unmerged_keys(temp_db, canonical_db, eligible)
    if not missing:
        print(f"verified: 0 missing keys in {canonical_db}")
        return 0

    conflict_tickers = sorted(merge_stats.get("price_conflict_reasons", {}))
    unknown_tickers = sorted(merge_stats.get("price_unknown_reasons", {}))
    rejected_tickers = set(conflict_tickers) | set(unknown_tickers)
    unexplained_tickers = [ticker for ticker in eligible if ticker not in rejected_tickers]
    unexpected_missing = unmerged_keys(temp_db, canonical_db, unexplained_tickers)
    if unexpected_missing:
        print(
            f"consumption verification FAILED: {unexpected_missing} refreshed "
            f"keys are absent from served generations in {canonical_db} "
            "without a recorded merge rejection",
            file=sys.stderr,
        )
        return 1

    conflict_sample = ", ".join(conflict_tickers[:20]) + (
        "..." if len(conflict_tickers) > 20 else ""
    )
    unknown_sample = ", ".join(unknown_tickers[:20]) + (
        "..." if len(unknown_tickers) > 20 else ""
    )
    print(
        f"WARNING: {missing} refreshed keys not served in {canonical_db}; "
        f"rejected conflict tickers ({len(conflict_tickers)}): "
        f"{conflict_sample or 'none'}; rejected unknown tickers "
        f"({len(unknown_tickers)}): {unknown_sample or 'none'}",
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refresh eligible asset prices into a throwaway temp database"
    )
    parser.add_argument(
        "--source-db", required=True, type=Path, help="read-only transactions source DB"
    )
    parser.add_argument(
        "--db", required=True, type=Path, help="temp output DB (must not exist)"
    )
    parser.add_argument("--start", type=date.fromisoformat, default=DEFAULT_PRICE_START)
    parser.add_argument(
        "--end",
        type=date.fromisoformat,
        default=None,
        help="defaults to the latest completed NYSE session",
    )
    parser.add_argument(
        "--max-staleness-days", type=int, default=DEFAULT_MAX_STALENESS_DAYS
    )
    parser.add_argument(
        "--report", type=Path, default=None, help="write the JSON refresh report here"
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing temp DB"
    )
    parser.add_argument(
        "--skip-dividends",
        action="store_true",
        help="skip ex-div enrichment (e.g. when the provider throttles)",
    )
    parser.add_argument(
        "--merge-into",
        type=Path,
        default=None,
        help=(
            "after the refresh, additively promote the temp DB's prices and "
            "dividends for the eligible universe into this canonical DB "
            "(missing keys only; never overwrites or deletes)"
        ),
    )
    parser.add_argument(
        "--merge-dry-run",
        action="store_true",
        help="report what --merge-into would insert without writing",
    )
    args = parser.parse_args(argv)

    merge_stats: dict | None = None
    cert_stats: dict[str, int] | None = None
    try:
        today = date.today()
        report = refresh_prices(
            args.source_db,
            args.db,
            start=args.start,
            end=args.end or refresh_end_date(today),
            created_at=datetime.now(),
            max_staleness_days=args.max_staleness_days,
            force=args.force,
            skip_dividends=args.skip_dividends,
            merge_into=args.merge_into,
        )
        if args.merge_into is not None:
            merge_stats = merge_price_database(
                args.db,
                args.merge_into,
                report.eligible_assets,
                dry_run=args.merge_dry_run,
                wait_seconds=60.0,
            )
            if not args.merge_dry_run and merge_stats.get("full_refetch_tickers"):
                escalated = sorted(set(merge_stats["full_refetch_tickers"]))
                window_end = date.fromisoformat(report.window_end)
                esc_bounds, _ = _load_ref_price_context(
                    args.merge_into, escalated, args.start, window_end
                )
                settings = Settings(data=DataSettings(data_dir=str(args.db.parent)))
                esc_db = Database(args.db, read_only=False)
                try:
                    _reset_tickers_in_temp_db(esc_db, escalated)
                    _fetch_grouped_full_history(
                        YFinancePriceSource(settings, read_only=False, db=esc_db),
                        PriceRepository(esc_db.conn),
                        esc_db,
                        escalated,
                        esc_bounds,
                        DEFAULT_PRICE_START,
                        window_end,
                        batch_size=DEFAULT_DOWNLOAD_BATCH_SIZE,
                        max_staleness_days=args.max_staleness_days,
                        fetch_errors={},
                    )
                finally:
                    esc_db.close()
                esc_merge = merge_price_database(
                    args.db,
                    args.merge_into,
                    sorted(set(escalated) | {BENCHMARK_TICKER}),
                    dry_run=False,
                    wait_seconds=60.0,
                )
                for key in ("price_candidates", "prices_added", "dividend_candidates", "dividends_added"):
                    merge_stats[key] = int(merge_stats.get(key, 0)) + int(esc_merge.get(key, 0))
                conflict_reasons = dict(merge_stats.get("price_conflict_reasons", {}))
                unknown_reasons = dict(merge_stats.get("price_unknown_reasons", {}))
                for t in escalated:
                    conflict_reasons.pop(t, None)
                    unknown_reasons.pop(t, None)
                conflict_reasons.update(esc_merge.get("price_conflict_reasons", {}))
                unknown_reasons.update(esc_merge.get("price_unknown_reasons", {}))
                merge_stats["price_conflict_reasons"] = conflict_reasons
                merge_stats["price_conflict_tickers"] = len(conflict_reasons)
                merge_stats["price_unknown_reasons"] = unknown_reasons
                merge_stats["price_unknown_tickers"] = len(unknown_reasons)
                if not conflict_reasons:
                    merge_stats["price_conflict_rows"] = 0
                    merge_stats["max_relative_divergence"] = 0.0
                merge_stats["full_refetch_tickers"] = esc_merge.get("full_refetch_tickers", [])
                report.escalated_full_refetch_tickers[:] = sorted(
                    set(report.escalated_full_refetch_tickers) | set(escalated)
                )
            if not args.merge_dry_run:
                canon = Database(args.merge_into, read_only=False, wait_seconds=60.0)
                try:
                    cert_stats = certify_price_generations(
                        canon, tickers=report.eligible_assets
                    )
                    canon.publish_snapshot()
                finally:
                    canon.close()
                verification_rc = _verify_consumed_keys(
                    args.db, args.merge_into, report.eligible_assets, merge_stats
                )
                if verification_rc:
                    return verification_rc
                else:
                    print(f"verified: 0 missing keys in {args.merge_into}")
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"refresh failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"refresh: rows={report.price_rows} resolved={report.resolved_tickers}/"
        f"{len(report.eligible_assets)} range={report.first_date}..{report.last_date} "
        f"window_end={report.window_end} "
        f"stale={len(report.stale_tickers)}"
    )
    if report.unavailable_tickers:
        print(
            "  unavailable (no price history in window): "
            + ", ".join(report.unavailable_tickers[:20])
            + ("..." if len(report.unavailable_tickers) > 20 else "")
        )
        for ticker in report.unavailable_tickers[:20]:
            print(f"    {ticker}: {report.unavailable_reasons[ticker]}")
    if report.stale_tickers:
        print(
            "  stale (unavailable for recent windows): "
            + ", ".join(report.stale_tickers[:20])
            + ("..." if len(report.stale_tickers) > 20 else "")
        )
    if merge_stats is not None:
        verb = "would add" if merge_stats.get("dry_run") else "added"
        print(
            f"merge: {verb} prices={merge_stats['prices_added']} "
            f"dividends={merge_stats['dividends_added']} "
            f"(candidates {merge_stats['price_candidates']}/"
            f"{merge_stats['dividend_candidates']}) into {args.merge_into}; "
            f"price conflicts={merge_stats['price_conflict_tickers']} tickers/"
            f"{merge_stats['price_conflict_rows']} rows, "
            f"unknown={merge_stats['price_unknown_tickers']}, "
            f"max divergence={merge_stats['max_relative_divergence']:.5%}"
        )
    if cert_stats is not None:
        print(
            f"certify: checked={cert_stats['checked']} "
            f"certified={cert_stats['certified']} "
            f"promoted={cert_stats['promoted']} "
            f"demoted={cert_stats['demoted']} "
            f"unknown={cert_stats['unknown']}"
        )
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        payload = report.to_dict()
        if merge_stats is not None:
            payload["merge"] = merge_stats
        if cert_stats is not None:
            payload["certification"] = cert_stats
        args.report.write_text(json.dumps(payload, indent=2))
        print(f"report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
