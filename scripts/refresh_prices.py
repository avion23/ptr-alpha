#!/usr/bin/env python3
"""Refresh price data for eligible congressional-disclosure assets.

Fetch closes from yfinance for every strategy-eligible asset referenced by a
source transactions database and persist them into a throwaway temp database.
The canonical ``data/congress.duckdb`` is never opened; the only writable
database is the explicit ``--db`` path (a fresh temp DB).

Enforcements:
* exact NYSE sessions: the window end defaults to the latest completed NYSE
  session (``previous_nyse_session(today - timedelta(days=1))``) and an
  explicit ``--end`` must be a session in the NYSE calendar;
* nonpositive quarantine: non-finite, zero, and negative closes are rejected
  before persistence and the persisted temp DB is re-verified afterwards;
* ticker/asset eligibility: only syntax-valid, non-quarantined, non-suspicious,
  non-reserved equity identifiers are requested (SPY benchmark always added);
* stale = unavailable: a ticker whose last close predates the window end by
  more than ``--max-staleness-days`` is reported as stale, so downstream
  consumers treat it as unavailable for recent windows;
* read-only against temp DBs: the source DB is opened read-only and the
  refresh refuses to run against an existing output DB (use ``--force``);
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
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for _entry in (str(REPO_ROOT), str(REPO_ROOT / "src")):
        if _entry not in sys.path:
            sys.path.insert(0, _entry)

import pandas as pd
import numpy as np

from analyzer.persistence.database import Database
from analyzer.persistence.ownership import database_owner, resolve_read_path
from analyzer.exceptions import DataSourceError
from analyzer.persistence.price_repository import (
    nyse_sessions,
    previous_nyse_session,
)
from analyzer.price_source import YFinancePriceSource
from analyzer.settings import DataSettings, Settings
from analyzer.ticker_resolver import TickerResolver

logger = logging.getLogger(__name__)

DEFAULT_PRICE_START = date(2014, 1, 1)
DEFAULT_MAX_STALENESS_DAYS = 30

_VALID_TICKER_RE = re.compile(r"^[A-Z]{1,5}([.-][A-Z]{1,2})?$")
# Non-equity identifiers rejected by the canonical transaction validation
# matrix (source_refresh_validation.validate_ticker_origin_matrix) must not request prices.
RESERVED_NON_EQUITY_TOKENS = frozenset(
    {"COUPON", "BOND", "BONDS", "NOTE", "NOTES", "STOCK", "TICKER"}
)
BENCHMARK_TICKER = "SPY"
DIVIDEND_LOOKBACK_DAYS = 90


def _recent_active_tickers(
    source_db: Path, start: date, end: date
) -> list[str]:
    """Tickers disclosed near the window: the only ones whose ex-divs can
    contaminate a decision. Bounded (recent activity, not the universe) so
    per-ticker corporate-action fetches stay feasible. Empty on any error —
    dividends are best-effort enrichment, never load-bearing for prices."""
    try:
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
    except Exception as exc:
        logger.warning("Dividend universe unavailable: %s", exc)
        return []
    return sorted({str(row[0]).strip().upper() for row in rows if row[0]})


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
    unresolved_tickers: list[str]
    unavailable_tickers: list[str]
    unavailable_reasons: dict[str, str]
    price_rows: int
    rejected_observations: int
    first_date: str
    last_date: str
    stale_tickers: list[str]
    source_db: str
    temp_db: str
    dividend_events: int = 0
    dividend_tickers_checked: int = 0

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
            "unresolved_tickers": self.unresolved_tickers,
            "unavailable_tickers": self.unavailable_tickers,
            "unavailable_reasons": self.unavailable_reasons,
            "price_rows": self.price_rows,
            "rejected_observations": self.rejected_observations,
            "first_date": self.first_date,
            "last_date": self.last_date,
            "stale_tickers": self.stale_tickers,
            "source_db": self.source_db,
            "temp_db": self.temp_db,
            "dividend_events": self.dividend_events,
            "dividend_tickers_checked": self.dividend_tickers_checked,
        }


def refresh_end_date(today: date | None = None) -> date:
    """Return the latest completed NYSE session before the supplied day."""
    reference_day = (today or date.today()) - timedelta(days=1)
    return previous_nyse_session(reference_day).date()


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
        if resolver.resolve(token).status == "quarantined":
            excluded.setdefault("quarantined_or_suspicious", []).append(token)
            continue
        if token in TickerResolver.RENAME_MAP:
            # Report-only: the token stays eligible under its filed spelling.
            # The price source maps it to the successor provider symbol and
            # materializes BOTH columns, so pre-rename history remains
            # evaluable under the contemporaneous symbol. Substituting the
            # successor here would defeat that and freeze the old column.
            successor = TickerResolver.RENAME_MAP[token][0]
            excluded.setdefault("renamed_resolves_via_successor", []).append(
                f"{token}->{successor}"
            )
        eligible.append(token)
    if include_benchmark and BENCHMARK_TICKER not in eligible:
        eligible.append(BENCHMARK_TICKER)
    return sorted(eligible), {
        reason: sorted(tokens) for reason, tokens in excluded.items()
    }


def _verify_persisted_prices(db: Database, start: date, end: date) -> int:
    """Return the number of non-finite/non-positive rows in the temp DB within
    the refresh window. The price repository quarantines those on upsert, so a
    healthy refresh reports zero."""
    row = db.conn.execute(
        """
        SELECT COUNT(*) FROM prices
        WHERE date BETWEEN ? AND ?
          AND (close <= 0 OR NOT isfinite(close))
        """,
        [start, end],
    ).fetchone()
    # pi-lens-ignore: ast-grep:unchecked-throwing-call-python
    return row[0] if row is not None else 0


def _compute_staleness(db: Database, end: date, max_staleness_days: int) -> list[str]:
    """Tickers whose last close predates the window end by more than the
    staleness budget. Stale means unavailable for recent windows."""
    rows = db.conn.execute(
        """
        SELECT ticker, MAX(date) AS last_date FROM prices GROUP BY ticker
        """
    ).fetchall()
    stale = [
        str(ticker)
        for ticker, last_date in rows
        if last_date is not None
        and (end - cast(pd.Timestamp, pd.Timestamp(last_date)).date()).days
        > max_staleness_days
    ]
    return sorted(stale)


def _source_tickers(source_db: Path) -> list[str]:
    db = Database(source_db, read_only=True)
    try:
        rows = db.conn.execute(
            "SELECT DISTINCT ticker FROM transactions WHERE ticker IS NOT NULL"
        ).fetchall()
    finally:
        db.close()
    return [str(row[0]) for row in rows]


def _persisted_tickers(db: Database, start: date, end: date) -> set[str]:
    rows = db.conn.execute(
        """
        SELECT DISTINCT ticker FROM prices
        WHERE date BETWEEN ? AND ? AND close > 0 AND isfinite(close)
        """,
        [start, end],
    ).fetchall()
    return {str(row[0]) for row in rows}


def refresh_prices(
    source_db: Path,
    temp_db: Path,
    *,
    start: date = DEFAULT_PRICE_START,
    end: date | None = None,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
    force: bool = False,
    skip_dividends: bool = False,
) -> RefreshReport:
    """Refresh eligible asset prices into a throwaway temp database.

    ``source_db`` is opened read-only; ``temp_db`` must not already exist
    unless ``force`` is set (the canonical database is never touched).
    """
    if end is None:
        end = refresh_end_date()
    if end < start:
        raise ValueError(f"refresh end {end} precedes start {start}")
    expected_sessions = nyse_sessions(start, end)
    if expected_sessions.empty:
        raise ValueError(f"no NYSE sessions in window {start}..{end}")
    if pd.Timestamp(end) not in expected_sessions:
        raise ValueError(
            f"refresh end {end} is not a completed NYSE session; "
            f"latest completed session is {cast(pd.Timestamp, expected_sessions[-1]).date()}"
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

    settings = Settings(data=DataSettings(data_dir=str(temp_db.parent)))
    db = Database(temp_db, read_only=False)
    try:
        price_source = YFinancePriceSource(settings, read_only=False, db=db)
        try:
            # A batch can legitimately return only a subset of symbols. Keep
            # every valid observation, then retry only the unresolved symbols
            # individually so one delisted/bad ticker cannot define the batch
            # outcome through an arbitrary success-rate threshold.
            fetch_errors: dict[str, str] = {}
            batch_error = None
            try:
                price_source.get_prices(eligible, start, end)
            except DataSourceError as exc:
                batch_error = str(exc)
            for ticker in sorted(set(eligible) - _persisted_tickers(db, start, end)):
                try:
                    price_source.get_prices([ticker], start, end)
                except DataSourceError as exc:
                    fetch_errors[ticker] = str(exc)
        finally:
            price_source.close()
        # Assets with no price history in the window (including those whose
        # empty download was masked by the cached benchmark column) are
        # recorded explicitly as unavailable.
        unavailable = sorted(set(eligible) - _persisted_tickers(db, start, end))
        unavailable_reasons = {
            ticker: fetch_errors.get(ticker)
            or (
                f"batch fetch failed ({batch_error}); individual retry returned no usable rows"
                if batch_error
                else f"yfinance returned no usable price rows for {ticker} in the requested window"
            )
            for ticker in unavailable
        }
        matrix = db.get_prices(eligible, start, end)
        rejected = _verify_persisted_prices(db, start, end)
        stale = _compute_staleness(db, end, max_staleness_days)
        # Ex-div enrichment for the R9 entry gate: best-effort, bounded to
        # recently-active tickers, never load-bearing for the price refresh.
        # Per-ticker corporate-action fetches fail silently under throttling;
        # missing rows mean unknown (gate stays off), never clean.
        dividend_events = 0
        dividend_tickers: list[str] = []
        if not skip_dividends:
            try:
                from analyzer.price_source import (
                    fetch_dividend_events,
                    upsert_dividends,
                )

                dividend_tickers = _recent_active_tickers(source_db, start, end)
                if dividend_tickers:
                    events = fetch_dividend_events(dividend_tickers)
                    dividend_events = upsert_dividends(db, events)
                    logger.info(
                        "Dividends: %d tickers checked", len(dividend_tickers)
                    )
            except Exception as exc:
                logger.warning("Dividend refresh failed, continuing: %s", exc)
    finally:
        db.close()

    resolved = [t for t in eligible if t in matrix.columns]
    unresolved = sorted(set(eligible) - set(matrix.columns))
    first_date = (
        str(cast(pd.Timestamp, matrix.index.min()).date()) if not matrix.empty else ""
    )
    last_date = (
        str(cast(pd.Timestamp, matrix.index.max()).date()) if not matrix.empty else ""
    )
    # np.int64 -> python int for the JSON-serializable report; fail closed on
    # any non-integer total rather than emitting a corrupted report.
    try:
        price_rows_total = int(matrix.notna().sum().sum())
    except (TypeError, ValueError) as exc:
        raise ValueError("non-integer price row total from price matrix") from exc

    return RefreshReport(
        generation="",
        created_at=datetime.now().isoformat(),
        window_start=str(start),
        window_end=str(end),
        max_staleness_days=max_staleness_days,
        requested_assets=len(tickers),
        eligible_assets=eligible,
        excluded_assets=excluded,
        resolved_tickers=len(resolved),
        unresolved_tickers=unresolved,
        unavailable_tickers=unavailable,
        unavailable_reasons=unavailable_reasons,
        price_rows=price_rows_total,
        rejected_observations=rejected,
        first_date=first_date,
        last_date=last_date,
        stale_tickers=stale,
        source_db=str(source_db),
        temp_db=str(temp_db),
        dividend_events=dividend_events,
        dividend_tickers_checked=len(dividend_tickers),
    )


def _price_series(rows: pd.DataFrame) -> pd.Series:
    """One ticker's close series from its (ticker, date)-ordered rows."""
    return pd.Series(
        rows.close.to_numpy(dtype=float), index=pd.to_datetime(rows.date)
    )


_NO_PRICE_ROWS = pd.DataFrame(
    {
        "ticker": pd.Series(dtype=object),
        "date": pd.Series(dtype="datetime64[ns]"),
        "close": pd.Series(dtype=float),
    }
)


def _merged_prices(old: pd.Series, new: pd.Series) -> pd.Series:
    """Canonical history once this ticker's missing source rows are inserted.

    The merge only inserts source rows whose (ticker, date) key is absent from
    canonical, so the post-insert history is exactly the canonical series plus
    the source dates it lacks. Computed from the already-loaded frames instead
    of re-reading the table per ticker.
    """
    added = new[~new.index.isin(old.index)]
    if added.empty:
        return old
    return pd.concat([old, added]).sort_index()


def _source_factor_series(rows: pd.DataFrame | None, index) -> pd.Series:
    """Source adjustment factors aligned onto one ticker's price index.

    Mirrors the per-ticker read: stored rows reindexed onto the index, or an
    all-NaN series when the ticker has no (ticker, generation) factor rows.
    """
    if rows is None or rows.empty:
        return pd.Series(np.nan, index=index, dtype=float)
    known = pd.Series(
        rows.adjustment_factor.to_numpy(), index=pd.to_datetime(rows.date)
    )
    return pd.to_numeric(known, errors="coerce").reindex(index)


def merge_temp_into_canonical(
    temp_db: Path,
    canonical_db: Path,
    eligible: list[str],
    *,
    dry_run: bool = False,
) -> dict:
    """Additively promote refreshed prices/dividends into the canonical DB.

    Only rows for tickers eligible in THIS refresh are considered, and only
    (ticker, date) / (ticker, ex_date) keys absent from canonical are
    inserted: the merge can add coverage but never overwrites or deletes a
    canonical row. Idempotent — merging the same temp database twice changes
    nothing (the second run inserts zero rows).
    """
    from analyzer.persistence.database import Database
    from analyzer.price_source import (
        _PRICE_CERTIFICATION_REL_TOL,
        _generation_id,
        compare_price_return_paths,
        set_generation_states,
        store_generations,
        canonical_price_hash,
        ensure_price_generation_schema,
        legacy_price_generation_state,
        price_generation_basis_map,
        price_generation_factors,
        price_generation_schema_exists,
        price_generation_states,
    )

    canonical_db = Path(canonical_db)
    if not canonical_db.exists():
        raise FileNotFoundError(f"canonical database not found: {canonical_db}")
    if canonical_db.resolve() == Path(temp_db).resolve():
        raise ValueError("merge source and target must be different files")

    canon = Database(canonical_db, read_only=dry_run)
    try:
        con = canon.conn
        # duckdb 1.5.x cannot bind ATTACH paths as parameters.
        attach_path = str(resolve_read_path(temp_db)).replace("'", "''")
        con.execute(f"ATTACH '{attach_path}' AS merge_src (READ_ONLY)")
        try:
            con.execute("CREATE TEMP TABLE _merge_eligible (ticker VARCHAR)")
            con.executemany(
                "INSERT INTO _merge_eligible VALUES (?)",
                [(t,) for t in sorted({str(t).strip().upper() for t in eligible})],
            )
            stats: dict = {}
            con.execute("BEGIN TRANSACTION")
            try:
                if not dry_run:
                    ensure_price_generation_schema(canon)
                source_prices = con.execute(
                    "SELECT s.ticker, s.date, s.close FROM merge_src.prices s "
                    "JOIN _merge_eligible e USING (ticker) ORDER BY s.ticker,s.date"
                ).fetchdf()
                canonical_prices = con.execute(
                    "SELECT p.ticker, p.date, p.close FROM prices p "
                    "JOIN _merge_eligible e USING (ticker) ORDER BY p.ticker,p.date"
                ).fetchdf()
                source_has_state = int(con.execute(
                    "SELECT COUNT(*) FROM duckdb_tables() "
                    "WHERE database_name='merge_src' AND table_name='price_generation_state'"
                ).fetchone()[0]) > 0
                source_has_values = int(con.execute(
                    "SELECT COUNT(*) FROM duckdb_tables() "
                    "WHERE database_name='merge_src' AND table_name='price_generation_values'"
                ).fetchone()[0]) > 0
                source_has_generations = int(con.execute(
                    "SELECT COUNT(*) FROM duckdb_tables() "
                    "WHERE database_name='merge_src' AND table_name='price_generations'"
                ).fetchone()[0]) > 0
                source_states = {}
                if source_has_state:
                    source_states = {
                        str(t): (g, status, reason)
                        for t, g, status, reason in con.execute(
                            "SELECT ticker,served_generation,comparability,reason "
                            "FROM merge_src.price_generation_state"
                        ).fetchall()
                    }
                source_headers = {}
                if source_has_generations:
                    source_headers = {
                        (str(t), str(g)): (basis, value_hash)
                        for t, g, basis, value_hash in con.execute(
                            "SELECT ticker,generation,basis,value_hash "
                            "FROM merge_src.price_generations"
                        ).fetchall()
                    }
                tickers = sorted(source_prices.ticker.unique()) if not source_prices.empty else []
                source_groups = {
                    key: frame for key, frame in source_prices.groupby("ticker", sort=False)
                }
                canonical_groups = {
                    key: frame for key, frame in canonical_prices.groupby("ticker", sort=False)
                }
                source_series = {t: _price_series(source_groups[t]) for t in tickers}
                old_series = {
                    t: _price_series(canonical_groups.get(t, _NO_PRICE_ROWS))
                    for t in tickers
                }
                schema_ready = price_generation_schema_exists(canon)
                state_rows = price_generation_states(canon, schema_exists=schema_ready)
                old_states = {}
                for ticker in tickers:
                    state = state_rows.get(str(ticker).strip().upper())
                    if state is None:
                        state = legacy_price_generation_state(ticker, old_series[ticker])
                    old_states[ticker] = state

                canonical_headers = {}
                if schema_ready:
                    canonical_headers = {
                        (str(t), str(g)): (basis, value_hash)
                        for t, g, basis, value_hash in con.execute(
                            "SELECT ticker,generation,basis,value_hash FROM price_generations"
                        ).fetchall()
                    }
                canonical_bases = price_generation_basis_map(
                    canon, schema_exists=schema_ready
                )
                old_factor_wants = {
                    ticker: state["generation_id"]
                    for ticker, state in old_states.items()
                    if state.get("generation_id")
                }
                old_factors = {t: pd.Series(dtype=float) for t in tickers}
                old_factors.update(
                    price_generation_factors(
                        canon, old_factor_wants, schema_exists=schema_ready
                    )
                )

                source_wanted = {
                    ticker: state[0]
                    for ticker, state in source_states.items()
                    if ticker in source_series and source_has_values and state[0]
                }
                source_factor_rows = None
                if source_wanted:
                    con.execute(
                        "CREATE OR REPLACE TEMP TABLE _merge_want_values "
                        "(ticker VARCHAR, generation VARCHAR)"
                    )
                    con.executemany(
                        "INSERT INTO _merge_want_values VALUES (?,?)",
                        sorted(source_wanted.items()),
                    )
                    source_factor_rows = con.execute(
                        "SELECT v.ticker,v.date,v.adjustment_factor "
                        "FROM merge_src.price_generation_values v "
                        "JOIN _merge_want_values w "
                        "ON w.ticker=v.ticker AND w.generation=v.generation"
                    ).fetchdf()
                source_factor_groups = (
                    {
                        key: frame
                        for key, frame in source_factor_rows.groupby("ticker", sort=False)
                    }
                    if source_factor_rows is not None and not source_factor_rows.empty
                    else {}
                )
                source_factors = {
                    t: _source_factor_series(
                        source_factor_groups.get(t), source_series[t].index
                    )
                    for t in tickers
                }

                def factors_are_valid(factors: pd.Series, index) -> bool:
                    values = pd.to_numeric(
                        factors.reindex(index), errors="coerce"
                    ).to_numpy(dtype="float64")
                    return bool(
                        len(values)
                        and np.isfinite(values).all()
                        and (values > 0).all()
                    )

                def generation_matches(
                    ticker, generation, series, factors, headers
                ) -> bool:
                    if not generation:
                        return False
                    header = headers.get((ticker, str(generation)))
                    if not header or not header[0] or not header[1]:
                        return False
                    basis = str(header[0])
                    closes_match = canonical_price_hash(
                        ticker, series, str(header[0]), str(generation)
                    ) == str(header[1])
                    factors = pd.to_numeric(
                        factors.reindex(series.index), errors="coerce"
                    )
                    return closes_match and _generation_id(
                        ticker, series, factors, basis
                    ) == str(generation)

                conflicts: dict[str, dict] = {}
                unresolved: dict[str, str] = {}
                served_status: dict[str, str] = {}
                promoted: dict[str, pd.Series] = {}
                promoted_factors: dict[str, pd.Series] = {}
                promoted_basis: dict[str, str] = {}
                promoted_generation: dict[str, str] = {}
                unverified_new: dict[str, pd.Series] = {}
                source_candidates: dict[str, tuple] = {}
                scales: dict[str, tuple[float, float]] = {}

                for ticker in tickers:
                    new = source_series[ticker]
                    old = old_series[ticker]
                    old_state = old_states[ticker]
                    source_state = source_states.get(ticker)
                    source_generation = source_state[0] if source_state else None
                    source_header = (
                        source_headers.get((ticker, str(source_generation)))
                        if source_generation
                        else None
                    )
                    source_factor = source_factors[ticker]
                    source_basis = (
                        str(source_header[0])
                        if source_header and source_header[0]
                        else None
                    )
                    source_generation_valid = generation_matches(
                        ticker, source_generation, new, source_factor, source_headers
                    )
                    old_generation = old_state.get("generation_id")
                    old_basis = (
                        canonical_bases.get((ticker, str(old_generation)))
                        if old_generation
                        else None
                    )
                    # A comparable served history stays comparable: a new fetch that
                    # fails to verify is stored as the alternate and logged, never a
                    # demotion. Only certification evidence changes served status.
                    served_status[ticker] = (
                        "comparable"
                        if not old.empty
                        and old_generation
                        and old_state.get("comparability_status") == "comparable"
                        else "unknown"
                    )

                    if source_generation_valid and source_basis:
                        candidate_generation = str(source_generation)
                        candidate_basis = source_basis
                        candidate_factors = source_factor
                    else:
                        candidate_basis = "legacy-unverified"
                        seed = canonical_price_hash(
                            ticker, new, candidate_basis, "refresh-unverified"
                        )
                        candidate_generation = f"refresh-unverified:{seed[:24]}"
                        candidate_factors = pd.Series(
                            np.nan, index=new.index, dtype=float
                        )
                    source_candidates[ticker] = (
                        candidate_generation, candidate_basis, candidate_factors
                    )

                    if source_state is None:
                        unresolved[ticker] = (
                            "price comparability unknown: source generation metadata is missing"
                        )
                        if old.empty:
                            unverified_new[ticker] = new
                        continue
                    if source_state[1] != "comparable":
                        unresolved[ticker] = source_state[2] or (
                            "price comparability unknown: source generation is not comparable"
                        )
                        if old.empty:
                            unverified_new[ticker] = new
                        continue
                    if not source_generation_valid or not source_basis:
                        unresolved[ticker] = (
                            "price comparability unknown: source generation header/hash is missing or mismatched"
                        )
                        if old.empty:
                            unverified_new[ticker] = new
                        continue
                    if source_basis == "legacy-unverified" or not factors_are_valid(
                        source_factor, new.index
                    ):
                        unresolved[ticker] = (
                            "price comparability unknown: source basis or adjustment-factor evidence is incomplete"
                        )
                        if old.empty:
                            unverified_new[ticker] = new
                        continue

                    if old.empty:
                        promoted[ticker] = new
                        promoted_factors[ticker] = source_factor
                        promoted_basis[ticker] = source_basis
                        promoted_generation[ticker] = str(source_generation)
                        continue

                    old_state = old_states[ticker]
                    old_generation = old_state.get("generation_id")
                    if (
                        not old_generation
                        or old_state.get("comparability_status") != "comparable"
                        or not generation_matches(
                            ticker, old_generation, old, old_factors[ticker], canonical_headers
                        )
                    ):
                        unresolved[ticker] = (
                            "price comparability unknown: served generation metadata/hash is missing or mismatched"
                        )
                        continue
                    if (
                        not old_basis
                        or old_basis != source_basis
                        or old_basis == "legacy-unverified"
                    ):
                        unresolved[ticker] = (
                            "price comparability unknown: adjusted-price bases do not match"
                        )
                        continue
                    if not factors_are_valid(old_factors[ticker], old.index):
                        unresolved[ticker] = (
                            "price comparability unknown: served adjustment-factor evidence is incomplete"
                        )
                        continue

                    price_comparison = compare_price_return_paths(old, new)
                    factor_comparison = compare_price_return_paths(
                        old_factors[ticker], source_factor
                    )
                    if not price_comparison.get("comparable"):
                        overlap_count = int(price_comparison.get("overlap_count", 0))
                        reason = price_comparison.get("reason") or "adjusted return paths differ"
                        message = f"price comparability unknown: {reason}"
                        if overlap_count >= 2:
                            conflicts[ticker] = {
                                "rows": overlap_count,
                                "max": float(price_comparison.get("max_normalized_error") or 0.0),
                                "reason": message,
                            }
                        else:
                            unresolved[ticker] = message
                        continue
                    if not factor_comparison.get("comparable"):
                        overlap_count = int(factor_comparison.get("overlap_count", 0))
                        reason = factor_comparison.get("reason") or "adjustment-factor paths differ"
                        message = f"price comparability unknown: {reason}"
                        if overlap_count >= 2:
                            conflicts[ticker] = {
                                "rows": overlap_count,
                                "max": float(factor_comparison.get("max_normalized_error") or 0.0),
                                "reason": message,
                            }
                        else:
                            unresolved[ticker] = message
                        continue

                    price_scale = float(price_comparison["scale"])
                    factor_scale = float(factor_comparison["scale"])
                    if (
                        not np.isfinite(price_scale)
                        or price_scale <= 0
                        or not np.isfinite(factor_scale)
                        or factor_scale <= 0
                    ):
                        unresolved[ticker] = (
                            "price comparability unknown: comparison returned an invalid scale"
                        )
                        continue
                    scale_error = abs(factor_scale / price_scale - 1.0)
                    if scale_error > _PRICE_CERTIFICATION_REL_TOL:
                        unresolved[ticker] = (
                            "price comparability unknown: adjusted-close and "
                            f"adjustment-factor scales disagree ({scale_error:.8g})"
                        )
                        continue
                    promoted[ticker] = new * price_scale
                    promoted_factors[ticker] = source_factor * price_scale
                    promoted_basis[ticker] = source_basis
                    scales[ticker] = (price_scale, factor_scale)

                skip_tickers = sorted(set(conflicts) | set(unresolved))
                stats["price_conflict_tickers"] = len(conflicts)
                stats["price_conflict_rows"] = sum(
                    value["rows"] for value in conflicts.values()
                )
                stats["price_unknown_tickers"] = len(unresolved)
                stats["price_conflict_reasons"] = {
                    ticker: value["reason"] for ticker, value in conflicts.items()
                }
                stats["price_unknown_reasons"] = dict(unresolved)
                stats["max_relative_divergence"] = max(
                    (value["max"] for value in conflicts.values()), default=0.0
                )

                insert_series = {**unverified_new, **promoted}
                promoted_prices = source_prices[
                    source_prices.ticker.isin(insert_series)
                ].copy()
                for ticker, series in insert_series.items():
                    mask = promoted_prices.ticker == ticker
                    days = pd.to_datetime(promoted_prices.loc[mask, "date"])
                    promoted_prices.loc[mask, "close"] = days.map(series)
                con.register("_merge_price_rows", promoted_prices)
                try:
                    stats["price_candidates"] = int(
                        con.execute(
                            "SELECT COUNT(*) FROM _merge_price_rows s "
                            "WHERE NOT EXISTS (SELECT 1 FROM prices p "
                            "WHERE p.ticker=s.ticker AND p.date=s.date)"
                        ).fetchone()[0]
                    )
                    if not dry_run and stats["price_candidates"]:
                        con.execute(
                            "INSERT INTO prices (ticker,date,close) "
                            "SELECT s.ticker,s.date,s.close FROM _merge_price_rows s "
                            "WHERE NOT EXISTS (SELECT 1 FROM prices p "
                            "WHERE p.ticker=s.ticker AND p.date=s.date)"
                        )
                finally:
                    con.unregister("_merge_price_rows")

                if not dry_run:
                    generation_writes = []
                    state_writes = []
                    for ticker in tickers:
                        old = old_series[ticker]
                        old_state = old_states[ticker]
                        base_generation = old_state.get("generation_id")
                        if ticker in skip_tickers:
                            if not old.empty and base_generation:
                                old_header = canonical_headers.get(
                                    (ticker, str(base_generation))
                                )
                                old_basis = (
                                    str(old_header[0])
                                    if old_header and old_header[0]
                                    else "legacy-unverified"
                                )
                                if generation_matches(
                                    ticker, base_generation, old, old_factors[ticker],
                                    canonical_headers
                                ) or (
                                    old_header is None
                                    and str(base_generation).startswith("legacy:")
                                ):
                                    generation_writes.append(
                                        (
                                            ticker, base_generation, old,
                                            old_factors[ticker], old_basis,
                                        )
                                    )
                            candidate_generation, candidate_basis, candidate_factors = (
                                source_candidates[ticker]
                            )
                            generation_writes.append(
                                (
                                    ticker, candidate_generation, source_series[ticker],
                                    candidate_factors, candidate_basis,
                                )
                            )
                            why = conflicts.get(ticker, {}).get("reason") or unresolved[ticker]
                            if served_status[ticker] == "comparable":
                                why = (
                                    "served generation remains comparable; new fetch "
                                    f"stored as alternate, not merged: {why}"
                                )
                                logger.warning("%s: %s", ticker, why)
                            state_writes.append(
                                (
                                    ticker, base_generation, served_status[ticker],
                                    candidate_generation, why,
                                )
                            )
                            continue

                        incoming = promoted[ticker]
                        factors = promoted_factors[ticker]
                        basis = promoted_basis[ticker]
                        if old.empty:
                            merged = incoming
                            merged_factors = factors.reindex(merged.index)
                            generation = promoted_generation[ticker]
                        else:
                            merged = _merged_prices(old, incoming)
                            merged_factors = old_factors[ticker].reindex(merged.index)
                            new_dates = factors.index[~factors.index.isin(old.index)]
                            merged_factors.update(factors.reindex(new_dates))
                            generation = _generation_id(
                                ticker, merged, merged_factors, basis
                            )
                        generation_writes.append(
                            (ticker, generation, merged, merged_factors, basis)
                        )
                        scale_reason = ""
                        if ticker in scales:
                            price_scale, factor_scale = scales[ticker]
                            scale_reason = (
                                f"verified adjusted return paths; close scale={price_scale:.12g}, "
                                f"factor scale={factor_scale:.12g}"
                            )
                        state_writes.append(
                            (ticker, generation, "comparable", None, scale_reason or None)
                        )
                    store_generations(canon, generation_writes)
                    set_generation_states(canon, state_writes)
                has_div = con.execute(
                    "SELECT COUNT(*) FROM duckdb_tables() "
                    "WHERE database_name='merge_src' AND table_name='dividends'"
                ).fetchone()[0]
                stats["dividend_candidates"] = 0
                if has_div:
                    stats["dividend_candidates"] = int(
                        con.execute(
                            """
                            SELECT COUNT(*) FROM (
                                SELECT DISTINCT ticker, ex_date
                                FROM merge_src.dividends
                            ) s
                            JOIN _merge_eligible e USING (ticker)
                            WHERE NOT EXISTS (
                                SELECT 1 FROM dividends d
                                WHERE d.ticker = s.ticker AND d.ex_date = s.ex_date
                            )
                            """
                        ).fetchone()[0]
                    )
                    if not dry_run and stats["dividend_candidates"]:
                        con.execute(
                            """
                            INSERT INTO dividends (ticker, ex_date, cash_amount)
                            SELECT s.ticker, s.ex_date, s.cash_amount
                            FROM (
                                SELECT ticker, ex_date,
                                       MAX(cash_amount) AS cash_amount
                                FROM merge_src.dividends
                                GROUP BY ticker, ex_date
                            ) s
                            JOIN _merge_eligible e USING (ticker)
                            WHERE NOT EXISTS (
                                SELECT 1 FROM dividends d
                                WHERE d.ticker = s.ticker AND d.ex_date = s.ex_date
                            )
                            """
                        )
                if dry_run:
                    con.execute("ROLLBACK")
                else:
                    con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
            stats["prices_added"] = (
                0 if dry_run else int(stats["price_candidates"])
            )
            stats["dividends_added"] = (
                0 if dry_run else int(stats["dividend_candidates"])
            )
            stats["dry_run"] = bool(dry_run)
        finally:
            con.execute("DETACH merge_src")
        if not dry_run:
            canon.publish_snapshot()
        return stats
    finally:
        canon.close()


def verify_consumption(
    temp_db: Path, canonical_db: Path, eligible: list[str]
) -> int:
    """Re-read canonical after a merge; count refreshed keys it still lacks.

    The incident this closes: a writer exits 0 believing its step done while
    canonical never received the rows. Re-reading the end product from a
    fresh read-only connection makes "the merge happened" a checked fact
    instead of an assumption; any nonzero return fails the writer.
    """
    canon = Database(canonical_db, read_only=True)
    try:
        con = canon.conn
        # duckdb 1.5.x cannot bind ATTACH paths as parameters.
        attach_path = str(resolve_read_path(temp_db)).replace("'", "''")
        con.execute(f"ATTACH '{attach_path}' AS verify_src (READ_ONLY)")
        try:
            con.execute("CREATE TEMP TABLE _verify_eligible (ticker VARCHAR)")
            con.executemany(
                "INSERT INTO _verify_eligible VALUES (?)",
                [(t,) for t in sorted({str(t).strip().upper() for t in eligible})],
            )
            has_generation_state = int(con.execute(
                "SELECT COUNT(*) FROM duckdb_tables() "
                "WHERE table_name='price_generation_state'"
            ).fetchone()[0]) > 0
            has_generation_values = int(con.execute(
                "SELECT COUNT(*) FROM duckdb_tables() "
                "WHERE table_name='price_generation_values'"
            ).fetchone()[0]) > 0
            rejected_candidate_exclusion = ""
            if has_generation_state and has_generation_values:
                rejected_candidate_exclusion = """
                    AND NOT EXISTS (
                        SELECT 1
                        FROM price_generation_state g
                        JOIN price_generation_values v
                          ON v.ticker=g.ticker
                         AND v.generation=g.alternate_generation
                         AND v.date=s.date
                        WHERE g.ticker=s.ticker
                          AND g.served_generation IS NOT NULL
                          AND g.alternate_generation IS NOT NULL
                          AND g.reason IS NOT NULL
                          AND EXISTS (
                              SELECT 1 FROM price_generation_values served_any
                              WHERE served_any.ticker=g.ticker
                                AND served_any.generation=g.served_generation
                          )
                          AND NOT EXISTS (
                              SELECT 1 FROM price_generation_values served_date
                              WHERE served_date.ticker=g.ticker
                                AND served_date.generation=g.served_generation
                                AND served_date.date=s.date
                          )
                    )
                """
            missing = int(
                con.execute(
                    f"""
                    SELECT COUNT(*) FROM verify_src.prices s
                    JOIN _verify_eligible e USING (ticker)
                    WHERE NOT EXISTS (
                        SELECT 1 FROM prices p
                        WHERE p.ticker = s.ticker AND p.date = s.date
                    ){rejected_candidate_exclusion}
                    """
                ).fetchone()[0]
            )
            has_div = con.execute(
                "SELECT COUNT(*) FROM duckdb_tables() "
                "WHERE database_name='verify_src' AND table_name='dividends'"
            ).fetchone()[0]
            if has_div:
                missing += int(
                    con.execute(
                        """
                        SELECT COUNT(*) FROM (
                            SELECT DISTINCT ticker, ex_date FROM verify_src.dividends
                        ) s
                        JOIN _verify_eligible e USING (ticker)
                        WHERE NOT EXISTS (
                            SELECT 1 FROM dividends d
                            WHERE d.ticker = s.ticker AND d.ex_date = s.ex_date
                        )
                        """
                    ).fetchone()[0]
                )
            return missing
        finally:
            con.execute("DETACH verify_src")
    finally:
        canon.close()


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
    try:
        report = refresh_prices(
            args.source_db,
            args.db,
            start=args.start,
            end=args.end,
            max_staleness_days=args.max_staleness_days,
            force=args.force,
            skip_dividends=args.skip_dividends,
        )
        if args.merge_into is not None:
            merge_stats = merge_temp_into_canonical(
                args.db,
                args.merge_into,
                report.eligible_assets,
                dry_run=args.merge_dry_run,
            )
            if not args.merge_dry_run:
                missing = verify_consumption(
                    args.db, args.merge_into, report.eligible_assets
                )
                if missing:
                    print(
                        f"consumption verification FAILED: {missing} refreshed "
                        f"keys are absent from {args.merge_into}",
                        file=sys.stderr,
                    )
                    return 1
                print(f"verified: 0 missing keys in {args.merge_into}")
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"refresh failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"refresh: rows={report.price_rows} resolved={report.resolved_tickers}/"
        f"{len(report.eligible_assets)} range={report.first_date}..{report.last_date} "
        f"window_end={report.window_end} rejected={report.rejected_observations} "
        f"stale={len(report.stale_tickers)}"
    )
    if report.unresolved_tickers:
        print(
            "  unresolved: "
            + ", ".join(report.unresolved_tickers[:20])
            + ("..." if len(report.unresolved_tickers) > 20 else "")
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
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        payload = report.to_dict()
        if merge_stats is not None:
            payload["merge"] = merge_stats
        args.report.write_text(json.dumps(payload, indent=2))
        print(f"report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
