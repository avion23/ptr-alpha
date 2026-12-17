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
from dataclasses import dataclass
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
DIVIDEND_FETCH_WORKERS = 8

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

    settings = Settings(data=DataSettings(data_dir=str(temp_db.parent)))
    db = Database(temp_db, read_only=False)
    try:
        price_source = YFinancePriceSource(settings, read_only=False, db=db)
        repository = PriceRepository(db.conn)

        def stored() -> pd.DataFrame:
            return repository.close_matrix(eligible, start, end)

        # Chunk downloads into bounded batches to avoid massive multi-thousand
        # ticker batch failures, then retry tickers with <2 rows or truncated
        # stale end dates individually.
        fetch_errors: dict[str, str] = {}
        batch_error = None
        step = max(1, int(batch_size))
        for offset in range(0, len(eligible), step):
            chunk = eligible[offset : offset + step]
            try:
                price_source.get_prices(chunk, start, end)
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
                "WHERE v.close IS NOT NULL AND isfinite(v.close) AND v.close > 0 "
                "  AND v.date BETWEEN ? AND ? "
                "GROUP BY s.ticker",
                [start, end],
            ).fetchall()
            for t, cnt, max_d in stats_rows:
                row_counts[str(t)] = int(cnt)
                if max_d is not None:
                    last_dates[str(t)] = pd.Timestamp(max_d).date()

        retry_tickers = sorted(
            ticker
            for ticker in eligible
            if row_counts.get(ticker, 0) < 2
            or (
                ticker in last_dates
                and (end - last_dates[ticker]).days > max_staleness_days
            )
        )
        for ticker in retry_tickers:
            try:
                price_source.get_prices([ticker], start, end)
            except DataSourceError as exc:
                fetch_errors[ticker] = str(exc)
        matrix = stored()
        dividend_events = 0
        dividend_tickers: list[str] = []
        if not skip_dividends:
            candidates = _recent_active_tickers(source_db, start, end)
            ref_db = merge_into if merge_into is not None else source_db
            dividend_tickers = _shifted_or_new_dividend_tickers(
                db.conn, ref_db, candidates
            )
            if dividend_tickers:
                dividend_events = upsert_dividends(
                    db,
                    fetch_dividend_events(
                        dividend_tickers,
                        sleep_s=0.0,
                        max_workers=DIVIDEND_FETCH_WORKERS,
                    ),
                )
                logger.info(
                    "Dividends: %d shifted/new ticker(s) checked (of %d active)",
                    len(dividend_tickers),
                    len(candidates),
                )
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
    )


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
            if not args.merge_dry_run:
                canon = Database(args.merge_into, read_only=False, wait_seconds=60.0)
                try:
                    cert_stats = certify_price_generations(
                        canon, tickers=report.eligible_assets
                    )
                    canon.publish_snapshot()
                finally:
                    canon.close()
                missing = unmerged_keys(
                    args.db, args.merge_into, report.eligible_assets
                )
                conflict_tickers = sorted(
                    merge_stats.get("price_conflict_reasons", {})
                )
                if missing:
                    non_conflict = [
                        ticker
                        for ticker in report.eligible_assets
                        if ticker not in conflict_tickers
                    ]
                    unexpected_missing = (
                        unmerged_keys(args.db, args.merge_into, non_conflict)
                        if conflict_tickers
                        else missing
                    )
                    if unexpected_missing:
                        print(
                            f"consumption verification FAILED: {unexpected_missing} refreshed "
                            f"keys are absent from served generations in {args.merge_into}",
                            file=sys.stderr,
                        )
                        return 1
                    sample = ", ".join(conflict_tickers[:20]) + (
                        "..." if len(conflict_tickers) > 20 else ""
                    )
                    print(
                        f"WARNING: {missing} refreshed keys not served in {args.merge_into} "
                        f"due to {len(conflict_tickers)} rejected alternate ticker(s): {sample}",
                        file=sys.stderr,
                    )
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
