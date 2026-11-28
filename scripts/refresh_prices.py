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

        # A batch can return only a subset of symbols. Keep every valid
        # observation, then retry the unresolved symbols one by one so a
        # delisted ticker cannot decide the outcome of the batch.
        fetch_errors: dict[str, str] = {}
        batch_error = None
        try:
            price_source.get_prices(eligible, start, end)
        except DataSourceError as exc:
            batch_error = str(exc)
        for ticker in sorted(set(eligible) - set(stored().columns)):
            try:
                price_source.get_prices([ticker], start, end)
            except DataSourceError as exc:
                fetch_errors[ticker] = str(exc)
        matrix = stored()
        dividend_events = 0
        dividend_tickers: list[str] = []
        if not skip_dividends:
            dividend_tickers = _recent_active_tickers(source_db, start, end)
            if dividend_tickers:
                dividend_events = upsert_dividends(
                    db, fetch_dividend_events(dividend_tickers)
                )
                logger.info("Dividends: %d tickers checked", len(dividend_tickers))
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
