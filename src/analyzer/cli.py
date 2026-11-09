#!/usr/bin/env python3

import logging
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from uuid import uuid4

import pandas as pd
import typer

from analyzer.persistence.database import Database, open_database as _open_database
from analyzer.persistence.ownership import resolve_read_path
from analyzer.download import HouseTransactionSource
from analyzer.exceptions import AnalyzerError, DataSourceError
from analyzer.freshness import (
    FreshnessCheck,
    monitoring_checks,
    source_freshness_metrics,
)
from analyzer.house_refresh import (
    acquire_house_archives,
    complete_house_refresh,
    house_refresh_counts,
    parse_house_archives,
)
from analyzer.price_snapshot import create_snapshot, save_snapshot
from analyzer.price_source import YFinancePriceSource
from analyzer.settings import Settings

_HEALTH_WINDOW_DAYS = 90

app = typer.Typer(help="Congressional PTR disclosure analyzer", no_args_is_help=True)
logger = logging.getLogger(__name__)
_CURRENT_YEAR = date.today().year
_HOUSE_PTR_FIRST_ARCHIVE_YEAR = 2015
_HOUSE_LEGACY_FIRST_ARCHIVE_YEAR = 2008


def _cli_exit(exit_code=0, message=None):
    if message is not None:
        print(message, file=sys.stderr)
    raise typer.Exit(exit_code) from None


def _parse_cli_date(value, error_message, default=None):
    if value is None:
        return default
    try:
        return date.fromisoformat(value)
    except ValueError:
        _cli_exit(1, error_message)


def _new_ingestion_generation():
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    return f"{timestamp}-{uuid4().hex[:12]}"


@dataclass
class AppContext:
    settings: Settings
    transaction_source: HouseTransactionSource
    price_source: YFinancePriceSource


def setup_logging(verbose):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logging.getLogger("analyzer").setLevel(level)
    logging.getLogger("scripts").setLevel(level)
    # yfinance prints one ERROR per bad symbol; price_source already emits one
    # bounded failure summary with the affected ticker count/sample.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)


def get_context(ctx, data_dir=None, read_only=False):
    if ctx.obj is None:
        settings = Settings()
        if data_dir and data_dir != "data":
            settings.data.data_dir = data_dir
        # Share a single DuckDB connection across both data sources to avoid
        # two independent Database instances pointing at the same file.
        if read_only:
            shared_db = Database(resolve_read_path(Path(settings.data.data_dir) / "congress.duckdb"), read_only=True)
        else:
            shared_db = _open_database(settings.data.data_dir, False)
        ctx.call_on_close(shared_db.close)
        ctx.obj = AppContext(
            settings=settings,
            transaction_source=HouseTransactionSource(
                settings, read_only=read_only, db=shared_db
            ),
            price_source=YFinancePriceSource(
                settings, read_only=read_only, db=shared_db
            ),
        )
    return ctx.obj



@app.callback()
def main_callback(
    ctx: typer.Context,
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Enable verbose logging"
    ),
):
    # Bulk commands avoid multi-GB Docling workers unless explicitly enabled.
    # Click closes the context on success and failure, including CliRunner use.
    if "PTR_SKIP_DOCLING" not in os.environ:
        os.environ["PTR_SKIP_DOCLING"] = "1"
        ctx.call_on_close(lambda: os.environ.pop("PTR_SKIP_DOCLING", None))
    setup_logging(verbose)



def end_to_end_freshness(app_ctx: AppContext, data_dir: str) -> list[FreshnessCheck]:
    """End-product freshness for the operator's monitoring command.

    Never raises: on an unusable context it returns one FAILED row so a
    broken monitor surfaces as data instead of a traceback. Module-level so
    tests can patch it independently of get_context.
    """
    try:
        conn = app_ctx.transaction_source.db.conn
    except Exception as exc:
        return [
            FreshnessCheck.unknown(
                "end_to_end", f"unavailable: {type(exc).__name__}: {exc}"
            )
        ]
    return monitoring_checks(conn)


def _print_end_to_end_freshness(freshness: list[FreshnessCheck]) -> None:
    print("end-to-end freshness (canonical end products; strict via --strict-freshness):")
    for check in freshness:
        print(f"  [{check.mark}] {check.name}: {check.detail}")


@app.command()
def health(
    ctx: typer.Context,
    as_of: str | None = typer.Option(
        None, help="Coverage cutoff date (YYYY-MM-DD; defaults to today)"
    ),
    window_days: int = typer.Option(
        _HEALTH_WINDOW_DAYS,
        "--window-days",
        help="Candidate-window length used by the coverage metric",
    ),
    strict_freshness: bool = typer.Option(
        False,
        "--strict-freshness",
        help="Fail (exit 1) when canonical end products (prices/dividends/"
        "house-ingestion) are stale or unknown, not just "
        "when a chamber is out of window",
    ),
    data_dir: str = typer.Option("data", help="Data directory"),
):
    """Report House/Senate candidate-window coverage for monitoring.

    This command does not change or authorize BUY signals. A nonzero exit means
    at least one chamber is missing or has no disclosure inside the requested
    window, which should trigger a refresh/investigation in operations.
    End-product freshness is always printed; pass --strict-freshness to make
    its failures part of the exit code (the daily doctor cron is strict by
    default).
    """
    if window_days < 1:
        _cli_exit(1, "Error: --window-days must be greater than zero")
    cutoff = _parse_cli_date(
        as_of or None, "Error: --as-of must use YYYY-MM-DD", date.today()
    )

    app_ctx = get_context(ctx, data_dir, read_only=True)
    try:
        metrics = source_freshness_metrics(
            app_ctx.transaction_source,
            pd.Timestamp(cutoff),
            window_days,
        )
    except Exception as exc:
        _cli_exit(
            1,
            f"Error: source freshness metric failed: {type(exc).__name__}: {exc}",
        )

    print(metrics.to_string(index=False))
    freshness = end_to_end_freshness(app_ctx, data_dir)
    _print_end_to_end_freshness(freshness)
    freshness_failed = any(not check.ok for check in freshness)
    if freshness_failed:
        print(
            "WARNING: canonical end-product freshness is stale or unknown; "
            "run scripts/doctor.py for the full audit.",
            file=sys.stderr,
        )
    coverage_healthy = bool((metrics["coverage_state"] == "in_window").all())
    healthy = coverage_healthy and not (strict_freshness and freshness_failed)
    _cli_exit(0 if healthy else 1)



def _print_house_fetch_summary(summary) -> None:
    print(
        f"  House {summary.archive_year}: metadata={summary.metadata_count}, "
        f"PTR={summary.ptr_count}, valid PDFs={summary.valid_pdf_count}, "
        f"downloaded={summary.downloaded_count}, skipped={summary.skipped_count}, "
        f"orphan PDFs={summary.orphan_pdf_count}, "
        f"removed docs={summary.removed_doc_count}, "
        f"quarantined PDFs={summary.quarantined_pdf_count}, "
        f"generation={summary.generation_id} ({summary.generation_status})"
    )


@app.command()
def fetch(
    ctx: typer.Context,
    year: int = typer.Option(_CURRENT_YEAR, help="House archive year to process"),
    data_dir: str = typer.Option("data", help="Data directory"),
    refresh_metadata: bool = typer.Option(
        False, "--refresh-metadata", help="Force refresh of metadata from House Clerk"
    ),
):
    """Download and reconcile House PDFs for one official archive."""
    app_ctx = get_context(ctx, data_dir, read_only=False)
    try:
        summary = app_ctx.transaction_source.fetch_and_cache_pdfs(
            year,
            refresh_metadata=refresh_metadata or year == date.today().year,
        )
    except Exception as exc:
        logger.error("House archive %d fetch failed: %s", year, exc)
        _cli_exit(1, f"House fetch incomplete: {exc}")
    _print_house_fetch_summary(summary)
    _cli_exit(0)


def _activate_house_generation(transaction_source, year: int) -> None:
    """Verify all artifacts parsed and activate the latest generation.

    Raises DataSourceError when no generation exists or artifacts remain
    unresolved, leaving the generation incomplete and new rows hidden
    from canonical reads.
    """
    generation_id = transaction_source.db.get_latest_house_generation(year)
    if generation_id is None:
        raise DataSourceError(
            f"No acquired House generation exists for archive {year}"
        )
    unresolved = transaction_source.db.get_unresolved_house_doc_ids(
        year, generation_id
    )
    if unresolved:
        raise DataSourceError(
            f"House archive {year} generation {generation_id} has "
            f"{len(unresolved)} unresolved artifacts"
        )
    transaction_source.db.mark_house_generation_parse_complete(year, generation_id)


@app.command()
def parse(
    ctx: typer.Context,
    year: int = typer.Option(_CURRENT_YEAR, help="House archive year to process"),
    data_dir: str = typer.Option("data", help="Data directory"),
    use_gemini_ocr: bool = typer.Option(
        False,
        "--gemini-ocr",
        help="Use Gemini LLM OCR for zero-row PDFs (slower, costs API quota)",
    ),
    force_full_reparse: bool = typer.Option(
        False,
        "--force-full-reparse",
        help="Ignore deterministic parse fingerprints and reparse every cached PDF",
    ),
):
    """Parse official acquired scope; API extraction requires --gemini-ocr."""
    from analyzer.ocr.coordinator import run_pipeline

    app_ctx = get_context(ctx, data_dir, read_only=False)
    result = run_pipeline(app_ctx.settings.data.data_dir, [year],
                          database=app_ctx.transaction_source.db,
                          local_workers=app_ctx.transaction_source.parallel_workers,
                          gemini_workers=int(use_gemini_ocr),
                          refresh_recipe=force_full_reparse)
    import json
    print(json.dumps(result, default=str))
    _cli_exit(int(result["unresolved"] > 0 or bool(result["missing_years"])))


@app.command()
def pipeline(
    data_dir: str = typer.Option("data", help="Data directory"),
    year: list[int] | None = typer.Option(None, "--year", help="Official archive year; repeatable"),
    doc_id: list[str] | None = typer.Option(None, "--doc-id", help="Official PTR document ID; repeatable"),
    extract_doc_id: list[str] | None = typer.Option(  # noqa: B008
        None, "--extract-doc-id", help="Restrict extraction and paid work; repeatable"
    ),
    status: bool = typer.Option(False, "--status", help="Read published work/status without starting workers"),
    local_workers: int = typer.Option(3, min=0),
    gemini_workers: int = typer.Option(0, min=0, help="Explicit billable Gemini slots; zero disables Gemini"),
    glm_workers: int = typer.Option(0, min=0, help="Explicit billable GLM slots; zero disables GLM"),
    refresh_recipe: bool = typer.Option(False, "--refresh-recipe", help="After unresolved work, include resolved scope under the current recipe"),
    replay_stored: bool = typer.Option(False, "--replay-stored", help="Re-ingest stored API/manual results of documents without canonical rows; no workers, no dispatch, one snapshot"),
):
    """Run the durable document coordinator, or inspect its published status."""
    import json
    from analyzer.ocr.coordinator import pipeline_status, run_pipeline

    routed_scope = {"doc_ids": doc_id} if doc_id is not None else {}
    if status:
        if extract_doc_id is not None:
            _cli_exit(1, "--extract-doc-id applies only when running the pipeline")
        result = pipeline_status(data_dir, years=year, **routed_scope)
    elif replay_stored:
        if extract_doc_id is not None or gemini_workers or glm_workers or refresh_recipe:
            _cli_exit(1, "--replay-stored takes no extraction options")
        result = run_pipeline(data_dir, year, replay_only=True, **routed_scope)
        print(json.dumps(result, default=str))
        return
    else:
        if extract_doc_id is not None:
            routed_scope["extract_doc_ids"] = extract_doc_id
        result = run_pipeline(data_dir, year, local_workers=local_workers,
                              gemini_workers=gemini_workers, glm_workers=glm_workers,
                              refresh_recipe=refresh_recipe, **routed_scope)
    print(json.dumps(result, default=str))
    if not status:
        _cli_exit(int(result["unresolved"] > 0 or bool(result["missing_years"])))


@app.command("fill-tickers")
def fill_tickers(
    manifest: Path = typer.Option(..., help="Write a new source-bound JSON fill manifest; never overwrite"),
    sec_file: Path | None = typer.Option(None, help="Current SEC company_tickers.json (default: <data-dir>/ticker_cache/company_tickers.json)"),
    data_dir: str = typer.Option("data", help="Database directory to fill and publish once"),
    dry_run: bool = typer.Option(False, help="Write the manifest and report counts; apply and publish nothing"),
):
    """Fill missing canonical tickers by name against the current snapshot and SEC file."""
    import json
    from collections import Counter

    from analyzer.persistence.ownership import resolve_read_path
    from analyzer.ticker_fill_model import load_filler

    if manifest.exists():
        _cli_exit(1, f"Error: manifest already exists: {manifest}")
    filler, provenance = load_filler(resolve_read_path(Path(data_dir) / "congress.duckdb"),
                                sec_file or Path(data_dir) / "ticker_cache" / "company_tickers.json")
    with _open_database(data_dir, False) as db:
        with db.canonical_as_of(date.today()):
            cursor = db.conn.execute("""
                SELECT id, doc_id, source, chamber, source_record_id, source_row_id,
                       ingestion_generation, artifact_sha256, transaction_date,
                       asset_description, raw_asset_description,
                       instrument_type, ticker_candidate
                FROM canonical_transactions
                WHERE ticker IS NULL AND source IN ('house_pdf', 'gemini_ocr', 'senate_efd')
                ORDER BY id
            """)
            columns = [column[0] for column in cursor.description]
            rows = [dict(zip(columns, values)) for values in cursor.fetchall()]
        fills = []
        reasons = Counter()
        for row in rows:
            candidate = row.pop("ticker_candidate")
            fill, reason = filler.fill(row["asset_description"] or "", row["transaction_date"],
                                       row["instrument_type"] or "", candidate)
            reasons[fill.method if fill else reason] += 1
            if fill is None:
                continue
            fills.append({
                **row,
                "transaction_date": row["transaction_date"].isoformat() if row["transaction_date"] else None,
                "ticker": fill.ticker,
                "resolution_reason": fill.method,
                "resolution_support": fill.support,
            })
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x", encoding="utf-8") as output:
            json.dump({"resolver": provenance, "fills": fills}, output, indent=2)
            output.write("\n")
        if dry_run:
            print(json.dumps({"rows_considered": len(rows), "outcomes": reasons, "fills": len(fills),
                              "manifest": str(manifest)}))
            return
        counts = db.apply_ticker_fills(manifest)
        if counts["stale"] or counts["conflict"]:
            print(json.dumps({"overlay": counts, "manifest": str(manifest)}))
            _cli_exit(1, "Error: ticker fill batch rejected; source identity or existing fill differs")
        snapshot = db.publish_snapshot()
    print(json.dumps({"rows_considered": len(rows), "outcomes": reasons,
                      "overlay": counts, "manifest": str(manifest), "snapshot": snapshot}))


@app.command()
def snapshot(
    ctx: typer.Context,
    data_dir: str = typer.Option("data", help="Data directory"),
    output: str = typer.Option(
        "data/price_snapshot.json", help="Output path for snapshot JSON"
    ),
):
    """Create a frozen price snapshot manifest for reproducible backtests."""
    app_ctx = get_context(ctx, data_dir, read_only=True)

    db = app_ctx.transaction_source.db
    tickers_result = db.conn.execute("SELECT DISTINCT ticker FROM prices").fetchall()
    all_tickers = sorted(
        {row[0] for row in tickers_result if row[0] and isinstance(row[0], str)}
    )

    if not all_tickers:
        print("No price data found in database")
        _cli_exit(1)

    date_range = db.conn.execute("SELECT MIN(date), MAX(date) FROM prices").fetchone()
    start_date = date_range[0]
    end_date = date_range[1]

    snap = create_snapshot(db, all_tickers, start_date, end_date)
    save_snapshot(snap, output)

    print(f"Snapshot created: {snap.snapshot_id}")
    print(f"  Created at:     {snap.created_at}")
    print(f"  Git SHA:        {(snap.git_sha or 'unknown')[:12]}")
    print(f"  yfinance:       {snap.yfinance_version}")
    print(f"  Python:         {snap.python_version}")
    print(
        f"  Tickers:        {snap.resolved_tickers}/{snap.requested_tickers} resolved"
    )
    if snap.unresolved_tickers:
        print(f"  Unresolved:     {', '.join(snap.unresolved_tickers[:10])}")
    print(f"  Price rows:     {snap.price_rows}")
    print(f"  Date range:     {snap.first_date} to {snap.last_date}")
    print(f"  Saved to:       {output}")
    _cli_exit(0)


@app.command()
def refresh(
    ctx: typer.Context,
    year: int = typer.Option(_CURRENT_YEAR, help="House archive year to refresh"),
    data_dir: str = typer.Option("data", help="Data directory"),
    use_gemini_ocr: bool = typer.Option(
        False, "--gemini-ocr", help="Use Gemini LLM OCR for zero-row PDFs"
    ),
    refresh_metadata: bool = typer.Option(
        False, "--refresh-metadata", help="Force refresh House Clerk metadata"
    ),
    all_years: bool = typer.Option(
        False,
        "--all-years",
        "--full-history",
        help=(
            "Refresh the currently downloadable official House PTR scope "
            "(2015 through today); legacy archives are inventoried as excluded"
        ),
    ),
    force_full_reparse: bool = typer.Option(
        False,
        "--force-full-reparse",
        help="Reparse every cached PDF after all requested archives reconcile",
    ),
):
    """Official House refresh: fetch PDFs, parse, and optionally run Gemini OCR."""

    app_ctx = get_context(ctx, data_dir, read_only=False)
    archive_years = (
        list(range(_HOUSE_PTR_FIRST_ARCHIVE_YEAR, date.today().year + 1))
        if all_years
        else [year]
    )

    if all_years:
        excluded_years = list(
            range(_HOUSE_LEGACY_FIRST_ARCHIVE_YEAR, _HOUSE_PTR_FIRST_ARCHIVE_YEAR)
        )
        print(
            "Official downloadable scope starts in 2015; "
            f"excluded legacy archive count={len(excluded_years)} "
            f"({excluded_years[0]}-{excluded_years[-1]}), PDF inventory unavailable"
        )

    canonical_count_before, raw_count_before = house_refresh_counts(
        app_ctx.transaction_source.db
    )
    failed_steps: list[str] = []

    # Fetch every requested archive before parsing or invoking a backup source.
    # A partial PDF set is not a usable refresh generation.
    label = (
        f"{archive_years[0]}-{archive_years[-1]}"
        if len(archive_years) > 1
        else str(archive_years[0])
    )
    print(f"[1/3] Fetching and reconciling House PDF archives {label}...")
    acquisition = acquire_house_archives(
        app_ctx.transaction_source,
        archive_years,
        all_years=all_years,
        refresh_metadata=refresh_metadata,
    )
    if acquisition.data is None:
        exc = acquisition.error or DataSourceError("House acquisition failed")
        print(f"House fetch incomplete: {exc}")
        print("FAILED steps: fetch")
        _cli_exit(1)
    summaries = acquisition.data
    fetched_years = {summary.archive_year for summary in summaries}
    fetch_failed_years = [
        archive_year for archive_year in archive_years if archive_year not in fetched_years
    ]
    for summary in summaries:
        _print_house_fetch_summary(summary)

    print(
        "  House totals: "
        f"archives={len(summaries)}, "
        f"metadata={sum(item.metadata_count for item in summaries)}, "
        f"PTR={sum(item.ptr_count for item in summaries)}, "
        f"valid PDFs={sum(item.valid_pdf_count for item in summaries)}, "
        f"orphan PDFs={sum(item.orphan_pdf_count for item in summaries)}, "
        f"removed docs={sum(item.removed_doc_count for item in summaries)}, "
        f"quarantined PDFs={sum(item.quarantined_pdf_count for item in summaries)}, "
        "generation status=incomplete pending artifact-bound parse/OCR"
    )
    if fetch_failed_years:
        print(
            f" fetch failed years (kept previous generations): "
            f"{sorted(fetch_failed_years)}"
        )

    print(f"[2/3] Parsing cached House PDF archives {label}...")
    failed_steps.extend(
        f"parse:{archive_year}"
        for archive_year in parse_house_archives(
            app_ctx.transaction_source,
            archive_years,
            app_ctx.settings.data.data_dir,
            force=force_full_reparse,
            gemini_workers=int(use_gemini_ocr),
        )
    )

    print("[3/3] Local/API work completed by the shared coordinator; publishing final status")

    generation_outcomes, metrics = complete_house_refresh(
        app_ctx.transaction_source,
        archive_years,
    )
    for archive_year in archive_years:
        generation_id, unresolved = generation_outcomes[archive_year]
        if generation_id is None:
            failed_steps.append(f"missing_house_generation:{archive_year}")
            continue
        if not unresolved:
            print(
                f"  House {archive_year} generation={generation_id} "
                "status=complete (activated)"
            )
            continue
        failed_steps.append(f"unresolved_house:{archive_year}")
        preview = ", ".join(unresolved[:10])
        print(
            f"  House {archive_year} generation incomplete: "
            f"{len(unresolved)} unresolved PDFs ({preview})"
        )

    (
        canonical_count_after,
        raw_count_after,
        max_date,
        max_disclosure_date,
        implausible_date_count,
    ) = metrics

    canonical_added = canonical_count_after - canonical_count_before
    raw_added = raw_count_after - raw_count_before
    failures = failed_steps + [
        f"fetch:{failed_year}" for failed_year in fetch_failed_years
    ]
    outcome = "Incomplete." if failures else "Done."
    print(
        f"\n{outcome} canonical {canonical_count_before} -> "
        f"{canonical_count_after} transactions "
        f"({'+' if canonical_added >= 0 else ''}{canonical_added}); "
        f"raw {raw_count_before} -> {raw_count_after} "
        f"({'+' if raw_added >= 0 else ''}{raw_added})"
    )
    print(f"Latest transaction date: {max_date} (eligible: not after disclosure)")
    print(f"Latest disclosure date: {max_disclosure_date}")
    if implausible_date_count:
        print(
            f"Excluded from analyses: {implausible_date_count} transaction(s) "
            "dated after disclosure"
        )
    if failures:
        print(f"FAILED steps: {', '.join(failures)}")
        _cli_exit(1)
    _cli_exit(0)



@app.command()
def fetch_senate_efd(
    ctx: typer.Context,
    start: str | None = typer.Option(
        None, help="Start date (YYYY-MM-DD). Defaults to one year before end."
    ),
    end: str | None = typer.Option(
        None, help="End date (YYYY-MM-DD). Defaults to today."
    ),
    lookback: int | None = typer.Option(
        None, help="If set, look back N days from end (overrides --start)"
    ),
    data_dir: str = typer.Option(
        "data", help="Data directory for the canonical congressional database"
    ),
):
    """Fetch Senate PTR trades from efdsearch.senate.gov (official source).

    Senate rows are persisted in the canonical congressional DuckDB; source and
    chamber identity keep Senate refreshes isolated from House rows.
    """
    from datetime import timedelta

    from analyzer.senate_efd import SenateEFDSource

    date_error = "Error: dates must be YYYY-MM-DD and lookback > 0"
    end_date = _parse_cli_date(end or None, date_error, date.today())
    if lookback is not None:
        if lookback <= 0:
            _cli_exit(1, date_error)
        start_date = end_date - timedelta(days=lookback)
    else:
        start_date = _parse_cli_date(start or None, date_error)
        if start_date is None:
            try:
                start_date = end_date.replace(year=end_date.year - 1)
            except ValueError:
                _cli_exit(1, date_error)

    if start_date > end_date:
        _cli_exit(1, "Error: --start must be on or before --end")

    ingestion_generation = _new_ingestion_generation()
    src = SenateEFDSource(
        data_dir=data_dir,
        read_only=False,
        ingestion_generation=ingestion_generation,
    )
    try:
        count = src.fetch_and_save_all(start_date, end_date)
        print(
            f"Saved {count} new Senate eFD trades ({start_date} to {end_date}) into {data_dir}/"
        )
    finally:
        src.close()

    _cli_exit(0)


def _replay_date(canonical_date: str | None) -> date:
    if canonical_date:
        return _parse_cli_date(canonical_date, "Error: --canonical-date must be YYYY-MM-DD")
    return date.today()


def _load_member_score_inputs(data_dir: str, roster: str | None, canonical_date: str | None):
    from analyzer.member_score_data import load_priced_episodes, load_roster

    people, roster_label = load_roster(Path(roster) if roster else None)
    replay_date = _replay_date(canonical_date)
    db = Database(resolve_read_path(Path(data_dir) / "congress.duckdb"), read_only=True)
    try:
        episodes, names, funnel = load_priced_episodes(db, people, replay_date)
    except BaseException:
        db.close()
        raise
    return episodes, names, funnel, str(db.db_path), roster_label, db


_ROSTER_OPTION = typer.Option(None, help="Override the packaged Bioguide roster (JSON file)")
_DATA_DIR_OPTION = typer.Option("data", help="Data directory for the canonical database")
_CANONICAL_DATE_OPTION = typer.Option(
    None, help="Replay frame: rows promoted by this date (YYYY-MM-DD; default today)"
)


def _print_header(snapshot_path: str, roster_label: str, funnel: dict) -> None:
    print(f"snapshot: {snapshot_path}")
    print(roster_label)
    print(
        "purchase rows "
        f"{funnel['purchase_rows']}: invalid dates {funnel['invalid_dates']}, "
        f"below PTR floor {funnel['below_ptr_floor']}, no person id {funnel['no_person_id']} "
        f"{funnel['no_person_id_by_reason']}, eligible {funnel['eligible_rows']} -> "
        f"{funnel['episodes']} episodes"
    )
    print(f"rows excluded as not a usable equity purchase, by reason: {funnel['excluded_by_reason']}")


@app.command("member-score")
def member_score(
    as_of: str = typer.Option(..., "--as-of", help="Decision date YYYY-MM-DD"),
    roster: str | None = _ROSTER_OPTION,
    data_dir: str = _DATA_DIR_OPTION,
    canonical_date: str | None = _CANONICAL_DATE_OPTION,
):
    """Rank Congress members by the posterior of their OWN past purchases' excess return.

    Read-only. Q1 only: each member purchase from its transaction date, 90 days,
    vs SPY. Units must be disclosed and matured strictly before --as-of.
    """
    from analyzer.member_score import score_as_of

    decision = _parse_cli_date(as_of, "Error: --as-of must be YYYY-MM-DD")
    episodes, names, funnel, snapshot_path, roster_label, db = _load_member_score_inputs(
        data_dir, roster, canonical_date
    )
    db.close()
    try:
        table, hyper, counts = score_as_of(episodes, pd.Timestamp(decision))
    except ValueError as error:
        _cli_exit(1, f"Error: cannot score as of {decision}: {error}")
    table = table.rename_axis("person_id").reset_index()
    table.insert(1, "name", table["person_id"].map(names))
    table["last_disclosure"] = table["last_disclosure"].dt.date
    _print_header(snapshot_path, roster_label, funnel)
    print(f"as of: {decision}")
    print(
        f"mu {hyper['mu']:.3f} pp  tau {hyper['tau2'] ** 0.5:.3f} pp  "
        f"sigma {hyper['sigma2'] ** 0.5:.3f} pp  "
        f"between_member_variance_detected {hyper['between_member_variance_detected']}"
    )
    print(
        f"hyperparameters from {hyper['n_persons']} persons with >=2 units "
        f"({hyper['n_units']} units); winsor [{hyper['winsor_low']:.2f}, {hyper['winsor_high']:.2f}]; "
        f"persons scored {len(table)} ({int(table['inactive'].sum())} inactive: no purchase "
        "disclosed in the last 24 months)"
    )
    print(
        f"price attrition at --as-of: episodes {counts['episodes']}, not matured {counts['not_matured']}, "
        f"no Q1 price {counts['no_price']} (missing {counts['no_price_missing']}, "
        f"non-comparable {counts['no_price_noncomparable']}), usable {counts['usable']} -> "
        f"{counts['units']} units; top-10 members hold {counts['units_top10_share']:.1%} of units"
    )
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


class RecommendationRule(str, Enum):
    SUMMED_EDGE = "summed-edge"
    OLDTOOL_JULY = "oldtool-july"
    OLDTOOL_AUGUST = "oldtool-august"


def _recommend_oldtool(rule, decision, top, roster, data_dir, canonical_date):
    import json

    from analyzer.committee_jurisdiction import load_jurisdiction
    from analyzer.member_score_data import load_roster
    from analyzer.oldtool_data import load_oldtool_inputs
    from analyzer.oldtool_ranking import (
        LegacyVariant,
        ReturnBasis,
        ScoreFilter,
        rank_oldtool_tickers,
    )

    variant = LegacyVariant.JULY_12657CA7 if rule is RecommendationRule.OLDTOOL_JULY else LegacyVariant.AUGUST_ACCB30F9
    people, roster_label = load_roster(Path(roster) if roster else None)
    classifier, jurisdiction_provenance = load_jurisdiction()
    frame_date = _parse_cli_date(canonical_date, "Error: --canonical-date must be YYYY-MM-DD", date.today())
    with Database(resolve_read_path(Path(data_dir) / "congress.duckdb"), read_only=True) as db:
        purchases, track, metadata = load_oldtool_inputs(
            db, people, frame_date, decision,
            "july" if variant is LegacyVariant.JULY_12657CA7 else "august",
        )
        # No minimum-buyer gate suppresses output: rank every buyer count, then label.
        ranked_all = rank_oldtool_tickers(
            purchases, track, as_of=decision, variant=variant,
            return_basis=ReturnBasis.LEGACY_DISCLOSURE_ON_OR_AFTER, return_horizon_days=90,
            score_origin="ticker_history", score_filter=ScoreFilter.POSITIVE_ONLY,
            top_n=10**9, min_buyers=1,
        )
        window = ranked_all.attrs
        multi = ranked_all.loc[ranked_all["num_buyers"] >= 2]
        single_only = multi.empty
        ranked = (ranked_all if single_only else multi).head(min(top, 20)).reset_index(drop=True)
        if not ranked.empty:
            start = ranked["candidate_window_start"].iloc[0]
            recent = purchases.loc[
                pd.to_datetime(purchases["disclosure_date"]).between(
                    start, decision,
                    inclusive="right" if variant is LegacyVariant.JULY_12657CA7 else "both",
                )
                & purchases["ticker"].isin(ranked["ticker"])
            ]
            ranked = ranked.join(classifier.summarize_purchases(recent), on="ticker")
        snapshot_path = str(db.db_path)
    print(f"snapshot: {snapshot_path}")
    print(roster_label)
    print(f"jurisdiction: {jurisdiction_provenance['sic_basis']}; transaction-quarter assignments; unknown is not outside")
    print(f"as of: {decision.date()}; rule: {variant.value}; positive raw scores only; legacy top-20 cap; tickers with >=2 distinct buyers")
    print("Training return: first close on or after disclosure, not Q1 or strictly-after-disclosure Q2.")
    print("Port adaptations: Bioguide identity and current purchase eligibility; July original had no positive filter.")
    print(json.dumps(metadata, default=str))
    latest = window["window_latest_disclosure"]
    print(f"window: {window['window_purchases']} purchases, {window['window_tickers']} tickers, "
          f"latest disclosure {latest.date() if pd.notna(latest) else 'none'}; "
          f"positive-only filter removed {window['removed_by_positive_filter']} tickers")
    if ranked.empty:
        print("No ticker with a positive score and a qualifying buyer in the window.")
        return
    if single_only:
        print("No ticker has >=2 distinct buyers; showing top single-buyer tickers by score (num_buyers=1).")
    names = {person["id"]: person["name"].get("official_full") or person["name"]["last"] for person in people}
    ranked["buyers"] = ranked["buyers"].map(lambda buyers: "; ".join(names.get(person, person) for person in buyers))
    print(ranked[["ticker", "signal_score", "signal_score_raw", "num_buyers", "scored_buyers",
                  "score_origin", "partial_windows_used", "jurisdiction",
                  "jurisdiction_within_buyers", "jurisdiction_unknown_buyers", "buyers"]].to_string(
        index=False, float_format=lambda value: f"{value:.3f}",
    ))
    print("Scores are legacy buyer-history averages in percentage points, not summed posterior edges or profit forecasts.")


@app.command("recommend")
def recommend(
    as_of: str = typer.Option(..., "--as-of", help="Decision date YYYY-MM-DD"),
    top: int = typer.Option(25, "--top", help="Number of stocks to print; legacy rules cap at 20"),
    roster: str | None = _ROSTER_OPTION,
    data_dir: str = _DATA_DIR_OPTION,
    canonical_date: str | None = _CANONICAL_DATE_OPTION,
    rule: RecommendationRule = typer.Option(  # noqa: B008
        RecommendationRule.SUMMED_EDGE, "--rule", help="Summed member edge or either positive-only legacy port"
    ),
):
    """Rank stocks by summed member edge or either positive-only legacy rule (read-only).

    Summed-edge purchases and sales are active from disclosure through disclosure
    date + 90 days; a sale counts against the stock. Call-option purchases count as
    purchases of the underlying, shown as (call). Puts are excluded.
    Legacy rules rank tickers with two or more distinct buyers in a 90-day disclosure window
    (num_buyers shown; falls back to single-buyer tickers, labelled, when none).
    entry_ref is the buyers' mean Q1 entry close (first close on or after the
    transaction date); below_entry is current <= entry_ref. Ranking is by edge.
    """
    from analyzer.member_score import active_purchases, score_as_of, stock_signal
    from analyzer.member_score_data import latest_closes, load_roster, load_sale_episodes
    from analyzer.committee_jurisdiction import load_jurisdiction

    decision = pd.Timestamp(_parse_cli_date(as_of, "Error: --as-of must be YYYY-MM-DD"))
    if rule is not RecommendationRule.SUMMED_EDGE:
        _recommend_oldtool(rule, decision, top, roster, data_dir, canonical_date)
        return
    classifier, jurisdiction_provenance = load_jurisdiction()
    episodes, names, funnel, snapshot_path, roster_label, db = _load_member_score_inputs(
        data_dir, roster, canonical_date
    )
    try:
        try:
            table, hyper, _ = score_as_of(episodes, decision)
        except ValueError as error:
            _cli_exit(1, f"Error: cannot score as of {as_of}: {error}")
        people, _ = load_roster(Path(roster) if roster else None)
        sale_episodes, sale_funnel = load_sale_episodes(db, people, _replay_date(canonical_date))
        active = active_purchases(episodes, decision)
        active_sales = active_purchases(sale_episodes, decision)
        signal = stock_signal(active, table, hyper, active_sales)
        latest = latest_closes(db, list(signal.index), decision)
    finally:
        db.close()
    _print_header(snapshot_path, roster_label, funnel)
    print(f"jurisdiction: {jurisdiction_provenance['sic_basis']}; transaction-quarter assignments; unknown is not outside")
    print(f"as of: {as_of}; filings not yet in the canonical data are invisible")
    print(
        f"mu {hyper['mu']:.3f} pp  tau {hyper['tau2'] ** 0.5:.3f} pp  sigma {hyper['sigma2'] ** 0.5:.3f} pp"
    )
    print(
        f"active purchases {len(active)} of {len(episodes)} episodes: "
        f"not yet disclosed {int((episodes['disclosure_date'] > decision).sum())}, "
        f"disclosed more than 90 days ago {int((episodes['disclosure_date'] + pd.Timedelta(days=90) < decision).sum())}; "
        f"stocks with a buyer or seller {len(signal)}; buyers without a posterior (edge 0): "
        f"{len(set(active['person_id']) - set(table.index))}"
    )
    print(
        f"of the active purchases {int(active['option'].sum())} are call options; "
        f"put purchases excluded: {funnel['excluded_by_reason'].get('put_option', 0)} rows; "
        f"active sales {len(active_sales)} of {sale_funnel['episodes']} sale episodes "
        f"(sale rows excluded: {sale_funnel['excluded_by_reason']})"
    )
    raw_ranking = not hyper["between_member_variance_detected"]
    if raw_ranking:
        print(
            "WARNING: tau^2 == 0, members cannot be told apart; every posterior equals mu. "
            "edge below is RAW: buyers' unit-weighted mean ybar - mu, no shrinkage; "
            "edge_sd and p_above_mu carry no information"
        )
        pairs = active.drop_duplicates(["person_id", "ticker"]).join(
            table[["n_units", "ybar"]], on="person_id", how="inner"
        )
        pairs["weighted"] = pairs["n_units"] * (pairs["ybar"] - hyper["mu"])
        grouped = pairs.groupby("ticker")
        signal["edge"] = (grouped["weighted"].sum() / grouped["n_units"].sum()).reindex(signal.index).fillna(0.0)
        signal = signal.sort_values("edge", ascending=False)
    bought = (signal["n_scored"] + signal["n_unscored"]) > 0
    print(
        f"{int((~bought).sum())} stocks with only active sellers are not listed (nothing to buy; "
        "their edge is still computed in stock_signal)"
    )
    signal = signal.loc[bought]
    signal = signal.assign(current=latest.reindex(signal.index))
    signal = signal.join(classifier.summarize_purchases(active))
    signal["ratio"] = signal["current"] / signal["entry_ref"]
    signal["below_entry"] = [
        "no_current" if pd.isna(current) else "no_entry" if pd.isna(entry) else bool(current <= entry)
        for current, entry in zip(signal["current"], signal["entry_ref"])
    ]

    def members_text(entries) -> str:
        return " ".join(
            f"{names.get(person, person).split(',')[0][:24]}{'(call)' if option else ''}({delta:+.2f})"
            for person, delta, option in entries
        )

    signal["buyers"] = [members_text(entries) for entries in signal["buyers"]]
    signal["sellers"] = [members_text(entries) for entries in signal["sellers"]]
    signal["buyers_scored/unscored"] = signal["n_scored"].astype(str) + "/" + signal["n_unscored"].astype(str)
    shown = signal.head(top).rename(columns={"p_above_baseline": "p_above_mu"}).reset_index()
    print(
        shown[["ticker", "edge", "edge_sd", "p_above_mu", "buyers_scored/unscored", "n_sellers",
               "entry_ref", "current", "ratio", "below_entry", "jurisdiction",
               "jurisdiction_within_buyers", "jurisdiction_unknown_buyers", "buyers", "sellers"]].to_string(
            index=False, float_format=lambda x: f"{x:.3f}"
        )
    )
    print(
        "edge, edge_sd: pp over mu; p_above_mu: P(stock 90d excess return > mu); buyers and sellers show "
        "(m - mu); a seller's (m - mu) counts against the stock; below_entry: current <= entry_ref "
        "(no_current / no_entry when a price is missing)"
    )


@app.command("member-score-eval")
def member_score_eval(
    roster: str | None = _ROSTER_OPTION,
    data_dir: str = _DATA_DIR_OPTION,
    canonical_date: str | None = _CANONICAL_DATE_OPTION,
):
    """Measure whether member scores carry forward (read-only; no verdict)."""
    from analyzer.member_score_eval import fama_macbeth, persistence_units, split_half, stock_months

    episodes, _, funnel, snapshot_path, roster_label, db = _load_member_score_inputs(
        data_dir, roster, canonical_date
    )
    db.close()
    _print_header(snapshot_path, roster_label, funnel)
    units = persistence_units(episodes)
    stocks = stock_months(episodes)
    checks = [
        ("1 member persistence: unit Q1 on z-score of posterior mean, pp per SD",
         fama_macbeth, units, "x_score", True),
        ("2 stock adding-up, all stocks: mean Q1 on summed (m - mu), pp per pp (1 under the model)",
         fama_macbeth, stocks, "x", False),
        ("2 stock adding-up, stocks with >= 2 distinct buyers",
         fama_macbeth, stocks.loc[stocks["n_buyers"] >= 2], "x", False),
    ]
    print("Do the scores carry forward? Measurements, no verdict.")
    for label, function, sample, column, standardise in checks:
        try:
            r = function(sample, column, standardise=standardise)
        except ValueError as error:
            print(f"{label}: not estimable ({error})")
            continue
        print(
            f"{label}\n    slope {r['slope']:.3f}  NW SE {r['se']:.3f}  t {r['t']:.2f}  "
            f"months {r['months']}  n {r['n']}  95% [{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
            f"MDE {r['mde']:.3f}  (months skipped: small {r['months_too_small']}, "
            f"no score spread {r['months_without_spread']})"
        )
    try:
        h = split_half(episodes)
    except ValueError as error:
        print(f"3 split-half persistence: not estimable ({error})")
        return
    print(
        f"3 split-half persistence: {h['members']} members with >= 5 units in each half "
        f"(tau {h['tau2'] ** 0.5:.3f} pp, sigma {h['sigma2'] ** 0.5:.3f} pp)\n"
        f"    Pearson {h['pearson']:.3f} 95% [{h['pearson_ci_low']:.3f}, {h['pearson_ci_high']:.3f}]  "
        f"Spearman {h['spearman']:.3f} 95% [{h['spearman_ci_low']:.3f}, {h['spearman_ci_high']:.3f}]  "
        f"model-implied {h['implied']:.3f}"
    )


@app.command("jurisdiction-eval")
def jurisdiction_eval(
    output: Path = typer.Option(..., help="New JSON result path; existing results are never overwritten"),  # noqa: B008
    roster: str | None = _ROSTER_OPTION,
    data_dir: str = _DATA_DIR_OPTION,
    canonical_date: str | None = _CANONICAL_DATE_OPTION,
):
    """Run the single preregistered signed purchase/sale contrast (read-only database)."""
    import json

    from analyzer.committee_jurisdiction import load_jurisdiction
    from analyzer.jurisdiction_data import load_read_only_jurisdiction_episodes
    from analyzer.jurisdiction_eval import evaluate_jurisdiction
    from analyzer.member_score_data import load_roster

    if output.exists():
        _cli_exit(1, f"Error: result already exists: {output}")
    frame_date = _parse_cli_date(canonical_date, "Error: --canonical-date must be YYYY-MM-DD", date.today())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as result_file:
        classifier, provenance = load_jurisdiction()
        people, roster_label = load_roster(Path(roster) if roster else None)
        with Database(resolve_read_path(Path(data_dir) / "congress.duckdb"), read_only=True) as db:
            snapshot_path = str(db.db_path)
            episodes, funnel = load_read_only_jurisdiction_episodes(db, people, frame_date, classifier)
        summary = evaluate_jurisdiction(episodes)
        result = {"specification": "docs/jurisdiction-test.md", "specifications_run": 1,
                  "snapshot": snapshot_path, "canonical_date": frame_date.isoformat(),
                  "roster": roster_label, "classification_provenance": provenance,
                  "funnel": funnel, "contrast": summary}
        json.dump(result, result_file, indent=2, allow_nan=False)
        result_file.write("\n")
    print(json.dumps({"output": str(output), "snapshot": snapshot_path,
                      "specifications_run": 1, "contrast": summary}, allow_nan=False))


def main():
    try:
        app()
    except AnalyzerError as e:
        _cli_exit(1, f"Error: {e}")
    except KeyboardInterrupt:
        _cli_exit(130, "\nOperation cancelled by user")
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.exception(f"Unexpected error: {e}")
        _cli_exit(1)


if __name__ == "__main__":
    main()
