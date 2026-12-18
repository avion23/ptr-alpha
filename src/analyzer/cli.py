#!/usr/bin/env python3

import logging
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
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
    active_ticker_price_status,
    monitoring_checks,
    source_freshness_metrics,
)
from analyzer.house_refresh import (
    acquire_house_archives,
    complete_house_refresh,
    house_refresh_counts,
    parse_house_archives,
)
from analyzer.price_source import YFinancePriceSource
from analyzer.settings import Settings

_HEALTH_WINDOW_DAYS = 90

app = typer.Typer(help="Congressional PTR disclosure analyzer", no_args_is_help=True)
logger = logging.getLogger(__name__)
_HOUSE_PTR_FIRST_ARCHIVE_YEAR = 2015
_HOUSE_LEGACY_FIRST_ARCHIVE_YEAR = 2008


def _today(ctx: typer.Context) -> date:
    """The day this invocation started; sampled once by the main callback."""
    return ctx.meta["today"]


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
    setup_logging(verbose)
    ctx.meta["today"] = date.today()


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
    year: int | None = typer.Option(None, help="House archive year to process (default: this year)"),
    data_dir: str = typer.Option("data", help="Data directory"),
    refresh_metadata: bool = typer.Option(
        False, "--refresh-metadata", help="Force refresh of metadata from House Clerk"
    ),
):
    """Download and reconcile House PDFs for one official archive."""
    app_ctx = get_context(ctx, data_dir, read_only=False)
    current_year = _today(ctx).year
    year = year or current_year
    try:
        summary = app_ctx.transaction_source.fetch_and_cache_pdfs(
            year,
            refresh_metadata=refresh_metadata or year == current_year,
        )
    except Exception as exc:
        logger.error("House archive %d fetch failed: %s", year, exc)
        _cli_exit(1, f"House fetch incomplete: {exc}")
    _print_house_fetch_summary(summary)
    _cli_exit(0)


@app.command()
def refresh(
    ctx: typer.Context,
    year: int | None = typer.Option(None, help="House archive year to refresh (default: this year)"),
    data_dir: str = typer.Option("data", help="Data directory"),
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
    """Official House refresh: fetch PDFs and parse electronic filings; no transcription (see `pipeline`)."""

    app_ctx = get_context(ctx, data_dir, read_only=False)
    current_year = _today(ctx).year
    archive_years = (
        list(range(_HOUSE_PTR_FIRST_ARCHIVE_YEAR, current_year + 1))
        if all_years
        else [year or current_year]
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
        current_year=current_year,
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
    parse_house_archives(
        app_ctx.transaction_source,
        archive_years,
        app_ctx.settings.data.data_dir,
        force=force_full_reparse,
    )

    print("[3/3] Activating resolved generations; publishing final status")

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
    end_date = _parse_cli_date(end or None, date_error, _today(ctx))
    if lookback is not None:
        if lookback <= 0:
            _cli_exit(1, date_error)
        start_date = end_date - timedelta(days=lookback)
    else:
        start_date = _parse_cli_date(start or None, date_error)
        if start_date is None:
            from analyzer.senate_efd import SenateEFDSource

            start_date = SenateEFDSource._one_year_before(end_date)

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


@app.command()
def parse(
    ctx: typer.Context,
    year: int | None = typer.Option(None, help="House archive year to process (default: this year)"),
    data_dir: str = typer.Option("data", help="Data directory"),
    glm_workers: int = typer.Option(
        0, min=0,
        help="Billable Z.AI vision lane slots (glm) for filings the parser cannot read; zero disables it",
    ),
    force_full_reparse: bool = typer.Option(
        False,
        "--force-full-reparse",
        help="Ignore deterministic parse fingerprints and reparse every cached PDF",
    ),
):
    """Parse one House archive year with the deterministic parser; the Z.AI vision lane runs only with --glm-workers."""
    from analyzer.ocr.coordinator import run_pipeline

    app_ctx = get_context(ctx, data_dir, read_only=False)
    result = run_pipeline(app_ctx.settings.data.data_dir, [year or _today(ctx).year],
                          database=app_ctx.transaction_source.db,
                          local_workers=app_ctx.transaction_source.parallel_workers,
                          glm_workers=glm_workers,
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
    gemini_workers: int = typer.Option(0, min=0, help="Gemini vision lane slots (default gemini-4-hydrogen via GEMINI_AI_ULTRA_API_KEY or GEMINI_API_KEY); zero disables it"),
    glm_workers: int = typer.Option(0, min=0, help="Z.AI vision lane slots (glm in code, via VISION_B_API_KEY); zero disables it"),
    refresh_recipe: bool = typer.Option(False, "--refresh-recipe", help="After unresolved work, include resolved scope under the current recipe"),
    replay_stored: bool = typer.Option(False, "--replay-stored", help="Re-ingest stored API/manual results of documents without canonical rows; no workers, no dispatch, one snapshot"),
):
    """Run the durable document coordinator, or inspect its published status.

    Scanned filings are read by the Gemini (--gemini-workers) or Z.AI
    (--glm-workers) vision lane. With --status and --year, every count covers
    the named years.
    """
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
    ctx: typer.Context,
    manifest: Path = typer.Option(..., help="Write a new source-bound JSON fill manifest; never overwrite"),
    sec_file: Path | None = typer.Option(None, help="Current SEC company_tickers.json (default: <data-dir>/ticker_cache/company_tickers.json)"),
    data_dir: str = typer.Option("data", help="Database directory to fill; one snapshot is published when a fill is applied"),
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
        with db.canonical_as_of(_today(ctx)):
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
        counts = db.apply_ticker_fills(manifest, as_of=_today(ctx))
        if counts["stale"] or counts["conflict"]:
            print(json.dumps({"overlay": counts, "manifest": str(manifest)}))
            _cli_exit(1, "Error: ticker fill batch rejected; source identity or existing fill differs")
        # Nothing applied means the database is unchanged: publish nothing.
        snapshot = db.publish_snapshot() if counts["applied"] else None
    print(json.dumps({"rows_considered": len(rows), "outcomes": reasons,
                      "overlay": counts, "manifest": str(manifest), "snapshot": snapshot}))


def _replay_date(ctx: typer.Context, canonical_date: str | None) -> date:
    return _parse_cli_date(
        canonical_date, "Error: --canonical-date must be YYYY-MM-DD", _today(ctx)
    )


def _load_member_score_inputs(
    data_dir: str,
    roster: str | None,
    replay_date: date,
    horizon_days: int,
    benchmark,
    shared_state: dict | None = None,
):
    from analyzer.member_names import MemberResolver
    from analyzer.member_score import MEMBER_SOURCES
    from analyzer.member_score_data import (
        _END_OF_DATA,
        _CachedResolver,
        load_priced_episodes,
        load_roster,
    )

    people, roster_label = load_roster(Path(roster) if roster else None)
    db = Database(resolve_read_path(Path(data_dir) / "congress.duckdb"), read_only=True)
    try:
        with db.canonical_as_of(replay_date):
            trades = db.get_transactions_by_date_range(
                date.min, _END_OF_DATA, sources=MEMBER_SOURCES
            )
        resolver = _CachedResolver(MemberResolver(people))
        if shared_state is not None:
            shared_state["trades"] = trades
            shared_state["people"] = people
            shared_state["resolver"] = resolver
        episodes, names, funnel = load_priced_episodes(
            db,
            people,
            replay_date,
            horizon_days,
            benchmark,
            trades=trades,
            resolver=resolver,
        )
    except BaseException:
        db.close()
        raise
    return episodes, names, funnel, str(db.db_path), roster_label, db


_ROSTER_OPTION = typer.Option(None, help="Override the packaged Bioguide roster (JSON file)")
_DATA_DIR_OPTION = typer.Option("data", help="Data directory for the canonical database")
_CANONICAL_DATE_OPTION = typer.Option(
    None, help="Replay frame: rows promoted by this date (YYYY-MM-DD; default today)"
)
_SOURCES_OPTION = typer.Option(
    "all",
    "--sources",
    help="Filings used: all (electronic + scanned House + Senate; default), "
    "electronic (excludes scanned House filings), or scanned (scanned House only)",
)
_HORIZON_OPTION = typer.Option(
    None, "--horizon", help="Outcome horizon in calendar days (default 180)"
)
_BENCHMARK_OPTION = typer.Option(
    "sector",
    "--benchmark",
    help="What a purchase's return is measured against: sector (the Select Sector SPDR ETF of "
    "the stock's SIC industry, SPY for a stock without one; default) or spy. Against SPY about "
    "half of the measured persistence is sector exposure (docs/core-algorithm.md, Benchmark)",
)


def _benchmark(value: str):
    from analyzer.excess_return import Benchmark

    try:
        return Benchmark(value)
    except ValueError:
        _cli_exit(1, "Error: --benchmark must be sector or spy")


def _source_set(value: str):
    from analyzer.member_score import SourceSet

    try:
        return SourceSet(value)
    except ValueError:
        _cli_exit(1, "Error: --sources must be electronic, scanned or all")


def _horizon(value: int | None) -> int:
    from analyzer.excess_return import HORIZON_DAYS

    if value is None:
        return HORIZON_DAYS
    if value < 1:
        _cli_exit(1, "Error: --horizon must be a positive number of days")
    return value


def _print_header(snapshot_path: str, roster_label: str, funnel: dict) -> None:
    print(f"snapshot: {snapshot_path}")
    print(roster_label)
    print(
        "purchase rows "
        f"{funnel['purchase_rows']}: invalid dates {funnel['invalid_dates']}, "
        f"below PTR floor {funnel['below_ptr_floor']}, no person id {funnel['no_person_id']} "
        f"{funnel['no_person_id_by_reason']}, eligible {funnel['eligible_rows']} -> "
        f"{funnel['episodes']} episodes ({funnel['episodes_scanned']} only in scanned House filings)"
    )
    quality = funnel["row_quality"]

    def share(part: dict) -> str:
        return f"{part['usable']} of {part['rows']} ({part['usable'] / max(part['rows'], 1):.1%})"

    print(
        "data quality, purchase rows with person id, resolved ticker and price series: "
        f"{share(quality['all'])}; electronic House + Senate {share(quality['electronic'])}, "
        f"scanned House {share(quality['scanned'])}; rows without (a row can lack several): "
        f"person id {quality['all']['no_person_id']}, resolved ticker {quality['all']['no_ticker']}, "
        f"price series {quality['all']['no_price_series']}"
    )
    print(f"rows excluded as not a usable equity or option purchase, by reason: {funnel['excluded_by_reason']}")
    print(f"option purchase rows by class and outcome: {funnel['option_rows']}")


def _benchmark_text(benchmark, episodes: pd.DataFrame) -> str:
    from analyzer.excess_return import Benchmark

    match benchmark:
        case Benchmark.SPY:
            return "SPY"
        case Benchmark.SECTOR:
            return (
                "the stock's sector ETF (SPY for "
                f"{int(episodes['benchmark_fallback'].sum())} of {len(episodes)} episodes without a sector)"
            )


def _print_diagnostic_warnings(
    episodes: pd.DataFrame, active_price_status: dict | None = None
) -> None:
    from analyzer.member_score import extreme_return_diagnostics

    extreme = extreme_return_diagnostics(episodes, log_warning=False)
    if extreme["count"] > 0:
        worst = ", ".join(
            f"{item['ticker']}({item['transaction_date']}: {item['q1']:+.1f}%)"
            for item in extreme["worst"][:3]
        )
        div = extreme["moment_divergence"]
        print(
            f"WARNING: {extreme['count']} extreme episode return(s) (>500%): {worst}; "
            f"unwinsorized mean={div['raw_mean']:.2f}% sd={div['raw_std']:.2f}% vs "
            f"winsorized mean={div['winsor_mean']:.2f}% sd={div['winsor_std']:.2f}%"
        )
    if active_price_status:
        frozen = active_price_status.get("frozen") or []
        stale = active_price_status.get("stale") or []
        if frozen:
            sample = ", ".join(frozen[:10]) + ("..." if len(frozen) > 10 else "")
            print(
                f"WARNING: {len(frozen)} active-window ticker(s) frozen behind alternate generation: {sample}"
            )
        if stale:
            sample = ", ".join(stale[:10]) + ("..." if len(stale) > 10 else "")
            print(
                f"WARNING: {len(stale)} active-window ticker(s) stale before {active_price_status['cutoff']}: {sample}"
            )


def _print_model(hyper: dict, horizon_days: int, benchmark_text: str) -> None:
    overlap_part = (
        f"  overlap_corr {hyper['overlap_corr']:.3f} (lag {hyper['overlap_lag']}m)"
        if "overlap_corr" in hyper and "overlap_lag" in hyper
        else ""
    )
    print(
        f"outcome: {horizon_days}-day excess return vs {benchmark_text} from the transaction date; "
        f"mu {hyper['mu']:.3f} pp  tau {hyper['tau2'] ** 0.5:.3f} pp  "
        f"member-month shock {hyper['month_var'] ** 0.5:.3f} pp  "
        f"single purchase {hyper['episode_var'] ** 0.5:.3f} pp{overlap_part}  "
        f"winsor [{hyper['winsor_low']:.2f}, {hyper['winsor_high']:.2f}]"
    )


@app.command("member-score")
def member_score(
    ctx: typer.Context,
    as_of: str = typer.Option(..., "--as-of", help="Decision date YYYY-MM-DD"),
    sources: str = _SOURCES_OPTION,
    benchmark: str = _BENCHMARK_OPTION,
    horizon: int | None = _HORIZON_OPTION,
    roster: str | None = _ROSTER_OPTION,
    data_dir: str = _DATA_DIR_OPTION,
    canonical_date: str | None = _CANONICAL_DATE_OPTION,
):
    """Rank Congress members by the posterior of their OWN past purchases' excess return.

    Read-only. Each purchase is measured from its transaction date over the
    horizon, against --benchmark. Only purchases disclosed and matured strictly
    before --as-of count. The header prints the main data-quality number: the
    share of purchase rows that have a person id, a resolved ticker and a price
    series.
    """
    from analyzer.member_score import score_as_of, select_sources

    decision = _parse_cli_date(as_of, "Error: --as-of must be YYYY-MM-DD")
    source_set, horizon_days, bench = _source_set(sources), _horizon(horizon), _benchmark(benchmark)
    episodes, names, funnel, snapshot_path, roster_label, db = _load_member_score_inputs(
        data_dir, roster, _replay_date(ctx, canonical_date), horizon_days, bench
    )
    db.close()
    episodes = select_sources(episodes, source_set)
    try:
        table, hyper, counts = score_as_of(
            episodes, pd.Timestamp(decision), horizon_days=horizon_days
        )
    except ValueError as error:
        _cli_exit(1, f"Error: cannot score as of {decision}: {error}")
    table = table.rename_axis("person_id").reset_index()
    table.insert(1, "name", table["person_id"].map(names))
    table["last_disclosure"] = table["last_disclosure"].dt.date
    _print_header(snapshot_path, roster_label, funnel)
    print(f"as of: {decision}; sources: {source_set.value} ({len(episodes)} episodes)")
    _print_model(hyper, horizon_days, _benchmark_text(bench, episodes))
    print(
        f"between_member_variance_detected {hyper['between_member_variance_detected']}; "
        f"{hyper['n_units']} member-months of {hyper['n_persons']} persons "
        f"({int(table['inactive'].sum())} inactive: no purchase disclosed in the last 24 months)"
    )
    print(
        f"price attrition at --as-of: episodes {counts['episodes']}, not matured {counts['not_matured']}, "
        f"no price {counts['no_price']} (missing {counts['no_price_missing']}, "
        f"non-comparable {counts['no_price_noncomparable']}), usable {counts['usable']} "
        f"({counts['terminal_exit']} of them closed at the last close of a series that ended inside the window)"
    )
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


@app.command("recommend")
def recommend(
    ctx: typer.Context,
    as_of: str = typer.Option(..., "--as-of", help="Decision date YYYY-MM-DD"),
    top: int = typer.Option(25, "--top", help="Number of stocks to print"),
    sources: str = _SOURCES_OPTION,
    benchmark: str = _BENCHMARK_OPTION,
    horizon: int | None = _HORIZON_OPTION,
    roster: str | None = _ROSTER_OPTION,
    data_dir: str = _DATA_DIR_OPTION,
    canonical_date: str | None = _CANONICAL_DATE_OPTION,
):
    """Rank stocks by summed member edge.

    Read-only.

    Purchases and sales are active from disclosure through disclosure
    date + 90 days; a member counts once per stock; a sale counts against the
    stock. Call purchases count as purchases of the underlying, shown as (call);
    put purchases count against it with the member's edge (put_buyers). Sold
    puts are excluded, sold calls count as sales. entry_ref is the long buyers'
    mean entry close of the underlying (first close on or after the transaction
    date); below_entry is current <= entry_ref. Ranking is by edge, then by
    number of buyers.
    """
    from analyzer.member_score import (
        ACTIVE_DAYS,
        active_purchases,
        score_as_of,
        select_sources,
        stock_signal,
    )
    from analyzer.member_score_data import latest_closes, load_roster, load_sale_episodes

    decision = pd.Timestamp(_parse_cli_date(as_of, "Error: --as-of must be YYYY-MM-DD"))
    replay_date = _replay_date(ctx, canonical_date)
    source_set, horizon_days, bench = _source_set(sources), _horizon(horizon), _benchmark(benchmark)
    shared_state: dict = {}
    all_episodes, names, funnel, snapshot_path, roster_label, db = _load_member_score_inputs(
        data_dir, roster, replay_date, horizon_days, bench, shared_state
    )
    episodes = select_sources(all_episodes, source_set)
    no_score: str | None = None
    active_price_status: dict | None = None
    try:
        try:
            table, hyper, _ = score_as_of(
                episodes, decision, horizon_days=horizon_days, log_extreme_warnings=False
            )
        except ValueError as error:
            # The ranked list is never withheld: without a score every edge
            # is 0 and stocks are ordered by their number of buyers.
            table, hyper, no_score = None, None, str(error)
        people = shared_state.get("people")
        if people is None:
            people, _ = load_roster(Path(roster) if roster else None)
        sale_episodes, sale_funnel = load_sale_episodes(
            db, people, replay_date, shared_state.get("trades"), shared_state.get("resolver")
        )
        sale_episodes = select_sources(sale_episodes, source_set)
        active = active_purchases(episodes, decision)
        active_sales = active_purchases(sale_episodes, decision)
        signal = stock_signal(active, table, hyper, active_sales)
        latest = latest_closes(db, list(signal.index), decision)
        if not signal.empty and getattr(db, "conn", None) is not None:
            active_price_status = active_ticker_price_status(
                db.conn, list(signal.index), decision.date()
            )
    finally:
        db.close()
    _print_header(snapshot_path, roster_label, funnel)
    print(
        f"as of: {as_of}; filings not yet in the canonical data are invisible; "
        f"sources: {source_set.value} ({len(episodes)} of {len(all_episodes)} purchase episodes; "
        f"active purchases in the other sources, not used: "
        f"{len(active_purchases(all_episodes, decision)) - len(active)}; --sources all includes them)"
    )
    if hyper is not None:
        _print_model(hyper, horizon_days, _benchmark_text(bench, episodes))
    print(
        f"active purchases {len(active)}: disclosed in the last {ACTIVE_DAYS} days; "
        f"not yet disclosed {int((episodes['disclosure_date'] > decision).sum())}; "
        f"stocks with a buyer or seller {len(signal)}; buyers without a posterior (edge 0): "
        f"{len(set(active['person_id']) - set(table.index if table is not None else []))}"
    )
    print(
        f"of the active purchases {int((active['option'] & (active['side'] > 0)).sum())} are call options "
        f"and {int((active['side'] < 0).sum())} are put options (counted against the stock); "
        f"active sales {len(active_sales)} of {len(sale_episodes)} sale episodes "
        f"(sale rows excluded: {sale_funnel['excluded_by_reason']})"
    )
    if no_score is not None:
        print(f"WARNING: no member score ({no_score}); every edge is 0, order is by number of buyers")
    elif not hyper["between_member_variance_detected"]:
        print(
            "WARNING: tau^2 == 0, members cannot be told apart; every edge is 0, "
            "order is by number of buyers"
        )
    _print_diagnostic_warnings(episodes, active_price_status)
    bought = signal["n_buyers"] > 0
    print(
        f"{int((~bought).sum())} stocks with only active sellers or put buyers are not listed (nothing to buy; "
        "their edge is still computed in stock_signal)"
    )
    signal = signal.loc[bought]
    # UX clarity, never suppression: say how many listed stocks beat mu.
    n_listed = int(bought.sum())
    n_pos = int((signal.loc[bought, "expected_excess"] > 0).sum())
    print(
        f"listed {n_listed} stocks with at least one buyer; "
        f"positive expected_excess {n_pos}/{n_listed}"
    )
    if (
        hyper is not None
        and hyper["between_member_variance_detected"]
        and n_pos == 0
        and n_listed > 0
    ):
        max_ee = float(signal.loc[bought, "expected_excess"].max())
        print(
            f"WARNING: 0 of {n_listed} listed stocks have expected_excess > 0 "
            f"(max {max_ee:+.3f} pp, baseline mu {hyper['mu']:.3f} pp); "
            "ranking orders relative edge above mu"
        )
    signal = signal.assign(current=latest.reindex(signal.index))
    signal["ratio"] = signal["current"] / signal["entry_ref"]
    signal["below_entry"] = [
        "no_current" if pd.isna(current) else "no_entry" if pd.isna(entry) else bool(current <= entry)
        for current, entry in zip(signal["current"], signal["entry_ref"])
    ]

    def members_text(entries, option_mark: str = '(call)') -> str:
        return " ".join(
            f"{(names.get(person) or person).split(',')[0][:24]}{option_mark if option else ''}"
            f"{'(scan)' if scanned else ''}({delta:+.2f})"
            for person, delta, option, scanned in entries
        )

    signal["buyers"] = [members_text(entries) for entries in signal["buyers"]]
    signal["sellers"] = [members_text(entries) for entries in signal["sellers"]]
    signal["put_buyers"] = [members_text(entries, "(put)") for entries in signal["put_buyers"]]
    signal["members_scored/unscored"] = signal["n_scored"].astype(str) + "/" + signal["n_unscored"].astype(str)
    shown = signal.head(top).rename(columns={"p_above_baseline": "p_above_mu"}).reset_index()
    print(
        shown[["ticker", "edge", "expected_excess", "edge_sd", "p_above_mu", "members_scored/unscored", "n_put_buyers", "n_sellers",
               "entry_ref", "current", "ratio", "below_entry",
               "buyers", "put_buyers", "sellers"]].to_string(
            index=False, float_format=lambda x: f"{x:.3f}"
        )
    )
    print(
        f"edge, edge_sd: pp over mu per {horizon_days} days; expected_excess: mu + edge (pp over benchmark); "
        "p_above_mu: P(stock excess return > mu); "
        "buyers and sellers show (m - mu), each member once per stock; a seller's (m - mu) counts "
        "against the stock, as does a put buyer's (put_buyers); below_entry: current <= entry_ref (no_current / no_entry when a price is missing). "
        "Validity of the score: run member-score-eval"
    )


@app.command("member-score-eval")
def member_score_eval(
    ctx: typer.Context,
    sources: str = _SOURCES_OPTION,
    benchmark: str = _BENCHMARK_OPTION,
    horizon: int | None = _HORIZON_OPTION,
    roster: str | None = _ROSTER_OPTION,
    data_dir: str = _DATA_DIR_OPTION,
    canonical_date: str | None = _CANONICAL_DATE_OPTION,
):
    """Measure whether member scores carry forward (read-only; no verdict).

    Same --sources, --benchmark and --horizon as member-score and recommend, so
    the measurement describes the score those commands use.
    """
    from analyzer.member_score import active_purchases, select_sources
    from analyzer.member_score_data import add_follower_returns, load_roster, load_sale_episodes
    from analyzer.member_score_eval import (
        fama_macbeth,
        overlap_lag,
        pooled_slope,
        split_half,
        walk_forward,
    )

    source_set, horizon_days, bench = _source_set(sources), _horizon(horizon), _benchmark(benchmark)
    replay_date = _replay_date(ctx, canonical_date)
    shared_state: dict = {}
    all_episodes, _, funnel, snapshot_path, roster_label, db = _load_member_score_inputs(
        data_dir, roster, replay_date, horizon_days, bench, shared_state
    )
    active_price_status: dict | None = None
    try:
        all_episodes = add_follower_returns(db, all_episodes, horizon_days)
        people = shared_state.get("people")
        if people is None:
            people, _ = load_roster(Path(roster) if roster else None)
        sale_episodes, _ = load_sale_episodes(
            db, people, replay_date, shared_state.get("trades"), shared_state.get("resolver")
        )
        if getattr(db, "conn", None) is not None:
            active_eval = active_purchases(
                select_sources(all_episodes, source_set), pd.Timestamp(replay_date)
            )
            if not active_eval.empty:
                active_price_status = active_ticker_price_status(
                    db.conn, active_eval["ticker"].tolist(), replay_date
                )
    finally:
        db.close()
    _print_header(snapshot_path, roster_label, funnel)
    lag = overlap_lag(horizon_days)
    print(
        f"Do the scores carry forward? Measurements, no verdict. Outcome: {horizon_days}-day excess "
        f"return vs {_benchmark_text(bench, select_sources(all_episodes, source_set))}; "
        f"walk-forward by month; Newey-West lag {lag}."
    )

    def report(label: str, function, *args, **kwargs) -> None:
        try:
            r = function(*args, **kwargs)
        except ValueError as error:
            print(f"  {label}: not estimable ({error})")
            return
        skipped = (
            f"  (months skipped: small {r['months_too_small']}, no score spread {r['months_without_spread']})"
            if "months_too_small" in r
            else ""
        )
        print(
            f"  {label}\n      slope {r['slope']:.3f}  SE {r['se']:.3f}  t {r['t']:.2f}  "
            f"months {r['months']}  n {r['n']}  95% [{r['ci_low']:.3f}, {r['ci_high']:.3f}]{skipped}"
        )

    episodes = select_sources(all_episodes, source_set)
    sales = select_sources(sale_episodes, source_set)
    print(f"sources: {source_set.value} ({len(episodes)} episodes)")
    _print_diagnostic_warnings(episodes, active_price_status)
    frames = walk_forward(
        episodes, sales=sales, horizon_days=horizon_days, log_extreme_warnings=False
    )
    stocks = frames["stocks"]
    report("1 member persistence: member-month Q1 on z-score of posterior mean, pp per SD",
           fama_macbeth, frames["members"], "x_score", standardise=True, lag=lag)
    report("1 member persistence, member-months weighted by model precision, pp per SD",
           fama_macbeth, frames["members"], "x_score", standardise=True, lag=lag, weight="precision")
    report("2 follower capture: return from the session after disclosure on the same z-score, pp per SD",
           fama_macbeth, frames["followers"], "x_score", standardise=True, lag=lag)
    report("2 follower capture, weighted by model precision, pp per SD",
           fama_macbeth, frames["followers"], "x_score", standardise=True, lag=lag, weight="precision")
    report("3 calibration: member-month Q1 on posterior mean, pp per pp (1 under the model)",
           pooled_slope, frames["members"], "x_score")
    report("3 stock adding-up, all stocks: mean Q1 on summed (m - mu), pp per pp (1 under the model)",
           pooled_slope, stocks, "x")
    report("3 stock adding-up, stocks with >= 2 distinct buyers",
           pooled_slope, stocks.loc[stocks["n_buyers"] >= 2] if len(stocks) else stocks, "x")
    try:
        h = split_half(episodes, horizon_days=horizon_days, log_extreme_warnings=False)
    except ValueError as error:
        print(f"  4 split-half persistence: not estimable ({error})")
        return
    print(
        f"  4 split-half persistence: {h['members']} members with >= 5 traded months in each half "
        f"(tau {h['tau2'] ** 0.5:.3f} pp, member-month shock {h['month_var'] ** 0.5:.3f} pp, "
        f"single purchase {h['episode_var'] ** 0.5:.3f} pp)\n"
        f"      Pearson {h['pearson']:.3f} 95% [{h['pearson_ci_low']:.3f}, {h['pearson_ci_high']:.3f}]  "
        f"Spearman {h['spearman']:.3f} 95% [{h['spearman_ci_low']:.3f}, {h['spearman_ci_high']:.3f}]  "
        f"model-implied {h['implied']:.3f}"
    )


def end_to_end_freshness(app_ctx: AppContext, today: date) -> list[FreshnessCheck]:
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
    return monitoring_checks(conn, today)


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
    its failures part of the exit code (scripts/doctor.py is strict by
    default).
    """
    if window_days < 1:
        _cli_exit(1, "Error: --window-days must be greater than zero")
    cutoff = _parse_cli_date(
        as_of or None, "Error: --as-of must use YYYY-MM-DD", _today(ctx)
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
    freshness = end_to_end_freshness(app_ctx, _today(ctx))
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


def main():
    try:
        app()
    except AnalyzerError as e:
        sys.exit(f"Error: {e}")
    except KeyboardInterrupt:
        print("\nOperation cancelled by user", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
