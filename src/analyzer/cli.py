#!/usr/bin/env python3

import logging
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import cast
from uuid import uuid4

import pandas as pd
import typer

from analyzer.actors import weights_for_candidates
from analyzer.canonical_scope import decision_history
from analyzer.member_ranking.buyer_scoring import (
    CONSENSUS_LOOKBACK_DAYS,
    CONSENSUS_MIN_BUYERS,
    get_consensus_price_tickers,
)
from analyzer.persistence.database import Database, open_database as _open_database
from analyzer.persistence.ownership import resolve_read_path
from analyzer.download import HouseTransactionSource
from analyzer.exceptions import AnalyzerError, DataSourceError
from analyzer.freshness import FreshnessCheck, monitoring_checks
from analyzer.house_refresh import (
    acquire_house_archives,
    complete_house_refresh,
    house_refresh_counts,
    parse_house_archives,
)
from analyzer.models import AnalysisMode
from analyzer.pipeline import (
    AnalysisParams,
    BacktestParams,
    TickerAnalysisParams,
    TickerScoringParams,
    run_analysis_pipeline,
    run_backtest_pipeline,
    run_recent_ticker_scoring,
    run_ticker_analysis,
    source_freshness_metrics,
)
from analyzer.price_snapshot import create_snapshot, save_snapshot
from analyzer.persistence.price_repository import ex_dividend_map as _ex_div_map
from analyzer.price_source import YFinancePriceSource, resolve_setup_quotes
from analyzer.settings import Settings

app = typer.Typer(help="Congressional PTR disclosure analyzer", no_args_is_help=True)
logger = logging.getLogger(__name__)
_CURRENT_YEAR = date.today().year
_HOUSE_PTR_FIRST_ARCHIVE_YEAR = 2015
_HOUSE_LEGACY_FIRST_ARCHIVE_YEAR = 2008
_BACKTEST_DEFAULTS = {
    name: field.default for name, field in BacktestParams.__dataclass_fields__.items()
}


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


def _save_results(
    table: pd.DataFrame,
    output_format: str,
    mode: AnalysisMode,
    member_filter: str | None,
    data_dir: Path,
) -> None:
    match mode:
        case AnalysisMode.MEMBER_SIGNALS | AnalysisMode.TOP_SIGNALS:
            display_cols = [
                "member",
                "ticker",
                "disclosure_date",
                "total_return_pct",
                "total_spy_alpha_pct",
            ]
        case AnalysisMode.MEMBER_RANKINGS:
            display_cols = [
                "member",
                "shrunk_alpha_pct",
                "shrunk_alpha_std_pct",
                "alpha_shrinkage",
                "avg_spy_alpha_pct",
                "avg_return_pct",
                "avg_spy_return_pct",
                "positive_alpha_rate",
                "positive_return_rate",
                "purchase_episodes",
            ]
        case _:
            display_cols = list(table.columns)
    available_display = [c for c in display_cols if c in table.columns]
    display_table = table[available_display]

    if output_format == "csv":
        match mode:
            case AnalysisMode.MEMBER_SIGNALS:
                if member_filter is None:
                    raise ValueError("member_filter is required for member signals")
                filename = f"{member_filter.replace(' ', '_').lower()}_signals.csv"
            case AnalysisMode.TOP_SIGNALS:
                filename = "top_signals.csv"
            case AnalysisMode.MEMBER_RANKINGS:
                filename = "member_rankings.csv"

        filepath = data_dir / filename
        data_dir.mkdir(parents=True, exist_ok=True)
        display_table.to_csv(filepath, index=False)
        logger.info(f"Results saved to {filepath}")
    else:
        print(display_table.to_string(index=False))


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


def _validate_mode(mode: str, member: str | None, ticker: str | None) -> None:
    """Validate mode/member/ticker combinations. Exits on error."""
    valid_modes = {"ranks", "signals", "member", "tickers"}
    if mode not in valid_modes:
        _cli_exit(1, f"Error: --mode must be one of {sorted(valid_modes)}")
    if mode == "member" and member is None and ticker is None:
        _cli_exit(1, "Error: --mode member requires --member NAME")


def _validate_positive_options(**options: int | float) -> None:
    """Reject nonsensical numeric CLI inputs before opening the database."""
    for name, value in options.items():
        if value <= 0:
            option = name.replace("_", "-")
            _cli_exit(1, f"Error: --{option} must be greater than zero")


def _validate_output(output: str) -> None:
    if output not in {"console", "csv"}:
        _cli_exit(1, "Error: --output must be one of ['console', 'csv']")


def _warn_live_ticker_coverage(app_ctx: AppContext, days_back: int) -> None:
    """Report candidate-window coverage metrics without gating BUY scoring."""
    as_of = date.today()
    try:
        metrics = source_freshness_metrics(
            app_ctx.transaction_source,
            pd.Timestamp(as_of),
            days_back,
        )
    except Exception as exc:
        print(
            f"WARNING: source freshness metric unavailable: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return

    for row in metrics.itertuples(index=False):
        if row.coverage_state == "in_window":
            continue
        if row.coverage_state == "missing":
            print(
                f"WARNING: {row.chamber} has no canonical disclosures in the unified "
                "database. Refresh before treating an empty result as current.",
                file=sys.stderr,
            )
            continue
        print(
            f"WARNING: {row.chamber} has no stored disclosure in the {days_back}-day "
            f"candidate window ending {as_of}; latest is {row.latest_disclosure_date} "
            f"({row.latest_disclosure_age_days} days ago). This is a coverage metric, "
            "not a trading-score input.",
            file=sys.stderr,
        )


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
    receipts = Path(data_dir) / "recommendations" / "receipts.log"
    return monitoring_checks(
        conn,
        receipts_path=receipts,
        staging_root=Path(data_dir) / "staging" / "glm-backlog",
    )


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
        CONSENSUS_LOOKBACK_DAYS,
        "--window-days",
        help="Candidate-window length used by the coverage metric",
    ),
    strict_freshness: bool = typer.Option(
        False,
        "--strict-freshness",
        help="Fail (exit 1) when canonical end products (prices/dividends/"
        "form4/receipts/house-ingestion/ocr-staging) are stale or unknown, not just "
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


def _consensus_score_display(score: pd.DataFrame) -> pd.DataFrame:
    columns = [
        column
        for column in (
            "ticker",
            "num_buyers",
            "buyers",
            "signal_score",
            "max_trade_to_disclosure_days",
        )
        if column in score.columns
    ]
    return score[columns]


def _receipt_data_dir(app_ctx):
    """Data directory for decision receipts, or None when unresolvable.

    Recording must never invent a write target. Callers treat an unresolvable
    path as a terminal receipt-publication error instead of scattering files
    relative to the working directory.
    """
    data = getattr(getattr(app_ctx, "settings", None), "data", None)
    data_dir = getattr(data, "data_dir", None)
    if isinstance(data_dir, (str, Path)) and str(data_dir):
        return data_dir
    return None


def _run_ticker_mode(
    app_ctx: AppContext,
    mode: str,
    ticker: str,
    year: int,
    days_back: int,
    min_buyers: int,
    as_of_date: date | None,
    output: str,
) -> None:
    """Handle --ticker analysis mode."""
    if mode != "ranks":
        print(
            f"WARNING: --mode {mode} is ignored when --ticker is provided; running ticker analysis.",
            file=sys.stderr,
        )
    if output == "csv":
        _cli_exit(
            1,
            "Error: --output csv is not supported for --ticker analysis; "
            "use --output console.",
        )
    params = TickerAnalysisParams(
        ticker=ticker,
        year=year,
        days_back=days_back,
        min_buyers=min_buyers,
        as_of_date=as_of_date,
    )
    result = run_ticker_analysis(params, app_ctx.transaction_source)
    if result.success and hasattr(result, "data") and result.data:
        from analyzer.decision_snapshot import record_ticker_decision_safely

        as_of_date = pd.Timestamp(
            params.as_of_date or min(date.today(), date(params.year, 12, 31))
        ).normalize().date()
        receipt_dir = _receipt_data_dir(app_ctx)
        if receipt_dir is None:
            _cli_exit(1, "Error: decision receipt data directory is unavailable")
        try:
            record_ticker_decision_safely(
                receipt_dir,
                as_of_date,
                inputs={"buyers": result.data["buyers"]},
                outputs={
                    "ticker": result.data["ticker"],
                    "score": result.data["score"],
                },
                scope={
                    "mode": "ticker",
                    "ticker": params.ticker,
                    "year": params.year,
                    "days_back": params.days_back,
                    "min_buyers": params.min_buyers,
                },
            )
        except Exception as exc:
            _cli_exit(1, f"Error: decision receipt failed: {exc}")
        print(f"\n=== Buyers of {result.data['ticker']} ===")
        print(result.data["buyers"].to_string(index=False))
        print("\n=== Signal Score ===")
        print(_consensus_score_display(result.data["score"]).to_string(index=False))
        score = result.data["score"]["signal_score"].iloc[0]
        verdict = "BUY CANDIDATE" if score > 0 else "NO BUY"
        print(f"\nRecommendation: {verdict} (score {score:.2f})")
    _cli_exit(0 if result.success else 1)


def _run_tickers_mode(
    app_ctx: AppContext,
    year: int,
    days_back: int,
    min_buyers: int,
    top_n: int,
    output: str,
    as_of_date: date | None,
) -> None:
    """Handle --mode tickers."""
    if output == "csv":
        _cli_exit(
            1,
            "Error: --output csv is not supported for --mode tickers; "
            "use --output console.",
        )
    params = TickerScoringParams(
        year=year,
        days_back=days_back,
        min_buyers=min_buyers,
        top_n=top_n,
        as_of_date=as_of_date,
    )
    result = run_recent_ticker_scoring(app_ctx.transaction_source, params)
    if result.success and hasattr(result, "data") and result.data:
        from analyzer.decision_snapshot import record_ticker_decision_safely

        receipt_dir = _receipt_data_dir(app_ctx)
        if receipt_dir is None:
            _cli_exit(1, "Error: decision receipt data directory is unavailable")
        try:
            record_ticker_decision_safely(
                receipt_dir,
                result.data["as_of_date"],
                inputs={
                    "days_back": params.days_back,
                    "min_buyers": params.min_buyers,
                    "top_n": params.top_n,
                },
                outputs={"result": result.data["result"]},
                scope={"mode": "tickers", "year": params.year},
            )
        except Exception as exc:
            _cli_exit(1, f"Error: decision receipt failed: {exc}")
        data = result.data
        if not data["result"].empty:
            print(
                f"\n=== Current Buy Candidates as of {data['as_of_date']} (Last {data['days_back']} Days, {data['min_buyers']}+ Buyers) ==="
            )
            print(_consensus_score_display(data["result"]).to_string(index=False))
        else:
            print(f"\nNo positive buy candidates as of {data['as_of_date']}.")
    _cli_exit(0 if result.success else 1)


def _run_analysis_mode(
    app_ctx: AppContext,
    year: int,
    horizons: list[int],
    member: str | None,
    top_n: int,
    mode: str,
    output: str,
    sectors: bool,
    as_of_date: date | None,
) -> None:
    """Handle ranks/signals/member modes via run_analysis_pipeline."""
    if member is not None:
        analysis_mode = AnalysisMode.MEMBER_SIGNALS
    elif mode == "signals":
        analysis_mode = AnalysisMode.TOP_SIGNALS
    else:
        analysis_mode = AnalysisMode.MEMBER_RANKINGS
    params = AnalysisParams(
        year=year,
        horizons=tuple(horizons),
        member_filter=member,
        top_n=top_n,
        mode=analysis_mode,
        include_sector_analysis=sectors,
        as_of_date=as_of_date,
    )
    data_path = Path(app_ctx.settings.data.data_dir)
    result = run_analysis_pipeline(
        params, app_ctx.transaction_source, app_ctx.price_source
    )
    if result.success and hasattr(result, "data") and result.data:
        _save_results(
            result.data["table"],
            output,
            result.data["mode"],
            result.data["member_filter"],
            data_path,
        )
        if (
            result.data["sector_results"] is not None
            and result.data["mode"] == AnalysisMode.MEMBER_RANKINGS
        ):
            print("\n=== Sector Analysis ===")
            print(result.data["sector_results"].to_string(index=False))
    _cli_exit(0 if result.success else 1)


@app.command()
def analyze(
    ctx: typer.Context,
    year: int = typer.Option(_CURRENT_YEAR, help="Year to process"),
    mode: str = typer.Option(
        "ranks",
        help="Output mode: ranks | signals | member | tickers",
    ),
    member: str | None = typer.Option(None, help="Filter to specific member"),
    ticker: str | None = typer.Option(None, help="Analyze specific ticker"),
    horizons: list[int] = typer.Option(
        [90],
        help=(
            "Single time horizon in days: ranks/signals/member rank on this "
            "horizon only. --mode tickers and --ticker ignore horizons and use "
            "a fixed 28-day consensus lookback."
        ),
    ),
    top_n: int = typer.Option(20, help="Number of results to show"),
    as_of: str | None = typer.Option(
        None,
        help="Analysis cutoff date (YYYY-MM-DD; defaults to today)",
    ),
    sectors: bool = typer.Option(
        False,
        "--sectors",
        help="Fetch optional sector metadata for rank output",
    ),
    output: str = typer.Option(
        "console",
        help="Output format: console or csv (csv is rejected for --mode tickers and --ticker)",
    ),
    data_dir: str = typer.Option("data", help="Data directory"),
):
    """
    Unified analysis command. Use --mode to select output type:

      ranks    - Descriptive member purchase outcomes (default)
      signals  - Show top historical purchase outcomes
      member   - Show historical purchase outcomes for one member
      tickers  - Score current multi-buyer equity candidates
    """
    _validate_mode(mode, member, ticker)
    _validate_positive_options(year=year, top_n=top_n)
    if not horizons or any(horizon <= 0 for horizon in horizons):
        _cli_exit(1, "Error: --horizons values must be greater than zero")
    if len(horizons) > 1:
        _cli_exit(
            1,
            "Error: --horizons accepts a single value; ranks/signals/member "
            f"rank on one horizon only (got {len(horizons)}: {sorted(horizons)}). "
            "Run once per horizon.",
        )
    _validate_output(output)
    if output == "csv" and (ticker is not None or mode == "tickers"):
        _cli_exit(
            1,
            "Error: --output csv is not supported for --ticker/--mode tickers; "
            "use --output console",
        )
    as_of_date = _parse_cli_date(
        as_of or None, "Error: --as-of must use YYYY-MM-DD"
    )
    app_ctx = get_context(ctx, data_dir, read_only=True)
    if (
        as_of_date is None
        and year == date.today().year
        and (ticker is not None or mode == "tickers")
    ):
        _warn_live_ticker_coverage(app_ctx, CONSENSUS_LOOKBACK_DAYS)

    if ticker:
        _run_ticker_mode(
            app_ctx,
            mode,
            ticker,
            year,
            CONSENSUS_LOOKBACK_DAYS,
            CONSENSUS_MIN_BUYERS,
            as_of_date,
            output,
        )
    elif mode == "tickers":
        _run_tickers_mode(
            app_ctx,
            year,
            CONSENSUS_LOOKBACK_DAYS,
            CONSENSUS_MIN_BUYERS,
            top_n,
            output,
            as_of_date,
        )
    else:
        _run_analysis_mode(
            app_ctx,
            year,
            horizons,
            member,
            top_n,
            mode,
            output,
            sectors,
            as_of_date,
        )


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
    model_dir: Path = typer.Option(..., help="Accepted frozen v2 model directory"),
    reference_snapshot: Path = typer.Option(..., help="Original price-date catalogue snapshot pinned by the model"),
    manifest: Path = typer.Option(..., help="Write a new source-bound JSON fill manifest; never overwrite"),
    data_dir: str = typer.Option("data", help="Database directory to fill and publish once"),
):
    """Fill missing canonical tickers using the accepted frozen resolver only."""
    import json
    from collections import Counter

    from analyzer.ticker_fill_model import load_frozen_resolver

    if manifest.exists():
        _cli_exit(1, f"Error: manifest already exists: {manifest}")
    resolver, provenance = load_frozen_resolver(model_dir, reference_snapshot)
    with _open_database(data_dir, False) as db:
        with db.canonical_as_of(date.today()):
            cursor = db.conn.execute("""
                SELECT id, doc_id, source, chamber, source_record_id, source_row_id,
                       ingestion_generation, artifact_sha256, transaction_date,
                       asset_description, raw_asset_description,
                       instrument_type
                FROM canonical_transactions
                WHERE ticker IS NULL AND source IN ('house_pdf', 'gemini_ocr', 'senate_efd')
                ORDER BY id
            """)
            columns = [column[0] for column in cursor.description]
            rows = [dict(zip(columns, values)) for values in cursor.fetchall()]
        fills = []
        reasons = Counter()
        for row in rows:
            resolved = resolver.resolve(row["asset_description"] or "", row["transaction_date"], row["instrument_type"] or "")
            reasons[resolved.reason] += 1
            if resolved.ticker is None:
                continue
            fills.append({
                **row,
                "transaction_date": row["transaction_date"].isoformat() if row["transaction_date"] else None,
                "ticker": resolved.ticker,
                "resolution_reason": resolved.reason,
                "resolution_support": resolved.support,
            })
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("x", encoding="utf-8") as output:
            json.dump({"resolver": provenance, "fills": fills}, output, indent=2)
            output.write("\n")
        counts = db.apply_ticker_fills(manifest)
        if counts["stale"] or counts["conflict"]:
            print(json.dumps({"overlay": counts, "manifest": str(manifest)}))
            _cli_exit(1, "Error: ticker fill batch rejected; source identity or existing fill differs")
        snapshot = db.publish_snapshot()
    print(json.dumps({"rows_considered": len(rows), "resolution_reasons": reasons,
                      "overlay": counts, "manifest": str(manifest), "snapshot": snapshot}))


@app.command()
def backtest(
    ctx: typer.Context,
    start: str = typer.Option(..., help="Backtest start date (YYYY-MM-DD)"),
    end: str = typer.Option(..., help="Backtest end date (YYYY-MM-DD)"),
    horizon: int = typer.Option(
        _BACKTEST_DEFAULTS["horizon"], help="Forward return horizon in days"
    ),
    top_n: int = typer.Option(
        _BACKTEST_DEFAULTS["top_n"], help="Top N recommendations per backtest date"
    ),
    frequency_days: int = typer.Option(
        _BACKTEST_DEFAULTS["frequency_days"], help="Days between rolling backtest dates"
    ),
    data_dir: str = typer.Option("data", help="Data directory"),
):
    """
    Run a rolling backtest of the recommendation algorithm.

    Simulates what the algorithm would have recommended at each date between
    --start and --end (stepped by --frequency-days), then evaluates the
    forward returns of those picks over --horizon days.

    Uses only disclosures public at each as-of date and enters on the next
    NYSE session. The declared --horizon is the evaluation holding horizon.
    """
    start_date, end_date = _parse_cli_date_range(start, end)

    _validate_positive_options(
        horizon=horizon,
        top_n=top_n,
        frequency_days=frequency_days,
    )

    app_ctx = get_context(ctx, data_dir, read_only=True)
    params = BacktestParams(
        start_date=start_date,
        end_date=end_date,
        horizon=horizon,
        lookback_days=CONSENSUS_LOOKBACK_DAYS,
        min_buyers=CONSENSUS_MIN_BUYERS,
        top_n=top_n,
        frequency_days=frequency_days,
    )
    result = run_backtest_pipeline(
        params, app_ctx.transaction_source, app_ctx.price_source
    )
    if result.success and hasattr(result, "data") and result.data:
        data = result.data
        snapshot = data.get("snapshot")
        if snapshot:
            print("\n=== Price Snapshot ===")
            print(f"  Snapshot ID:  {snapshot.snapshot_id}")
            print(f"  Created:      {snapshot.created_at}")
            print(f"  Git SHA:      {(snapshot.git_sha or 'unknown')[:12]}")
            print(f"  yfinance:     {snapshot.yfinance_version}")
            print(
                f"  Tickers:      {snapshot.resolved_tickers}/{snapshot.requested_tickers} resolved"
            )
            if snapshot.unresolved_tickers:
                print(f"  Unresolved:   {', '.join(snapshot.unresolved_tickers[:10])}")
            print(f"  Price rows:   {snapshot.price_rows}")
            print(f"  Date range:   {snapshot.first_date} to {snapshot.last_date}")

        combined = data.get("combined", pd.DataFrame())
        if not combined.empty:
            display_cols = [
                "as_of_date",
                "rank",
                "ticker",
                "num_buyers",
                "signal_score",
                "bt_entry_price",
                "bt_exit_price",
                "bt_return_pct",
                "bt_spy_return_pct",
                "bt_alpha_pct",
            ]
            available = [c for c in display_cols if c in combined.columns]
            for as_of_date, group in combined.groupby("as_of_date"):
                print(f"\n=== Backtest as of {as_of_date} ===")
                print(group[available].to_string(index=False))

            print(f"\n{'=' * 60}")
            print("=== Backtest Summary (by rank) ===")
            print(f"{'=' * 60}")
            summary = data.get("summary", pd.DataFrame())
            if not summary.empty:
                print(summary.to_string(index=False))
            benchmark_status = summary.attrs.get("spy_benchmark_status")
            if benchmark_status:
                benchmark_reason = summary.attrs.get("spy_benchmark_reason")
                detail = f" ({benchmark_reason})" if benchmark_reason else ""
                print(f"SPY buy/hold benchmark: {benchmark_status}{detail}")

            observations = data.get("date_observations", pd.DataFrame())
            recommendations = (
                int(observations["recommendation_count"].sum())
                if "recommendation_count" in observations.columns
                else 0
            )
            evaluable = (
                int(observations["evaluable_recommendation_count"].sum())
                if "evaluable_recommendation_count" in observations.columns
                else 0
            )
            print(
                f"\nDates evaluated: {data.get('evaluable_dates', 0)}/{data.get('total_as_of_dates', 0)}"
            )
            print(
                f"Recommendations issued: {recommendations}; individually evaluable: {evaluable}"
            )
        else:
            print("\n=== No backtest results produced ===")
    _cli_exit(0 if result.success else 1)


@app.command()
def portfolio(
    ctx: typer.Context,
    start: str = typer.Option(..., help="Simulation start date (YYYY-MM-DD)"),
    end: str = typer.Option(..., help="Simulation end date (YYYY-MM-DD)"),
    top_n: int = typer.Option(
        _BACKTEST_DEFAULTS["top_n"], help="Top N recommendations per backtest date"
    ),
    # Intentionally bi-weekly (not the backtest's 30d step): rebalance cadence
    # for the portfolio sim, independent of the sweep-calibrated backtest.
    frequency_days: int = typer.Option(14, help="Days between rolling backtest dates"),
    initial_capital: float = typer.Option(20000, help="Initial portfolio capital"),
    max_positions: int = typer.Option(5, help="Maximum concurrent positions"),
    hold_days: int = typer.Option(120, help="Hold period in days before forced exit"),
    entry_slippage_bps: float = typer.Option(
        0.0, help="Modeled entry slippage in basis points"
    ),
    exit_slippage_bps: float = typer.Option(
        0.0, help="Modeled exit slippage in basis points"
    ),
    data_dir: str = typer.Option("data", help="Data directory"),
):
    """
    Run portfolio-level simulation with overlapping positions and constraints.

    Unlike the backtest command which evaluates each recommendation independently,
    this simulates one shared cash account across overlapping holding periods.
    """
    start_date, end_date = _parse_cli_date_range(start, end)

    _validate_positive_options(
        top_n=top_n,
        frequency_days=frequency_days,
        initial_capital=initial_capital,
        max_positions=max_positions,
        hold_days=hold_days,
    )
    for name, value in (
        ("entry-slippage-bps", entry_slippage_bps),
        ("exit-slippage-bps", exit_slippage_bps),
    ):
        if not 0 <= value < 10_000:
            _cli_exit(1, f"Error: --{name} must be in [0, 10000)")

    app_ctx = get_context(ctx, data_dir, read_only=True)

    from analyzer.portfolio.equal_slot import PortfolioConfig, PortfolioSimulator

    prices, recommendations = _load_portfolio_inputs(
        app_ctx,
        None,
        end_date,
        CONSENSUS_LOOKBACK_DAYS,
        CONSENSUS_MIN_BUYERS,
        top_n,
        frequency_days,
        start_date,
    )

    config = PortfolioConfig(
        initial_capital=initial_capital,
        max_positions=max_positions,
        hold_period_days=hold_days,
        rebalance_freq_days=frequency_days,
        entry_slippage_pct=entry_slippage_bps / 10_000.0,
        exit_slippage_pct=exit_slippage_bps / 10_000.0,
    )

    sim = PortfolioSimulator(config)
    results_df = sim.run(recommendations, prices, start_date, end_date)
    metrics = sim.compute_metrics(prices)
    if metrics.get("valuation_status") != "unavailable":
        _print_portfolio_results(
            results_df, config, start_date, end_date, hold_days, max_positions
        )
    if metrics:
        _print_portfolio_metrics(metrics)
    if sim.closed_positions:
        _print_closed_positions(sim.closed_positions)


def _parse_cli_date_range(start, end):
    """Parse optional YYYY-MM-DD inputs and validate end >= start."""
    start_date = _parse_cli_date(start, "Error: dates must be in YYYY-MM-DD format")
    end_date = _parse_cli_date(end, "Error: dates must be in YYYY-MM-DD format")

    if start_date is not None and end_date is not None and end_date < start_date:
        _cli_exit(1, "Error: --end must be on or after --start")

    return start_date, end_date


def _load_portfolio_inputs(
    app_ctx,
    all_transactions,
    end_date,
    lookback_days,
    min_buyers,
    top_n,
    frequency_days,
    start_date,
):
    """Load execution prices and consensus recommendations."""
    from analyzer import analysis

    as_of_dates = pd.date_range(start_date, end_date, freq=f"{frequency_days}D")
    decision_frames = decision_history(
        app_ctx.transaction_source.db, start_date - pd.Timedelta(days=lookback_days), as_of_dates,
        lookback_days=lookback_days,
    )
    all_tickers = sorted({"SPY"}.union(*(
        get_consensus_price_tickers(frame) for frame in decision_frames
    )))
    prices = app_ctx.transaction_source.db.get_prices(
        all_tickers, start_date, end_date
    )
    if prices.empty:
        _cli_exit(1, "Error: no price data available")

    all_recs = []
    for as_of, decision_transactions in zip(as_of_dates, decision_frames):
        # date_range never yields NaT; narrow the stubs' union explicitly.
        recs = analysis.backtest_recommendations(
            decision_transactions,
            cast(pd.Timestamp, pd.Timestamp(as_of)),
            lookback_days=lookback_days,
            min_buyers=min_buyers,
            top_n=top_n,
        )
        if recs.empty:
            continue
        recs = recs.copy()
        recs["as_of_date"] = as_of
        all_recs.append(recs)

    if not all_recs:
        _cli_exit(1, "No recommendations produced for any backtest date")

    recommendations = pd.concat(all_recs, ignore_index=True)
    print(
        f"Collected {len(recommendations)} recommendations across {len(as_of_dates)} dates"
    )
    return prices, recommendations


def _print_portfolio_results(
    results_df: pd.DataFrame,
    config,
    start_date,
    end_date,
    hold_days: int,
    max_positions: int,
) -> None:
    """Print the simulation result summary block."""
    print(f"\n{'=' * 60}")
    print("=== Portfolio Simulation Results ===")
    print(f"{'=' * 60}")
    if not results_df.empty:
        print(f"  Period:             {start_date} to {end_date}")
        print(f"  Initial capital:    ${config.initial_capital:,.2f}")
        print(f"  Final value:        ${results_df.iloc[-1]['total_value']:,.2f}")
        print(f"  Cash remaining:     ${results_df.iloc[-1]['cash']:,.2f}")
        print(f"  Max positions:      {max_positions}")
        print(f"  Hold period:        {hold_days} days")


def _print_portfolio_metrics(metrics: dict) -> None:
    """Print performance metrics (Sharpe, drawdown, win rate, etc.)."""
    print("\n=== Performance Metrics ===")
    if metrics.get("valuation_status") == "unavailable":
        print("  Valuation:          UNAVAILABLE")
        print(f"  Reason:             {metrics.get('valuation_reason', 'unknown')}")
        print(f"  Open positions:     {metrics.get('open_position_count', 0)}")
        return
    print(f"  Total return:       {metrics['total_return_pct']:.2f}%")
    print(f"  Return status:      {metrics.get('return_status', 'unknown')}")
    print(f"  Annualized return:  {metrics['annualized_return_pct']:.2f}%")
    if metrics.get("daily_risk_status") != "available":
        print("  Daily risk metrics: UNAVAILABLE (nonconsecutive valuations)")
    else:
        print(f"  Sharpe ratio:       {metrics['sharpe_ratio']:.3f}")
        print(f"  Max drawdown:       {metrics['max_drawdown_pct']:.2f}%")
        print(f"  Volatility:         {metrics['volatility_pct']:.2f}%")
    if metrics["total_closed_trades"]:
        print(f"  Win rate:           {metrics['win_rate_pct']:.1f}%")
        print(f"  Avg holding days:   {metrics['avg_holding_days']:.1f}")
        print(f"  Turnover rate:      {metrics['turnover_rate']:.3f}")
    else:
        print("  Win rate:           N/A (no closed trades)")
        print("  Avg holding days:   N/A (no closed trades)")
        print("  Turnover rate:      N/A (no closed trades)")
    print(f"  Max concurrent:     {metrics['max_concurrent_positions']}")
    print(f"  Total closed:       {metrics['total_closed_trades']}")
    if metrics.get("spy_return_pct") is not None:
        print(f"  SPY buy-and-hold:   {metrics['spy_return_pct']:.2f}%")


def _print_closed_positions(closed_positions: list[dict]) -> None:
    """Print per-position close details (ticker, return, holding days)."""
    print(f"\n=== Closed Positions ({len(closed_positions)}) ===")
    closed_df = pd.DataFrame(closed_positions)
    display_cols = [
        "ticker",
        "entry_date",
        "exit_date",
        "return_pct",
        "holding_days",
    ]
    available = [c for c in display_cols if c in closed_df.columns]
    print(closed_df[available].to_string(index=False))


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
    skip_capitol: bool = typer.Option(
        False,
        "--skip-capitol",
        help="Explicitly skip third-party reconciliation notice",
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
    """
    Official House refresh: fetch PDFs, parse, and optionally run Gemini OCR.

    Capitol Trades is third-party reconciliation data and is explicitly excluded
    from canonical refresh. Use `fetch-capitol` with an output manifest separately.
    """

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
    print(f"[1/4] Fetching and reconciling House PDF archives {label}...")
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

    print(f"[2/4] Parsing cached House PDF archives {label}...")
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

    # Step 3: Third-party reconciliation is never part of official refresh.
    if skip_capitol:
        print("[3/4] Skipping Capitol Trades reconciliation (--skip-capitol)")

    else:
        print(
            "[3/4] Excluding Capitol Trades from official refresh "
            "(use fetch-capitol --output ... --generation ... for reconciliation)"
        )

    print("[4/4] Local/API work completed by the shared coordinator; publishing final status")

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
def fetch_form4(
    ctx: typer.Context,
    ticker: str | None = typer.Option(
        None, help="Fetch Form 4 open-market purchases for one ticker (e.g. VST)"
    ),
    year: int = typer.Option(
        date.today().year, help="Filing year to scan for Form 4 purchases"
    ),
    sweep_days: int = typer.Option(
        0, "--sweep-days", help="Discover recent Form 4 purchases over this many days"
    ),
    data_dir: str = typer.Option(
        "data", help="Data directory for the canonical database"
    ),
):
    """Fetch SEC Form 4 open-market insider purchases (official source).

    Rows persist in the canonical DuckDB with source='form4'; only Table I
    transaction-code-P purchases are stored, fail-closed on missing fields.
    """
    from analyzer.form4 import Form4Error, Form4Source

    if ticker is not None and not ticker.strip():
        _cli_exit(1, "Error: --ticker must be non-empty")
    if year < 2000 or year > date.today().year + 1:
        _cli_exit(1, "Error: --year is out of plausible range")
    if sweep_days < 0:
        _cli_exit(1, "Error: --sweep-days must be non-negative")

    ingestion_generation = _new_ingestion_generation()
    src = Form4Source(
        data_dir=data_dir,
        read_only=False,
        ingestion_generation=ingestion_generation,
    )
    try:
        try:
            if sweep_days:
                if not hasattr(src, "fetch_and_save_sweep"):
                    _cli_exit(
                        1,
                        "Error: Form 4 sweep is unavailable; "
                        "fetch_and_save_sweep is not implemented",
                    )
                count = src.fetch_and_save_sweep(sweep_days)
                print(f"Saved {count} new Form 4 purchase rows from {sweep_days}-day sweep")
            elif ticker:
                count = src.fetch_and_save_ticker(ticker, year)
                print(
                    f"Saved {count} new Form 4 purchase rows for "
                    f"{ticker.strip().upper()} ({year})"
                )
            else:
                _cli_exit(
                    1,
                    "Error: --ticker is required unless --sweep-days is given",
                )
        except Form4Error as exc:
            _cli_exit(1, f"Error: {exc}")
    finally:
        src.close()

    _cli_exit(0)


@app.command()
def follow_member(
    ctx: typer.Context,
    member: str = typer.Option(..., "--member", help="Member name as filed (e.g. 'Nancy Pelosi')"),
    discount_pct: float = typer.Option(
        10.0, help="Alert threshold: flag positions this far below cost, in percent"
    ),
    min_cost: float = typer.Option(
        0.0, help="Ignore positions with total cost below this dollar amount"
    ),
    include_unpromoted: bool = typer.Option(
        False,
        "--include-unpromoted",
        help="Add unvalidated filings from not-yet-promoted House generations",
    ),
    as_of: str | None = typer.Option(
        None, help="Position date (YYYY-MM-DD). Defaults to today."
    ),
    data_dir: str = typer.Option(
        "data", help="Data directory for the canonical database"
    ),
):
    """Show a member's open positions with cost basis vs current price.

    Reconstructs holdings from all canonical filings (buys add implied
    shares, sells relieve FIFO) and flags positions trading below the
    member's cost — the follow-through that closed-window scoring misses.
    """
    from analyzer.positions import (
        PositionsError,
        build_positions,
        discount_alerts,
        load_member_trades,
        load_price_history,
    )

    as_of_date = _parse_cli_date(
        as_of or None, "Error: --as-of must be YYYY-MM-DD", date.today()
    )
    if discount_pct < 0:
        _cli_exit(1, "Error: --discount-pct must be non-negative")
    if not member:
        _cli_exit(1, "Error: provide at least one --member")

    db = Database(resolve_read_path(Path(data_dir) / "congress.duckdb"), read_only=True)
    try:
        try:
            with db.canonical_as_of(as_of_date):
                trades = load_member_trades(
                    db, member, include_unpromoted=include_unpromoted
                )
        except Exception as exc:
            _cli_exit(1, f"Error: {exc}")
        if include_unpromoted:
            print(
                "Warning: unpromoted rows are unvalidated and approximate; "
                "canonical rows take precedence.",
                file=sys.stderr,
            )
        if trades.empty:
            print(f"No canonical transactions for {member!r}")
            _cli_exit(0)
        histories = {}
        for ticker in trades["ticker"].dropna().unique():
            histories[str(ticker)] = load_price_history(db, str(ticker))
        try:
            positions = build_positions(trades, histories, as_of=as_of_date)
        except PositionsError as exc:
            _cli_exit(1, f"Error: {exc}")
    finally:
        db.close()

    if min_cost > 0:
        positions = positions.loc[positions["total_cost"] >= min_cost].copy()
    alerts = discount_alerts(positions, threshold_pct=-abs(discount_pct))

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\n=== Open positions for {member} (as of {as_of_date}) ===")
        if positions.empty:
            print("No open positions.")
        else:
            show = positions[
                [
                    "ticker",
                    "shares",
                    "cost_basis",
                    "current_price",
                    "discount_pct",
                    "first_buy",
                    "last_activity",
                ]
            ].copy()
            show["shares"] = show["shares"].round(1)
            show["cost_basis"] = show["cost_basis"].round(2)
            show["current_price"] = show["current_price"].round(2)
            show["discount_pct"] = show["discount_pct"].round(1)
            print(show.to_string(index=False))
        print(f"\n=== On sale (>= {discount_pct:.0f}% below {member} cost) ===")
        if alerts.empty:
            print("None.")
        else:
            for row in alerts.itertuples():
                print(
                    f"{row.ticker}: cost ${row.cost_basis:.2f} -> "
                    f"${row.current_price:.2f} ({row.discount_pct:.1f}%)"
                )

    _cli_exit(0)


@app.command()
def setups(
    ctx: typer.Context,
    member: list[str] = typer.Option([], "--member", help="Member name; repeatable"),
    ticker: list[str] = typer.Option([], "--ticker", help="Ticker filter; repeatable"),
    as_of: str | None = typer.Option(
        None, "--as-of", help="Cutoff date (YYYY-MM-DD; defaults to today)"
    ),
    include_unpromoted: bool = typer.Option(
        False,
        "--include-unpromoted",
        help="Include unvalidated filings from unpromoted House generations",
    ),
    data_dir: str = typer.Option("data", "--data-dir", help="Data directory"),
    record: bool = typer.Option(
        True,
        "--receipt/--no-receipt",
        help="Write an immutable decision receipt (tests use --no-receipt "
        "so the suite never pollutes the production oracle)",
    ),
):
    """Rank cross-source setups with per-actor price discipline.

    Candidates = holdings (per --member, persistent) + purchase events
    (all official sources, point-in-time). Actor priors are discounted until
    positive 90-day forward excess is validated from matured disclosures.
    Fair region is enforced per actor inside scoring: current <= 1.05 x that
    actor's entry reference.
    """
    as_of_date = _parse_cli_date(
        as_of or None, "Error: --as-of must use YYYY-MM-DD", date.today()
    )

    try:
        from analyzer.member_names import canonicalize_actor_ids
        from analyzer.pipeline import eligible_events
        from analyzer.positions import (
            is_13f_corroboration_enabled,
            coalesce_actor_variants,
            dedupe_member_names,
            gate_closed_events,
            holdings_candidates,
            holdings_candidates_batch,
        )
        from analyzer.manager_watchlist import watchlist_actor_ids
        from analyzer.setups import score as score_setups
        from analyzer.decision_snapshot import record_decision_safely

        def _congress_holdings(frame):
            """Congress rows initiate scoring; officer/manager holdings rows
            exist only for closure gating (their events carry the references)."""
            if frame.empty or "kind" not in frame.columns:
                return frame
            return frame.loc[frame["kind"] == "congress"].copy()
    except ImportError as exc:
        _cli_exit(1, f"Error: setups is unavailable ({exc})")

    decision_13f = is_13f_corroboration_enabled(None)
    try:
        db = Database(resolve_read_path(Path(data_dir) / "congress.duckdb"), read_only=True)
    except Exception as exc:
        _cli_exit(1, f"Error: could not open read-only database: {exc}")

    requested_tickers = {symbol.strip().upper() for symbol in ticker}
    try:
        frames = []
        candidate_frames = []
        # One human, one holdings load: drop requested names that denote an
        # already-requested member (variants, nicknames, middle names).
        member = dedupe_member_names(list(member))
        decision_scope = {"members": member, "tickers": sorted(requested_tickers),
                          "include_unpromoted": include_unpromoted}
        for selected_member in member:
            frame = holdings_candidates(
                db,
                selected_member,
                as_of_date,
                include_unpromoted=include_unpromoted,
                enable_13f_corroboration=decision_13f,
            )
            if not frame.empty:
                frames.append(frame)
                candidate_frames.append(_congress_holdings(frame))
        events = eligible_events(db, as_of_date)
        frames = [frame for frame in frames if not frame.empty]
        if not events.empty:
            if requested_tickers:
                events = events.loc[
                    events["ticker"].astype("string").str.upper().isin(
                        requested_tickers
                    )
                ].copy()
            elif frames:
                held = {
                    str(value).strip().upper()
                    for frame in frames
                    for value in frame["ticker"].dropna()
                }
                if held:
                    events = events.loc[
                        events["ticker"].astype("string").str.upper().isin(held)
                    ].copy()
            elif member or requested_tickers:
                # Explicitly scoped, but the scope resolved to no holdings:
                # return nothing rather than silently expanding to every name.
                events = events.iloc[0:0]
            if not events.empty:
                event_kinds: dict[str, str] = {}
                for actor_id in events["actor_id"].dropna():
                    text = str(actor_id)
                    if ":" not in text:
                        continue
                    kind, _, name = text.partition(":")
                    if name:
                        event_kinds.setdefault(name, kind)
                event_tickers = set(events["ticker"].astype("string").str.upper())
                event_members = dedupe_member_names(
                    sorted(event_kinds), exclude=list(member)
                )
                batched = holdings_candidates_batch(
                    db,
                    event_members,
                    as_of_date,
                    include_unpromoted=include_unpromoted,
                    enable_13f_corroboration=decision_13f,
                )
                for event_member in event_members:
                    frame = batched.get(event_member)
                    if frame is None or frame.empty:
                        continue
                    frame = frame.loc[
                        frame["ticker"]
                        .astype("string")
                        .str.upper()
                        .isin(event_tickers)
                    ].copy()
                    if not frame.empty:
                        frames.append(frame)
                        candidate_frames.append(_congress_holdings(frame))
                position_candidates = (
                    pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
                )
                events = coalesce_actor_variants(events, position_candidates)
                events = gate_closed_events(
                    events,
                    position_candidates,
                    enable_13f_corroboration=decision_13f,
                )
                frames.append(events)
                candidate_frames.append(events)
        candidate_frames = [frame for frame in candidate_frames if not frame.empty]
        if not candidate_frames:
            if record:
                record_decision_safely(data_dir, as_of_date, pd.DataFrame(), {}, {},
                                       watchlist_actor_ids(), scope=decision_scope,
                                       ex_dividends={},
                                       dividend_source="canonical_database.dividends",
                                       enable_13f_corroboration=decision_13f)
            print("No candidates.")
            _cli_exit(0)
        candidates = pd.concat(candidate_frames, ignore_index=True)
        if requested_tickers:
            candidates = candidates.loc[
                candidates["ticker"].astype("string").str.upper().isin(
                    requested_tickers
                )
            ].copy()
        aliases = (
            candidates["_pre_coalesced_actor_id"].dropna().astype(str).tolist()
            if "_pre_coalesced_actor_id" in candidates
            else ()
        )
        candidates["actor_id"] = canonicalize_actor_ids(
            candidates["actor_id"].astype(str).tolist(), aliases=aliases
        )
        if candidates.empty:
            if record:
                record_decision_safely(data_dir, as_of_date, candidates, {}, {},
                                       watchlist_actor_ids(), scope=decision_scope,
                                       ex_dividends={},
                                       dividend_source="canonical_database.dividends",
                                       enable_13f_corroboration=decision_13f)
            print("No candidates.")
            _cli_exit(0)

        symbols = sorted(
            {str(value).strip().upper() for value in candidates["ticker"].dropna()}
        )
        current_prices = resolve_setup_quotes(db, symbols, as_of_date)

        weights = weights_for_candidates(db, candidates, as_of_date)
        decision_watchlist = watchlist_actor_ids()
        ex_dividends = _ex_div_map(db, symbols, as_of_date)
        ranked, blocked = score_setups(
            candidates,
            weights,
            current_prices,
            watchlist=decision_watchlist,
            ex_dividends=ex_dividends,
            enable_13f_corroboration=decision_13f,
        )
        if record:
            dividend_source = (
                "canonical_database.dividends"
                if ex_dividends is not None
                else "canonical_database.dividends.unavailable"
            )
            record_decision_safely(
                data_dir, as_of_date, candidates, weights, current_prices,
                decision_watchlist, ranked, blocked, scope=decision_scope,
                ex_dividends=ex_dividends,
                dividend_source=dividend_source,
                enable_13f_corroboration=decision_13f,
            )
    except typer.Exit:
        raise
    except Exception as exc:
        _cli_exit(1, f"Error: setup ranking failed: {exc}")
    finally:
        db.close()

    print("=== Ranked setups ===")
    print(ranked.to_string(index=False) if not ranked.empty else "None.")
    print("\n=== Blocked ===")
    print(blocked.to_string(index=False) if not blocked.empty else "None.")
    _cli_exit(0)


@app.command()
def fetch_13f(
    ctx: typer.Context,
    watchlist: str = typer.Option(
        "VST:VISTRA",
        help="Comma-separated TICKER:keyword pairs scoping 13F name matching",
    ),
    all_increases: bool = typer.Option(
        False,
        "--all-increases",
        help="Fetch and save all discovered 13F position increases",
    ),
    data_dir: str = typer.Option(
        "data", help="Data directory for the canonical database"
    ),
):
    """Fetch 13F-HR quarter-over-quarter position increases for watchlist managers.

    Rows persist in the canonical DuckDB with source='13f' and subtype
    INFERRED_POSITION_INCREASE (13F shows positions, not trades).
    """
    from analyzer.form13f import ThirteenFError, ThirteenFSource

    parsed: dict[str, set[str]] = {}
    for item in watchlist.split(","):
        if ":" not in item:
            _cli_exit(
                1,
                f"Error: --watchlist items must be TICKER:keyword, got {item!r}",
            )
        symbol, keyword = item.split(":", 1)
        if not symbol.strip() or not keyword.strip():
            _cli_exit(
                1,
                f"Error: --watchlist items must be TICKER:keyword, got {item!r}",
            )
        parsed.setdefault(symbol.strip().upper(), set()).add(keyword.strip())

    ingestion_generation = _new_ingestion_generation()
    src = ThirteenFSource(
        watchlist=parsed,
        data_dir=data_dir,
        read_only=False,
        ingestion_generation=ingestion_generation,
    )
    try:
        try:
            if all_increases:
                if not hasattr(src, "fetch_all_increases") or not hasattr(
                    src, "save_increases"
                ):
                    _cli_exit(
                        1,
                        "Error: 13F increase discovery is unavailable; "
                        "fetch_all_increases/save_increases is not implemented",
                    )
                count = src.save_increases(src.fetch_all_increases())
            else:
                count = src.fetch_and_save_all()
        except ThirteenFError as exc:
            _cli_exit(1, f"Error: {exc}")
        print(f"Saved {count} new 13F position-increase rows ({len(parsed)} tickers)")
    finally:
        src.close()

    _cli_exit(0)


@app.command()
def fetch_capitol(
    ctx: typer.Context,
    politician: str | None = typer.Option(
        None, help="Fetch reconciliation records for one politician"
    ),
    all: bool = typer.Option(False, "--all", help="Fetch all reconciliation records"),
    chamber: str | None = typer.Option(None, help="Filter by chamber (house/senate)"),
    start: str | None = typer.Option(None, help="Start date filter (YYYY-MM-DD)"),
    end: str | None = typer.Option(None, help="End date filter (YYYY-MM-DD)"),
    output: Path = typer.Option(..., "--output", help="New reconciliation manifest"),
    generation: str = typer.Option(
        ..., "--generation", help="Non-empty ingestion run generation"
    ),
    data_dir: str = typer.Option("data", help="Data directory (never written)"),
):
    """Fetch a Capitol Trades reconciliation artifact; never save canonical rows."""
    from analyzer.capitol_trades import CapitolTradesError, CapitolTradesSource

    if bool(politician) == all:
        _cli_exit(1, "Error: specify exactly one of --politician NAME or --all")

    start_date, end_date = _parse_cli_date_range(start or None, end or None)

    try:
        capitol = CapitolTradesSource(
            data_dir=data_dir, read_only=True, generation=generation
        )
        try:
            if politician:
                df = capitol.fetch_trades(politician, start_date, end_date)
            else:
                df = capitol.fetch_all_trades(start_date, end_date, chamber)
            capitol.write_reconciliation_artifact(output)
        finally:
            capitol.close()
    except CapitolTradesError as exc:
        _cli_exit(1, f"Error: {exc}")

    print(f"Wrote {len(df)} reconciliation records to {output}")
    print("No canonical transactions were saved.")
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
        ranked = rank_oldtool_tickers(
            purchases, track, as_of=decision, variant=variant,
            return_basis=ReturnBasis.LEGACY_DISCLOSURE_ON_OR_AFTER, return_horizon_days=90,
            score_origin="ticker_history", score_filter=ScoreFilter.POSITIVE_ONLY,
            top_n=min(top, 20),
        )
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
    print(f"as of: {decision.date()}; rule: {variant.value}; positive raw scores only; legacy top-20 cap")
    print("Training return: first close on or after disclosure, not Q1 or strictly-after-disclosure Q2.")
    print("Port adaptations: Bioguide identity and current purchase eligibility; July original had no positive filter.")
    print(json.dumps(metadata, default=str))
    if ranked.empty:
        print("No positive-scoring ticker has at least three qualifying distinct buyers.")
        return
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
    Legacy rules require three distinct buyers in a 28-day disclosure window.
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
    if not hyper["between_member_variance_detected"]:
        print("tau^2 == 0: members cannot be told apart, every edge is 0; no ranking printed")
        return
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
