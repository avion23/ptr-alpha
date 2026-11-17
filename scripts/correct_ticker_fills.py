"""Correct name-derived tickers the current fill model contradicts. Dry-run unless --apply.

Two kinds of name-derived ticker exist. Both are re-derived here from the
description with ``analyzer.ticker_fill_model`` (the model never learns from them):

1. ``transactions.ticker`` written by the retired substring backfill
   (``ticker_origin = 'resolved_asset_name'``). Audit 2026-11-17: 7 of 60 random
   rows wrong; 39 of 50 wrong where the model disagrees ('U.S. BANCORP' -> TBBK,
   bonds and futures given a stock ticker). Where the model does not return the
   same ticker the stored one is retracted: the old row goes to
   ``transaction_versions`` and the ticker becomes NULL, so the row is filled
   like any other untickered row by ``fill-tickers`` afterwards.

2. Overlay fills (``ticker_overlay``). Where the model resolves the description
   to a ticker and the filled ticker carries no name that matches the
   description (it is another company, not an earlier or later symbol of the
   same issuer), a newer overlay row with the model's ticker is appended; the
   canonical view reads the newest row. A wrong fill the model cannot replace
   (it abstains) cannot be withdrawn through the overlay; those rows are only
   listed in the report.

Run ``python -m analyzer.cli fill-tickers`` after ``--apply`` to fill the
retracted and the remaining untickered rows.

    python scripts/correct_ticker_fills.py --db-path <db> --sec-file <company_tickers.json> --report <out.json> [--apply] [--publish]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from analyzer.issuer_resolution import symbol_key
from analyzer.persistence.database import Database
from analyzer.persistence.ownership import resolve_read_path
from analyzer.row_history import accept_corrections
from analyzer.ticker_fill_model import load_filler

# What an untickered row of each source carries in ticker_origin.
_UNTICKERED_ORIGIN = {"gemini_ocr": "not_reported", "senate_efd": "missing", "house_pdf": None}
_IDENTITY = (
    "doc_id", "source", "chamber", "source_record_id", "source_row_id", "ingestion_generation",
    "artifact_sha256", "transaction_date", "asset_description", "raw_asset_description",
    "instrument_type",
)


def _model_ticker(filler, row) -> tuple[str | None, str]:
    day = pd.Timestamp(row.transaction_date).date() if pd.notna(row.transaction_date) else None
    text = lambda value: value if isinstance(value, str) else ""  # noqa: E731
    fill, outcome = filler.fill(
        text(row.asset_description), day, text(row.instrument_type), text(row.ticker_candidate) or None
    )
    return (fill.ticker, fill.method) if fill else (None, outcome)


def plan(conn, filler) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(retractions, overlay corrections, unconfirmed overlay fills)."""
    backfilled = conn.execute(
        "SELECT id, source, asset_description, transaction_date, instrument_type, "
        "ticker_candidate, ticker FROM transactions "
        "WHERE ticker_origin = 'resolved_asset_name' AND ticker IS NOT NULL ORDER BY id"
    ).df()
    model = [_model_ticker(filler, row) for row in backfilled.itertuples()]
    backfilled["model_ticker"] = [ticker for ticker, _ in model]
    backfilled["model_outcome"] = [outcome for _, outcome in model]
    same = [symbol_key(a) == symbol_key(b) for a, b in zip(backfilled["ticker"], backfilled["model_ticker"])]
    retractions = backfilled.loc[[not s for s in same]].copy()

    identity = ", ".join(f"c.{name}" for name in _IDENTITY)
    filled = conn.execute(
        f"SELECT c.id, {identity}, c.ticker_candidate, c.ticker FROM canonical_transactions c "
        "JOIN transactions t ON t.id = c.id "
        "WHERE t.ticker IS NULL AND c.ticker IS NOT NULL "
        "AND c.id IN (SELECT transaction_id FROM ticker_overlay) ORDER BY c.id"
    ).df()
    model = [_model_ticker(filler, row) for row in filled.itertuples()]
    filled["model_ticker"] = [ticker for ticker, _ in model]
    filled["model_outcome"] = [outcome for _, outcome in model]
    differs = [symbol_key(a) != symbol_key(b) for a, b in zip(filled["ticker"], filled["model_ticker"])]
    another_company = [
        not filler.directory.names(description or "", symbol_key(ticker))
        for description, ticker in zip(filled["asset_description"], filled["ticker"])
    ]
    resolved = filled["model_ticker"].notna().tolist()
    corrections = filled.loc[[d and a and r for d, a, r in zip(differs, another_company, resolved)]].copy()
    unconfirmed = filled.loc[[d and a and not r for d, a, r in zip(differs, another_company, resolved)]].copy()
    return retractions, corrections, unconfirmed


def apply(conn, retractions: pd.DataFrame, corrections: pd.DataFrame, provenance: dict) -> None:
    """One transaction: version and retract backfilled tickers, append overlay corrections."""
    conn.execute("BEGIN TRANSACTION")
    try:
        if len(retractions):
            ids = retractions[["id"]]  # noqa: F841  (read by DuckDB)
            conn.execute(
                "INSERT INTO transaction_versions BY NAME "
                "SELECT t.*, CURRENT_TIMESTAMP AS retired_at FROM transactions t "
                "WHERE t.id IN (SELECT id FROM ids) AND t.ticker_origin = 'resolved_asset_name'"
            )
            for source, origin in _UNTICKERED_ORIGIN.items():
                conn.execute(
                    "UPDATE transactions SET ticker = NULL, ticker_origin = ? "
                    "WHERE id IN (SELECT id FROM ids) AND source = ? "
                    "AND ticker_origin = 'resolved_asset_name'",
                    [origin, source],
                )
            accept_corrections(conn)
        if len(corrections):
            rows = corrections.assign(  # noqa: F841  (read by DuckDB)
                resolver_provenance=json.dumps(provenance, sort_keys=True, separators=(",", ":")),
                resolution_reason="correction:" + corrections["model_outcome"],
            )
            identity = ", ".join(_IDENTITY)
            conn.execute(
                f"INSERT INTO ticker_overlay (transaction_id, {identity}, ticker, "
                "resolver_provenance, resolution_reason, resolution_support, applied_at) "
                f"SELECT id, {identity}, model_ticker, CAST(resolver_provenance AS JSON), "
                "resolution_reason, 0, CURRENT_TIMESTAMP FROM rows"
            )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=Path("data/congress.duckdb"))
    parser.add_argument("--sec-file", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--publish", action="store_true", help="publish one reader snapshot after --apply")
    args = parser.parse_args()
    if args.report.exists():
        raise SystemExit(f"report already exists: {args.report}")

    # The model reads prices and stated tickers through its own read-only connection,
    # so it is built before the writer opens the file.
    filler, provenance = load_filler(
        args.db_path if args.apply else resolve_read_path(args.db_path), args.sec_file
    )
    db = Database(args.db_path if args.apply else resolve_read_path(args.db_path), read_only=not args.apply)
    try:
        with db.canonical_as_of(date.today()):
            retractions, corrections, unconfirmed = plan(db.conn, filler)
            if args.apply:
                apply(db.conn, retractions, corrections, provenance)
        summary = {
            "backfilled_tickers_retracted": len(retractions),
            "retracted_model_resolves_otherwise": int(retractions["model_ticker"].notna().sum()),
            "retracted_by_model_outcome": retractions["model_outcome"].value_counts().to_dict(),
            "overlay_fills_corrected": len(corrections),
            "overlay_fills_unconfirmed_not_changed": len(unconfirmed),
            "applied": args.apply,
        }
        if args.apply and args.publish:
            summary["snapshot"] = db.publish_snapshot()
    finally:
        db.close()
    columns = ["id", "asset_description", "transaction_date", "ticker", "model_ticker", "model_outcome"]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "resolver": provenance, "summary": summary,
        "retractions": json.loads(retractions[columns].to_json(orient="records", date_format="iso")),
        "corrections": json.loads(corrections[columns].to_json(orient="records", date_format="iso")),
        "unconfirmed": json.loads(unconfirmed[columns].to_json(orient="records", date_format="iso")),
    }, indent=1, default=str) + "\n")
    print(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
