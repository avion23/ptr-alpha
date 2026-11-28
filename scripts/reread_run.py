"""Re-read named scanned House filings with the Z.AI vision lane and replace their canonical rows.

Usage:
    python scripts/reread_run.py DATA_DIR DOC_IDS_FILE --log PROGRESS_LOG [--batch 40] [--workers 6]
                                 [--stats-csv PATH] [--wait-seconds 600]

DOC_IDS_FILE lists one doc id per line, in the order to read. Provider settings come from
~/.config/ptr-backlog/env (sourced by the caller); nothing about them is printed.

Per batch: take the writer lock, re-read the batch's filings (analyzer.ocr.reread), publish one
snapshot, release the lock. A batch that stops on three failed reads in a row waits and resumes with
the filings it did not finish. A held writer lock is waited on, never overridden.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzer.ocr.reread import reread_batch  # noqa: E402
from analyzer.persistence.database import Database  # noqa: E402
from analyzer.persistence.ownership import OwnershipError  # noqa: E402


TERMINAL_OUTCOMES = frozenset({"accepted", "verified_empty", "needs_review", "blocked", "skipped"})


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_counts(db: Database, doc_ids: list[str]) -> dict[str, int]:
    rows = db.conn.execute("""SELECT doc_id, COUNT(*) FROM canonical_transactions
        WHERE doc_id IN (SELECT UNNEST(?)) GROUP BY doc_id""", [doc_ids]).fetchall()
    return {doc: n for doc, n in rows}


def ticker_coverage(db: Database, doc_ids: list[str]) -> tuple[int, int]:
    """(canonical rows, rows with a ticker) of these filings."""
    return db.conn.execute("""SELECT COUNT(*), COUNT(ticker) FROM canonical_transactions
        WHERE doc_id IN (SELECT UNNEST(?))""", [doc_ids]).fetchone()


def fill_batch_tickers(db: Database, data_dir: Path, doc_ids: list[str], manifest: Path, sec_file: Path) -> dict:
    """The `fill-tickers` code path (cli.fill_tickers), restricted to this batch's filings.

    Re-read rows carry no fill (fills are bound to the old row contents); they must not be
    published without tickers. Runs inside the batch's writer session, before its snapshot."""
    from analyzer.persistence.ownership import resolve_read_path
    from analyzer.ticker_fill_model import load_filler

    today = datetime.now().date()
    filler, provenance = load_filler(resolve_read_path(data_dir / "congress.duckdb"), sec_file)
    with db.canonical_as_of(today):
        cursor = db.conn.execute("""
            SELECT id, doc_id, source, chamber, source_record_id, source_row_id,
                   ingestion_generation, artifact_sha256, transaction_date,
                   asset_description, raw_asset_description, instrument_type, ticker_candidate
            FROM canonical_transactions
            WHERE ticker IS NULL AND source IN ('house_pdf', 'gemini_ocr', 'senate_efd')
              AND doc_id IN (SELECT UNNEST(?)) ORDER BY id""", [doc_ids])
        columns = [column[0] for column in cursor.description]
        rows = [dict(zip(columns, values)) for values in cursor.fetchall()]
    fills = []
    for row in rows:
        candidate = row.pop("ticker_candidate")
        fill, _ = filler.fill(row["asset_description"] or "", row["transaction_date"],
                              row["instrument_type"] or "", candidate)
        if fill is not None:
            fills.append({**row, "transaction_date": row["transaction_date"].isoformat() if row["transaction_date"] else None,
                          "ticker": fill.ticker, "resolution_reason": fill.method, "resolution_support": fill.support})
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as output:
        json.dump({"resolver": provenance, "fills": fills}, output, indent=2)
    counts = db.apply_ticker_fills(manifest, as_of=today)
    if counts["stale"] or counts["conflict"]:
        raise RuntimeError(f"ticker fill rejected: {counts}; manifest {manifest}")
    return {"considered": len(rows), **counts}


def task_details(db: Database, doc_ids: list[str]) -> dict[str, tuple[str, str]]:
    """Latest GLM task state and detail per doc."""
    rows = db.conn.execute("""SELECT json_extract_string(envelope, '$.doc_id'), status, COALESCE(detail, '')
        FROM extraction_work WHERE lane = 'glm' AND json_extract_string(envelope, '$.doc_id') IN (SELECT UNNEST(?))
        ORDER BY updated_at""", [doc_ids]).fetchall()
    return {doc: (status, detail) for doc, status, detail in rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("docs_file")
    ap.add_argument("--log", required=True)
    ap.add_argument("--stats-csv")
    ap.add_argument("--sec-file", help="SEC company_tickers.json (default DATA_DIR/ticker_cache/company_tickers.json)")
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wait-seconds", type=float, default=600.0)
    ap.add_argument("--pause-seconds", type=float, default=60.0, help="writer lock stays free this long between batches")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    sec_file = Path(args.sec_file) if args.sec_file else data_dir / "ticker_cache" / "company_tickers.json"
    docs = [line.strip() for line in Path(args.docs_file).read_text().split() if line.strip()]
    log_file = open(args.log, "a", buffering=1)

    def log(message: str) -> None:
        line = f"{now()} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")

    manifests = Path(args.log).parent / "ticker-fill-manifests"
    stats_file = open(args.stats_csv, "a", newline="") if args.stats_csv else None
    stats = csv.writer(stats_file) if stats_file else None
    for start in range(0, len(docs), args.batch):
        batch = docs[start:start + args.batch]
        remaining = list(batch)
        before: dict[str, int] = {}
        while remaining:
            try:
                db = Database(data_dir / "congress.duckdb")
            except OwnershipError:
                log("writer lock held elsewhere; waiting 60s")
                time.sleep(60)
                continue
            with db:
                if not before:
                    before = canonical_counts(db, batch)
                session_docs = list(remaining)
                cov_before = ticker_coverage(db, session_docs)
                log(f"batch {start // args.batch + 1}: reading {len(remaining)} filings")
                report = reread_batch(db, data_dir, remaining, workers=args.workers, log=log)
                finished = {
                    doc_id for doc_id, state in report["outcomes"].items()
                    if state in TERMINAL_OUTCOMES
                }
                after = canonical_counts(db, batch)
                details = task_details(db, batch)
                cov_reread = ticker_coverage(db, session_docs)
                fill = (
                    fill_batch_tickers(db, data_dir, sorted(finished), manifests / f"fill-{now().replace(':', '')}.json", sec_file)
                    if finished
                    else {"considered": 0, "applied": 0, "stale": 0, "conflict": 0}
                )
                cov_after = ticker_coverage(db, session_docs)
                snapshot = db.publish_snapshot()
            remaining = [d for d in remaining if d not in finished]
            states: dict[str, int] = {}
            for state in report["outcomes"].values():
                states[state] = states.get(state, 0) + 1
            log(f"batch {start // args.batch + 1} snapshot {snapshot.get('version', snapshot)} outcomes {json.dumps(states, sort_keys=True)}"
                f" rows_before {sum(before.get(d, 0) for d in finished)} rows_after {sum(after.get(d, 0) for d in finished)}"
                f" stopped {report['stopped']} unread {len(remaining)}")
            log(f"batch {start // args.batch + 1} ticker coverage (rows with ticker/rows) of the filings read in this session: "
                f"before {cov_before[1]}/{cov_before[0]} (batch start), after re-read {cov_reread[1]}/{cov_reread[0]}, "
                f"after fill {cov_after[1]}/{cov_after[0]}; fill {json.dumps(fill, sort_keys=True)}")
            if stats:
                for doc in sorted(finished):
                    status, detail = details.get(doc, ("", ""))
                    stats.writerow([doc, report["outcomes"][doc], before.get(doc, 0), after.get(doc, 0), status, detail[:300]])
                stats_file.flush()
            time.sleep(args.pause_seconds)  # a waiting writer can take the lock here
            retry_waiting = [d for d in remaining if report["outcomes"].get(d) == "retry_wait"]
            if report["stopped"] and remaining:
                log(f"lane stopped on consecutive failures; waiting {args.wait_seconds:.0f}s, then resuming")
                time.sleep(args.wait_seconds)
            elif retry_waiting:
                log(f"{len(retry_waiting)} filings in retry_wait; resuming next session")
            elif remaining:
                # Filings left without an outcome in a run that did not stop: do not loop forever.
                log(f"{len(remaining)} filings had no outcome; moving on: {remaining[:5]}")
                break
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
