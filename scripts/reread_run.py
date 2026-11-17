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


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_counts(db: Database, doc_ids: list[str]) -> dict[str, int]:
    rows = db.conn.execute("""SELECT doc_id, COUNT(*) FROM canonical_transactions
        WHERE doc_id IN (SELECT UNNEST(?)) GROUP BY doc_id""", [doc_ids]).fetchall()
    return {doc: n for doc, n in rows}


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
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--wait-seconds", type=float, default=600.0)
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    docs = [line.strip() for line in Path(args.docs_file).read_text().split() if line.strip()]
    log_file = open(args.log, "a", buffering=1)

    def log(message: str) -> None:
        line = f"{now()} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")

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
                log(f"batch {start // args.batch + 1}: reading {len(remaining)} filings")
                report = reread_batch(db, data_dir, remaining, workers=args.workers, log=log)
                finished = set(report["outcomes"])
                after = canonical_counts(db, batch)
                details = task_details(db, batch)
                snapshot = db.publish_snapshot()
            remaining = [d for d in remaining if d not in finished]
            states: dict[str, int] = {}
            for state in report["outcomes"].values():
                states[state] = states.get(state, 0) + 1
            log(f"batch {start // args.batch + 1} snapshot {snapshot.get('version', snapshot)} outcomes {json.dumps(states, sort_keys=True)}"
                f" rows_before {sum(before.get(d, 0) for d in finished)} rows_after {sum(after.get(d, 0) for d in finished)}"
                f" stopped {report['stopped']} unread {len(remaining)}")
            if stats:
                for doc in sorted(finished):
                    status, detail = details.get(doc, ("", ""))
                    stats.writerow([doc, report["outcomes"][doc], before.get(doc, 0), after.get(doc, 0), status, detail[:300]])
                stats_file.flush()
            if report["stopped"] and remaining:
                log(f"lane stopped on consecutive failures; waiting {args.wait_seconds:.0f}s, then resuming")
                time.sleep(args.wait_seconds)
            elif remaining:
                # Filings left without an outcome in a run that did not stop: do not loop forever.
                log(f"{len(remaining)} filings had no outcome; moving on: {remaining[:5]}")
                break
    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
