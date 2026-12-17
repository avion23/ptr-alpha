"""Explicit re-read of named scanned filings by a vision lane (Gemini or Z.AI).

A normal pipeline run never changes the rows of a filing that already has
canonical rows. This module is the one path that does, and only when a script
names the filings (``scripts/reread_run.py``). Each filing is read once; the read
goes through the same row-level admission as any other transcription; when it
admits at least one row, the filing's canonical OCR rows become the new rows and
the old rows are archived to ``transaction_versions`` (history and as-of reads
keep them). A read that admits nothing, fails, or reports no transactions leaves
the existing rows untouched.

The caller owns the database connection (one writer). Provider threads receive
only immutable work envelopes.
"""
from __future__ import annotations

import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable

from analyzer.ocr.contracts import ExtractionLane, FailureKind
from analyzer.persistence.database import Database

RETRY_PAUSE_SECONDS = 30.0
LEASE_SECONDS = 3600


def reread_batch(
    db: Database, data_dir: str | Path, doc_ids: list[str], *, workers: int = 6,
    lane: ExtractionLane = ExtractionLane.GEMINI,
    log: Callable[[str], None] = print,
) -> dict:
    """Re-read ``doc_ids`` once each; return per-filing outcomes.

    ``outcomes[doc_id]`` is the final task state (``accepted``, ``needs_review``,
    ``retry_wait``, ``skipped``) and ``stopped`` is true when three failed reads in a
    row ended the run early (filings not yet read have no outcome).
    """
    from analyzer.ocr.coordinator import (
        MAX_RETRY_ATTEMPTS_PER_RUN as MAX_ATTEMPTS_PER_RUN, _envelope, _failure_streak, _ingest_registered,
        _register_receipt, _scope,
    )
    from analyzer.ocr.workers import extract_document, extraction_recipe, load_result

    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not isinstance(lane, ExtractionLane) or lane not in (ExtractionLane.GEMINI, ExtractionLane.GLM):
        raise ValueError(f"unsupported reread lane: {lane!r}")
    base = Path(data_dir).resolve()
    spool = base / "pipeline"
    recipe = extraction_recipe(lane)
    scope = _scope(db, None, sorted(set(doc_ids)))
    outcomes: dict[str, str] = {}
    queue: deque[tuple[str, float]] = deque()  # (task_id, not before monotonic time)
    tasks: dict[str, dict] = {}
    for item in scope:
        work = _envelope(item, base, lane, recipe)
        db.work.register(work, priority=0)
        status = db.conn.execute("SELECT status FROM extraction_work WHERE task_id = ?",
                                 [work.task_id]).fetchone()[0]
        if status == "accepted":
            outcomes[work.doc_id] = "skipped"  # already re-read under this recipe
            continue
        if status == "running":
            # Only one writer exists: a running task is a dead earlier run's.
            db.conn.execute("UPDATE extraction_work SET status = 'pending', lease_until = NULL "
                            "WHERE task_id = ?", [work.task_id])
        else:
            db.work.requeue(work.task_id)
        tasks[work.task_id] = {"doc_id": work.doc_id, "attempts": 0}
        queue.append((work.task_id, 0.0))

    streak = 0
    stopped = False
    running = {}
    with ThreadPoolExecutor(workers, thread_name_prefix="reread") as pool:
        while queue or running:
            now = time.monotonic()
            while queue and len(running) < workers and not stopped:
                task_id, not_before = queue[0]
                if not_before > now:
                    break
                queue.popleft()
                work = db.work.claim(task_id, lease_seconds=LEASE_SECONDS)
                tasks[task_id]["attempts"] += 1
                running[pool.submit(extract_document, work, str(spool))] = work
            if not running:
                if stopped or not queue:
                    break
                time.sleep(max(0.0, min(queue[0][1] - time.monotonic(), RETRY_PAUSE_SECONDS)))
                continue
            done, _ = wait(running, timeout=5.0, return_when=FIRST_COMPLETED)
            for future in done:
                work = running.pop(future)
                path = future.result()
                result = load_result(path)
                if result.work != work:
                    raise ValueError("worker returned a different work identity")
                info = tasks[work.task_id]
                streak = _failure_streak(work.lane, result.outcome, streak)
                stopped = streak >= MAX_ATTEMPTS_PER_RUN
                receipt, predecessor = _register_receipt(db, result, Path(path))
                last_attempt = info["attempts"] >= MAX_ATTEMPTS_PER_RUN
                state = _ingest_registered(db, result, receipt, predecessor, base, None,
                                           None, retry_exhausted=last_attempt, replace=True)
                failure = result.evidence.get("failure_kind")
                retryable = (state == "retry_wait"
                             or (state == "needs_review"
                                 and failure in (FailureKind.PARSE_ERROR.value, FailureKind.UNEXPECTED.value)))
                if retryable and not last_attempt and not stopped:
                    db.work.requeue(work.task_id)
                    queue.append((work.task_id, time.monotonic() + RETRY_PAUSE_SECONDS))
                    log(f"{work.doc_id} attempt {info['attempts']} {state} ({failure}); will retry")
                    continue
                outcomes[work.doc_id] = state
                log(f"{work.doc_id} attempt {info['attempts']} -> {state}")
    return {"outcomes": outcomes, "stopped": stopped,
            "unread": sorted(tasks[t]["doc_id"] for t, _ in queue)}
