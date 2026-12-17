"""An explicit re-read replaces a filing's canonical rows; nothing else ever does."""
from pathlib import Path

from analyzer.ocr import coordinator, reread, workers
from analyzer.ocr.contracts import ExtractionLane, ExtractionOutcome, ResultBundle

from .test_row_admission import BAD, CANON, bundle, env, publish, register, row  # noqa: F401

OLD = [row(asset="Apple Inc. (AAPL)", date="01/15/25"), row(asset="Microsoft (MSFT)", date="01/16/25")]
NEW = [row(asset="Apple Inc. (AAPL)", date="01/14/25", type="Sale"), row(asset="Microsoft (MSFT)", date="01/16/25"),
       row(asset="Tesla (TSLA)", date="01/17/25")]
ROWS = ("SELECT source_row_id, asset_description, transaction_date, transaction_type "
        "FROM canonical_transactions WHERE doc_id=? ORDER BY source_row_id")


def canonical_document(db, root, doc_id="canon"):
    first = register(db, root, doc_id, ExtractionLane.GLM)
    assert coordinator._ingest(db, bundle(first, OLD), publish(bundle(first, OLD), root), root, None) == "accepted"
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=(SELECT COUNT(DISTINCT doc_id) FROM house_generation_metadata), "
                    "ptr_count=(SELECT COUNT(DISTINCT doc_id) FROM house_generation_metadata)")


def fresh_read(db, root, result_rows, doc_id="canon", outcome=ExtractionOutcome.CANDIDATE, lane=ExtractionLane.GEMINI):
    work = register(db, root, doc_id, lane, new_document=False)
    result = bundle(work, result_rows or [row()])
    if outcome is not ExtractionOutcome.CANDIDATE:
        result = ResultBundle(work, outcome, [], None, result.evidence)
    receipt, predecessor = coordinator._register_receipt(db, result, publish(result, root))
    return result, receipt, predecessor


def test_a_fresh_read_that_admits_rows_replaces_the_canonical_rows_and_archives_the_old_ones(env):
    db, root = env
    canonical_document(db, root)
    before = db.conn.execute(ROWS, ["canon"]).fetchall()
    result, receipt, predecessor = fresh_read(db, root, NEW)
    assert coordinator._ingest_registered(db, result, receipt, predecessor, root, None, replace=True) == "accepted"
    after = db.conn.execute(ROWS, ["canon"]).fetchall()
    assert [r[1] for r in after] == ["Apple Inc. (AAPL)", "Microsoft (MSFT)", "Tesla (TSLA)"]
    assert str(after[0][2]) == "2025-01-14" and after[0][3] == "Sale"
    archived = {tuple(r) for r in db.conn.execute(
        "SELECT source_row_id, asset_description, transaction_date, transaction_type "
        "FROM transaction_versions WHERE doc_id='canon'").fetchall()}
    assert set(map(tuple, before)) <= archived  # every old row is retained with its old values


def test_without_replace_a_fresh_read_never_changes_canonical_rows(env):
    db, root = env
    canonical_document(db, root)
    before = db.conn.execute(ROWS, ["canon"]).fetchall()
    result, receipt, predecessor = fresh_read(db, root, NEW)
    assert coordinator._ingest_registered(db, result, receipt, predecessor, root, None) == "needs_review"
    assert db.conn.execute(ROWS, ["canon"]).fetchall() == before


def test_a_read_that_admits_no_row_leaves_the_canonical_rows(env):
    db, root = env
    canonical_document(db, root)
    before = db.conn.execute(ROWS, ["canon"]).fetchall()
    result, receipt, predecessor = fresh_read(db, root, [BAD])
    state = coordinator._ingest_registered(db, result, receipt, predecessor, root, None, replace=True)
    assert state == "needs_review"
    assert db.conn.execute(ROWS, ["canon"]).fetchall() == before


def test_an_empty_read_supersedes_canonical_rows_only_when_replacing(env):
    import json

    db, root = env
    canonical_document(db, root)
    before = db.conn.execute(ROWS, ["canon"]).fetchall()
    result, receipt, predecessor = fresh_read(db, root, [], outcome=ExtractionOutcome.VERIFIED_EMPTY)
    assert coordinator._ingest_registered(db, result, receipt, predecessor, root, None, replace=False) == "needs_review"
    assert db.conn.execute(ROWS, ["canon"]).fetchall() == before
    # Explicit replacement (replace=True) lets verified_empty supersede stale canonical rows and archive them.
    db.work.requeue(result.work.task_id)
    result2, receipt2, predecessor2 = fresh_read(db, root, [], outcome=ExtractionOutcome.VERIFIED_EMPTY, lane=ExtractionLane.GEMINI)
    state = coordinator._ingest_registered(db, result2, receipt2, predecessor2, root, None, replace=True)
    assert state == "verified_empty"
    assert db.conn.execute(ROWS, ["canon"]).fetchall() == []
    archived = {tuple(r) for r in db.conn.execute(
        "SELECT source_row_id, asset_description, transaction_date, transaction_type "
        "FROM transaction_versions WHERE doc_id='canon'").fetchall()}
    assert set(map(tuple, before)) <= archived
    detail = json.loads(db.conn.execute(
        "SELECT detail FROM extraction_results WHERE result_id=?", [receipt2["result_id"]]
    ).fetchone()[0])
    assert detail["supersedes_stored_row_reads"]["superseded_canonical"] is True


def test_reread_batch_reads_each_named_filing_once_and_replaces_its_rows(env, monkeypatch):
    db, root = env
    canonical_document(db, root)
    calls = []

    def extract(work, spool):
        calls.append(work.doc_id)
        return str(publish(bundle(work, NEW), Path(spool).parent))

    monkeypatch.setattr(workers, "extract_document", extract)
    report = reread.reread_batch(db, root, ["canon"], workers=1, log=lambda _: None)
    assert report["outcomes"] == {"canon": "accepted"} and not report["stopped"] and calls == ["canon"]
    assert len(db.conn.execute(ROWS, ["canon"]).fetchall()) == 3
    # The same recipe already re-read this filing: running again reads nothing.
    again = reread.reread_batch(db, root, ["canon"], workers=1, log=lambda _: None)
    assert again["outcomes"] == {"canon": "skipped"} and calls == ["canon"]


def test_a_normal_run_decodes_no_stored_result_of_a_resolved_filing(env, monkeypatch):
    """Cost of a run must not grow with the ~20k stored results: finished ones that cannot change a row are not loaded."""
    db, root = env
    canonical_document(db, root)
    loaded = []
    real = workers.load_result
    monkeypatch.setattr(workers, "load_result", lambda path: loaded.append(path) or real(path))
    monkeypatch.setattr(workers, "extract_document", lambda *a, **k: (_ for _ in ()).throw(AssertionError("dispatched")))
    coordinator.run_pipeline(root, [2025], database=db, gemini_workers=1)
    assert loaded == []


def test_year_scoped_status_counts_only_that_years_work(env):
    db, root = env
    canonical_document(db, root)
    before = coordinator.pipeline_status(root, years=[2025], database=db)["work"]
    db.conn.execute("""INSERT INTO extraction_work (task_id, envelope, lane, status)
        VALUES ('foreign', '{"archive_year":2024,"generation_id":"h","doc_id":"x"}', 'glm', 'pending')""")
    scoped = coordinator.pipeline_status(root, years=[2025], database=db)["work"]
    assert scoped == before and "pending" not in scoped["by_state"]


def test_reread_batch_resets_stopped_when_inflight_read_succeeds(env, monkeypatch):
    """A burst of 3 failures pauses dispatch, but an intervening in-flight success resets the streak."""
    import threading

    db, root = env
    docs = [f"d{i}" for i in range(5)]
    for doc_id in docs:
        canonical_document(db, root, doc_id)

    monkeypatch.setattr(reread, "RETRY_PAUSE_SECONDS", 0.05)
    attempts: dict[str, int] = {}
    attempts_lock = threading.Lock()
    saw_stopped = threading.Event()

    def log(msg: str) -> None:
        if "-> retry_wait" in msg:
            saw_stopped.set()

    def extract(work, spool):
        with attempts_lock:
            attempt = attempts.get(work.doc_id, 0) + 1
            attempts[work.doc_id] = attempt
        if attempt == 1 and work.doc_id in {"d0", "d1", "d2", "d4"}:
            res = ResultBundle(
                work,
                ExtractionOutcome.RETRY_WAIT,
                [],
                None,
                {"page_count": 1, "page_outcomes": [{"page_number": 1, "outcome": "unknown"}],
                 "failure_kind": "rate_limited"},
                "rate_limited: burst",
                retry_after=0.01,
            )
            return str(publish(res, Path(spool).parent))
        if work.doc_id == "d3":
            assert saw_stopped.wait(timeout=30), "never observed stopped state"
        return str(publish(bundle(work, NEW), Path(spool).parent))

    monkeypatch.setattr(workers, "extract_document", extract)
    report = reread.reread_batch(db, root, docs, workers=4, log=log)
    assert saw_stopped.is_set()
    assert not report["stopped"]
    assert report["outcomes"]["d3"] == "accepted"
    assert report["unread"] == []
    # Requeued siblings from before the pause were dispatched and accepted after d3 cleared stopped.
    assert sum(state == "accepted" for state in report["outcomes"].values()) >= 3


def test_reread_run_keeps_retry_wait_in_remaining(tmp_path, monkeypatch):
    """In-flight retry_wait siblings stay in remaining for the next batch; terminal states are dropped."""
    import scripts.reread_run as reread_run
    from analyzer.persistence.database import Database

    docs_file = tmp_path / "docs.txt"
    docs_file.write_text("d_acc\nd_empty\nd_rev\nd_retry\n")
    log_path = tmp_path / "progress.log"

    db_path = tmp_path / "congress.duckdb"
    with Database(db_path) as db:
        db.publish_snapshot()

    calls = []

    def fake_reread_batch(db, data_dir, doc_ids, *, workers, log):
        calls.append(list(doc_ids))
        if len(calls) == 1:
            return {
                "outcomes": {
                    "d_acc": "accepted",
                    "d_empty": "verified_empty",
                    "d_rev": "needs_review",
                    "d_retry": "retry_wait",
                },
                "stopped": True,
                "unread": [],
            }
        return {
            "outcomes": {"d_retry": "accepted"},
            "stopped": False,
            "unread": [],
        }

    monkeypatch.setattr(reread_run, "reread_batch", fake_reread_batch)
    monkeypatch.setattr(
        reread_run,
        "fill_batch_tickers",
        lambda db, data_dir, doc_ids, manifest, sec_file: {"considered": len(doc_ids), "applied": 0, "stale": 0, "conflict": 0},
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "reread_run.py",
            str(tmp_path),
            str(docs_file),
            "--log",
            str(log_path),
            "--batch",
            "10",
            "--pause-seconds",
            "0",
            "--wait-seconds",
            "0",
        ],
    )
    assert reread_run.main() == 0
    assert calls == [["d_acc", "d_empty", "d_rev", "d_retry"], ["d_retry"]]
