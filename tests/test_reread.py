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
    first = register(db, root, doc_id)
    assert coordinator._ingest(db, bundle(first, OLD), publish(bundle(first, OLD), root), root, None) == "accepted"
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=(SELECT COUNT(DISTINCT doc_id) FROM house_generation_metadata), "
                    "ptr_count=(SELECT COUNT(DISTINCT doc_id) FROM house_generation_metadata)")


def fresh_read(db, root, result_rows, doc_id="canon", outcome=ExtractionOutcome.CANDIDATE):
    work = register(db, root, doc_id, ExtractionLane.GLM, new_document=False)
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


def test_an_empty_read_never_deletes_canonical_rows_even_when_replacing(env):
    db, root = env
    canonical_document(db, root)
    before = db.conn.execute(ROWS, ["canon"]).fetchall()
    result, receipt, predecessor = fresh_read(db, root, [], outcome=ExtractionOutcome.VERIFIED_EMPTY)
    state = coordinator._ingest_registered(db, result, receipt, predecessor, root, None, replace=True)
    assert state == "needs_review"
    assert db.conn.execute(ROWS, ["canon"]).fetchall() == before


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
