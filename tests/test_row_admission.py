"""Rows that pass the deterministic per-row validators are admitted without document review."""
import hashlib
import json
from pathlib import Path

import pytest

from analyzer.ocr import common, coordinator, workers
from analyzer.ocr.contracts import ExtractionLane, ExtractionOutcome, ResultBundle
from analyzer.ocr.ingestion import final_ocr_projection
from analyzer.ocr.normalization import normalize_candidate
from analyzer.persistence.database import Database

from .conftest import make_text_pdf


def row(**overrides):
    item = {"asset": "Apple Inc. (AAPL)", "type": "Purchase", "date": "01/15/25",
            "notif_date": "01/20/25", "amount_raw": "$12,345.67", "owner": "SP",
            "account": None, "instrument_type": "unknown", **overrides}
    item.setdefault("raw_cells", {name: item[name] for name in (
        "asset", "type", "date", "notif_date", "amount_raw", "owner")})
    return item


BAD = row(amount_raw="not an amount")


def output(rows):
    return "SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\n" + "\n".join("ROW: " + json.dumps(r) for r in rows)


def register(db, root, doc_id, lane=ExtractionLane.GEMINI, new_document=True):
    pdf = make_text_pdf(root / f"2025/pdfs/{doc_id}.pdf", [
        "HOUSE PERIODIC TRANSACTION REPORT", "Filer: Jane Doe", "Filed: 01/20/2025", f"Document {doc_id}"])
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if new_document:
        db.conn.execute("INSERT INTO house_generation_metadata (archive_year,generation_id,doc_id,first_name,last_name,filing_date,filing_type) VALUES (2025,'g',?,'Jane','Doe','2025-01-20','P')", [doc_id])
        db.conn.execute("INSERT INTO house_pdf_artifacts (archive_year,generation_id,doc_id,artifact_sha256) VALUES (2025,'g',?,?)", [doc_id, digest])
    work = coordinator._envelope({"archive_year": 2025, "generation_id": "g", "doc_id": doc_id, "artifact_sha256": digest,
                                  "first_name": "Jane", "last_name": "Doe", "filing_date": "2025-01-20"},
                                 root, lane, workers.extraction_recipe(lane))
    db.work.register(work)
    return db.work.claim(work.task_id)


def bundle(work, rows, **evidence):
    parsed = common.parse_gemini_output(output(rows), expected_page_count=1)
    return ResultBundle(work, ExtractionOutcome.CANDIDATE, parsed.transactions, output(rows), {
        "artifact_verified": True, "output_schema_version": 4, "page_count": 1,
        "page_outcomes": [{"page_number": 1, "outcome": "transactions"}], **evidence})


@pytest.fixture
def env(tmp_path):
    with Database(tmp_path / "congress.duckdb") as db:
        db.conn.execute("INSERT INTO house_archive_generations (archive_year,generation_id,metadata_count,ptr_count) VALUES (2025,'g',2,2)")
        yield db, tmp_path


def ingest(db, result, root):
    path = workers._publish(result, str(root / "pipeline" / "results"))
    return coordinator._ingest(db, result, Path(path), root, None)


def test_a_bad_row_never_blocks_its_siblings(env):
    db, root = env
    work = register(db, root, "d1")
    candidate = normalize_candidate(work, bundle(work, [row(), BAD, row(asset="Microsoft (MSFT)")]))
    assert candidate["status"] == "candidate"
    assert [r["source_occurrence"] for r in candidate["rows"]] == [1, 3]
    assert candidate["findings"] == {"invalid_amount": 1}
    assert candidate["raw_row_count"] == 3


def test_only_an_unusable_read_rejects_every_row(env):
    db, root = env
    work = register(db, root, "d1")
    candidate = normalize_candidate(work, bundle(work, [row(), row()], page_outcomes=[]))
    assert candidate["status"] == "needs_review" and candidate["document_findings"]


def test_a_row_without_source_cells_is_admitted_like_any_other(env):
    """The lean transport carries typed fields only; raw cells are optional evidence."""
    db, root = env
    work = register(db, root, "d1")
    unchecked = {key: value for key, value in row().items() if key != "raw_cells"}
    result = bundle(work, [row()])
    result = ResultBundle(work, result.outcome, [*result.rows, unchecked], result.raw_response, result.evidence)
    candidate = normalize_candidate(work, result)
    assert candidate["status"] == "candidate" and candidate["document_findings"] == {}
    assert [r["source_occurrence"] for r in candidate["rows"]] == [1, 2]
    assert candidate["findings"] == {}


def test_a_row_that_cannot_be_projected_drops_only_itself(env, monkeypatch):
    from analyzer.ocr import ingestion

    db, root = env
    work = register(db, root, "d1")
    real = ingestion.validate_ticker_provenance

    def reject_tesla(projected):
        if "Tesla" in projected["asset_description"]:
            raise ValueError("synthetic projection defect")
        real(projected)

    monkeypatch.setattr(ingestion, "validate_ticker_provenance", reject_tesla)
    assert ingest(db, bundle(work, [row(), row(asset="Tesla (TSLA)")]), root) == "accepted"
    assert db.conn.execute("SELECT source_row_id FROM transactions").fetchall() == [("d1:page:1:row:1",)]
    assert ingest(db, bundle(register(db, root, "d2"), [row(asset="Tesla (TSLA)")]), root) == "needs_review"
    detail, = db.conn.execute("SELECT detail FROM extraction_work WHERE status='needs_review'").fetchone()
    assert "no row passed validation (0 of 1)" in detail and "invalid_projection" in detail


def test_one_complete_read_without_rows_resolves_the_filing_as_empty(env):
    db, root = env
    work = register(db, root, "d1")
    empty = ResultBundle(work, ExtractionOutcome.CANDIDATE, [], "SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\nNO_TRANSACTIONS\n", {
        "artifact_verified": True, "output_schema_version": 4, "page_count": 1,
        "page_outcomes": [{"page_number": 1, "outcome": "unknown", "basis": "model_reported_no_transactions"}]})
    assert ingest(db, empty, root) == "verified_empty"
    assert db.conn.execute("SELECT status, transaction_count FROM pdf_parse_runs WHERE doc_id='d1'").fetchall() == [("no_txs", 0)]


def test_zero_admitted_rows_stay_needs_review_with_a_specific_reason(env):
    db, root = env
    work = register(db, root, "d1")
    assert ingest(db, bundle(work, [BAD, BAD]), root) == "needs_review"
    detail, = db.conn.execute("SELECT detail FROM extraction_work WHERE task_id=?", [work.task_id]).fetchone()
    assert "no row passed validation (0 of 2)" in detail and "invalid_amount" in detail
    assert db.conn.execute("SELECT COUNT(*) FROM transactions").fetchone() == (0,)


def test_source_row_id_is_the_original_position(env):
    db, root = env
    work = register(db, root, "d1")
    ids = []
    for rows in ([row(), row(asset="Microsoft (MSFT)"), row(asset="Tesla (TSLA)")],
                 [row(), BAD, row(asset="Tesla (TSLA)")]):
        candidate = normalize_candidate(work, bundle(work, rows))
        ids.append([r["source_row_id"] for r in final_ocr_projection(work, candidate["rows"])[1]])
    assert ids[0] == ["d1:page:1:row:1", "d1:page:1:row:2", "d1:page:1:row:3"]
    assert ids[1] == [ids[0][0], ids[0][2]]


def test_partial_admission_is_canonical_and_identifiable_without_review(env):
    db, root = env
    work = register(db, root, "d1")
    assert ingest(db, bundle(work, [row(), BAD, row(asset="Microsoft (MSFT)")]), root) == "accepted"
    version, raw, admitted = db.conn.execute(
        "SELECT parser_version, raw_row_count, transaction_count FROM pdf_parse_runs WHERE doc_id='d1'").fetchone()
    assert version.startswith("row-validated-v1:") and (raw, admitted) == (3, 2)
    assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions WHERE doc_id='d1'").fetchone() == (2,)
    detail, = db.conn.execute("SELECT detail FROM extraction_work WHERE task_id=?", [work.task_id]).fetchone()
    assert json.loads(detail)["document_review"] == "none"
    assert not (root / "pipeline" / "reviews").exists()


def test_replay_admits_stored_results_once_and_never_touches_canonical_documents(env, monkeypatch):
    db, root = env
    stored = register(db, root, "stored")
    canonical = register(db, root, "canon")
    assert ingest(db, bundle(canonical, [row(), row(asset="Microsoft (MSFT)")]), root) == "accepted"
    glm = register(db, root, "canon", ExtractionLane.GLM, new_document=False)
    # Refused historical results, as left by the retired review gate; the second is a smaller subset.
    for work, rows in ((stored, [row(), BAD]), (glm, [row()])):
        result = bundle(work, rows)
        path = workers._publish(result, str(root / "pipeline" / "results"))
        receipt, _ = coordinator._register_receipt(db, result, Path(path))
        db.work.finish(receipt, "needs_review", "GLM pixel audit required")
    before = db.conn.execute("SELECT * FROM canonical_transactions WHERE doc_id='canon' ORDER BY source_row_id").fetchall()
    snapshots = root / "congress.duckdb.snapshots"
    published = len(list(snapshots.glob("*.duckdb"))) if snapshots.exists() else 0
    dispatched = []
    monkeypatch.setattr(workers, "extract_document", lambda *a, **k: dispatched.append(a))

    def forbidden(*args, **kwargs):
        raise AssertionError("replay started a worker pool")

    monkeypatch.setattr(coordinator, "ProcessPoolExecutor", forbidden)
    monkeypatch.setattr(coordinator, "ThreadPoolExecutor", forbidden)
    summary = coordinator.run_pipeline(root, [2025], database=db, replay_only=True)
    assert summary["admitted_documents"] == 1 and not dispatched
    assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions WHERE doc_id='stored'").fetchone() == (1,)
    assert db.conn.execute("SELECT * FROM canonical_transactions WHERE doc_id='canon' ORDER BY source_row_id").fetchall() == before
    assert len(list(snapshots.glob("*.duckdb"))) == published + 1


def publish(result, root):
    return Path(workers._publish(result, str(root / "pipeline")))


def withdraw(db, work, root):
    """Append the needs_review decision a quarantine leaves on a task."""
    from dataclasses import replace

    result = bundle(work, [row()])
    receipt, _ = coordinator._register_receipt(db, result, publish(result, root))
    db.work.finish(receipt, "needs_review", "withdrawn")
    decision = replace(result, outcome=ExtractionOutcome.NEEDS_REVIEW, rows=[], detail="withdrawn")
    path = workers._publish(decision, str(root / "pipeline" / "admission-decisions"))
    db.work.append_admission_decision(receipt, decision, path, "needs_review", {"reason": "quarantine"})


def run_normal(db, root, monkeypatch):
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=(SELECT COUNT(DISTINCT doc_id) FROM house_generation_metadata), ptr_count=(SELECT COUNT(DISTINCT doc_id) FROM house_generation_metadata)")
    dispatched = []
    monkeypatch.setattr(workers, "extract_document", lambda *a, **k: dispatched.append(a))
    coordinator.run_pipeline(root, [2025], database=db, gemini_workers=1)
    assert not dispatched


CANON = "SELECT source_row_id, source FROM canonical_transactions WHERE doc_id=? ORDER BY 1"


def test_a_stored_result_with_fewer_rows_never_changes_a_canonical_document(env, monkeypatch):
    db, root = env
    first = register(db, root, "canon")
    assert ingest(db, bundle(first, [row(), row(asset="Microsoft (MSFT)")]), root) == "accepted"
    sibling = register(db, root, "canon", ExtractionLane.GLM, new_document=False)
    publish(bundle(sibling, [row(), BAD]), root)
    before = db.conn.execute(CANON, ["canon"]).fetchall()
    run_normal(db, root, monkeypatch)
    assert db.conn.execute(CANON, ["canon"]).fetchall() == before and len(before) == 2


def test_a_stored_verified_empty_result_never_deletes_a_canonical_documents_rows(env, monkeypatch):
    db, root = env
    first = register(db, root, "canon")
    assert ingest(db, bundle(first, [row(), row(asset="Microsoft (MSFT)")]), root) == "accepted"
    sibling = register(db, root, "canon", ExtractionLane.GLM, new_document=False)
    empty = ResultBundle(sibling, ExtractionOutcome.VERIFIED_EMPTY, [], None, {
        "artifact_verified": True, "output_schema_version": 4, "page_count": 1,
        "page_outcomes": [{"page_number": 1, "outcome": "verified_nontransaction"}]})
    publish(empty, root)
    before = db.conn.execute(CANON, ["canon"]).fetchall()
    run_normal(db, root, monkeypatch)
    assert db.conn.execute(CANON, ["canon"]).fetchall() == before and len(before) == 2


def test_a_stored_result_never_duplicates_a_canonical_house_pdf_document(env):
    import pandas as pd

    db, root = env
    work = register(db, root, "local")
    candidate = normalize_candidate(work, bundle(work, [row()]))
    local = {**final_ocr_projection(work, candidate["rows"])[1][0], "source": "house_pdf", "source_row_id": "local:r1"}
    db.upsert_transactions(pd.DataFrame([local]), source="house_pdf")
    db.parse_runs.upsert(doc_id="local", year=2025, parser_version="pdftotext", status="success",
                         engines_attempted="pdftotext", raw_row_count=1, transaction_count=1,
                         artifact_sha256=work.artifact_sha256, ingestion_generation="g")
    assert ingest(db, bundle(work, [row(), row(asset="Microsoft (MSFT)")]), root) == "needs_review"
    assert db.conn.execute(CANON, ["local"]).fetchall() == [("local:r1", "house_pdf")]


def test_an_earlier_withdrawn_decision_does_not_keep_a_later_valid_read_out(env):
    """A needs_review decision on one result is history, not a document verdict."""
    db, root = env
    first = register(db, root, "q")
    withdraw(db, first, root)
    sibling = register(db, root, "q", ExtractionLane.GLM, new_document=False)
    assert ingest(db, bundle(sibling, [row()]), root) == "accepted"
    assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions WHERE doc_id='q'").fetchone() == (1,)


def test_a_normal_run_publishes_one_snapshot_not_one_per_admitted_document(env, monkeypatch):
    db, root = env
    for doc in ("a", "b", "c"):
        publish(bundle(register(db, root, doc), [row()]), root)
    run_normal(db, root, monkeypatch)
    assert db.conn.execute("SELECT COUNT(DISTINCT doc_id) FROM canonical_transactions").fetchone() == (3,)
    assert len(list((root / "congress.duckdb.snapshots").glob("*.duckdb"))) <= 2


def test_normal_run_publishes_exactly_one_snapshot_for_the_batch(env, monkeypatch):
    db, root = env
    for doc in ("a", "b", "c"):
        publish(bundle(register(db, root, doc), [row()]), root)
    snapshots = root / "congress.duckdb.snapshots"
    before = len(list(snapshots.glob("*.duckdb"))) if snapshots.exists() else 0

    run_normal(db, root, monkeypatch)

    assert len(list(snapshots.glob("*.duckdb"))) - before == 1


def test_replay_admits_the_stored_result_with_the_most_admitted_rows(env):
    db, root = env
    glm = register(db, root, "d", ExtractionLane.GLM)
    gemini = register(db, root, "d", ExtractionLane.GEMINI, new_document=False)
    for work, rows in ((glm, [row(), row(asset="Microsoft (MSFT)")]), (gemini, [row()])):
        result = bundle(work, rows)
        receipt, _ = coordinator._register_receipt(db, result, publish(result, root))
        db.work.finish(receipt, "needs_review", "GLM pixel audit required")
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=1, ptr_count=1")
    db.conn.execute("UPDATE extraction_work SET updated_at = TIMESTAMP '2026-01-01' WHERE lane = 'glm'")
    db.conn.execute("UPDATE extraction_work SET updated_at = TIMESTAMP '2026-02-01' WHERE lane = 'gemini'")
    assert coordinator.run_pipeline(root, [2025], database=db, replay_only=True)["admitted_documents"] == 1
    assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions WHERE doc_id='d'").fetchone() == (2,)


def test_a_model_name_that_disagrees_with_the_index_is_recorded_not_a_reason_to_drop_rows(env):
    db, root = env
    work = register(db, root, "m")
    assert ingest(db, bundle(work, [row(), row(asset="Microsoft (MSFT)")], member="Jane Dooe"), root) == "accepted"
    assert db.conn.execute("SELECT DISTINCT member FROM canonical_transactions WHERE doc_id='m'").fetchall() == [("Jane Doe",)]
    detail, = db.conn.execute("SELECT detail FROM extraction_results WHERE task_id=? AND state='accepted'", [work.task_id]).fetchone()
    assert json.loads(detail)["member_disagreement"] == {"member_read": "Jane Dooe", "filing_index_member": "Jane Doe"}


def cell_findings(typed, cells):
    from analyzer.ocr.normalization import raw_cell_consistency_findings

    return [f["reason"] for f in raw_cell_consistency_findings({**row(**typed), "raw_cells": cells}, 1)]


@pytest.mark.parametrize("typed,cells", [
    ({"amount_raw": "$15,001-$50,000"}, {"Amount": "B ($15,001-$50,000)"}),
    ({"amount_raw": "$50,001-$100,000"}, {"Amount": {"C $50,001-$100,000": "X", "D $100,001-$250,000": ""}}),
    ({"amount_raw": "$100,001-$250,000"}, {"Amount": "X under $100,001-$250,000"}),
    ({"amount_raw": "$1,001-$15,000"}, {"Amount": "A ($1,001-$15,000) X"}),
    ({"amount_raw": "$15,001-$50,000"}, {"A ($1,001; $15,000)": "", "B ($15,001; $50,000)": "✓", "J (>$50,000,000)": ""}),
    ({"amount_raw": "$15,001-$50,000"}, {"Amount": "A ($15,001-$50,000) X"}),
    ({"type": "Purchase"}, {"Type": "PURCHASE: X"}),
    ({"date": "02/26/25"}, {"Date": {"Date": "02/26/2025"}}),
])
def test_annotated_cells_that_agree_with_the_typed_value_produce_no_finding(typed, cells):
    assert cell_findings(typed, cells) == []


@pytest.mark.parametrize("typed,cells,reason", [
    ({"amount_raw": "$15,001-$50,000"}, {"Amount": "B ($50,001-$100,000)"}, "typed_source_mismatch"),
    ({"amount_raw": "$15,001-$50,000"}, {"Amount": "C $50,001-$100,000: X"}, "typed_source_mismatch"),
    ({"amount_raw": "$15,001-$50,000"}, {"Amount": "$15,001-$50,000 or $50,001-$100,000"}, "source_unreadable_or_ambiguous"),
    ({"type": "Purchase"}, {"Type": "SALE: X"}, "typed_source_mismatch"),
    ({"date": "02/26/25"}, {"Date": {"Date": "02/27/2025"}}, "typed_source_mismatch"),
    ({"owner": "(GA)"}, {"Owner": "(GA)"}, "source_unreadable_or_ambiguous"),
    ({"notif_date": "03/01/25"}, {"Notification Date": "\" (same as above)"}, "source_unreadable_or_ambiguous"),
])
def test_cells_that_disagree_or_cannot_be_read_still_produce_a_finding(typed, cells, reason):
    assert cell_findings(typed, cells) == [reason]


def test_an_explicitly_named_failed_read_is_attempted_again(env, monkeypatch):
    """A scan whose only read failed validation must be able to leave needs_review."""
    db, root = env
    work = register(db, root, "retry", ExtractionLane.GLM)
    assert ingest(db, bundle(work, [BAD]), root) == "needs_review"
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=1, ptr_count=1")

    def read_again(claimed, spool_dir):
        return workers._publish(bundle(claimed, [row()]), spool_dir)

    monkeypatch.setattr(workers, "extract_document", read_again)
    coordinator.run_pipeline(root, [2025], database=db, local_workers=0, glm_workers=1,
                             refresh_recipe=True, extract_doc_ids=["retry"])
    assert db.conn.execute("SELECT status FROM extraction_work WHERE task_id=?", [work.task_id]).fetchone() == ("accepted",)
    assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions WHERE doc_id='retry'").fetchone() == (1,)


def test_a_failed_read_is_not_retried_without_being_named(env, monkeypatch):
    db, root = env
    work = register(db, root, "stay", ExtractionLane.GLM)
    assert ingest(db, bundle(work, [BAD]), root) == "needs_review"
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=1, ptr_count=1")
    dispatched = []
    monkeypatch.setattr(workers, "extract_document", lambda *a, **k: dispatched.append(a))
    coordinator.run_pipeline(root, [2025], database=db, local_workers=0, glm_workers=1)
    assert not dispatched


def test_an_empty_read_never_hides_rows_another_stored_read_reported(env):
    from dataclasses import replace

    db, root = env
    first = register(db, root, "d1")
    admissible = replace(bundle(first, [row(), row(asset="Microsoft (MSFT)")]), outcome=ExtractionOutcome.NEEDS_REVIEW, detail="quarantined")
    assert ingest(db, admissible, root) == "needs_review"
    second = register(db, root, "d1", ExtractionLane.GLM, new_document=False)
    empty = ResultBundle(second, ExtractionOutcome.CANDIDATE, [], "SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\nNO_TRANSACTIONS\n", {
        "artifact_verified": True, "output_schema_version": 4, "page_count": 1,
        "page_outcomes": [{"page_number": 1, "outcome": "unknown"}]})
    assert ingest(db, empty, root) == "needs_review"
    detail, = db.conn.execute("SELECT detail FROM extraction_work WHERE task_id=?", [second.task_id]).fetchone()
    assert detail == "empty read conflicts with a stored read reporting 2 rows"
    assert db.conn.execute("SELECT COUNT(*) FROM pdf_parse_runs WHERE doc_id='d1' AND status='no_txs'").fetchone() == (0,)


def _unread_scope(db, root, documents):
    for number in range(documents):
        doc_id = f"d{number}"
        pdf = make_text_pdf(root / f"2025/pdfs/{doc_id}.pdf", ["HOUSE PERIODIC TRANSACTION REPORT", f"Document {doc_id}"])
        db.conn.execute("INSERT INTO house_generation_metadata (archive_year,generation_id,doc_id,first_name,last_name,filing_date,filing_type) VALUES (2025,'g',?,'Jane','Doe','2025-01-20','P')", [doc_id])
        db.conn.execute("INSERT INTO house_pdf_artifacts (archive_year,generation_id,doc_id,artifact_sha256) VALUES (2025,'g',?,?)",
                        [doc_id, hashlib.sha256(pdf.read_bytes()).hexdigest()])
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=?, ptr_count=?", [documents, documents])


def _failing_provider(monkeypatch, body, retry_after):
    attempts = []

    def provider_down(work, spool):
        attempts.append(work.doc_id)
        failed = ResultBundle(work, ExtractionOutcome.RETRY_WAIT, [], None, {
            "artifact_verified": True, "page_count": work.page_count, "provider_responses": [body]},
            "rate_limited: provider extraction failed (quota)", retry_after)
        return workers._publish(failed, spool)

    monkeypatch.setattr(workers, "extract_document", provider_down)
    return attempts


def test_a_lane_that_keeps_failing_is_stopped_for_the_run(env, monkeypatch):
    db, root = env
    _unread_scope(db, root, 4)
    attempts = _failing_provider(monkeypatch, "connection reset", 0.01)
    summary = coordinator.run_pipeline(root, [2025], database=db, local_workers=0, gemini_workers=1)
    # Three failures in a row stop the lane; a lane still backing off with nothing else running ends the run sooner.
    assert 1 <= len(attempts) <= 3
    assert summary.get("unavailable_lanes") == (["gemini"] if len(attempts) == 3 else None)
    states = dict(db.conn.execute("SELECT status, COUNT(*) FROM extraction_work GROUP BY 1").fetchall())
    assert not {"blocked", "running"} & set(states)  # everything stays attemptable


def test_a_rate_limited_document_is_attempted_three_times_per_run_then_left_requeueable(env, monkeypatch):
    db, root = env
    _unread_scope(db, root, 1)
    attempts = _failing_provider(monkeypatch, '{"error": {"code": "1302", "message": "Rate limit reached"}}', 0.5)
    coordinator.run_pipeline(root, [2025], database=db, local_workers=0, glm_workers=1)
    assert attempts == ["d0"] * 3
    assert db.conn.execute("SELECT status, detail FROM extraction_work").fetchall() == [
        ("needs_review", "rate_limited: provider extraction failed (quota); 3 attempts this run")]


@pytest.mark.parametrize("lane", [ExtractionLane.GEMINI, ExtractionLane.GLM])
def test_an_admitted_row_records_the_lane_that_read_it_and_a_range_amount(env, lane):
    db, root = env
    assert ingest(db, bundle(register(db, root, "lane", lane), [row(amount_raw="Over $1,000,000")]), root) == "accepted"
    assert db.conn.execute(
        "SELECT source, read_lane, amount_raw, amount_midpoint FROM transactions WHERE doc_id = 'lane'"
    ).fetchall() == [("gemini_ocr", lane.value, "Over $1,000,000", 1000000.0)]
