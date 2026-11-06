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


@pytest.mark.parametrize("evidence", [{"page_outcomes": []}, {"output_schema_version": 3}])
def test_document_level_defects_reject_every_row(env, evidence):
    db, root = env
    work = register(db, root, "d1")
    candidate = normalize_candidate(work, bundle(work, [row(), row()], **evidence))
    assert candidate["status"] == "needs_review" and candidate["document_findings"]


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
        ids.append([r["source_row_id"] for r in final_ocr_projection(work, candidate["rows"])])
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
