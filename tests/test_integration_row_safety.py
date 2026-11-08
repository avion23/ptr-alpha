"""Integration regressions for stored House-reading admission safety."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from analyzer.ocr import common, coordinator, workers
from analyzer.ocr.contracts import (
    ExtractionLane,
    ExtractionOutcome,
    ResultBundle,
    task_key,
)
from analyzer.persistence.database import Database

from .conftest import make_text_pdf

_ASSETS = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corp.",
    "TSLA": "Tesla, Inc.",
    "NVDA": "NVIDIA Corp.",
    "AMD": "Advanced Micro Devices, Inc.",
}


def row(ticker, *, amount="$12,345.67"):
    asset = f"{_ASSETS[ticker]} ({ticker})"
    item = {
        "asset": asset,
        "type": "Purchase",
        "date": "01/15/25",
        "notif_date": "01/20/25",
        "amount_raw": amount,
        "owner": "SP",
        "account": None,
        "instrument_type": "unknown",
    }
    item["raw_cells"] = {name: item[name] for name in (
        "asset", "type", "date", "notif_date", "amount_raw", "owner")}
    return item


def result(work, rows):
    raw = "SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\n" + "\n".join(
        "ROW: " + json.dumps(item) for item in rows
    )
    parsed = common.parse_gemini_output(raw, expected_page_count=1)
    return ResultBundle(work, ExtractionOutcome.CANDIDATE, parsed.transactions, raw, {
        "artifact_verified": True,
        "output_schema_version": 4,
        "page_count": 1,
        "page_outcomes": [{"page_number": 1, "outcome": "transactions"}],
    })


@pytest.fixture
def env(tmp_path):
    with Database(tmp_path / "congress.duckdb") as db:
        db.conn.execute(
            "INSERT INTO house_archive_generations "
            "(archive_year, generation_id, metadata_count, ptr_count) "
            "VALUES (2025, 'g', 1, 1)"
        )
        yield db, tmp_path


def register(db, root, doc_id, lane=ExtractionLane.GEMINI, recipe=None):
    pdf = make_text_pdf(root / f"2025/pdfs/{doc_id}.pdf", [
        "HOUSE PERIODIC TRANSACTION REPORT", "Filer: Jane Doe",
        "Filed: 01/20/2025", f"Document {doc_id}",
    ])
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if not db.conn.execute(
        "SELECT 1 FROM house_generation_metadata WHERE doc_id = ?", [doc_id]
    ).fetchone():
        db.conn.execute(
            "INSERT INTO house_generation_metadata "
            "(archive_year,generation_id,doc_id,first_name,last_name,filing_date,filing_type) "
            "VALUES (2025,'g',?,'Jane','Doe','2025-01-20','P')", [doc_id]
        )
        db.conn.execute(
            "INSERT INTO house_pdf_artifacts "
            "(archive_year,generation_id,doc_id,artifact_sha256) VALUES (2025,'g',?,?)",
            [doc_id, digest],
        )

    work = coordinator._envelope({
        "archive_year": 2025,
        "generation_id": "g",
        "doc_id": doc_id,
        "artifact_sha256": digest,
        "first_name": "Jane",
        "last_name": "Doe",
        "filing_date": "2025-01-20",
    }, root, lane, workers.extraction_recipe(lane))
    if recipe is not None:
        work = replace(
            work,
            extraction_recipe=recipe,
            task_id=task_key(doc_id, 2025, "g", digest, recipe, lane),
        )
    db.work.register(work)
    return db.work.claim(work.task_id)


def publish(db, root, work_result, *, state=None):
    path = Path(workers._publish(work_result, str(root / "pipeline")))
    if state is not None:
        receipt, _ = coordinator._register_receipt(db, work_result, path)
        db.work.finish(receipt, state, "stored reading awaiting admission")
    return path


def canonical_rows(db, doc_id):
    return db.conn.execute(
        "SELECT ticker, source_row_id FROM canonical_transactions "
        "WHERE doc_id = ? ORDER BY source_row_id", [doc_id]
    ).fetchall()


def test_changed_recipe_stored_subset_cannot_replace_canonical_rows(env, monkeypatch):
    db, root = env
    first = register(db, root, "canonical")
    initial = result(first, [row("AAPL"), row("MSFT")])
    coordinator._ingest(db, initial, publish(db, root, initial), root, None)
    before = canonical_rows(db, "canonical")

    changed_recipe = workers.extraction_recipe(ExtractionLane.GEMINI) + ":changed"
    changed = register(db, root, "canonical", recipe=changed_recipe)
    publish(db, root, result(changed, [row("TSLA")]))
    dispatched = []
    monkeypatch.setattr(
        workers, "extract_document", lambda *args, **kwargs: dispatched.append(args)
    )

    coordinator.run_pipeline(root, [2025], database=db, gemini_workers=1)

    assert canonical_rows(db, "canonical") == before
    assert {ticker for ticker, _ in before} == {"AAPL", "MSFT"}
    assert not dispatched


def test_a_withdrawn_decision_on_one_task_never_blocks_another_tasks_stored_reading(env):
    db, root = env
    original = register(db, root, "quarantined")
    original_result = result(original, [row("AAPL")])
    receipt, _ = coordinator._register_receipt(
        db, original_result, publish(db, root, original_result)
    )
    db.work.finish(receipt, "needs_review", "withdrawn admission")
    decision = replace(
        original_result,
        outcome=ExtractionOutcome.NEEDS_REVIEW,
        rows=[],
        detail="withdrawn admission",
    )
    decision_path = workers._publish(
        decision, str(root / "pipeline" / "admission-decisions")
    )
    db.work.append_admission_decision(
        receipt, decision, decision_path, "needs_review", {"reason": "withdrawn"}
    )

    sibling = register(db, root, "quarantined", ExtractionLane.GLM)
    publish(db, root, result(sibling, [row("MSFT")]), state="needs_review")
    db.conn.execute(
        "UPDATE house_archive_generations SET metadata_count=1, ptr_count=1"
    )

    coordinator.run_pipeline(root, [2025], database=db, replay_only=True)

    assert len(canonical_rows(db, "quarantined")) == 1
    assert db.conn.execute(
        "SELECT ticker FROM canonical_transactions WHERE doc_id='quarantined'"
    ).fetchall() == [("MSFT",)]


def test_replay_selects_candidate_with_most_rows_that_pass_validation(env):
    db, root = env
    strongest = register(db, root, "candidates", ExtractionLane.GLM)
    publish(
        db, root,
        result(strongest, [row("AAPL"), row("MSFT"), row("TSLA")]),
        state="needs_review",
    )
    recent = register(db, root, "candidates", ExtractionLane.GEMINI)
    publish(
        db, root,
        result(recent, [row("NVDA"), row("AMD"), row("AAPL", amount="not an amount")]),
        state="needs_review",
    )
    db.conn.execute(
        "UPDATE extraction_work SET updated_at=TIMESTAMP '2026-01-01' WHERE task_id=?",
        [strongest.task_id],
    )
    db.conn.execute(
        "UPDATE extraction_work SET updated_at=TIMESTAMP '2026-02-01' WHERE task_id=?",
        [recent.task_id],
    )

    coordinator.run_pipeline(root, [2025], database=db, replay_only=True)

    assert {ticker for ticker, _ in canonical_rows(db, "candidates")} == {
        "AAPL", "MSFT", "TSLA",
    }


def test_bad_row_does_not_discard_valid_siblings_during_canonical_admission(env):
    db, root = env
    work = register(db, root, "siblings")
    candidate = result(
        work, [row("AAPL"), row("MSFT", amount="not an amount"), row("TSLA")]
    )

    coordinator._ingest(db, candidate, publish(db, root, candidate), root, None)

    assert {ticker for ticker, _ in canonical_rows(db, "siblings")} == {"AAPL", "TSLA"}
    assert db.conn.execute(
        "SELECT raw_row_count, transaction_count FROM pdf_parse_runs WHERE doc_id='siblings'"
    ).fetchone() == (3, 2)
