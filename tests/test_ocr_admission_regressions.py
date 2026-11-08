"""Row admission preserves projection integrity, repeated lots and canonical rows."""
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from analyzer.ocr import common, coordinator, workers
from analyzer.ocr.contracts import ExtractionLane, ExtractionOutcome, ResultBundle
from analyzer.persistence.database import Database

from .conftest import make_ocr_output, make_text_pdf


@pytest.fixture
def candidate(tmp_path, request):
    occurrences = getattr(request, "param", 1)
    pdf = make_text_pdf(tmp_path / "2025/pdfs/rows.pdf", [
        "HOUSE PERIODIC TRANSACTION REPORT", "Filer: Jane Doe", "Filed: 01/20/2025",
        "Asset | Type | Transaction Date | Notification Date | Amount | Owner",
    ] + ["Apple Inc. (AAPL) | Purchase | 01/15/25 | 01/20/25 | $12,345.67 | SP"] * occurrences)
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    with Database(tmp_path / "congress.duckdb") as db:
        db.conn.execute("INSERT INTO house_archive_generations (archive_year,generation_id,metadata_count,ptr_count) VALUES (2025,'g',1,1)")
        db.conn.execute("INSERT INTO house_generation_metadata (archive_year,generation_id,doc_id,first_name,last_name,filing_date,filing_type) VALUES (2025,'g','rows','Jane','Doe','2025-01-20','P')")
        db.conn.execute("INSERT INTO house_pdf_artifacts (archive_year,generation_id,doc_id,artifact_sha256) VALUES (2025,'g','rows',?)", [digest])
        work = coordinator._envelope({"archive_year": 2025, "generation_id": "g", "doc_id": "rows", "artifact_sha256": digest,
                                      "first_name": "Jane", "last_name": "Doe", "filing_date": "2025-01-20"},
                                     tmp_path, ExtractionLane.GEMINI, workers.extraction_recipe(ExtractionLane.GEMINI))
        db.work.register(work)
        work = db.work.claim(work.task_id)
        raw = make_ocr_output(date="01/15/25", notif_date="01/20/25")
        raw += ("\n" + raw.splitlines()[-1]) * (occurrences - 1)
        parsed = common.parse_gemini_output(raw, expected_page_count=1)
        result = ResultBundle(work, ExtractionOutcome.CANDIDATE, parsed.transactions, raw, {
            "artifact_verified": True, "output_schema_version": 4, "page_count": 1,
            "page_outcomes": [{"page_number": 1, "outcome": "transactions"}],
        })
        yield db, result, tmp_path


def ingest(db, result, root):
    path = workers._publish(result, str(root / "pipeline"))
    return coordinator._ingest(db, result, Path(path), root, None)


def test_projection_failure_rolls_back_before_receipt_acceptance(candidate, monkeypatch):
    from analyzer.ocr import ingestion

    db, result, root = candidate
    verify = ingestion._verified_final_admission

    def corrupt(conn, doc_id, admission):
        conn.execute("UPDATE transactions SET transaction_type='Sale' WHERE doc_id=?", [doc_id])
        return verify(conn, doc_id, admission)

    monkeypatch.setattr(ingestion, "_verified_final_admission", corrupt)
    with pytest.raises(ValueError, match="final SQL rows differ"):
        ingest(db, result, root)
    assert db.conn.execute("SELECT COUNT(*) FROM transactions").fetchone() == (0,)
    assert db.conn.execute("SELECT COUNT(*) FROM pdf_parse_runs WHERE status='success'").fetchone() == (0,)
    receipt = db.conn.execute("SELECT result_id,task_id,attempt_id,path FROM extraction_results WHERE task_id=?", [result.work.task_id]).fetchone()
    assert db.work.effective_admission_decision(dict(zip(("result_id", "task_id", "attempt_id", "path"), receipt)))["state"] == "needs_review"


@pytest.mark.parametrize("candidate", [2], indirect=True)
def test_repeated_lots_remain_distinct_and_replay_is_idempotent(candidate):
    db, result, root = candidate
    assert ingest(db, result, root) == "accepted"
    receipts = db.conn.execute("SELECT * FROM extraction_results").fetchall()
    rows = db.conn.execute("SELECT source_row_id FROM canonical_transactions ORDER BY source_row_id").fetchall()
    assert len(rows) == 2 and rows[0] != rows[1]
    assert ingest(db, result, root) == "accepted"
    assert db.conn.execute("SELECT * FROM extraction_results").fetchall() == receipts
    assert db.conn.execute("SELECT source_row_id FROM canonical_transactions ORDER BY source_row_id").fetchall() == rows


@pytest.mark.parametrize("trade,notification,expected_sources,local_status,state", [
    ("2025-01-21", "2025-01-21", ["gemini_ocr"], "invalidated", "accepted"),
    ("2025-01-15", "2025-01-14", ["house_pdf"], "success", "needs_review"),
    ("2025-01-15", None, ["house_pdf"], "success", "needs_review"),
    ("2025-01-15", "2025-01-15", ["house_pdf"], "success", "needs_review"),
])
def test_only_invalid_local_rows_can_be_replaced(candidate, trade, notification, expected_sources, local_status, state):
    db, result, root = candidate
    local = {"doc_id": "rows", "member": "Jane Doe", "ticker": "AAPL", "source_row_id": "local:r1",
             "transaction_date": trade, "notification_date": notification, "disclosure_date": "2025-01-20",
             "official_filing_date": "2025-01-20", "transaction_type": "Purchase", "amount_raw": "$12,345.67",
             "amount_midpoint": 12345.67, "owner_code": "SP", "chamber": "house", "source_record_id": "rows",
             "ingestion_generation": "g", "artifact_sha256": result.work.artifact_sha256}
    db.upsert_transactions(pd.DataFrame([local]), source="house_pdf")
    db.parse_runs.upsert(doc_id="rows", year=2025, parser_version="pdftotext", status="success",
                        engines_attempted="pdftotext", raw_row_count=1, transaction_count=1,
                        artifact_sha256=result.work.artifact_sha256, ingestion_generation="g")
    assert ingest(db, result, root) == state
    assert [row[0] for row in db.conn.execute("SELECT source FROM transactions ORDER BY source").fetchall()] == expected_sources
    assert db.conn.execute("SELECT status FROM pdf_parse_runs WHERE parser_version='pdftotext'").fetchone() == (local_status,)
