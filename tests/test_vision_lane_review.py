"""Offline boundary regressions for the vision-lane first-principles review."""

from datetime import date
from pathlib import Path

import pytest

from analyzer.ocr import common, coordinator, glm, workers
from analyzer.ocr.contracts import ExtractionOutcome, ResultBundle
from analyzer.ocr.normalization import normalize_rows

from . import test_row_admission
from .test_row_admission import (
    BAD,
    _failing_provider,
    _unread_scope,
    bundle,
    ingest,
    register,
    row,
)

env = test_row_admission.env


@pytest.mark.parametrize("timeout", ["nan", "inf", "-inf"])
def test_timeout_must_be_finite(timeout):
    with pytest.raises(glm.VisionReadError) as failure:
        glm.VisionBConfig.from_env({
            "VISION_B_BASE_URL": "http://unused.invalid/v1",
            "VISION_B_MODEL": "glm-5.3-flash",
            "VISION_B_TIMEOUT": timeout,
        })
    assert failure.value.kind is glm.ReadErrorKind.CONFIG


def test_validation_uses_supplied_filing_time_not_the_wall_clock(monkeypatch):
    class NoClock(date):
        @classmethod
        def today(cls):
            raise AssertionError("ambient clock in core validation")

    monkeypatch.setattr(common, "date", NoClock)
    admitted, findings = common.validate_transactions(
        "d1", "Jane Doe", [row(date="01/15/30", notif_date="01/20/30")],
        "2030-01-20", "Jane Doe",
    )
    assert len(admitted) == 1 and not findings
    assert admitted[0]["notif_date"] == "01/20/30"


def test_nonfinite_amount_drops_only_its_row():
    admitted, findings = normalize_rows(
        "d1", "Jane Doe", [row(), row(amount_raw="$" + "9" * 400)],
        "2025-01-20", "Jane Doe", "a" * 64,
    )
    assert [item["source_occurrence"] for item in admitted] == [1]
    assert findings == {"invalid_amount": 1}


def test_missing_binding_evidence_is_reviewable_not_a_permanent_wrong_document(env):
    db, root = env
    work = register(db, root, "d1")
    result = bundle(work, [row()], artifact_verified=False)
    assert ingest(db, result, root) == "needs_review"
    assert db.conn.execute("SELECT detail FROM extraction_work").fetchone() == (
        "artifact verification evidence missing",
    )


def test_legacy_canonical_rows_are_not_replaced_by_stored_readings(env):
    db, root = env
    work = register(db, root, "d1")
    db.conn.execute(
        """INSERT INTO transactions (doc_id, member, source, source_row_id,
               transaction_date, disclosure_date)
           VALUES ('d1', 'Jane Doe', 'gemini_ocr', 'legacy', '2025-01-15', '2025-01-20')"""
    )
    before = db.conn.execute("SELECT * FROM canonical_transactions WHERE doc_id='d1'").fetchall()
    assert len(before) == 1
    assert ingest(db, bundle(work, [row()]), root) == "needs_review"
    assert db.conn.execute("SELECT * FROM canonical_transactions WHERE doc_id='d1'").fetchall() == before


def test_startup_sees_conflicting_stored_rows_before_admitting_empty_read(env, monkeypatch):
    from analyzer.ocr.contracts import ExtractionLane

    db, root = env
    first = register(db, root, "d1")
    second = register(db, root, "d1", ExtractionLane.GLM, new_document=False)
    empty = ResultBundle(
        first, ExtractionOutcome.CANDIDATE, [], evidence={
            "artifact_verified": True, "page_count": 1,
            "page_outcomes": [{"page_number": 1, "outcome": "unknown"}],
        },
    )
    empty_path = workers._publish(empty, str(root / "pipeline"))
    row_path = workers._publish(bundle(second, [BAD]), str(root / "pipeline"))
    # All deliveries are durable but not registered; make the empty one sort
    # first without changing their immutable content hashes.
    def empty_delivery_first(values, *args, **kwargs):
        values = list(values)
        if (len(values) == 2 and all(isinstance(item, Path) for item in values)
                and set(values) == {Path(empty_path), Path(row_path)}):
            return [Path(empty_path), Path(row_path)]
        return sorted(values, *args, **kwargs)

    monkeypatch.setattr(coordinator, "sorted", empty_delivery_first, raising=False)
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=1, ptr_count=1")
    monkeypatch.setattr(workers, "extract_document", lambda *a, **kw: pytest.fail("unexpected reader"))
    coordinator.run_pipeline(root, [2025], database=db, local_workers=0, gemini_workers=1)
    assert db.conn.execute(
        "SELECT COUNT(*) FROM pdf_parse_runs WHERE doc_id='d1' AND status='no_txs'",
    ).fetchone() == (0,)


def test_three_consecutive_rate_limits_stop_the_lane_even_with_other_filings(env, monkeypatch):
    db, root = env
    _unread_scope(db, root, 4)
    attempts = _failing_provider(
        monkeypatch, '{"error":{"code":"1302","message":"Rate limit reached"}}', 0.01,
    )
    summary = coordinator.run_pipeline(
        root, [2025], database=db, local_workers=0, glm_workers=1,
    )
    assert len(attempts) == 3
    assert summary["unavailable_lanes"] == ["glm"]


def test_three_consecutive_parse_failures_stop_the_lane(env, monkeypatch):
    db, root = env
    _unread_scope(db, root, 4)
    attempts = []

    def unreadable(work, spool):
        attempts.append(work.doc_id)
        return workers._publish(ResultBundle(
            work, ExtractionOutcome.NEEDS_REVIEW, [],
            evidence={"artifact_verified": True, "failure_kind": "parse_error"},
            detail="parse_error: incomplete response",
        ), spool)

    monkeypatch.setattr(workers, "extract_document", unreadable)
    summary = coordinator.run_pipeline(
        root, [2025], database=db, local_workers=0, glm_workers=1,
    )
    assert len(attempts) == 3
    assert summary["unavailable_lanes"] == ["glm"]


def test_retry_exhaustion_does_not_spend_a_fourth_attempt_in_another_lane(env, monkeypatch):
    db, root = env
    _unread_scope(db, root, 1)
    attempts = _failing_provider(monkeypatch, "connection reset", 1e-9)
    coordinator.run_pipeline(
        root, [2025], database=db, local_workers=0, gemini_workers=1, glm_workers=1,
    )
    assert attempts == ["d0"] * 3


def test_a_chunk_cannot_report_pages_it_was_not_sent(monkeypatch):
    # Together these outputs cover the PDF, but page 9 was invented by the
    # first request, which received only pages 1..8.
    responses = iter([range(1, 10), range(10, 17)])

    def read_one(*args):
        return "SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: 16\n" + "".join(
            f"PAGE: {page}\nNO_TRANSACTIONS\n" for page in next(responses)
        )

    monkeypatch.setattr(glm, "_read_one_request", read_one)
    with pytest.raises(glm.VisionReadError) as failure:
        glm.read_pages(["unused"] * 16, glm.VisionBConfig("http://unused.invalid", "glm-5.3-flash"))
    assert failure.value.kind is glm.ReadErrorKind.PARSE
