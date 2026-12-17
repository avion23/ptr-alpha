"""Offline boundary regressions; integration cases use only temporary fixtures."""
from dataclasses import replace
from datetime import date
from types import SimpleNamespace
from analyzer.ocr.contracts import ExtractionLane

import pytest

from analyzer.ocr import common, coordinator, glm, ingestion, normalization, workers
from analyzer.ocr.contracts import ExtractionLane, ExtractionOutcome, ResultBundle

from .test_row_admission import BAD, bundle, env, publish, register, row, _unread_scope


def test_notification_validation_has_no_ambient_clock(monkeypatch):
    class NoClock(date):
        @classmethod
        def today(cls):
            raise AssertionError("core sampled the clock")

    monkeypatch.setattr(common, "date", NoClock)
    args = ("1", "Jane Doe", [row()], "2025-02-01", "Jane Doe")
    valid, _ = common.validate_transactions(*args)
    assert valid[0]["notif_date"] == "01/20/25"
    valid, _ = common.validate_transactions(*args, as_of_date=date(2025, 1, 19))
    assert valid[0]["notif_date"] is None
    with pytest.raises(ValueError, match="as_of_date is required"):
        common.validate_transactions("1", "Jane Doe", [row()], None, "Jane Doe")


@pytest.mark.parametrize("timeout", ["nan", "inf", "-inf", "0", "-1"])
def test_timeout_boundary_rejects_nonfinite_or_nonpositive_values(timeout):
    with pytest.raises(glm.VisionReadError) as error:
        glm.VisionBConfig.from_env({
            "VISION_B_BASE_URL": "https://example.invalid", "VISION_B_MODEL": "glm-5.3-flash",
            "VISION_B_TIMEOUT": timeout,
        })
    assert error.value.kind is glm.ReadErrorKind.CONFIG
    with pytest.raises(glm.VisionReadError):
        glm.VisionBConfig("https://example.invalid", "glm-5.3-flash", timeout=float(timeout))


@pytest.mark.parametrize("invalid,reason", [
    ({"expiry_date": "not a date"}, "invalid final date: expiry_date"),
])
def test_invalid_final_sql_date_drops_only_its_row(invalid, reason):
    work = SimpleNamespace(doc_id="1", member="Jane Doe", filing_date="2025-01-20",
                           artifact_sha256="a" * 64, generation_id="g", lane=ExtractionLane.GLM)
    normalized, _ = normalization.normalize_rows(
        work.doc_id, work.member, [row(expiry_date="02/21/25"), row(**invalid)],
        work.filing_date, work.member, work.artifact_sha256)
    admitted, projection, findings = ingestion.final_ocr_projection(work, normalized)
    assert [r["source_occurrence"] for r in admitted] == [1]
    assert projection[0]["expiry_date"] == "2025-02-21"
    assert findings == [{"source_occurrence": 2, "reason": reason}]


def test_nonfinite_amount_midpoint_is_neutralized_upstream():
    """normalize_amount nulls a nonfinite midpoint (defense at the transform);
    validate_transactions then rejects the amount-less row with a finding, so
    the projection never sees the invalid value and its siblings survive."""
    work = SimpleNamespace(doc_id="1", member="Jane Doe", filing_date="2025-01-20",
                           artifact_sha256="a" * 64, generation_id="g", lane=ExtractionLane.GLM)
    normalized, findings = normalization.normalize_rows(
        work.doc_id, work.member, [row(expiry_date="02/21/25"),
                                   row(amount_raw="9" * 400)],
        work.filing_date, work.member, work.artifact_sha256)
    assert [r["source_occurrence"] for r in normalized] == [1]
    assert findings["invalid_amount"] == 1
    admitted, projection, proj_findings = ingestion.final_ocr_projection(
        work, normalized)
    assert [r["source_occurrence"] for r in admitted] == [1]
    assert projection[0]["expiry_date"] == "2025-02-21"
    assert proj_findings == []


def chunk(pages, total=9):
    return f"SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: {total}\n" + "".join(
        f"PAGE: {page}\nNO_TRANSACTIONS\n" for page in pages)


def test_chunk_cannot_claim_a_page_whose_image_was_not_supplied(monkeypatch):
    # Previously the first chunk's invented page 9 could replace the real final
    # page; the whole-document parser tolerates extra empty page 10.
    answers = iter([chunk(range(1, 10), total=10), chunk([10], total=10)])
    monkeypatch.setattr(glm, "_read_one_request", lambda *args: next(answers))
    with pytest.raises(glm.VisionReadError, match="chunk page coverage") as error:
        glm.read_pages(["image"] * 9, glm.VisionBConfig("https://example.invalid", "glm-5.3-flash"))
    assert error.value.kind is glm.ReadErrorKind.PARSE


def test_chunk_header_whitespace_preserves_all_prior_pages(monkeypatch):
    answers = iter([chunk(range(1, 9)), "\n  " + chunk([1]).replace("\n", "\n  ")])
    monkeypatch.setattr(glm, "_read_one_request", lambda *args: next(answers))
    raw = glm.read_pages(["image"] * 9, glm.VisionBConfig("https://example.invalid", "glm-5.3-flash", pages_per_request=8))
    assert common.parse_gemini_output(raw, expected_page_count=9).covered_pages == frozenset(range(1, 10))


@pytest.mark.parametrize("outcome", list(ExtractionOutcome))
def test_failure_streak_counts_every_provider_failure(outcome):
    streak = 0
    for _ in range(3):
        streak = coordinator._failure_streak(ExtractionLane.GLM, outcome, streak)
    assert streak == (0 if outcome in {ExtractionOutcome.CANDIDATE, ExtractionOutcome.VERIFIED_EMPTY} else 3)
    assert coordinator._failure_streak(ExtractionLane.LOCAL, ExtractionOutcome.NEEDS_REVIEW, 0) == 0


def test_normal_replay_never_exempts_legacy_canonical_rows():
    conn = SimpleNamespace(execute=lambda *args: SimpleNamespace(fetchone=lambda: (True,)))
    db = SimpleNamespace(conn=conn)
    assert coordinator._stored_result_blocker(db, "1", {"1"}) is None  # explicit fresh/manual intake
    assert "canonical rows" in coordinator._stored_result_blocker(db, "1", {"1"}, allow_legacy=False)


@pytest.mark.slow
@pytest.mark.parametrize("source", ["house_pdf", "gemini_ocr"])
def test_normal_replay_preserves_legacy_canonical_rowset(env, monkeypatch, source):
    db, root = env
    work = register(db, root, "legacy")
    publish(bundle(work, [row(), row(asset="Microsoft (MSFT)")]), root)
    db.conn.execute("""INSERT INTO transactions
        (doc_id, member, source, transaction_date, disclosure_date, transaction_type)
        VALUES ('legacy', 'Jane Doe', ?, '2025-01-15', '2025-01-20', 'Purchase')""", [source])
    before = db.conn.execute("SELECT * FROM canonical_transactions").fetchall()
    assert len(before) == 1
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=1, ptr_count=1")
    monkeypatch.setattr(workers, "extract_document", lambda *args: pytest.fail("unexpected dispatch"))
    coordinator.run_pipeline(root, [2025], database=db, local_workers=0, gemini_workers=1)
    assert db.conn.execute("SELECT * FROM transactions").fetchall() == before
    assert db.conn.execute("SELECT * FROM canonical_transactions").fetchall() == before


@pytest.mark.slow
def test_empty_replay_sees_row_delivery_even_when_it_sorts_later(env, monkeypatch):
    db, root = env
    nonempty = replace(
        bundle(register(db, root, "same"), [row(), row(asset="Microsoft (MSFT)")]),
        outcome=ExtractionOutcome.NEEDS_REVIEW,
        detail="quarantined",
    )
    row_path = publish(nonempty, root)
    work = register(db, root, "same", ExtractionLane.GLM, new_document=False)
    empty = ResultBundle(work, ExtractionOutcome.CANDIDATE, [], evidence={
        "artifact_verified": True, "page_count": 1,
        "page_outcomes": [{"page_number": 1, "outcome": "unknown"}],
    })
    # Select an immutable empty delivery that sorts before the row delivery,
    # retaining only the selected one. No provider, PDF reread or live data.
    import hashlib
    for nonce in range(1000):
        selected = replace(empty, detail=f"empty {nonce}")
        if hashlib.sha256(workers._encode(selected.to_dict())).hexdigest() < row_path.stem:
            break
    else:
        pytest.fail("could not arrange the deterministic replay order")
    assert publish(selected, root).name < row_path.name
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=1, ptr_count=1")
    monkeypatch.setattr(workers, "extract_document", lambda *args: pytest.fail("unexpected dispatch"))
    summary = coordinator.run_pipeline(root, [2025], database=db, local_workers=0, gemini_workers=1)
    assert summary["unresolved"] == 1
    assert db.conn.execute("SELECT COUNT(*) FROM pdf_parse_runs WHERE status='no_txs'").fetchone() == (0,)
    detail = db.conn.execute("SELECT detail FROM extraction_work WHERE lane='glm'").fetchone()[0]
    assert "stored read reporting 2 rows" in detail


@pytest.mark.slow
@pytest.mark.parametrize("outcome", [ExtractionOutcome.RETRY_WAIT, ExtractionOutcome.NEEDS_REVIEW])
def test_three_provider_failures_stop_dispatch_even_for_rate_or_parse_errors(env, monkeypatch, outcome):
    db, root = env
    _unread_scope(db, root, 5)
    attempts = []

    def failed(work, spool):
        attempts.append(work.doc_id)
        return workers._publish(ResultBundle(work, outcome, [], evidence={
            "provider_responses": ['{"error":{"code":"1302"}}'],
        }, retry_after=0.01), spool)

    monkeypatch.setattr(workers, "extract_document", failed)
    summary = coordinator.run_pipeline(root, [2025], database=db, local_workers=0, glm_workers=1)
    assert len(attempts) == 3
    assert summary["unavailable_lanes"] == ["glm"]
