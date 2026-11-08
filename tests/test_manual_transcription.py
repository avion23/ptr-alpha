import hashlib
import json
from pathlib import Path
from uuid import uuid4

import duckdb
import pytest

from analyzer.ocr import coordinator
from analyzer.ocr.contracts import ExtractionLane, WorkEnvelope, task_key
from analyzer.ocr.coordinator import _engine_model_for
from analyzer.ocr.manual import (
    ingest_manual_result,
    manual_extraction_recipe,
    prepare_manual_result,
)
from analyzer.ocr.normalization import normalize_candidate, verified_empty_evidence
from analyzer.persistence.database import Database
from analyzer.persistence.work_repository import WorkRepository

from .conftest import make_text_pdf

MODEL = "openai/gpt-6-luna#xhigh"
READER = "agent-local"
PROMPT_SHA256 = "a" * 64


class ParentDatabase:
    def __init__(self):
        self.conn = duckdb.connect(":memory:")
        self.work = WorkRepository(self.conn)
        self.work.init_schema()
        self.conn.execute(
            "CREATE TABLE canonical_transactions (doc_id VARCHAR, source VARCHAR, "
            "chamber VARCHAR, ingestion_generation VARCHAR)"
        )
        self.conn.execute(
            """CREATE TABLE house_pdf_artifacts (
                archive_year INTEGER, generation_id VARCHAR, doc_id VARCHAR,
                artifact_sha256 VARCHAR)"""
        )
        self.snapshots = 0
        self.generation = "generation-1"

    def get_latest_house_generation(self, archive_year):
        return self.generation

    def publish_snapshot(self):
        self.snapshots += 1

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def _row(asset, kind="Purchase", date="01/15/25"):
    cells = {
        "Asset": asset,
        "Type": kind,
        "Date": date,
        "Notif Date": "01/20/25",
        "Amount": "$12,345.67",
        "Owner": "SP",
    }
    return {
        "asset": asset,
        "type": kind,
        "date": date,
        "notif_date": "01/20/25",
        "amount_raw": "$12,345.67",
        "owner": "SP",
        "account": None,
        "instrument_type": "unknown",
        "raw_cells": cells,
    }


def _transcript(rows):
    lines = ["SCHEMA: 4", "MEMBER: Jane Doe", "PAGES: 1", "PAGE: 1"]
    if not rows:
        lines.append("NO_TRANSACTIONS")
    else:
        lines.extend("ROW: " + json.dumps(row) for row in rows)
    return "\n".join(lines)


def _parent_work(db, tmp_path, *, reader=READER):
    artifact = tmp_path / "synthetic.pdf"
    content = b"%PDF-1.4\nsynthetic-manual-fixture\n%%EOF\n"
    artifact.write_bytes(content)
    artifact_sha256 = hashlib.sha256(content).hexdigest()
    recipe = manual_extraction_recipe(MODEL, reader, PROMPT_SHA256)
    task_id = task_key(
        "900001", 2025, db.generation, artifact_sha256, recipe, ExtractionLane.MANUAL
    )
    pending = WorkEnvelope(
        task_id=task_id,
        attempt_id=str(uuid4()),
        doc_id="900001",
        archive_year=2025,
        generation_id=db.generation,
        artifact_sha256=artifact_sha256,
        artifact_path=str(artifact),
        member="Jane Doe",
        filing_date="2025-01-25",
        page_count=1,
        extraction_recipe=recipe,
        lane=ExtractionLane.MANUAL,
    )
    db.work.register(pending)
    work = db.work.claim(task_id)
    db.conn.execute(
        "INSERT INTO house_pdf_artifacts VALUES (?, ?, ?, ?)",
        [2025, db.generation, work.doc_id, artifact_sha256],
    )
    return work, artifact_sha256


def _prepared(work, artifact_sha256, rows=None, reader=READER):
    return prepare_manual_result(
        work,
        _transcript(rows if rows is not None else [_row("Apple Inc. (AAPL)")]),
        model=MODEL,
        reader_id=reader,
        prompt_sha256=PROMPT_SHA256,
        source_artifact_sha256=artifact_sha256,
    )


def test_schema4_transcript_uses_row_validators_and_keeps_good_siblings(tmp_path):
    with ParentDatabase() as db:
        work, artifact_hash = _parent_work(db, tmp_path)
        result = _prepared(
            work,
            artifact_hash,
            [
                _row("Apple Inc. (AAPL)"),
                _row("Microsoft Corp. (MSFT)", date="01/16/25"),
                _row("Bad direction (ZZZZ)", kind="Hold", date="01/17/25"),
            ],
        )

        candidate = normalize_candidate(work, result)

        assert result.work.lane is ExtractionLane.MANUAL
        assert result.evidence["model"] == MODEL
        assert result.evidence["reader_id"] == READER
        assert _engine_model_for(result) == MODEL
        assert len(candidate["rows"]) == 2
        assert candidate["raw_row_count"] == 3
        assert candidate["findings"]
        assert candidate["document_findings"] == {}


def test_saved_reader_identity_does_not_change_when_admission_rules_change(monkeypatch):
    from analyzer.ocr import normalization

    original = manual_extraction_recipe(MODEL, READER, PROMPT_SHA256)
    monkeypatch.setattr(normalization, "NORMALIZATION_RECIPE", "synthetic-next-admission-version")
    assert manual_extraction_recipe(MODEL, READER, PROMPT_SHA256) == original


def test_zero_rows_are_review_not_verified_empty_and_invalid_schema_has_no_fallback(
    tmp_path,
):
    with ParentDatabase() as db:
        work, artifact_hash = _parent_work(db, tmp_path)
        empty = _prepared(work, artifact_hash, [])
        candidate = normalize_candidate(work, empty)

        assert candidate["status"] == "needs_review"
        assert "absence is unverified" in empty.detail
        assert not verified_empty_evidence(empty.evidence)
        assert empty.evidence["page_outcomes"][0]["outcome"] == "unknown"
        with pytest.raises(ValueError, match="schema 4"):
            prepare_manual_result(
                work,
                "MEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\nApple | Purchase | 01/15/25 | 01/20/25 | A",
                model=MODEL,
                reader_id=READER,
                prompt_sha256=PROMPT_SHA256,
                source_artifact_sha256=artifact_hash,
            )


def test_synthetic_artifact_hash_is_bound_before_result_creation(tmp_path):
    with ParentDatabase() as db:
        work, artifact_hash = _parent_work(db, tmp_path)
        with pytest.raises(ValueError, match="does not match"):
            prepare_manual_result(
                work,
                _transcript([_row("Apple Inc. (AAPL)")]),
                model=MODEL,
                reader_id=READER,
                prompt_sha256=PROMPT_SHA256,
                source_artifact_sha256="0" * 64,
            )
        assert artifact_hash == work.artifact_sha256


def test_changed_current_artifact_binding_is_refused_before_publication(
    tmp_path, monkeypatch
):
    from analyzer.ocr import workers

    with ParentDatabase() as db:
        work, artifact_hash = _parent_work(db, tmp_path)
        result = _prepared(work, artifact_hash)
        db.conn.execute(
            "UPDATE house_pdf_artifacts SET artifact_sha256 = ? WHERE doc_id = ?",
            ["0" * 64, work.doc_id],
        )
        monkeypatch.setattr(
            workers,
            "_publish",
            lambda *args, **kwargs: pytest.fail("published stale artifact result"),
        )

        with pytest.raises(ValueError, match="no longer current"):
            ingest_manual_result(db, tmp_path, work, result)

        assert db.snapshots == 0


def test_manual_model_attribution_and_same_saved_reading_are_idempotent(
    tmp_path, monkeypatch
):
    from analyzer import vision_engines
    from analyzer.ocr import common, workers

    with ParentDatabase() as db:
        work, artifact_hash = _parent_work(db, tmp_path)

        def no_provider(*args, **kwargs):
            pytest.fail("manual intake called a provider API")

        monkeypatch.setattr(common, "call_gemini", no_provider)
        monkeypatch.setattr(vision_engines, "read_document_with_engine_b", no_provider)
        result = _prepared(work, artifact_hash)
        calls = {"publish": 0, "ingest": 0}
        real_publish = workers._publish

        def publish(bundle, spool_dir):
            calls["publish"] += 1
            return real_publish(bundle, spool_dir)

        def ingest(parent, bundle, path, data_dir, source):
            calls["ingest"] += 1
            result_id = parent.work.register_result(bundle, str(path))
            parent.work.finish(
                {
                    "result_id": result_id,
                    "task_id": bundle.work.task_id,
                    "attempt_id": bundle.work.attempt_id,
                },
                "accepted",
            )
            return "accepted"

        monkeypatch.setattr(workers, "_publish", publish)
        monkeypatch.setattr(coordinator, "_ingest", ingest)

        first = ingest_manual_result(db, tmp_path, work, result)
        second = ingest_manual_result(db, tmp_path, work, result)

        assert first == second
        assert calls == {"publish": 1, "ingest": 2}
        assert db.snapshots == 0


def test_manual_result_uses_current_parent_writer_admission_and_model_provenance(
    tmp_path, monkeypatch
):
    from analyzer import vision_engines
    from analyzer.ocr import common
    from analyzer.ocr.workers import _publish, load_result

    def no_provider(*args, **kwargs):
        pytest.fail("manual intake called a provider API")

    monkeypatch.setattr(common, "call_gemini", no_provider)
    monkeypatch.setattr(vision_engines, "read_document_with_engine_b", no_provider)
    snapshot_calls = []
    monkeypatch.setattr(
        Database,
        "publish_snapshot",
        lambda self: snapshot_calls.append(self),
    )
    pdf = make_text_pdf(
        tmp_path / "2025/pdfs/900001.pdf",
        ["HOUSE PERIODIC TRANSACTION REPORT", "Filer: Jane Doe", "Filed: 01/25/2025"],
    )
    artifact_sha256 = hashlib.sha256(pdf.read_bytes()).hexdigest()

    with Database(tmp_path / "congress.duckdb") as db:
        db.conn.execute(
            "INSERT INTO house_archive_generations "
            "(archive_year,generation_id,metadata_count,ptr_count) VALUES (2025,'g',1,1)"
        )
        db.conn.execute(
            "INSERT INTO house_generation_metadata "
            "(archive_year,generation_id,doc_id,first_name,last_name,filing_date,filing_type) "
            "VALUES (2025,'g','900001','Jane','Doe','2025-01-25','P')"
        )
        db.conn.execute(
            "INSERT INTO house_pdf_artifacts "
            "(archive_year,generation_id,doc_id,artifact_sha256) "
            "VALUES (2025,'g','900001',?)",
            [artifact_sha256],
        )
        recipe = manual_extraction_recipe(MODEL, READER, PROMPT_SHA256)
        work = coordinator._envelope(
            {
                "archive_year": 2025,
                "generation_id": "g",
                "doc_id": "900001",
                "artifact_sha256": artifact_sha256,
                "first_name": "Jane",
                "last_name": "Doe",
                "filing_date": "2025-01-25",
            },
            tmp_path,
            ExtractionLane.MANUAL,
            recipe,
        )
        db.work.register(work)
        work = db.work.claim(work.task_id)
        result = _prepared(
            work,
            artifact_sha256,
            [
                _row("Apple Inc. (AAPL)"),
                _row("Microsoft Corp. (MSFT)", date="01/16/25"),
            ],
        )
        result_path = _publish(result, str(tmp_path / "pipeline"))
        state = coordinator._ingest(
            db, result, Path(result_path), tmp_path, source=None
        )

        canonical = db.conn.execute(
            "SELECT source, source_row_id FROM canonical_transactions "
            "WHERE doc_id='900001' ORDER BY source_row_id"
        ).fetchall()
        parse_run = db.conn.execute(
            "SELECT parser_version, engines_attempted, raw_row_count, transaction_count "
            "FROM pdf_parse_runs WHERE doc_id='900001' ORDER BY parsed_at DESC LIMIT 1"
        ).fetchone()
        stored = load_result(result_path)

        assert state == "accepted"
        assert canonical == [
            ("gemini_ocr", "900001:page:1:row:1"),
            ("gemini_ocr", "900001:page:1:row:2"),
        ]
        assert parse_run == (
            "row-validated-v1:manual:" + recipe.split(":", 2)[2],
            MODEL,
            2,
            2,
        )
        assert stored.evidence["reader_id"] == READER
        assert snapshot_calls == []


@pytest.mark.parametrize("blocker", ["canonical", "quarantine"])
def test_existing_canonical_or_quarantined_document_is_refused_before_publish(
    tmp_path, monkeypatch, blocker
):
    from analyzer.ocr import workers

    with ParentDatabase() as db:
        work, artifact_hash = _parent_work(db, tmp_path)
        result = _prepared(work, artifact_hash)
        if blocker == "canonical":
            db.conn.execute(
                "INSERT INTO canonical_transactions VALUES (?, 'house_pdf', 'house', 'generation-1')",
                [work.doc_id],
            )
        else:
            other = WorkEnvelope(
                task_id="quarantined-task",
                attempt_id=str(uuid4()),
                doc_id=work.doc_id,
                archive_year=work.archive_year,
                generation_id=work.generation_id,
                artifact_sha256=work.artifact_sha256,
                artifact_path=work.artifact_path,
                member=work.member,
                filing_date=work.filing_date,
                page_count=work.page_count,
                extraction_recipe="old-recipe",
                lane=ExtractionLane.GEMINI,
            )
            db.conn.execute(
                "INSERT INTO extraction_work (task_id,envelope,lane,status) VALUES (?,?,?,?)",
                [
                    other.task_id,
                    json.dumps(other.to_dict()),
                    other.lane.value,
                    "needs_review",
                ],
            )
            db.conn.execute(
                """INSERT INTO extraction_results
                   (result_id,task_id,attempt_id,path,state,detail,finished_at)
                   VALUES ('q-result',?,?, 'unused.json','needs_review',?,CURRENT_TIMESTAMP)""",
                [
                    other.task_id,
                    other.attempt_id,
                    json.dumps({"kind": "admission_decision"}),
                ],
            )

        monkeypatch.setattr(
            workers,
            "_publish",
            lambda *args, **kwargs: pytest.fail("published blocked document"),
        )
        monkeypatch.setattr(
            coordinator,
            "_ingest",
            lambda *args, **kwargs: pytest.fail("ingested blocked document"),
        )
        before = db.conn.execute(
            "SELECT COUNT(*) FROM canonical_transactions"
        ).fetchone()[0]

        with pytest.raises(ValueError, match="canonical|withdrawn"):
            ingest_manual_result(db, tmp_path, work, result)

        after = db.conn.execute(
            "SELECT COUNT(*) FROM canonical_transactions"
        ).fetchone()[0]
        assert after == before
        assert db.snapshots == 0


def test_a_second_manual_task_for_same_artifact_is_rejected(tmp_path, monkeypatch):
    from analyzer.ocr import workers

    with ParentDatabase() as db:
        first, artifact_hash = _parent_work(db, tmp_path, reader="reader-one")
        second_recipe = manual_extraction_recipe(MODEL, "reader-two", PROMPT_SHA256)
        task_id = task_key(
            first.doc_id,
            first.archive_year,
            first.generation_id,
            first.artifact_sha256,
            second_recipe,
            ExtractionLane.MANUAL,
        )
        pending = WorkEnvelope(
            task_id=task_id,
            attempt_id=str(uuid4()),
            doc_id=first.doc_id,
            archive_year=first.archive_year,
            generation_id=first.generation_id,
            artifact_sha256=first.artifact_sha256,
            artifact_path=first.artifact_path,
            member=first.member,
            filing_date=first.filing_date,
            page_count=first.page_count,
            extraction_recipe=second_recipe,
            lane=ExtractionLane.MANUAL,
        )
        db.work.register(pending)
        second = db.work.claim(task_id)
        result = _prepared(second, artifact_hash, reader="reader-two")
        monkeypatch.setattr(
            workers,
            "_publish",
            lambda *args, **kwargs: pytest.fail("published second read"),
        )

        with pytest.raises(ValueError, match="already assigned"):
            ingest_manual_result(db, tmp_path, second, result)

        assert db.snapshots == 0


def test_first_generation_rows_do_not_block_but_generation_bound_rows_do():
    from analyzer.ocr.coordinator import _stored_result_blocker

    with ParentDatabase() as db:
        db.conn.execute(
            "INSERT INTO canonical_transactions VALUES ('1', 'house_pdf', NULL, NULL)"
        )
        assert _stored_result_blocker(db, "1") is None
        db.conn.execute(
            "INSERT INTO canonical_transactions VALUES ('1', 'house_pdf', 'house', 'g1')"
        )
        assert "canonical rows" in _stored_result_blocker(db, "1")
