"""Schema-4 GLM staging, artifact binding, and retry behavior in glm_stage.py.

Every case uses synthetic temporary artifacts. No live database or model calls are made.
"""

from __future__ import annotations

import base64
import builtins
import hashlib
import io
import json
import os
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from analyzer.vision_engines import (
    GoogleVisionBRateLimitError,
    GoogleVisionBServiceUnavailableError,
    VisionBConfig,
    VisionBUnavailable,
)
from scripts import glm_stage, ocr_zero_rows as operational_ocr_zero_rows
from analyzer.ocr import ingestion as ocr_zero_rows
from analyzer.ocr.common import PROMPT_SHA256

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    import socket

    def refused(*args, **kwargs):
        raise AssertionError("GLM tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", refused)
    monkeypatch.setattr(socket, "create_connection", refused)

GLM_OUTPUT_ONE_ROW = (
    "MEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\n"
    "Apple Inc. (AAPL) | Purchase | 01/15/24 | 01/20/24 | A\n"
)
GLM_OUTPUT_NO_TXS = "MEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\nNO_TRANSACTIONS\n"
GLM_OUTPUT_PAGE2 = (
    "MEMBER: Jane Doe\nPAGES: 2\nPAGE: 1\nNO_TRANSACTIONS\nPAGE: 2\n"
    "Microsoft Corp (MSFT) | Sale | 02/02/24 | 02/05/24 | B\n"
)


def make_pdf(path: Path, pages: int = 1) -> Path:
    """Minimal blank-page PDF that poppler (pdfinfo/pdftoppm) can read."""
    objs = {}
    objs[1] = "<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{3 + i} 0 R" for i in range(pages))
    objs[2] = f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>"
    for i in range(pages):
        objs[3 + i] = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>"
    body = ["%PDF-1.4"]
    offsets = {}
    for number in sorted(objs):
        offsets[number] = sum(len(segment) + 1 for segment in body)
        body.append(f"{number} 0 obj {objs[number]} endobj")
    xref_at = sum(len(segment) + 1 for segment in body)
    size = len(objs) + 1
    body += ["xref", f"0 {size}", "0000000000 65535 f "]
    for number in range(1, size):
        body.append(f"{offsets[number]:010d} 00000 n ")
    body += [
        "trailer",
        f"<< /Size {size} /Root 1 0 R >>",
        "startxref",
        str(xref_at),
        "%%EOF",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body), encoding="ascii")
    return path


def seed_year(data_dir: Path, year: int, doc_ids: list[str], pages: int = 1) -> None:
    for doc_id in doc_ids:
        make_pdf(data_dir / str(year) / "pdfs" / f"{doc_id}.pdf", pages=pages)


def seed_house_queue(data_dir, doc_ids, *, archive_year=2024, filing_year=2024):
    """Synthetic current House acquisitions; never opens the live database."""
    from analyzer.persistence.database import Database

    seed_year(data_dir, archive_year, doc_ids)
    db_path = data_dir / "congress.duckdb"
    db = Database(db_path)
    digests = {}
    db.conn.execute(
        "INSERT INTO house_archive_generations (archive_year, generation_id, metadata_count, ptr_count) VALUES (?, 'current', ?, ?)",
        [archive_year, len(doc_ids), len(doc_ids)],
    )
    for doc_id in doc_ids:
        digest = glm_stage.pdf_sha256(glm_stage.default_pdf_path(data_dir, archive_year, doc_id))
        digests[doc_id] = digest
        date = f"{filing_year}-02-01"
        db.conn.execute(
            "INSERT INTO metadata (doc_id, archive_year, filing_date, filing_type) VALUES (?, ?, ?, 'P')",
            [doc_id, archive_year, date],
        )
        db.conn.execute(
            "INSERT INTO house_generation_metadata (doc_id, archive_year, generation_id, filing_date, filing_type) VALUES (?, ?, 'current', ?, 'P')",
            [doc_id, archive_year, date],
        )
        db.conn.execute(
            "INSERT INTO house_pdf_artifacts (doc_id, archive_year, generation_id, artifact_sha256) VALUES (?, ?, 'current', ?)",
            [doc_id, archive_year, digest],
        )
        ocr_zero_rows.record_parse_run(
            db.conn, doc_id, archive_year, "error", 0, 0,
            parser_version="deterministic", engines_attempted="pdfplumber",
            artifact_sha256=digest, ingestion_generation="current",
        )
    db.close()
    return db_path, digests


def read_fn_from_outputs(outputs: dict[str, str]):
    def read_fn(pdf_path, page_count):
        return outputs[Path(pdf_path).stem]

    return read_fn


@pytest.fixture
def data_dir(tmp_path) -> Path:
    return tmp_path / "data"


@pytest.fixture
def private_read_spy(monkeypatch):
    """Observe both path opens and fd-backed reads before asserting rejection."""
    def install(private_root):
        reads = []
        private_root = private_root.resolve()
        for owner in (builtins, io):
            original = owner.open

            def tracked(file, mode="r", *args, _open=original, **kwargs):
                path = Path(os.readlink(f"/proc/self/fd/{file}")) if isinstance(file, int) else Path(file)
                if "r" in mode and path.resolve().is_relative_to(private_root):
                    reads.append(str(path))
                return _open(file, mode, *args, **kwargs)

            monkeypatch.setattr(owner, "open", tracked)
        return reads
    return install


def test_artifact_request_normalizes_only_identity_without_changing_evidence():
    legacy = {
        "doc_id": "legacy", "year": 2024, "pdf_sha256": "digest",
        "model": "legacy-model", "prompt_sha256": PROMPT_SHA256,
        "parsed_at_utc": "2026-10-18T00:00:00Z",
        "parser_version": "v1-glm53-vision", "pages": 1,
        "member": "Jane Doe",
        "rows": [["original evidence", "Purchase", "01/15/24", None, "A"]],
        "raw_output": None, "parse_status": "success", "error": None,
        "audit": "pass",
    }
    raw = json.dumps(legacy)
    record = glm_stage.decode_staging_record(raw)
    request = glm_stage.ArtifactRequest.from_record(record)
    assert request.resolver_fields() == {
        "doc_id": "legacy", "year": 2024, "archive_year": None,
        "artifact_sha256": "digest", "ingestion_generation": None,
    }
    assert json.dumps(record) == raw  # no defaults added to content-bound JSON
    record["artifact_sha256"] = "different"
    with pytest.raises(RuntimeError, match="conflicting"):
        glm_stage.ArtifactRequest.from_record(record)
    with pytest.raises(RuntimeError, match="conflicting"):
        glm_stage.ArtifactRequest.from_manifest(record)


# --------------------------------------------------------------------------
# stage: record format + round trip
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# finding 6: provenance (render_dpi, row_pages, raw_output evidence, snapshot)
# --------------------------------------------------------------------------


def test_stage_record_schema_round_trip(data_dir):
    seed_year(data_dir, 2024, ["1001", "1002"])
    outputs = {"1001": GLM_OUTPUT_ONE_ROW, "1002": GLM_OUTPUT_NO_TXS}
    result = glm_stage.stage_batch(
        2024, 10, data_dir=data_dir, read_fn=read_fn_from_outputs(outputs)
    )
    assert result["staged"] == 2
    assert result["errors"] == 0
    assert result["quota_stop"] is False

    record = glm_stage.load_staging_record(data_dir, 2024, "1001")
    assert record is not None
    # Documented schema fields:
    assert record["doc_id"] == "1001"
    assert record["year"] == 2024
    assert record["pdf_sha256"] == glm_stage.pdf_sha256(
        data_dir / "2024" / "pdfs" / "1001.pdf"
    )
    assert record["prompt_sha256"] == PROMPT_SHA256
    assert record["parser_version"] == "v1-glm53-vision"
    assert record["parsed_at_utc"].endswith("Z")
    assert record["pages"] == 1
    assert record["rows"] == [
        ["Apple Inc. (AAPL)", "Purchase", "01/15/24", "01/20/24", "A"]
    ]
    assert record["parse_status"] == "success"
    assert record["error"] is None
    assert record["member"] == "Jane Doe"
    assert record["raw_output"] == GLM_OUTPUT_ONE_ROW

    no_txs = glm_stage.load_staging_record(data_dir, 2024, "1002")
    assert no_txs["parse_status"] == "no_txs"
    assert no_txs["rows"] == []

    # Re-running stages nothing new: existing records are skipped.
    again = glm_stage.stage_batch(
        2024, 10, data_dir=data_dir, read_fn=read_fn_from_outputs(outputs)
    )
    assert again["candidates"] == 0


def test_legacy_review_metadata_survives_staging_record_codec(data_dir):
    seed_year(data_dir, 2024, ["old-metadata"])
    record = glm_stage.build_staging_record(
        "old-metadata", 2024,
        glm_stage.default_pdf_path(data_dir, 2024, "old-metadata"),
        None, read_fn=lambda *_: GLM_OUTPUT_ONE_ROW,
    )
    record.update(
        audit="pass",
        audit_severity="cosmetic",
        audit_notes="opaque historical data",
        audited_at_utc="2026-10-01T00:00:00Z",
        asset_review=True,
        asset_review_reasons=["legacy reason"],
        promotion={"legacy": True},
    )
    assert glm_stage.decode_staging_record(json.dumps(record)) == record


def test_stage_limit_and_error_records(data_dir):
    seed_year(data_dir, 2023, ["a", "b", "c", "d"])
    outputs = {
        "a": GLM_OUTPUT_ONE_ROW,
        "b": GLM_OUTPUT_NO_TXS,
        "c": GLM_OUTPUT_ONE_ROW,
        "d": GLM_OUTPUT_ONE_ROW,
    }

    limited = glm_stage.stage_batch(
        2023, 2, data_dir=data_dir, read_fn=read_fn_from_outputs(outputs)
    )
    assert limited["candidates"] == 2
    assert glm_stage.load_staging_record(data_dir, 2023, "a") is not None
    assert glm_stage.load_staging_record(data_dir, 2023, "c") is None

    # One bad doc never kills the batch: 'c' errors while 'd' still stages.
    def broken_read(pdf_path, page_count):
        if Path(pdf_path).stem == "c":
            raise ValueError("malformed pixels")
        return outputs[Path(pdf_path).stem]

    bad = glm_stage.stage_batch(2023, 5, data_dir=data_dir, read_fn=broken_read)
    assert bad["candidates"] == 2
    assert bad["staged"] == 1 and bad["errors"] == 1
    error_record = glm_stage.load_staging_record(data_dir, 2023, "c")
    assert error_record["parse_status"] == "error"
    assert error_record["error"] == "malformed pixels"
    good_record = glm_stage.load_staging_record(data_dir, 2023, "d")
    assert good_record["parse_status"] == "success"


def test_quota_stop_is_clean_and_reports_remaining(data_dir):
    seed_year(data_dir, 2024, ["d1", "d2", "d3"])
    attempted = []

    def quota_read(pdf_path, page_count):
        attempted.append(Path(pdf_path).stem)
        raise VisionBUnavailable("visionb http 429")

    result = glm_stage.stage_batch(2024, 10, data_dir=data_dir, read_fn=quota_read)
    assert result["quota_stop"] is True
    assert result["remaining"] == 3
    assert attempted == ["d1"]  # batch stopped; later docs untouched
    assert list((data_dir / "staging" / "glm-backlog" / "2024").glob("*.json")) == []


# --------------------------------------------------------------------------
# stage: bounded transient retries + error classification (FP finding 7)
# --------------------------------------------------------------------------


def test_transient_failures_are_retried_with_jittered_backoff(data_dir, monkeypatch):
    from analyzer.vision_engines import TransientVisionBError

    seed_year(data_dir, 2024, ["r1"])
    attempts = []
    sleeps = []

    def flaky_read(pdf_path, page_count):
        attempts.append(1)
        if len(attempts) < 3:
            raise TransientVisionBError("visionb http 503: upstream overload")
        return GLM_OUTPUT_ONE_ROW

    monkeypatch.setattr(
        glm_stage, "time", SimpleNamespace(sleep=sleeps.append)
    )
    monkeypatch.setattr(glm_stage.random, "uniform", lambda a, b: 0.5)
    result = glm_stage.stage_batch(
        2024, 10, data_dir=data_dir, read_fn=flaky_read, cooldown=0
    )
    assert result["staged"] == 1 and result["errors"] == 0
    assert len(attempts) == 3  # initial attempt + 2 bounded retries
    # Jittered exponential backoff: base * 2**attempt + jitter.
    assert sleeps == [2.0 + 0.5, 4.0 + 0.5]
    record = glm_stage.load_staging_record(data_dir, 2024, "r1")
    assert record["parse_status"] == "success"


def test_google_429_retry_waits_at_least_one_minute(data_dir, monkeypatch):
    from analyzer import vision_engines as ve

    seed_year(data_dir, 2024, ["rate-limited"])
    monkeypatch.setattr(glm_stage, "rasterize_page_data_urls", lambda *a: ["page"])
    monkeypatch.setattr(glm_stage, "time", SimpleNamespace(sleep=lambda _: None))

    class _RateLimitedResponse:
        status_code = 429
        text = "RESOURCE_EXHAUSTED: quota exceeded for quota metric per minute"

    monkeypatch.setattr(
        ve.requests, "post", lambda *args, **kwargs: _RateLimitedResponse()
    )
    sleeps = []
    with pytest.raises(GoogleVisionBRateLimitError):
        glm_stage.read_document(
            data_dir / "2024" / "pdfs" / "rate-limited.pdf",
            VisionBConfig(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                model="gemini-3-flash-preview",
            ),
            sleep_fn=sleeps.append,
            jitter_fn=lambda low, high: high,
        )

    assert len(sleeps) == 2
    assert all(60 <= delay <= 90 for delay in sleeps)


def test_google_503_uses_long_backoff_without_expanding_retry_budget(
    data_dir, monkeypatch
):
    from analyzer import vision_engines as ve

    seed_year(data_dir, 2024, ["busy"])
    monkeypatch.setattr(glm_stage, "rasterize_page_data_urls", lambda *a: ["page"])

    class _UnavailableResponse:
        status_code = 503
        text = "UNAVAILABLE: model currently experiencing high demand"

    attempts = []
    monkeypatch.setattr(
        ve.requests,
        "post",
        lambda *args, **kwargs: (attempts.append(1) or _UnavailableResponse()),
    )
    sleeps = []
    with pytest.raises(GoogleVisionBServiceUnavailableError):
        glm_stage.read_document(
            data_dir / "2024" / "pdfs" / "busy.pdf",
            VisionBConfig(
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                model="gemini-3.1-flash-lite",
            ),
            sleep_fn=sleeps.append,
            jitter_fn=lambda low, high: high,
        )

    assert len(attempts) == glm_stage.MAX_READ_RETRIES + 1 == 3
    assert sleeps == [90.0, 90.0]


def test_zai_503_keeps_short_transient_backoff(data_dir, monkeypatch):
    from analyzer import vision_engines as ve
    from analyzer.vision_engines import TransientVisionBError

    seed_year(data_dir, 2024, ["zai-busy"])
    monkeypatch.setattr(glm_stage, "rasterize_page_data_urls", lambda *a: ["page"])

    class _UnavailableResponse:
        status_code = 503
        text = "UNAVAILABLE: upstream busy"

    attempts = []
    monkeypatch.setattr(
        ve.requests,
        "post",
        lambda *args, **kwargs: (attempts.append(1) or _UnavailableResponse()),
    )
    sleeps = []
    with pytest.raises(TransientVisionBError) as excinfo:
        glm_stage.read_document(
            data_dir / "2024" / "pdfs" / "zai-busy.pdf",
            VisionBConfig(base_url="https://api.z.ai/v1", model="glm-5.3-flash"),
            sleep_fn=sleeps.append,
            jitter_fn=lambda low, high: 0.5,
        )

    assert type(excinfo.value) is TransientVisionBError
    assert len(attempts) == glm_stage.MAX_READ_RETRIES + 1 == 3
    assert sleeps == [2.5, 4.5]


def test_google_429_streak_degrades_to_batch_stop(data_dir, monkeypatch, capsys):
    from analyzer import vision_engines as ve

    doc_ids = [f"rate-{index}" for index in range(7)]
    seed_year(data_dir, 2024, doc_ids)
    monkeypatch.setattr(glm_stage, "rasterize_page_data_urls", lambda *a: ["page"])
    monkeypatch.setattr(glm_stage, "time", SimpleNamespace(sleep=lambda _: None))

    class _RateLimitedResponse:
        status_code = 429
        text = "RESOURCE_EXHAUSTED: quota exceeded for quota metric per minute"

    requests = []

    def rate_limited_post(*args, **kwargs):
        requests.append(1)
        return _RateLimitedResponse()

    monkeypatch.setattr(ve.requests, "post", rate_limited_post)
    config = VisionBConfig(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-3-flash-preview",
    )

    result = glm_stage.stage_batch(2024, 10, data_dir=data_dir, config=config)

    assert glm_stage.GOOGLE_429_CONSECUTIVE_STOP_THRESHOLD == 5
    assert result["quota_stop"] is True
    assert result["google_quota_dead"] is True
    assert result["remaining"] == 3
    assert result["errors"] == 4
    assert len(requests) == 5 * (glm_stage.MAX_READ_RETRIES + 1)
    staged_dir = data_dir / "staging" / "glm-backlog" / "2024"
    records = sorted(staged_dir.glob("*.json"))
    assert [record.stem for record in records] == doc_ids[:4]
    assert all(
        glm_stage.load_staging_record(data_dir, 2024, doc_id)["error_kind"]
        == "transient"
        for doc_id in doc_ids[:4]
    )

    monkeypatch.setattr(glm_stage, "stage_batch", lambda *a, **k: result)
    assert glm_stage.main(["--data-dir", str(data_dir), "stage", "--year", "2024"]) == 0
    assert "Google quota dead for the session" in capsys.readouterr().out


def test_google_503_streak_stops_with_saturation_message(
    data_dir, monkeypatch, capsys
):
    from analyzer import vision_engines as ve

    doc_ids = [f"busy-{index}" for index in range(7)]
    seed_year(data_dir, 2024, doc_ids)
    monkeypatch.setattr(glm_stage, "rasterize_page_data_urls", lambda *a: ["page"])
    monkeypatch.setattr(glm_stage, "time", SimpleNamespace(sleep=lambda _: None))

    class _UnavailableResponse:
        status_code = 503
        text = "UNAVAILABLE: model currently experiencing high demand"

    requests = []

    def unavailable_post(*args, **kwargs):
        requests.append(1)
        return _UnavailableResponse()

    monkeypatch.setattr(ve.requests, "post", unavailable_post)
    config = VisionBConfig(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-3.1-flash-lite",
    )

    result = glm_stage.stage_batch(2024, 10, data_dir=data_dir, config=config)

    assert glm_stage.GOOGLE_503_CONSECUTIVE_STOP_THRESHOLD == 5
    assert result["quota_stop"] is True
    assert result["google_endpoint_saturated"] is True
    assert result["google_quota_dead"] is False
    assert result["remaining"] == 3
    assert result["errors"] == 4
    assert len(requests) == 5 * (glm_stage.MAX_READ_RETRIES + 1)
    staged_dir = data_dir / "staging" / "glm-backlog" / "2024"
    records = sorted(staged_dir.glob("*.json"))
    assert [record.stem for record in records] == doc_ids[:4]
    assert all(
        glm_stage.load_staging_record(data_dir, 2024, doc_id)["error_kind"]
        == "transient"
        for doc_id in doc_ids[:4]
    )

    monkeypatch.setattr(glm_stage, "stage_batch", lambda *a, **k: result)
    assert glm_stage.main(["--data-dir", str(data_dir), "stage", "--year", "2024"]) == 0
    assert (
        "google endpoint saturated — stopping cleanly; error records remain for the next explicit run"
        in capsys.readouterr().out.lower()
    )


def test_transient_retries_exhaust_into_error_record_and_batch_continues(
    data_dir, monkeypatch
):
    from analyzer.vision_engines import TransientVisionBError

    seed_year(data_dir, 2024, ["x1", "x2"])
    attempts = []
    monkeypatch.setattr(glm_stage, "time", SimpleNamespace(sleep=lambda *_: None))

    def down_read(pdf_path, page_count):
        attempts.append(Path(pdf_path).stem)
        raise TransientVisionBError("visionb transport failure: refused")

    result = glm_stage.stage_batch(2024, 10, data_dir=data_dir, read_fn=down_read)
    assert attempts == ["x1"] * 3 + ["x2"] * 3  # each doc retried, batch lived
    assert result["staged"] == 0 and result["errors"] == 2
    assert result["quota_stop"] is False and result["fatal_stop"] is False
    record = glm_stage.load_staging_record(data_dir, 2024, "x1")
    assert record["parse_status"] == "error"
    assert record["error_kind"] == "transient"


def test_quota_is_never_retried_and_stops_cleanly(data_dir, monkeypatch):
    from analyzer.vision_engines import VisionBQuotaError

    seed_year(data_dir, 2024, ["q1", "q2"])
    attempts = []

    def quota_read(pdf_path, page_count):
        attempts.append(1)
        raise VisionBQuotaError("visionb quota/rate-limit exhausted (http 429)")

    result = glm_stage.stage_batch(2024, 10, data_dir=data_dir, read_fn=quota_read)
    assert attempts == [1]  # no retry: a quota stop is not transient
    assert result["quota_stop"] is True and result["fatal_stop"] is False
    assert list((data_dir / "staging" / "glm-backlog" / "2024").glob("*.json")) == []


def test_auth_defect_alerts_and_stops_batch_without_records(data_dir, monkeypatch, capsys):
    from analyzer.vision_engines import VisionBAuthError

    seed_year(data_dir, 2024, ["a1", "a2"])
    attempts = []

    def auth_read(pdf_path, page_count):
        attempts.append(Path(pdf_path).stem)
        raise VisionBAuthError(
            "visionb auth rejected (http 401): {\"error\":{\"code\":1002,"
            '"message":"invalid api key"}}'
        )

    result = glm_stage.stage_batch(2024, 10, data_dir=data_dir, read_fn=auth_read)
    assert attempts == ["a1"]  # no retry: credentials are broken, not busy
    assert result["fatal_stop"] is True and result["quota_stop"] is False
    assert list((data_dir / "staging" / "glm-backlog" / "2024").glob("*.json")) == []
    out = capsys.readouterr().out
    assert "ALERT" in out and "auth" in out

    # The CLI surfaces the fatal stop as a failure exit, not a silent 0.
    monkeypatch.setattr(
        glm_stage,
        "stage_batch",
        lambda *a, **k: {
            "year": 2024,
            "candidates": 2,
            "staged": 0,
            "errors": 0,
            "quota_stop": False,
            "fatal_stop": True,
            "remaining": 2,
        },
    )
    rc = glm_stage.main(["--data-dir", str(data_dir), "stage", "--year", "2024"])
    assert rc == 1
    assert "auth/config defect stopped the batch" in capsys.readouterr().out


def test_error_records_carry_the_classified_kind(data_dir):
    from analyzer.vision_engines import (
        TransientVisionBError,
        TruncatedCompletion,
        VisionBPermanentError,
        VisionBQuotaError,
    )

    seed_year(data_dir, 2024, ["k1", "k2", "k3", "k4"])
    cases = {
        "k1": (TransientVisionBError("visionb http 503"), "transient"),
        "k2": (TruncatedCompletion("visionb truncated completion"), "truncated"),
        "k3": (VisionBQuotaError("visionb quota (http 429)"), "quota"),
        "k4": (VisionBPermanentError("visionb http 400: bad image"), "permanent"),
    }

    def classified_read(pdf_path, page_count):
        exc, _ = cases[Path(pdf_path).stem]
        raise exc

    # build_staging_record never raises: it classifies into error_kind so
    # the batch loop can tell per-doc defects from batch-wide stops.
    for doc_id, (_, kind) in cases.items():
        record = glm_stage.build_staging_record(
            doc_id, 2024, glm_stage.default_pdf_path(data_dir, 2024, doc_id),
            None, read_fn=classified_read,
        )
        assert record["parse_status"] == "error"
        assert record["error_kind"] == kind
    # A schema-level parse failure (not an engine class) is its own kind.
    record = glm_stage.build_staging_record(
        "k5", 2024, glm_stage.default_pdf_path(data_dir, 2024, "k5"),
        None, read_fn=lambda *a: "not the schema",
    )
    assert record["error_kind"] == "parse"


def test_renders_are_cached_across_transient_retries(data_dir, monkeypatch):
    from analyzer.vision_engines import TransientVisionBError

    seed_year(data_dir, 2024, ["rc1"])
    renders = []

    def fake_rasterize(pdf_path, dpi=glm_stage.RENDER_DPI):
        renders.append(1)
        return ["data:image/png;base64,QUJD"]

    def transient_then_ok(page_urls, config):
        assert page_urls == ["data:image/png;base64,QUJD"]
        if len(renders) == 1 and not getattr(transient_then_ok, "ok", False):
            transient_then_ok.ok = True
            raise TransientVisionBError("visionb http 502")
        return GLM_OUTPUT_ONE_ROW

    monkeypatch.setattr(glm_stage, "rasterize_page_data_urls", fake_rasterize)
    monkeypatch.setattr(
        glm_stage, "read_document_with_vision_b", transient_then_ok
    )
    monkeypatch.setattr(glm_stage, "time", SimpleNamespace(sleep=lambda *_: None))
    config = VisionBConfig(base_url="http://127.0.0.1:1", model="stub")
    record = glm_stage.build_staging_record(
        "rc1", 2024, glm_stage.default_pdf_path(data_dir, 2024, "rc1"), config
    )
    assert record["parse_status"] == "success"
    assert len(renders) == 1  # one render, reused by the retry


def test_check_canonical_skips_successfully_parsed_docs(data_dir, monkeypatch):
    seed_year(data_dir, 2024, ["keep", "parsed"])
    monkeypatch.setattr(
        glm_stage, "canonical_parsed_doc_ids", lambda db_path: {"parsed"}
    )
    candidates = glm_stage.select_candidates(
        2024, 10, data_dir, check_canonical=True, db_path="unused.duckdb"
    )
    assert candidates == ["keep"]


# --------------------------------------------------------------------------
# Staging lifecycle
# --------------------------------------------------------------------------


def stage_one(data_dir, year, doc_id, output):
    seed_year(data_dir, year, [doc_id])
    return glm_stage.stage_batch(
        year, 5, data_dir=data_dir, read_fn=read_fn_from_outputs({doc_id: output})
    )


def test_operational_legacy_writer_archives_concurrent_record(data_dir, monkeypatch):
    seed_year(data_dir, 2024, ["legacy-writer"])
    pdf = glm_stage.default_pdf_path(data_dir, 2024, "legacy-writer")
    original = glm_stage.build_staging_record(
        "legacy-writer", 2024, pdf, None, read_fn=lambda *_: GLM_OUTPUT_ONE_ROW,
        data_dir=data_dir,
    )
    replacement = glm_stage.build_staging_record(
        "legacy-writer", 2024, pdf, None, read_fn=lambda *_: GLM_OUTPUT_NO_TXS,
        data_dir=data_dir,
    )
    original_bytes = []

    def publish_while_legacy_reads(*_args, **_kwargs):
        glm_stage.write_staging_record(data_dir, original)
        original_bytes.append(
            glm_stage.staging_record_path(data_dir, 2024, "legacy-writer").read_bytes()
        )
        return replacement

    monkeypatch.setattr(
        operational_ocr_zero_rows.time, "sleep", lambda *_args: None
    )
    monkeypatch.setattr(glm_stage, "build_staging_record", publish_while_legacy_reads)
    operational_ocr_zero_rows._run_visionb_staging(
        [("legacy-writer", 2024, pdf)], None, data_dir=data_dir
    )

    (attempt_number, archived_path), = glm_stage.archived_attempts(
        data_dir, 2024, "legacy-writer"
    )
    assert attempt_number == 0 and archived_path.read_bytes() == original_bytes[0]
    assert glm_stage.load_staging_record(data_dir, 2024, "legacy-writer")[
        "parse_status"
    ] == "no_txs"


def test_staging_status_counts(data_dir):
    seed_year(data_dir, 2024, ["5001", "5002", "5003"])
    outputs = {
        "5001": GLM_OUTPUT_ONE_ROW,
        "5002": GLM_OUTPUT_NO_TXS,
        "5003": GLM_OUTPUT_ONE_ROW,
    }

    def half_broken(pdf_path, page_count):
        if Path(pdf_path).stem == "5003":
            raise ValueError("nope")
        return outputs[Path(pdf_path).stem]

    result = glm_stage.stage_batch(2024, 10, data_dir=data_dir, read_fn=half_broken)
    assert result["staged"] == 2 and result["errors"] == 1
    assert glm_stage.staging_status(data_dir) == [
        {"year": 2024, "staged": 3, "success": 1, "no_txs": 1, "errors": 1}
    ]


# --------------------------------------------------------------------------
# audit: sampler determinism, bundle, verdicts, report math
# --------------------------------------------------------------------------


def write_staged_records(data_dir, spec: dict[int, list[str]]):
    for year, doc_ids in spec.items():
        for doc_id in doc_ids:
            make_pdf(data_dir / str(year) / "pdfs" / f"{doc_id}.pdf")
            glm_stage.write_staging_record(
                data_dir,
                {
                    "doc_id": doc_id,
                    "year": year,
                    "pdf_sha256": f"sha-{doc_id}",
                    "model": "glm-5.3-flash",
                    "prompt_sha256": PROMPT_SHA256,
                    "parser_version": "v1-glm53-vision",
                    "parsed_at_utc": "2026-10-18T00:00:00Z",
                    "pages": 1,
                    "member": "Jane Doe",
                    "rows": [["X", "Purchase", "01/15/24", None, "A"]],
                    "raw_output": None,
                    "parse_status": "success",
                    "error": None,
                    "audit": None,
                },
            )


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="poppler missing")
def test_glm_rasterizer_renders_synthetic_pages(data_dir):
    pdf = make_pdf(data_dir / "2024" / "pdfs" / "7001.pdf", pages=3)
    urls = glm_stage.rasterize_page_data_urls(pdf)
    assert len(urls) == 3
    for url in urls:
        assert url.startswith("data:image/png;base64,")
        base64.b64decode(url.split(",", 1)[1])
        assert len(url) < 5_000_000


# --------------------------------------------------------------------------
# CLI contract
# --------------------------------------------------------------------------


def test_cli_help_clean(capsys):
    with pytest.raises(SystemExit) as exc:
        glm_stage.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "stage" in out and "status" in out and "promote" not in out

    with pytest.raises(SystemExit) as exc:
        glm_stage.main(["stage", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--check-canonical" in help_text
    assert "--limit" in help_text


def test_cli_stage_without_endpoint_config_fails_cleanly(
    data_dir, monkeypatch, capsys
):
    for var in (
        "VISION_B_BASE_URL",
        "VISION_B_MODEL",
        "VISION_B_API_KEY",
        "VISION_B_TIMEOUT",
    ):
        monkeypatch.delenv(var, raising=False)
    seed_year(data_dir, 2024, ["x1"])
    rc = glm_stage.main(["--data-dir", str(data_dir), "stage", "--year", "2024"])
    assert rc == 1
    assert "not configured" in capsys.readouterr().err
    assert list((data_dir / "staging").rglob("*.json")) == []


# --------------------------------------------------------------------------
# Staging provenance
# --------------------------------------------------------------------------


def test_staging_records_carry_render_dpi_and_row_pages(data_dir):
    make_pdf(data_dir / "2024" / "pdfs" / "pg1.pdf", pages=2)
    record = glm_stage.build_staging_record(
        "pg1",
        2024,
        glm_stage.default_pdf_path(data_dir, 2024, "pg1"),
        None,
        read_fn=lambda *a: GLM_OUTPUT_PAGE2,
    )
    assert record["parse_status"] == "success"
    assert record["render_dpi"] == glm_stage.RENDER_DPI == 150
    # Per-row page attribution, aligned with rows: the row was read on page 2.
    assert record["row_pages"] == [2]
    assert len(record["rows"]) == len(record["row_pages"]) == 1
    assert record["rows"][0][0] == "Microsoft Corp (MSFT)"


def test_schema4_staging_roundtrip_preserves_every_raw_field(data_dir):
    seed_year(data_dir, 2024, ["lossless"])
    row = {
        "asset": "Apple Inc. (AAPL)", "type": "Purchase", "date": "01/15/24",
        "notif_date": None, "amount_raw": "$12,345.67", "owner": "SP",
        "account": "Joint account", "instrument_type": "call", "strike_price": "100",
        "expiry_date": "2025-01-17", "option_terms": {"contracts": "3", "verbatim": "100 calls"},
        "raw_cells": {"Amount": "$12,345.67", "Owner": "SP", "Extra": "untouched"},
    }
    raw = "SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\nROW: " + json.dumps(row)
    record = glm_stage.build_staging_record(
        "lossless", 2024, glm_stage.default_pdf_path(data_dir, 2024, "lossless"),
        None, read_fn=lambda *args: raw,
    )
    assert record["parse_status"] == "success", record["error"]
    assert record["output_schema_version"] == 4
    assert record["legacy_limited"] is False
    assert record["rows"] == [{**row, "page_number": 1}]
    assert record["raw_output"] == raw
    assert record["row_pages"] == [1]
    glm_stage.publish_staging_record(data_dir, record)
    restored = glm_stage.load_staging_record(data_dir, 2024, "lossless")
    assert restored == record
    assert glm_stage.staged_rows_sha256(restored["rows"]) == record["staged_rows_sha256"]
    changed = json.loads(json.dumps(restored["rows"]))
    changed[0]["owner"] = "JT"
    assert glm_stage.staged_rows_sha256(changed) != record["staged_rows_sha256"]


def test_coordinator_hash_ignores_legacy_review_stamps(data_dir):
    seed_year(data_dir, 2024, ["legacy-stamps"])
    record = glm_stage.build_staging_record(
        "legacy-stamps", 2024,
        glm_stage.default_pdf_path(data_dir, 2024, "legacy-stamps"),
        None, read_fn=lambda *_: GLM_OUTPUT_ONE_ROW,
    )
    before = glm_stage.audit_staged_record_sha256(record)
    legacy = dict(
        record,
        audit="pass",
        audit_severity="cosmetic",
        audit_notes="historical stamp",
        audited_at_utc="2026-10-01T00:00:00Z",
        asset_review=True,
        asset_review_reasons=["legacy reason"],
    )
    assert glm_stage.audit_staged_record_sha256(legacy) == before
    legacy["rows"] = []
    assert glm_stage.audit_staged_record_sha256(legacy) != before


def test_error_records_retain_raw_output_as_evidence(data_dir):
    seed_year(data_dir, 2024, ["evid1"])
    invalid = "MEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\ngarbage line\n"
    record = glm_stage.build_staging_record(
        "evid1",
        2024,
        glm_stage.default_pdf_path(data_dir, 2024, "evid1"),
        None,
        read_fn=lambda *a: invalid,
    )
    assert record["parse_status"] == "error"
    assert record["error_kind"] == "parse"
    # The invalid response text is retained for diagnostics.
    assert record["raw_output"] == invalid


def test_record_binds_sha256_to_the_exact_bytes_the_render_saw(
    data_dir, monkeypatch
):
    seed_year(data_dir, 2024, ["snap1"])
    rendered = {}

    def fake_rasterize(pdf_path, dpi=glm_stage.RENDER_DPI):
        data = Path(pdf_path).read_bytes()
        rendered["sha"] = hashlib.sha256(data).hexdigest()
        rendered["dpi"] = dpi
        return ["data:image/png;base64,QUJD"]

    monkeypatch.setattr(glm_stage, "rasterize_page_data_urls", fake_rasterize)
    monkeypatch.setattr(
        glm_stage, "read_document_with_vision_b", lambda *a, **k: GLM_OUTPUT_ONE_ROW
    )
    config = VisionBConfig(base_url="http://127.0.0.1:1", model="stub")
    record = glm_stage.build_staging_record(
        "snap1", 2024, glm_stage.default_pdf_path(data_dir, 2024, "snap1"), config
    )
    assert record["parse_status"] == "success"
    # The hashed artifact IS the artifact the model rendered from — one
    # snapshot, not a hash of the live path read separately from the render.
    assert rendered["sha"] == record["pdf_sha256"]
    assert rendered["dpi"] == record["render_dpi"] == 150
    assert record["pdf_sha256"] == glm_stage.pdf_sha256(
        data_dir / "2024" / "pdfs" / "snap1.pdf"
    )


def test_archived_attempts_are_not_live_records(data_dir):
    write_staged_records(data_dir, {2024: ["iso1"]})
    glm_stage.archive_current_attempt(data_dir, 2024, "iso1")
    write_staged_records(data_dir, {2024: ["iso1"]})
    glm_stage.archive_current_attempt(data_dir, 2024, "iso1")
    assert glm_stage.load_staging_record(data_dir, 2024, "iso1") is None
    assert [n for n, _ in glm_stage.archived_attempts(data_dir, 2024, "iso1")] == [0, 1]
    assert glm_stage.iter_staging_records(data_dir) == []
    assert glm_stage.staging_status(data_dir) == []
    archived_bytes = [
        path.read_bytes()
        for _, path in glm_stage.archived_attempts(data_dir, 2024, "iso1")
    ]
    assert glm_stage.archive_current_attempt(data_dir, 2024, "iso1") is None
    assert [
        path.read_bytes()
        for _, path in glm_stage.archived_attempts(data_dir, 2024, "iso1")
    ] == archived_bytes


def test_archive_publication_never_replaces_a_concurrent_attempt(data_dir, monkeypatch):
    write_staged_records(data_dir, {2024: ["exclusive"]})
    live = glm_stage.staging_record_path(data_dir, 2024, "exclusive")
    live_bytes = live.read_bytes()
    first_target = glm_stage.attempts_dir(data_dir, 2024) / "exclusive.attempt-0.json"
    original_link = glm_stage.os.link
    injected = False

    def occupy_first_number(source, destination):
        nonlocal injected
        if Path(destination) == first_target and not injected:
            first_target.write_bytes(b"concurrent-attempt")
            injected = True
        return original_link(source, destination)

    monkeypatch.setattr(glm_stage.os, "link", occupy_first_number)
    archived = glm_stage.archive_current_attempt(data_dir, 2024, "exclusive")
    assert injected
    assert archived == glm_stage.attempts_dir(data_dir, 2024) / "exclusive.attempt-1.json"
    assert first_target.read_bytes() == b"concurrent-attempt"
    assert archived.read_bytes() == live_bytes
    assert not live.exists()


def test_concurrent_restage_publications_preserve_every_attempt(data_dir):
    seed_year(data_dir, 2024, ["restage-race"])
    pdf = glm_stage.default_pdf_path(data_dir, 2024, "restage-race")

    def initial_failure(*_):
        raise ValueError("initial failure")

    initial = glm_stage.build_staging_record(
        "restage-race", 2024, pdf, None, read_fn=initial_failure
    )
    glm_stage.write_staging_record(data_dir, initial)
    initial_bytes = glm_stage.staging_record_path(data_dir, 2024, "restage-race").read_bytes()
    inference_barrier = threading.Barrier(2)
    outputs = {
        "restage-a": GLM_OUTPUT_ONE_ROW,
        "restage-b": (
            "MEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\n"
            "Microsoft Corp (MSFT) | Sale | 02/02/24 | 02/05/24 | B\n"
        ),
    }

    def read_fn(*_):
        inference_barrier.wait(timeout=5)
        return outputs[threading.current_thread().name]

    results = []
    errors = []

    def restage(name):
        threading.current_thread().name = name
        try:
            results.append(
                glm_stage.stage_batch(
                    2024,
                    1,
                    data_dir=data_dir,
                    manifest=[{"doc_id": "restage-race", "year": 2024}],
                    read_fn=read_fn,
                )
            )
        except BaseException as exc:
            errors.append(exc)

    workers = [
        threading.Thread(target=restage, args=(name,))
        for name in outputs
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=15)
    assert not any(worker.is_alive() for worker in workers)
    assert errors == []
    assert len(results) == 2 and all(result["staged"] == 1 for result in results)

    attempts = glm_stage.archived_attempts(data_dir, 2024, "restage-race")
    assert [number for number, _ in attempts] == [0, 1]
    assert attempts[0][1].read_bytes() == initial_bytes
    published = {attempts[1][1].read_bytes(), glm_stage.staging_record_path(
        data_dir, 2024, "restage-race"
    ).read_bytes()}
    assert len(published) == 2
    assert {json.loads(raw)["raw_output"] for raw in published} == set(outputs.values())


def test_unreadable_live_record_blocks_staging_enumeration(data_dir):
    write_staged_records(data_dir, {2024: ["population"]})
    bad = glm_stage.staging_root(data_dir) / "2024" / "unreadable.json"
    bad_bytes = b"{broken"
    bad.write_bytes(bad_bytes)

    with pytest.raises(ValueError, match="unreadable staging record .*unreadable.json"):
        glm_stage.iter_staging_records(data_dir)
    assert bad.read_bytes() == bad_bytes


def test_staging_record_contract_rejects_semantic_corruption(data_dir):
    error_record = {
        "doc_id": "legacy-error", "year": 2024, "pdf_sha256": None,
        "model": None, "prompt_sha256": PROMPT_SHA256,
        "parsed_at_utc": "2026-10-18T00:00:00Z",
        "parser_version": "v1-glm53-vision", "pages": None,
        "member": None, "rows": [], "raw_output": "invalid response",
        "parse_status": "error", "error": "parse failed", "audit": None,
    }
    # Legacy error records need neither the additive attempt metadata nor
    # artifact binding; failed work remains in the live staging set.
    assert glm_stage.decode_staging_record(json.dumps(error_record)) == error_record
    error_path = glm_stage.staging_record_path(data_dir, 2024, "legacy-error")
    error_path.parent.mkdir(parents=True, exist_ok=True)
    error_path.write_text(json.dumps(error_record), encoding="utf-8")
    assert glm_stage.iter_staging_records(data_dir) == [(2024, error_record)]

    for payload in (
        {},
        {**error_record, "year": True},
        {**error_record, "parse_status": "unknown"},
        {**error_record, "rows": {"not": "a row list"}},
        {**error_record, "error": None},
    ):
        with pytest.raises(ValueError, match="staging record"):
            glm_stage.decode_staging_record(json.dumps(payload))

    # A syntactically valid JSON object is still a failed live record, not an
    # ignored file or an empty population entry.
    malformed_path = glm_stage.staging_root(data_dir) / "2024" / "empty.json"
    malformed_path.parent.mkdir(parents=True, exist_ok=True)
    malformed_path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="unreadable staging record .*empty.json"):
        glm_stage.iter_staging_records(data_dir)
    malformed_path.write_text(json.dumps(error_record), encoding="utf-8")
    with pytest.raises(ValueError, match="identity does not match its live path"):
        glm_stage.iter_staging_records(data_dir)


def test_restage_preserves_all_archived_attempt_bytes(data_dir):
    seed_year(data_dir, 2024, ["cap1"])
    manifest = [{"doc_id": "cap1", "year": 2024}]
    counter = {"n": 0}
    expected_archives = {}

    def failing_read(pdf_path, page_count):
        counter["n"] += 1
        raise ValueError(f"boom {counter['n']}")

    # Six manifest-mode re-stages of the still-unresolved doc: every write
    # archives the previous attempt instead of overwriting it.
    for _ in range(6):
        live = glm_stage.staging_record_path(data_dir, 2024, "cap1")
        if live.exists():
            expected_archives[len(expected_archives)] = live.read_bytes()
        result = glm_stage.stage_batch(
            2024,
            5,
            data_dir=data_dir,
            read_fn=failing_read,
            manifest=manifest,
            cooldown=0,
        )
        assert result["errors"] == 1
    live = glm_stage.load_staging_record(data_dir, 2024, "cap1")
    assert live["parse_status"] == "error"
    assert live["error"] == "boom 6"  # newest attempt keeps the canonical name
    archives = glm_stage.archived_attempts(data_dir, 2024, "cap1")
    assert [n for n, _ in archives] == list(range(5))
    assert [path.read_bytes() for _, path in archives] == [
        expected_archives[number] for number, _ in archives
    ]
    assert [hashlib.sha256(path.read_bytes()).hexdigest() for _, path in archives] == [
        hashlib.sha256(expected_archives[number]).hexdigest() for number, _ in archives
    ]
    contents = [json.loads(path.read_text()) for _, path in archives]
    assert [record["error"] for record in contents] == [
        f"boom {attempt}" for attempt in range(1, 6)
    ]


def test_dir_scan_mode_does_not_retry_error_records(data_dir):
    seed_year(data_dir, 2024, ["scanerr"])
    manifest = [{"doc_id": "scanerr", "year": 2024}]

    def failing_read(pdf_path, page_count):
        raise ValueError("boom")

    glm_stage.stage_batch(
        2024, 5, data_dir=data_dir, read_fn=failing_read,
        manifest=manifest, cooldown=0,
    )
    # Manual dir-scan mode keeps legacy semantics: staged docs (errors
    # included) are skipped. Only the authoritative manifest queue retries.
    again = glm_stage.stage_batch(
        2024, 5, data_dir=data_dir, read_fn=failing_read, cooldown=0
    )
    assert again["candidates"] == 0


def test_manifest_mode_drains_authoritative_queue_and_notes_missing_pdfs(
    data_dir, capsys
):
    seed_year(data_dir, 2024, ["1001", "1002"])
    outputs = {"1001": GLM_OUTPUT_ONE_ROW, "1002": GLM_OUTPUT_NO_TXS}
    read_fn = read_fn_from_outputs(outputs)
    # 1002 is already staged, so a stale manifest must not trigger a repeat read.
    record = glm_stage.build_staging_record(
        "1002", 2024, glm_stage.default_pdf_path(data_dir, 2024, "1002"),
        None, read_fn=read_fn,
    )
    glm_stage.write_staging_record(data_dir, record)

    manifest = [
        {"doc_id": "1001", "year": 2024},
        {"doc_id": "1002", "year": 2024},  # already staged -> skipped
        {"doc_id": "zz", "year": 2024},  # no local PDF -> note, never silent
        {"doc_id": "2019-doc", "year": 2019},  # other year -> ignored
    ]
    result = glm_stage.stage_batch(
        2024, 10, data_dir=data_dir, read_fn=read_fn,
        manifest=manifest, cooldown=0,
    )
    assert result["candidates"] == 1
    assert result["staged"] == 1
    assert result["missing_pdfs"] == 1
    staged_record = glm_stage.load_staging_record(data_dir, 2024, "1001")
    assert staged_record["parse_status"] == "success"
    assert glm_stage.load_staging_record(data_dir, 2024, "zz") is None
    out = capsys.readouterr().out
    assert "[zz] manifest entry has no local PDF" in out


def test_load_work_manifest_items_fail_closed(data_dir):
    root = glm_stage.staging_root(data_dir)
    items, error = glm_stage.load_work_manifest_items(root / "work-manifest.json")
    assert items == [] and error and "unreadable" in error

    root.mkdir(parents=True, exist_ok=True)
    foreign = root / "wm.json"
    foreign.write_text(json.dumps({"schema": "other-v1", "items": []}))
    items, error = glm_stage.load_work_manifest_items(foreign)
    assert items == [] and "not a glm-work-manifest-v1" in error

    foreign.write_text(
        json.dumps({"schema": glm_stage.WORK_MANIFEST_SCHEMA, "items": [{"doc_id": "a"}]})
    )
    items, error = glm_stage.load_work_manifest_items(foreign)
    assert items == [] and "malformed manifest item" in error

    foreign.write_text(
        json.dumps(
            {"schema": glm_stage.WORK_MANIFEST_SCHEMA, "items": [{"doc_id": "a", "year": 2024}]}
        )
    )
    items, error = glm_stage.load_work_manifest_items(foreign)
    assert error is None
    assert items == [{"doc_id": "a", "year": 2024}]


def test_cli_stage_from_manifest_refuses_unusable_manifest(data_dir, capsys):
    seed_year(data_dir, 2024, ["x1"])
    rc = glm_stage.main(
        [
            "--data-dir", str(data_dir), "stage", "--year", "2024",
            "--from-manifest", str(data_dir / "nope.json"),
        ]
    )
    assert rc == 2
    assert "work manifest" in capsys.readouterr().err


def test_manifest_years_are_data_derived_and_validated():
    years, error = glm_stage.manifest_years(
        [
            {"doc_id": "a", "year": 2014},
            {"doc_id": "b", "year": 2025},
            {"doc_id": "c", "year": 2014},
        ]
    )
    assert error is None and years == [2025, 2014]
    years, error = glm_stage.manifest_years([{"doc_id": "bad", "year": "2014"}])
    assert years == [] and "malformed manifest year" in error


def test_cli_manifest_dry_run_checks_canonical_and_reports_missing_directory(
    data_dir, monkeypatch, capsys
):
    seed_year(data_dir, 2024, ["queued", "staged", "canonical", "directory-only"])
    staged = glm_stage.build_staging_record(
        "staged",
        2024,
        glm_stage.default_pdf_path(data_dir, 2024, "staged"),
        None,
        read_fn=lambda *_: GLM_OUTPUT_ONE_ROW,
    )
    staged.update(archive_year=2024, ingestion_generation="current")
    glm_stage.write_staging_record(data_dir, staged)
    db_path, digests = seed_house_queue(data_dir, ["canonical", "staged"])
    from analyzer.persistence.database import Database

    db = Database(db_path)
    ocr_zero_rows.record_parse_run(
        db.conn, "canonical", 2024, "no_txs", 0, 0,
        parser_version="v1-glm53-vision", engines_attempted="visionb",
        artifact_sha256=digests["canonical"], ingestion_generation="current",
    )
    db.close()
    manifest_path = data_dir / "work-manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema": glm_stage.WORK_MANIFEST_SCHEMA,
                "items": [
                    {"doc_id": "queued", "year": 2024},
                    {"doc_id": "staged", "year": 2024},
                    {"doc_id": "canonical", "year": 2024},
                    {"doc_id": "missing-pdf", "year": 2024},
                ],
            }
        )
    )
    rc = glm_stage.main(
        [
            "--data-dir",
            str(data_dir),
            "stage",
            "--year",
            "2024",
            "--from-manifest",
            str(manifest_path),
            "--check-canonical",
            "--dry-run",
        ]
    )
    assert rc == 0
    output = capsys.readouterr().out
    assert "DRY RUN year=2024: manifest_candidates=1" in output
    assert "missing_pdfs=1" in output
    assert glm_stage.load_staging_record(data_dir, 2024, "queued") is None
    assert glm_stage.load_staging_record(data_dir, 2024, "directory-only") is None

    # A missing year directory is an explicit counted skip, not empty success.
    empty_manifest = data_dir / "empty-manifest.json"
    empty_manifest.write_text(
        json.dumps({"schema": glm_stage.WORK_MANIFEST_SCHEMA, "items": []})
    )
    rc = glm_stage.main(
        [
            "--data-dir",
            str(data_dir),
            "stage",
            "--year",
            "2012",
            "--from-manifest",
            str(empty_manifest),
            "--dry-run",
        ]
    )
    assert rc == 2
    output = capsys.readouterr().out
    assert "missing PDF directory" in output
    assert "missing_dirs=1" in output


def test_manifest_terminal_skip_requires_current_identity_source_count_and_provenance(data_dir):
    from analyzer.persistence.database import Database

    complete = [f"empty-{i}" for i in range(11)] + ["success", "invalid"]
    outstanding = ["old-generation", "wrong-hash", "unbound", "wrong-source", "wrong-count", "bad-provenance", "empty-with-rows"]
    db_path, digests = seed_house_queue(data_dir, complete + outstanding)
    db = Database(db_path)
    for doc_id in complete + outstanding:
        status = "no_txs" if doc_id.startswith("empty") else "invalid" if doc_id == "invalid" else "success"
        digest = "other" if doc_id == "wrong-hash" else None if doc_id == "unbound" else digests[doc_id]
        generation = "old" if doc_id == "old-generation" else None if doc_id == "unbound" else "current"
        count = 0 if status != "success" else 2 if doc_id == "wrong-count" else 1
        ocr_zero_rows.record_parse_run(
            db.conn, doc_id, 2024, status, count, count,
            parser_version="v1-glm53-vision", engines_attempted="visionb",
            artifact_sha256=digest, ingestion_generation=generation,
        )
        if status == "success" or doc_id == "empty-with-rows":
            db.conn.execute(
                """INSERT INTO transactions (
                    doc_id, source, chamber, source_record_id, source_row_id,
                    transaction_date, disclosure_date, official_filing_date,
                    artifact_sha256, ingestion_generation
                ) VALUES (?, ?, 'House', ?, ?, '2024-01-15', '2024-02-01', '2024-02-01', ?, ?)""",
                [doc_id, "house_pdf" if doc_id == "wrong-source" else "gemini_ocr",
                 doc_id, None if doc_id == "bad-provenance" else f"{doc_id}:row:1", digest, generation],
            )
    db.close()
    items = [dict(doc_id=d, year=2024, artifact_sha256=digests[d], ingestion_generation="current") for d in complete + outstanding]
    candidates, notes = glm_stage.select_candidates_from_manifest(items, 2024, 100, data_dir, check_canonical=True)
    assert candidates == outstanding
    assert notes == []
    assert len(items) - len(candidates) == 13
    # The legacy manual directory selector retains its documented semantics.
    assert "old-generation" in glm_stage.canonical_parsed_doc_ids(db_path)


def test_archive_year_queue_export_deduplicates_scoped_and_default_work(data_dir):
    db_path, digests = seed_house_queue(data_dir, ["8216835"], archive_year=2018, filing_year=2020)
    expected = [("8216835", 2018, str(data_dir / "2018/pdfs/8216835.pdf"))]
    assert ocr_zero_rows.get_ocr_work_items(db_path=str(db_path), data_dir=data_dir) == expected
    assert ocr_zero_rows.get_ocr_work_items(db_path=str(db_path), data_dir=data_dir, year=2018) == expected
    assert ocr_zero_rows.get_ocr_work_items(db_path=str(db_path), data_dir=data_dir, year=2020) == []
    manifest = ocr_zero_rows.build_work_manifest(db_path=str(db_path), data_dir=data_dir)
    assert manifest["items"] == [dict(doc_id="8216835", year=2018, archive_year=2018, artifact_sha256=digests["8216835"], ingestion_generation="current")]


def test_legacy_cross_year_manifest_stage_uses_one_bound_artifact(data_dir):
    _, digests = seed_house_queue(data_dir, ["8216835"], archive_year=2018, filing_year=2020)
    pdf = data_dir / "2018/pdfs/8216835.pdf"
    snapshots = []

    def read_fn(path, page_count):
        snapshots.append((Path(path).read_bytes(), page_count))
        return GLM_OUTPUT_ONE_ROW

    item = {"doc_id": "8216835", "year": 2020, "artifact_sha256": None,
            "ingestion_generation": None}
    result = glm_stage.stage_batch(2020, 10, data_dir=data_dir, manifest=[item], read_fn=read_fn)
    assert result["staged"] == 1 and result["missing_pdfs"] == result["missing_dirs"] == 0
    assert snapshots == [(pdf.read_bytes(), 1)]
    record = glm_stage.load_staging_record(data_dir, 2020, "8216835")
    assert record["year"] == 2020 and record["archive_year"] == 2018
    assert record["pdf_sha256"] == digests["8216835"] and record["ingestion_generation"] == "current"
    assert glm_stage.load_staging_record(data_dir, 2018, "8216835") is None
    repeat = glm_stage.stage_batch(2020, 10, data_dir=data_dir, manifest=[item], dry_run=True)
    assert repeat["candidates"] == repeat["missing_dirs"] == repeat["missing_pdfs"] == 0
    regrouped = {**item, "year": 2018, "archive_year": 2018,
                 "artifact_sha256": digests["8216835"], "ingestion_generation": "current"}
    assert glm_stage.select_candidates_from_manifest([regrouped], 2018, 10, data_dir) == ([], [])


def test_manifest_refuses_wrong_hash_generation_and_unrecorded_cross_year(data_dir):
    from analyzer.persistence.database import Database

    db_path, digests = seed_house_queue(data_dir, ["bound"], archive_year=2018, filing_year=2020)
    base = dict(doc_id="bound", year=2020, artifact_sha256=digests["bound"], ingestion_generation="current")
    for field, value in [("artifact_sha256", "wrong"), ("ingestion_generation", "old"), ("archive_year", 2017)]:
        candidates, notes = glm_stage.select_candidates_from_manifest([dict(base, **{field: value})], 2020, 10, data_dir)
        assert candidates == [] and len(notes) == 1
        assert "artifact binding refused" in notes[0] and "has no local PDF" not in notes[0]
    db = Database(db_path)
    db.conn.execute("DELETE FROM house_pdf_artifacts")
    db.close()
    # An unrelated same-ID PDF elsewhere must never satisfy the queue.
    make_pdf(data_dir / "2017/pdfs/bound.pdf", pages=2)
    candidates, notes = glm_stage.select_candidates_from_manifest([dict(doc_id="bound", year=2020)], 2020, 10, data_dir)
    assert candidates == [] and "recorded House acquisition" in notes[0]
    result = glm_stage.stage_batch(2020, 10, data_dir=data_dir, manifest=[dict(doc_id="bound", year=2020)], dry_run=True)
    assert result["blocked_artifacts"] == 1 and result["missing_pdfs"] == 0
    (data_dir / "2018/pdfs/bound.pdf").unlink()
    candidates, notes = glm_stage.select_candidates_from_manifest([dict(doc_id="bound", year=2020)], 2020, 10, data_dir)
    assert candidates == [] and "has no local PDF" in notes[0]


def test_manifest_snapshot_hash_is_checked_before_model_read(data_dir):
    pdf = make_pdf(data_dir / "2024/pdfs/changed.pdf")
    calls = []
    record = glm_stage.build_staging_record(
        "changed", 2024, pdf, None, read_fn=lambda *args: calls.append(args),
        artifact_identity=dict(archive_year=2024, artifact_sha256="not-the-snapshot", ingestion_generation="current"),
    )
    assert record["parse_status"] == "error" and "changed after manifest selection" in record["error"]
    assert calls == []


@pytest.mark.parametrize("binding", ["old-generation", "unbound", "wrong-archive"])
def test_manifest_blocks_incompatible_staged_identity_without_mutating_record(data_dir, binding):
    _, digests = seed_house_queue(data_dir, ["stale"])
    pdf = glm_stage.default_pdf_path(data_dir, 2024, "stale")
    record = glm_stage.build_staging_record("stale", 2024, pdf, None, read_fn=lambda *_: GLM_OUTPUT_ONE_ROW)
    if binding != "unbound":
        record.update(archive_year=2023 if binding == "wrong-archive" else 2024,
                      ingestion_generation="current" if binding == "wrong-archive" else "old")
    record["audit"] = "pass"  # opaque field retained from historical records
    glm_stage.write_staging_record(data_dir, record)
    staged_path = glm_stage.staging_record_path(data_dir, 2024, "stale")
    before = staged_path.read_bytes()
    item = {"doc_id": "stale", "year": 2024, "archive_year": 2024,
            "artifact_sha256": digests["stale"], "ingestion_generation": "current"}
    candidates, notes = glm_stage.select_candidates_from_manifest([item], 2024, 10, data_dir)
    assert candidates == [] and "evidence reconciliation required" in notes[0]
    assert staged_path.read_bytes() == before
    assert not list((glm_stage.staging_root(data_dir) / "attempts").glob("*"))


def test_manifest_does_not_treat_two_unbound_same_hash_records_as_complete(data_dir):
    seed_year(data_dir, 2024, ["legacy"])
    record = glm_stage.build_staging_record("legacy", 2024,
        glm_stage.default_pdf_path(data_dir, 2024, "legacy"), None,
        read_fn=lambda *_: GLM_OUTPUT_ONE_ROW)
    glm_stage.write_staging_record(data_dir, record)
    candidates, notes = glm_stage.select_candidates_from_manifest(
        [dict(doc_id="legacy", year=2024)], 2024, 10, data_dir)
    assert candidates == [] and "evidence reconciliation required" in notes[0]


@pytest.mark.parametrize("workers", [1, 2])
def test_cli_non_dry_run_reports_blocked_artifacts_for_every_worker_path(data_dir, monkeypatch, capsys, workers):
    seed_year(data_dir, 2024, ["mismatch"])
    path = data_dir / "work-manifest.json"
    path.write_text(json.dumps(dict(schema=glm_stage.WORK_MANIFEST_SCHEMA, items=[
        dict(doc_id="mismatch", year=2024, artifact_sha256="wrong")
    ])))
    monkeypatch.setattr(glm_stage.VisionBConfig, "from_env", lambda: SimpleNamespace(model="synthetic"))
    monkeypatch.setattr(glm_stage, "build_staging_record", lambda *a, **k: pytest.fail("blocked artifact read"))
    result = glm_stage.main(["--data-dir", str(data_dir), "stage", "--year", "2024",
                             "--from-manifest", str(path), "--workers", str(workers)])
    assert result == 2
    output = capsys.readouterr().out
    assert "blocked_artifacts=1" in output and "errors=0" in output


@pytest.mark.parametrize("link_kind", ["file", "directory", "internal-file"])
def test_manifest_symlinks_never_reach_model(data_dir, tmp_path, link_kind, private_read_spy):
    seed_year(data_dir, 2024, ["private"])
    pdf = glm_stage.default_pdf_path(data_dir, 2024, "private")
    private = make_pdf(tmp_path / "outside/private.pdf", pages=2)
    if link_kind == "directory":
        pdf.unlink()
        pdf.parent.rmdir()
        pdf.parent.symlink_to(private.parent, target_is_directory=True)
    else:
        if link_kind == "internal-file":
            private = make_pdf(data_dir / "internal/private.pdf", pages=2)
        pdf.unlink()
        pdf.symlink_to(private)
    calls = []
    private_reads = private_read_spy(private.parent)
    result = glm_stage.stage_batch(2024, 10, data_dir=data_dir,
        manifest=[dict(doc_id="private", year=2024)], read_fn=lambda *a: calls.append(a))
    assert private_reads == []
    assert result["blocked_artifacts"] == 1 and result["staged"] == 0
    assert calls == []


def test_snapshot_read_is_root_anchored_during_directory_retarget(data_dir, tmp_path, monkeypatch):
    seed_year(data_dir, 2024, ["race"])
    pdf = glm_stage.default_pdf_path(data_dir, 2024, "race")
    safe_bytes = pdf.read_bytes()
    private = make_pdf(tmp_path / "outside/race.pdf", pages=2)
    real_open = ocr_zero_rows.os.open
    retargeted = []

    def open_then_retarget(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if path == "pdfs" and not retargeted:
            pdf.parent.rename(data_dir / "pinned-pdfs")
            pdf.parent.symlink_to(private.parent, target_is_directory=True)
            retargeted.append(True)
        return fd

    monkeypatch.setattr(ocr_zero_rows.os, "open", open_then_retarget)
    assert ocr_zero_rows.read_work_artifact(data_dir, pdf) == safe_bytes
    assert retargeted
    with pytest.raises(OSError):
        ocr_zero_rows.read_work_artifact(data_dir, pdf)


def test_snapshot_rejects_file_symlink_swapped_at_open(data_dir, tmp_path, monkeypatch):
    seed_year(data_dir, 2024, ["race"])
    pdf = glm_stage.default_pdf_path(data_dir, 2024, "race")
    private = make_pdf(tmp_path / "outside/race.pdf", pages=2)
    real_open = ocr_zero_rows.os.open

    def retarget_then_open(path, flags, *args, **kwargs):
        if path == "race.pdf":
            pdf.unlink()
            pdf.symlink_to(private)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(ocr_zero_rows.os, "open", retarget_then_open)
    calls = []
    record = glm_stage.build_staging_record("race", 2024, pdf, None,
        data_dir=data_dir, read_fn=lambda *a: calls.append(a))
    assert record["parse_status"] == "error" and calls == []


def test_approved_data_root_symlink_is_pinned_before_manifest_read(data_dir, tmp_path, monkeypatch):
    seed_year(data_dir, 2024, ["safe"])
    safe_bytes = glm_stage.default_pdf_path(data_dir, 2024, "safe").read_bytes()
    outside = tmp_path / "outside"
    make_pdf(outside / "2024/pdfs/safe.pdf", pages=2)
    alias = tmp_path / "approved-root"
    alias.symlink_to(data_dir, target_is_directory=True)
    assert ocr_zero_rows.read_work_artifact(alias, alias / "2024/pdfs/safe.pdf") == safe_bytes
    resolve = glm_stage.manifest_artifact

    def retarget_root_then_resolve(*args, **kwargs):
        alias.unlink()
        alias.symlink_to(outside, target_is_directory=True)
        return resolve(*args, **kwargs)

    monkeypatch.setattr(glm_stage, "manifest_artifact", retarget_root_then_resolve)
    seen = []

    def read_fn(snapshot, pages):
        seen.append((Path(snapshot).read_bytes(), pages))
        return GLM_OUTPUT_ONE_ROW

    result = glm_stage.stage_batch(2024, 10, data_dir=alias,
        manifest=[dict(doc_id="safe", year=2024)], read_fn=read_fn)
    assert result["staged"] == 1 and seen == [(safe_bytes, 1)]


@pytest.mark.parametrize("workers", [1, 2])
def test_operation_root_survives_physical_rename_and_external_replacement(
    data_dir, tmp_path, monkeypatch, private_read_spy, workers
):
    seed_year(data_dir, 2024, ["safe"])
    safe_bytes = glm_stage.default_pdf_path(data_dir, 2024, "safe").read_bytes()
    outside = tmp_path / "private"
    make_pdf(outside / "2024/pdfs/safe.pdf", pages=2)
    private_reads = private_read_spy(outside)
    moved = tmp_path / "original-root"
    select = glm_stage.select_candidates_from_manifest
    root_fds = []

    def select_then_replace(*args, **kwargs):
        result = select(*args, **kwargs)
        root_fds.append(args[3].fd)
        data_dir.rename(moved)
        data_dir.symlink_to(outside, target_is_directory=True)
        return result

    monkeypatch.setattr(glm_stage, "select_candidates_from_manifest", select_then_replace)
    seen = []

    def read_fn(snapshot, pages):
        seen.append((Path(snapshot).read_bytes(), pages))
        return GLM_OUTPUT_ONE_ROW

    result = glm_stage.stage_batch(2024, 10, data_dir=data_dir, workers=workers,
        manifest=[dict(doc_id="safe", year=2024)], read_fn=read_fn)
    assert private_reads == []
    assert result["staged"] == 1 and seen == [(safe_bytes, 1)]
    assert glm_stage.load_staging_record(moved, 2024, "safe")["pages"] == 1
    assert not (outside / "staging").exists()
    for fd in root_fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_operation_root_fd_closes_when_selection_raises(data_dir, monkeypatch):
    seed_year(data_dir, 2024, ["safe"])
    fds = []

    def fail(*args, **kwargs):
        fds.append(args[3].fd)
        raise RuntimeError("synthetic selection failure")

    monkeypatch.setattr(glm_stage, "select_candidates_from_manifest", fail)
    with pytest.raises(RuntimeError, match="synthetic selection failure"):
        glm_stage.stage_batch(2024, 10, data_dir=data_dir,
            manifest=[dict(doc_id="safe", year=2024)])
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


# --------------------------------------------------------------------------
# finding 11: workers cap (Z.AI allows 2 streams; overrides are refused)
# --------------------------------------------------------------------------


def test_workers_above_two_stream_budget_refused(data_dir):
    seed_year(data_dir, 2024, ["w1"])
    outputs = {"w1": GLM_OUTPUT_ONE_ROW}
    with pytest.raises(ValueError, match="2 concurrent vision streams"):
        glm_stage.stage_batch(
            2024, 5, data_dir=data_dir,
            read_fn=read_fn_from_outputs(outputs), workers=3,
        )
    with pytest.raises(ValueError):
        glm_stage.stage_batch(
            2024, 5, data_dir=data_dir,
            read_fn=read_fn_from_outputs(outputs), workers=0,
        )
    # workers=2 is exactly the budget and must be accepted.
    result = glm_stage.stage_batch(
        2024, 5, data_dir=data_dir,
        read_fn=read_fn_from_outputs(outputs), workers=2, cooldown=0,
    )
    assert result["staged"] == 1


def test_cli_stage_workers_override_refused(data_dir, capsys):
    seed_year(data_dir, 2024, ["w2"])
    rc = glm_stage.main(
        ["--data-dir", str(data_dir), "stage", "--year", "2024", "--workers", "8"]
    )
    assert rc == 2
    assert "workers=8 refused" in capsys.readouterr().err
