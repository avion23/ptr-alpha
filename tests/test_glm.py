"""Z.AI vision lane contract: request shape, failure kinds, staging record, parse-run identity.

Synthetic artifacts only; no network and no database.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pytest

from analyzer.ocr import common, glm, workers
from analyzer.ocr.contracts import (
    ExtractionLane,
    ExtractionOutcome,
    FailureKind,
    WorkEnvelope,
    failure_outcome,
    task_key,
)
from analyzer.ocr.glm import ReadErrorKind, VisionBConfig, VisionReadError

DATA_URL = "data:image/png;base64,UEEx"
ENV = {"VISION_B_BASE_URL": "http://visionb.invalid/v1/", "VISION_B_MODEL": "glm-5.3-flash"}
ONE_ROW = (
    'SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\nROW: {"asset": "Apple Inc. (AAPL)", '
    '"type": "Purchase", "date": "01/15/24", "notif_date": "01/20/24", "amount_raw": "$1,001 - $15,000", '
    '"owner": "SP", "account": null, "instrument_type": "unknown", "raw_cells": {"Asset": "Apple Inc. (AAPL)"}}\n'
)
NO_TXS = "SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\nNO_TRANSACTIONS\n"


def make_pdf(path: Path, pages: int = 1) -> Path:
    """Minimal blank-page PDF that poppler (pdfinfo/pdftoppm) can read."""
    objs = {1: "<< /Type /Catalog /Pages 2 0 R >>",
            2: f"<< /Type /Pages /Kids [{' '.join(f'{3 + i} 0 R' for i in range(pages))}] /Count {pages} >>"}
    for i in range(pages):
        objs[3 + i] = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>"
    body, offsets = ["%PDF-1.4"], {}
    for number in sorted(objs):
        offsets[number] = sum(len(segment) + 1 for segment in body)
        body.append(f"{number} 0 obj {objs[number]} endobj")
    xref_at = sum(len(segment) + 1 for segment in body)
    size = len(objs) + 1
    body += ["xref", f"0 {size}", "0000000000 65535 f "]
    body += [f"{offsets[number]:010d} 00000 n " for number in range(1, size)]
    body += ["trailer", f"<< /Size {size} /Root 1 0 R >>", "startxref", str(xref_at), "%%EOF"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(body), encoding="ascii")
    return path


class _Response:
    def __init__(self, status=200, content=NO_TXS, finish_reason="stop", text=None):
        self.status_code = status
        self._body = {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
        self.text = json.dumps(self._body) if text is None else text

    def json(self):
        return self._body


@pytest.fixture
def post(monkeypatch):
    """Replace the HTTP call; returns the list of captured requests."""
    calls = []

    def install(response):
        remaining = list(response) if isinstance(response, list) else None

        def fake_post(url, *, json=None, headers=None, timeout=None):
            calls.append({"url": url, "payload": json, "headers": headers, "timeout": timeout})
            if remaining is not None:
                item = remaining.pop(0)
            else:
                item = response
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(glm.requests, "post", fake_post)
        return calls

    return install


def bound_work(tmp_path, monkeypatch, pages=1) -> WorkEnvelope:
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    pdf = make_pdf(tmp_path / "artifact" / "8200001.pdf", pages)
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    recipe = workers.extraction_recipe(ExtractionLane.GLM)
    return WorkEnvelope(task_key("8200001", 2024, "g", digest, recipe, ExtractionLane.GLM), str(uuid4()),
                        "8200001", 2024, "g", digest, str(pdf), "Jane Doe", "2024-02-01", pages, recipe,
                        ExtractionLane.GLM)


def test_request_sends_pages_in_order_prompt_last_with_low_effort_budget(post):
    calls = post(_Response())
    config = VisionBConfig.from_env({**ENV, "VISION_B_API_KEY": "k"})
    pages = [DATA_URL, DATA_URL + "y", DATA_URL + "z"]
    assert glm.read_pages(pages, config) == NO_TXS
    request, = calls
    assert request["url"] == "http://visionb.invalid/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer k"
    assert request["timeout"] == (10.0, 120 + 60 * 3)
    payload = request["payload"]
    assert (payload["model"], payload["temperature"], payload["reasoning_effort"]) == ("glm-5.3-flash", 0, "low")
    assert payload["max_tokens"] == 131072
    content = payload["messages"][0]["content"]
    assert [part["image_url"]["url"] for part in content[:-1]] == pages
    assert content[-1]["text"].startswith(glm.lean_prompt(common.PROMPT))
    assert "exactly 3 page images" in content[-1]["text"]


def test_other_models_get_no_reasoning_effort_and_a_page_sized_budget(post):
    calls = post(_Response())
    glm.read_pages([DATA_URL] * 3, VisionBConfig("http://visionb.invalid", "stub", timeout=0.5))
    payload = calls[0]["payload"]
    assert "reasoning_effort" not in payload
    assert payload["messages"][0]["content"][-1]["text"].startswith(glm.lean_prompt(common.PROMPT))
    assert payload["max_tokens"] == 16384 and calls[0]["timeout"] == (10.0, 0.5)
    assert glm.request_max_tokens(1, "stub") == 16384
    assert glm.request_max_tokens(10_000, "stub") == 131072
    assert glm.request_timeout(40, None) == 600  # one hung connection holds a worker ten minutes at most


def test_a_rate_limited_request_waits_and_is_sent_again_without_failing_the_read(post, monkeypatch):
    waits = []
    monkeypatch.setattr(glm.time, "sleep", waits.append)
    limited = _Response(429, text='{"error":{"code":"1302","message":"Rate limit reached for requests"}}')
    calls = post([limited, limited, _Response()])
    assert glm.read_pages([DATA_URL], VisionBConfig("http://visionb.invalid", "stub")) == NO_TXS
    assert len(calls) == 3 and waits == [10, 20]


def test_chunks_of_one_read_run_concurrently_but_never_exceed_the_request_slots(monkeypatch):
    import threading
    import time as real_time

    active, peak, lock = 0, 0, threading.Lock()

    def slow_post(url, *, json=None, headers=None, timeout=None):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        real_time.sleep(0.05)
        with lock:
            active -= 1
        text = json["messages"][0]["content"][-1]["text"]
        first = int(text.split("physical PDF pages ")[1].split()[0])
        count = len(json["messages"][0]["content"]) - 1
        body = "SCHEMA: 4\nMEMBER: J\nPAGES: 12\n" + "".join(
            f"PAGE: {n}\nNO_TRANSACTIONS\n" for n in range(first, first + count))
        return _Response(content=body)

    monkeypatch.setattr(glm.requests, "post", slow_post)
    config = VisionBConfig("http://visionb.invalid", "stub", pages_per_request=1)
    text = glm.read_pages([DATA_URL] * 12, config)
    assert [line for line in text.splitlines() if line.startswith("PAGE: ")] == [f"PAGE: {n}" for n in range(1, 13)]
    assert 1 < peak <= glm.REQUEST_SLOTS


@pytest.mark.parametrize(("env", "message"), [
    ({}, "not configured"),
    ({**ENV, "VISION_B_TIMEOUT": "soon"}, "VISION_B_TIMEOUT"),
    ({**ENV, "VISION_B_TIMEOUT": "0"}, "VISION_B_TIMEOUT"),
])
def test_missing_or_invalid_settings_are_config_errors(env, message):
    with pytest.raises(VisionReadError, match=message) as error:
        VisionBConfig.from_env(env)
    assert error.value.kind is ReadErrorKind.CONFIG


@pytest.mark.parametrize(("status", "body", "kind"), [
    (500, "Internal Error", "transient"),
    (500, '{"error":{"code":"1200","message":"API Call Error"}}', "transient"),
    (429, "Rate limit reached for requests", "quota"),
    (503, '{"error":{"code":"1302","message":"Rate limit reached for requests"}}', "quota"),
    (402, '{"error":{"code":"1113","message":"Insufficient balance or no resource package. Please recharge."}}', "quota"),
    (429, '{"error":{"code":"1305","message":"The service may be temporarily overloaded, please try again later"}}', "transient"),
    (429, '{"error":{"code":"1309","message":"Your GLM Coding Plan package has expired and is temporarily unavailable."}}', "auth"),
    (429, '{"error":{"code":"1311","message":"Your current subscription plan does not yet include access to glm-5.3-flash"}}', "auth"),
    (401, '{"error":{"code":"1002","message":"Invalid API key"}}', "auth"),
    (403, '{"error":{"code":"1220","message":"You do not have permission to access this API"}}', "auth"),
    (400, '{"error":{"code":"1261","message":"Prompt too long"}}', "permanent"),
])
def test_documented_http_failures_classify_and_keep_a_bounded_body(post, monkeypatch, status, body, kind):
    monkeypatch.setattr(glm, "RATE_LIMIT_WAITS", ())  # a 1302 is retried in production; here it is classified
    post(_Response(status=status, text=body + " " + "x" * 600))
    sink = []
    with pytest.raises(VisionReadError) as error:
        glm.read_pages([DATA_URL], VisionBConfig.from_env(ENV), response_sink=sink.append)
    assert error.value.kind.value == kind
    assert body[:40] in str(error.value) and len(str(error.value)) < 500
    assert sink == [body + " " + "x" * 600]  # the full body is evidence


@pytest.mark.parametrize(("finish_reason", "kind"), [
    ("length", ReadErrorKind.TRUNCATED), ("sensitive", ReadErrorKind.PERMANENT),
    ("model_context_window_exceeded", ReadErrorKind.PERMANENT), ("network_error", ReadErrorKind.TRANSIENT),
])
def test_only_a_complete_stop_is_a_reading(post, finish_reason, kind):
    post(_Response(content=ONE_ROW, finish_reason=finish_reason))
    with pytest.raises(VisionReadError) as error:
        glm.read_pages([DATA_URL], VisionBConfig.from_env(ENV))
    assert error.value.kind is kind
    post(_Response(content=ONE_ROW, finish_reason=None))
    assert glm.read_pages([DATA_URL], VisionBConfig.from_env(ENV)) == ONE_ROW


def test_transport_failures_empty_and_malformed_envelopes_are_transient(post):
    config = VisionBConfig.from_env(ENV)
    for response in (glm.requests.ConnectionError("refused"), _Response(content=" "), _Response(text="{}")):
        if isinstance(response, _Response) and response.text == "{}":
            response._body = {}
        post(response)
        with pytest.raises(VisionReadError) as error:
            glm.read_pages([DATA_URL], config)
        assert error.value.kind is ReadErrorKind.TRANSIENT


def test_rasterizer_renders_every_page_in_order(tmp_path):
    urls = glm.rasterize_page_data_urls(make_pdf(tmp_path / "three.pdf", pages=3))
    assert len(urls) == 3 and all(url.startswith("data:image/png;base64,iVBOR") for url in urls)
    assert 8.5 * glm.RENDER_DPI <= 6000 and 11 * glm.RENDER_DPI <= 6000  # documented image cap


def test_failure_kinds_map_exhaustively_and_only_a_broken_binding_is_permanent():
    outcomes = {kind: failure_outcome(kind) for kind in FailureKind}
    assert outcomes == {
        FailureKind.RATE_LIMITED: ExtractionOutcome.RETRY_WAIT,
        FailureKind.TRANSIENT_IO: ExtractionOutcome.RETRY_WAIT,
        FailureKind.PROVIDER_ERROR: ExtractionOutcome.NEEDS_REVIEW,
        FailureKind.PARSE_ERROR: ExtractionOutcome.NEEDS_REVIEW,
        FailureKind.UNEXPECTED: ExtractionOutcome.NEEDS_REVIEW,
        FailureKind.WRONG_DOCUMENT: ExtractionOutcome.BLOCKED,
    }
    assert {kind: workers._read_failure(kind) for kind in ReadErrorKind} == {
        ReadErrorKind.QUOTA: FailureKind.RATE_LIMITED,
        ReadErrorKind.TRANSIENT: FailureKind.TRANSIENT_IO,
        ReadErrorKind.AUTH: FailureKind.PROVIDER_ERROR,
        ReadErrorKind.CONFIG: FailureKind.PROVIDER_ERROR,
        ReadErrorKind.PERMANENT: FailureKind.PROVIDER_ERROR,
        ReadErrorKind.TRUNCATED: FailureKind.PARSE_ERROR,
        ReadErrorKind.PARSE: FailureKind.PARSE_ERROR,
    }


@pytest.mark.parametrize(("response", "outcome", "failure_kind", "error_kind", "retry_after"), [
    (_Response(content=ONE_ROW), ExtractionOutcome.CANDIDATE, None, None, None),
    (_Response(content=NO_TXS), ExtractionOutcome.CANDIDATE, None, None, None),
    (_Response(status=429, text="Rate limit reached"), ExtractionOutcome.RETRY_WAIT, "rate_limited", "quota", 60.0),
    (_Response(status=502, text="bad gateway"), ExtractionOutcome.RETRY_WAIT, "transient_io", "transient", 60.0),
    (_Response(status=401, text="Invalid API key"), ExtractionOutcome.NEEDS_REVIEW, "provider_error", "auth", None),
    (_Response(content=ONE_ROW, finish_reason="length"), ExtractionOutcome.NEEDS_REVIEW, "parse_error", "truncated", None),
    (_Response(content="I cannot read this."), ExtractionOutcome.NEEDS_REVIEW, "parse_error", "parse", None),
])
def test_worker_publishes_one_classified_result_per_read(
        tmp_path, monkeypatch, post, response, outcome, failure_kind, error_kind, retry_after):
    work = bound_work(tmp_path, monkeypatch)
    calls = post(response)
    result = workers.load_result(workers.extract_document(work, str(tmp_path / "pipeline")))
    assert len(calls) == 1  # one read; the queue, not the worker, decides on another
    assert (result.outcome, result.retry_after) == (outcome, retry_after)
    assert result.evidence.get("failure_kind") == failure_kind
    assert result.evidence["provider_responses"] == [response.text]
    record = result.evidence["staging_record"]
    assert record["error_kind"] == error_kind
    assert (record["doc_id"], record["pdf_sha256"], record["model"], record["render_dpi"]) == (
        "8200001", work.artifact_sha256, "glm-5.3-flash", glm.RENDER_DPI)
    assert record["parser_version"] == "v1-glm53-vision" and record["extraction_recipe"] == work.extraction_recipe
    assert json.loads(Path(result.evidence["staging_path"]).read_text()) == record
    if outcome is ExtractionOutcome.CANDIDATE:
        assert record["parse_status"] == ("success" if result.rows else "no_txs")
        assert result.rows == record["rows"] and result.raw_response == record["raw_output"]
    else:
        assert record["parse_status"] == "error" and result.rows == []


def test_unconfigured_endpoint_and_broken_binding(tmp_path, monkeypatch, post):
    work = bound_work(tmp_path, monkeypatch)
    calls = post(_Response())
    monkeypatch.delenv("VISION_B_BASE_URL")
    result = workers.load_result(workers.extract_document(work, str(tmp_path / "pipeline")))
    # The recipe binds the model, not the URL: the read fails as a provider error.
    assert (result.outcome, result.evidence["failure_kind"]) == (ExtractionOutcome.NEEDS_REVIEW, "provider_error")
    Path(work.artifact_path).write_bytes(make_pdf(tmp_path / "other.pdf", pages=2).read_bytes())
    result = workers.load_result(workers.extract_document(work, str(tmp_path / "pipeline")))
    assert (result.outcome, result.evidence["failure_kind"]) == (ExtractionOutcome.BLOCKED, "wrong_document")
    assert result.detail != "extraction recipe changed"
    assert calls == []


def test_recipe_changed_blocked_detail_matches_requeue_contract(tmp_path, monkeypatch):
    from dataclasses import replace
    from analyzer.ocr import coordinator
    from analyzer.persistence.database import Database

    work = bound_work(tmp_path, monkeypatch)
    stale = replace(work, extraction_recipe=work.extraction_recipe + ":stale")
    path = workers.extract_document(stale, str(tmp_path / "pipeline"))
    result = workers.load_result(path)
    assert result.outcome is ExtractionOutcome.BLOCKED
    assert result.evidence["failure_kind"] == "wrong_document"
    assert result.detail == "extraction recipe changed"
    with Database(tmp_path / "requeue.duckdb") as db:
        db.work.register(stale)
        claimed = db.work.claim(stale.task_id)
        stale_res = replace(result, work=claimed)
        res_path = workers._publish(stale_res, str(tmp_path / "pipeline"))
        receipt, _ = coordinator._register_receipt(db, stale_res, Path(res_path))
        db.work.finish(receipt, "blocked", stale_res.detail)
        db.work.requeue(claimed.task_id)
        status = db.conn.execute(
            "SELECT status FROM extraction_work WHERE task_id = ?", [claimed.task_id]
        ).fetchone()[0]
        assert status == "pending"


def test_parse_run_identity_of_the_lane_is_pinned(tmp_path, monkeypatch):
    """A run of this lane is classified gemini_ocr from the ``visionb`` engine prefix,
    and that is the source stored with the run; a changed string drops canonical rows."""
    import re

    from analyzer.ocr import ingestion
    from analyzer.ocr.contracts import ResultBundle
    from analyzer.ocr.coordinator import _engine_model_for
    from analyzer.persistence.database import Database
    from analyzer.persistence.parse_run_repository import ParseSource, parse_run_source

    work = bound_work(tmp_path, monkeypatch)
    parser_version = workers.row_validated_version(work.extraction_recipe)
    assert re.fullmatch(r"bound-extraction-v1:glm:[0-9a-f]{64}", work.extraction_recipe)
    assert re.fullmatch(r"row-validated-v1:glm:[0-9a-f]{64}", parser_version)
    result = ResultBundle(work, ExtractionOutcome.CANDIDATE, [], NO_TXS,
                          {"staging_record": {"model": "glm-5.3-flash"}})
    engines_attempted = _engine_model_for(result)
    assert engines_attempted == "visionb/glm-5.3-flash"
    assert glm.GLM_PARSER_VERSION == "v1-glm53-vision"
    assert parse_run_source(parser_version, engines_attempted) is ParseSource.GEMINI_OCR
    with Database(tmp_path / "source.duckdb") as db:
        ingestion.record_parse_run(db.conn, "pinned", 2024, "no_txs", 0, 0,
                                   parser_version=parser_version,
                                   engines_attempted=engines_attempted)
        assert db.conn.execute(
            "SELECT source FROM pdf_parse_runs WHERE doc_id = 'pinned'").fetchone() == ("gemini_ocr",)


def test_staging_record_hash_ignores_review_stamps_of_older_records():
    record = {"doc_id": "1", "rows": [], "audit": None}
    stamped = {**record, "audit": "pass", "audited_at_utc": "2026-10-20T00:00:00Z", "asset_review": True}
    assert glm.staging_record_sha256(stamped) == glm.staging_record_sha256(record)
    assert glm.staging_record_sha256({**record, "rows": [["x"]]}) != glm.staging_record_sha256(record)


def _chunk_response(pages, member="Jane Doe", total=None):
    body = [f"SCHEMA: 4", f"MEMBER: {member}", f"PAGES: {total if total is not None else max(pages)}"]
    for page in pages:
        body.append(f"PAGE: {page}")
        body.append("NO_TRANSACTIONS")
    return _Response(content="\n".join(body) + "\n")


def test_long_low_effort_reads_are_chunked_and_merged(post, monkeypatch):
    monkeypatch.setattr(glm, "REQUEST_SLOTS", 1)  # one chunk at a time, so the stub answers in order
    calls = post([_chunk_response(range(1, 9), total=20), _chunk_response(range(9, 17), total=20),
                  _chunk_response(range(17, 21), total=20)])
    sink: list[str] = []
    pages = [DATA_URL] * 20
    text = glm.read_pages(
        pages, VisionBConfig.from_env({**ENV, "VISION_B_PAGES_PER_REQUEST": "8"}), response_sink=sink.append)

    assert len(calls) == 3
    image_counts = [len([p for p in call["payload"]["messages"][0]["content"] if "image_url" in p])
                    for call in calls]
    assert image_counts == [8, 8, 4]
    for call in calls:
        binding = call["payload"]["messages"][0]["content"][-1]["text"]
        assert binding.startswith(glm.lean_prompt(common.PROMPT))
    first, second, third = (call["payload"]["messages"][0]["content"][-1]["text"] for call in calls)
    assert "pages 1 through 8 of a 20-page document" in first
    assert "pages 9 through 16 of a 20-page document" in second
    assert "pages 17 through 20 of a 20-page document" in third
    assert len(sink) == 3

    parsed = common.parse_gemini_output(text, expected_page_count=20)
    assert parsed.page_count == 20
    assert parsed.covered_pages == frozenset(range(1, 21))


def test_chunk_answering_with_one_based_pages_is_renumbered(post, monkeypatch):
    monkeypatch.setattr(glm, "REQUEST_SLOTS", 1)
    calls = post([_chunk_response(range(1, 9), total=20),
                  _chunk_response(range(1, 9), total=20),  # model ignores the binding
                  _chunk_response(range(1, 5), total=20)])
    text = glm.read_pages([DATA_URL] * 20, VisionBConfig.from_env({**ENV, "VISION_B_PAGES_PER_REQUEST": "8"}))

    parsed = common.parse_gemini_output(text, expected_page_count=20)
    assert parsed.covered_pages == frozenset(range(1, 21))


def test_eight_or_fewer_pages_stay_one_request(post):
    calls = post([_Response()])
    glm.read_pages([DATA_URL] * glm.MAX_PAGES_PER_REQUEST, VisionBConfig.from_env(ENV))
    assert len(calls) == 1
    assert f"exactly {glm.MAX_PAGES_PER_REQUEST} page images" in calls[0]["payload"]["messages"][0]["content"][-1]["text"]
