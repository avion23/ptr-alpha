"""Tests for native Gemini Flash vision lane, validation invariants, empty supersession, and overlay cleanup."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
import time as real_time
import urllib.error
from datetime import date
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest

from analyzer.ocr import common, coordinator, gemini, ingestion, manual, normalization, reread, workers
from analyzer.ocr.contracts import (
    ExtractionLane,
    ExtractionOutcome,
    FailureKind,
    ResultBundle,
    WorkEnvelope,
    task_key,
)
from analyzer.persistence.database import Database
from analyzer.persistence.parse_run_repository import ParseSource, parse_run_source

from .conftest import make_text_pdf
from .test_glm import make_pdf
from .test_row_admission import BAD, bundle, env, ingest, publish, register, row


def _schema4_text(member="Jane Doe", pages=1, body_lines=None):
    lines = ["SCHEMA: 4", f"MEMBER: {member}", f"PAGES: {pages}"]
    if body_lines is None:
        lines.extend(["PAGE: 1", "NO_TRANSACTIONS"])
    else:
        lines.extend(body_lines)
    return "\n".join(lines) + "\n"


def _gemini_http_ok(text: str, finish_reason: str = "STOP") -> bytes:
    return json.dumps({
        "candidates": [{
            "content": {"parts": [{"text": text}]},
            "finishReason": finish_reason,
        }]
    }).encode("utf-8")


class _FakeHTTPResponse:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_gemini_key_and_model_resolution_and_recipe_isolation(monkeypatch):
    monkeypatch.delenv("GEMINI_AI_ULTRA_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_MEDIA_RESOLUTION", raising=False)
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    monkeypatch.delenv("GEMINI_UPRIGHT_ROTATE", raising=False)

    assert gemini.resolve_gemini_model() == "gemini-4-hydrogen"
    assert gemini.resolve_gemini_model({"GEMINI_MODEL": "gemini-3.1-flash-lite"}) == "gemini-3.1-flash-lite"
    assert gemini.resolve_gemini_model({"GEMINI_MODEL": "gemini/gemini-3.5-flash"}) == "gemini-3.5-flash"
    assert gemini.resolve_gemini_media_resolution() == "MEDIA_RESOLUTION_HIGH"
    assert gemini.resolve_gemini_media_resolution({"GEMINI_MEDIA_RESOLUTION": "low"}) == "MEDIA_RESOLUTION_LOW"
    assert gemini.resolve_gemini_media_resolution({"GEMINI_MEDIA_RESOLUTION": "off"}) is None
    assert gemini.resolve_gemini_thinking_level() == "medium"
    assert gemini.resolve_gemini_thinking_level({"GEMINI_THINKING_LEVEL": "none"}) is None
    assert gemini.resolve_gemini_pre_rotate_upright() is True
    assert gemini.resolve_gemini_pre_rotate_upright({"GEMINI_UPRIGHT_ROTATE": "0"}) is False

    with pytest.raises(gemini.GeminiReadError) as exc_info:
        gemini.resolve_gemini_api_key({})
    assert exc_info.value.kind is FailureKind.PROVIDER_ERROR

    assert gemini.resolve_gemini_api_key({
        "GEMINI_AI_ULTRA_API_KEY": "ultra-secret",
        "GEMINI_API_KEY": "std-secret",
    }) == "ultra-secret"
    assert gemini.resolve_gemini_api_key({"GEMINI_API_KEY": "std-secret"}) == "std-secret"

    # API keys must never affect extraction_recipe, while model and vision knobs must.
    monkeypatch.setenv("GEMINI_AI_ULTRA_API_KEY", "secret-key-one")
    recipe_a = workers.extraction_recipe(ExtractionLane.GEMINI)
    monkeypatch.setenv("GEMINI_AI_ULTRA_API_KEY", "secret-key-two")
    recipe_b = workers.extraction_recipe(ExtractionLane.GEMINI)
    assert recipe_a == recipe_b
    assert "secret-key" not in recipe_a

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash")
    recipe_c = workers.extraction_recipe(ExtractionLane.GEMINI)
    assert recipe_c != recipe_a

    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "low")
    recipe_d = workers.extraction_recipe(ExtractionLane.GEMINI)
    assert recipe_d != recipe_c


def test_gemini_https_request_uses_header_not_query_param_and_retries_transient_errors(monkeypatch, tmp_path):
    secret = "AIza-super-secret-value"
    monkeypatch.setenv("GEMINI_AI_ULTRA_API_KEY", secret)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    captured = []
    sleeps = []
    monkeypatch.setattr(gemini, "_sleep", sleeps.append)
    monkeypatch.setattr(gemini.random, "uniform", lambda a, b: 0.1)
    monkeypatch.setattr(gemini.glm, "rasterize_page_data_urls", lambda path, dpi=200: ["data:image/png;base64,ZmFrZQ=="])

    responses = [
        urllib.error.HTTPError(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
            429,
            "Too Many Requests",
            {},
            io.BytesIO(b'{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"quota"}}'),
        ),
        urllib.error.HTTPError(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
            503,
            "Unavailable",
            {},
            io.BytesIO(b'{"error":{"code":503,"message":"backend error"}}'),
        ),
        _FakeHTTPResponse(_gemini_http_ok(_schema4_text())),
    ]

    def fake_urlopen(request, timeout=None):
        captured.append({
            "url": request.full_url,
            "headers": {k.lower(): v for k, v in request.header_items()},
            "payload": json.loads(request.data.decode("utf-8")),
            "timeout": timeout,
        })
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(gemini.urllib.request, "urlopen", fake_urlopen)

    pdf = make_text_pdf(tmp_path / "2025/pdfs/g1.pdf", ["Page 1"])
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    recipe = workers.extraction_recipe(ExtractionLane.GEMINI)
    work = WorkEnvelope(
        task_key("g1", 2025, "gen", digest, recipe, ExtractionLane.GEMINI),
        str(uuid4()), "g1", 2025, "gen", digest, str(pdf), "Jane Doe", "2025-02-01", 1, recipe, ExtractionLane.GEMINI,
    )
    bundle_path = workers.extract_document(work, str(tmp_path / "spool"))
    result = workers.load_result(bundle_path)

    assert result.outcome is ExtractionOutcome.CANDIDATE
    assert result.evidence["model"] == "gemini-3.5-flash-lite"
    assert len(captured) == 3
    assert len(sleeps) == 2
    req = captured[0]
    assert req["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
    assert "?" not in req["url"] and secret not in req["url"]
    assert req["headers"]["x-goog-api-key"] == secret
    assert req["payload"]["generationConfig"] == {
        "temperature": 0,
        "mediaResolution": "MEDIA_RESOLUTION_HIGH",
        "thinkingConfig": {"thinkingLevel": "medium"},
    }
    parts = req["payload"]["contents"][0]["parts"]
    assert parts[0] == {"inline_data": {"mime_type": "image/png", "data": "ZmFrZQ=="}}
    assert "raw_cells" not in parts[1]["text"]

    engine_model = coordinator._engine_model_for(result)
    assert engine_model == "gemini/gemini-3.5-flash-lite"
    assert parse_run_source(workers.row_validated_version(work.extraction_recipe), engine_model) is ParseSource.GEMINI_OCR


@pytest.mark.parametrize(("status", "body", "expected_outcome", "expected_kind"), [
    (429, b'{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}', ExtractionOutcome.RETRY_WAIT, "rate_limited"),
    (401, b'{"error":{"code":401,"message":"API key invalid AIza-secret"}}', ExtractionOutcome.NEEDS_REVIEW, "provider_error"),
    (403, b'{"error":{"code":403,"message":"Permission denied"}}', ExtractionOutcome.NEEDS_REVIEW, "provider_error"),
])
def test_gemini_http_error_mapping_and_secret_redaction(monkeypatch, tmp_path, status, body, expected_outcome, expected_kind):
    secret = "AIza-secret"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    monkeypatch.setattr(gemini, "_sleep", lambda _: None)
    monkeypatch.setattr(gemini.glm, "rasterize_page_data_urls", lambda path, dpi=200: ["data:image/png;base64,ZmFrZQ=="])

    def fake_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, status, "err", {}, io.BytesIO(body))

    monkeypatch.setattr(gemini.urllib.request, "urlopen", fake_urlopen)
    pdf = make_text_pdf(tmp_path / "2025/pdfs/gerr.pdf", ["Page 1"])
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    recipe = workers.extraction_recipe(ExtractionLane.GEMINI)
    work = WorkEnvelope(
        task_key("gerr", 2025, "gen", digest, recipe, ExtractionLane.GEMINI),
        str(uuid4()), "gerr", 2025, "gen", digest, str(pdf), "Jane Doe", "2025-02-01", 1, recipe, ExtractionLane.GEMINI,
    )
    result = workers.load_result(workers.extract_document(work, str(tmp_path / "spool")))
    assert result.outcome is expected_outcome
    assert result.evidence["failure_kind"] == expected_kind
    assert secret not in json.dumps(result.to_dict())


def test_gemini_chunking_respects_concurrency_bound(monkeypatch):
    active, peak, lock = 0, 0, threading.Lock()

    def fake_post(url, payload, config, timeout):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        real_time.sleep(0.03)
        with lock:
            active -= 1
        prompt = payload["contents"][0]["parts"][-1]["text"]
        first = int(prompt.split("physical PDF pages ")[1].split()[0])
        count = len(payload["contents"][0]["parts"]) - 1
        body = _schema4_text(
            pages=10,
            body_lines=[f"PAGE: {p}\nNO_TRANSACTIONS" for p in range(first, first + count)],
        )
        return 200, _gemini_http_ok(body).decode("utf-8")

    monkeypatch.setattr(gemini, "_post_generate_content", fake_post)
    cfg = gemini.GeminiConfig(model="gemini-3.5-flash-lite", api_key="secret-api-key", pages_per_request=2)
    merged = gemini.read_pages(["data:image/png;base64,QQ=="] * 10, cfg)
    assert "secret-api-key" not in repr(cfg)
    assert [line for line in merged.splitlines() if line.startswith("PAGE: ")] == [f"PAGE: {p}" for p in range(1, 11)]
    assert 1 < peak <= gemini.REQUEST_SLOTS


def test_reread_batch_defaults_to_gemini_and_allows_glm(env, monkeypatch):
    db, root = env
    for doc_id in ("d_gem", "d_glm"):
        pdf = make_text_pdf(root / f"2025/pdfs/{doc_id}.pdf", ["HOUSE PTR"])
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        db.conn.execute(
            "INSERT INTO house_generation_metadata (archive_year,generation_id,doc_id,first_name,last_name,filing_date,filing_type) VALUES (2025,'g',?,'Jane','Doe','2025-01-20','P')",
            [doc_id],
        )
        db.conn.execute(
            "INSERT INTO house_pdf_artifacts (archive_year,generation_id,doc_id,artifact_sha256) VALUES (2025,'g',?,?)",
            [doc_id, digest],
        )
    db.conn.execute("UPDATE house_archive_generations SET metadata_count=2, ptr_count=2")

    seen_lanes = []

    def fake_extract(work, spool):
        seen_lanes.append((work.doc_id, work.lane))
        return str(publish(bundle(work, [row()]), Path(spool).parent))

    monkeypatch.setattr(workers, "extract_document", fake_extract)
    rep1 = reread.reread_batch(db, root, ["d_gem"], workers=1, log=lambda _: None)
    rep2 = reread.reread_batch(db, root, ["d_glm"], workers=1, lane=ExtractionLane.GLM, log=lambda _: None)
    assert rep1["outcomes"] == {"d_gem": "accepted"}
    assert rep2["outcomes"] == {"d_glm": "accepted"}
    assert seen_lanes == [("d_gem", ExtractionLane.GEMINI), ("d_glm", ExtractionLane.GLM)]


def test_validation_rejects_pre_2010_and_far_future_dates_and_over_50m_closed_bands():
    txs = [
        {"asset": "Apple (AAPL)", "type": "Purchase", "date": "12/31/2009", "amount_raw": "$1,001 - $15,000"},
        {"asset": "Apple (AAPL)", "type": "Purchase", "date": "01/02/2030", "amount_raw": "$1,001 - $15,000"},
        {"asset": "Apple (AAPL)", "type": "Purchase", "date": "01/15/2025", "amount_raw": "$51,000,001 - $55,000,000"},
        {"asset": "Apple (AAPL)", "type": "Purchase", "date": "01/15/2025", "amount_raw": "$50,000,001 - $100,000,000"},
        {"asset": "Apple (AAPL)", "type": "Purchase", "date": "01/15/2025", "amount_raw": "$25,000,001 - $50,000,000"},
        {"asset": "Apple (AAPL)", "type": "Purchase", "date": "01/15/2025", "amount_raw": "Over $50,000,000"},
    ]
    valid, rejections = common.validate_transactions(
        "9999999", "Jane Doe", txs, "2025-02-01", "Jane Doe", as_of_date=date(2035, 1, 1),
    )
    assert rejections == {"date_out_of_window": 2, "invalid_amount": 2}
    assert [v["amount_midpoint"] for v in valid] == [37500000.5, 50000000.0]


def test_non_trading_day_and_repeat_hallucination_and_member_crosscheck_warnings(env, caplog):
    db, root = env
    # 2025-01-04 is Saturday (weekend); 2025-01-01 is New Year's Day (NYSE holiday).
    # 6 identical rows across 2 pages trigger repeat hallucination warning without dropping rows;
    # 3 identical rows (legitimate split) do NOT trigger it.
    split_row = lambda p: row(asset="Microsoft (MSFT)", date="01/02/25", notif_date="01/20/25", page_number=p)
    repeat_row = lambda p: row(asset="Nvidia (NVDA)", date="01/03/25", notif_date="01/20/25", page_number=p)
    all_rows = [
        row(asset="Apple (AAPL)", date="01/04/25", notif_date="01/20/25", page_number=1),
        row(asset="Tesla (TSLA)", date="01/01/25", notif_date="01/20/25", page_number=1),
        split_row(1), split_row(1), split_row(2),
        repeat_row(1), repeat_row(1), repeat_row(1), repeat_row(2), repeat_row(2), repeat_row(2),
    ]
    pdf = make_pdf(root / "2025/pdfs/9106475.pdf", pages=2)
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    db.conn.execute(
        "INSERT INTO house_generation_metadata (archive_year,generation_id,doc_id,first_name,last_name,filing_date,filing_type) VALUES (2025,'g','9106475','David E.','Price','2025-01-20','P')",
    )
    db.conn.execute(
        "INSERT INTO house_pdf_artifacts (archive_year,generation_id,doc_id,artifact_sha256) VALUES (2025,'g','9106475',?)",
        [digest],
    )
    recipe = workers.extraction_recipe(ExtractionLane.GEMINI)
    work = coordinator._envelope(
        {"archive_year": 2025, "generation_id": "g", "doc_id": "9106475", "artifact_sha256": digest,
         "first_name": "David E.", "last_name": "Price", "filing_date": "2025-01-20"},
        root, ExtractionLane.GEMINI, recipe,
    )
    db.work.register(work)
    work = db.work.claim(work.task_id)
    # Build 2-page raw transcript with Thomas Price reading (distinct first name vs David E. Price)
    p1_rows = [r for r in all_rows if r["page_number"] == 1]
    p2_rows = [r for r in all_rows if r["page_number"] == 2]
    raw = (
        "SCHEMA: 4\nMEMBER: Thomas Price\nPAGES: 2\nPAGE: 1\n"
        + "\n".join("ROW: " + json.dumps(r) for r in p1_rows)
        + "\nPAGE: 2\n"
        + "\n".join("ROW: " + json.dumps(r) for r in p2_rows)
    )
    parsed = common.parse_gemini_output(raw, expected_page_count=2)
    result = ResultBundle(work, ExtractionOutcome.CANDIDATE, parsed.transactions, raw, {
        "artifact_verified": True, "output_schema_version": 4, "page_count": 2,
        "member": "Thomas Price",
        "page_outcomes": [{"page_number": 1, "outcome": "transactions"}, {"page_number": 2, "outcome": "transactions"}],
    })

    with caplog.at_level(logging.WARNING):
        state = ingest(db, result, root)

    assert state == "accepted"
    # No rows were dropped by warnings!
    assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions WHERE doc_id='9106475'").fetchone() == (11,)
    assert db.conn.execute("SELECT DISTINCT member FROM canonical_transactions WHERE doc_id='9106475'").fetchall() == [("David E. Price",)]

    detail = json.loads(db.conn.execute(
        "SELECT detail FROM extraction_results WHERE task_id=? AND state='accepted'", [work.task_id]
    ).fetchone()[0])
    warnings = detail["warnings"]
    assert warnings["member_disagreement"] == {
        "member_read": "Thomas Price",
        "filing_index_member": "David E. Price",
        "reason": "distinct_first_name_mismatch",
    }
    assert [(w["transaction_date"], w["reason"]) for w in warnings["non_trading_tx_date"]] == [
        ("2025-01-04", "weekend"),
        ("2025-01-01", "nyse_holiday"),
    ]
    assert len(warnings["possible_ocr_repeat_hallucination"]) == 1
    assert warnings["possible_ocr_repeat_hallucination"][0]["asset"] == "Nvidia (NVDA)"
    assert warnings["possible_ocr_repeat_hallucination"][0]["count"] == 6
    assert warnings["possible_ocr_repeat_hallucination"][0]["pages"] == [1, 2]
    log_text = caplog.text
    assert "distinct_first_name_mismatch" in log_text
    assert "non-trading transaction date" in log_text
    assert "repeat hallucination" in log_text.lower()


def test_verified_empty_ignores_rejected_rows_and_manual_supersedes_stored_reads(env):
    db, root = env
    # Case 1: prior rejected bundle (e.g. "Nothing to report for September 2024" / invalid amount) yields 0 admissible rows.
    first = register(db, root, "9107269")
    rejected_bundle = bundle(first, [row(asset="Nothing to report for September 2024", amount_raw="N/A")])
    assert ingest(db, rejected_bundle, root) == "needs_review"
    assert coordinator._stored_row_reads(db, first) == 0

    second = register(db, root, "9107269", ExtractionLane.GLM, new_document=False)
    empty = ResultBundle(second, ExtractionOutcome.CANDIDATE, [], _schema4_text(), {
        "artifact_verified": True, "output_schema_version": 4, "page_count": 1,
        "page_outcomes": [{"page_number": 1, "outcome": "unknown"}],
    })
    assert ingest(db, empty, root) == "verified_empty"
    assert db.conn.execute("SELECT status FROM pdf_parse_runs WHERE doc_id='9107269' ORDER BY parsed_at DESC LIMIT 1").fetchone() == ("no_txs",)

    # Case 2: prior non-canonical stored bundle WITH admissible rows is superseded by ExtractionLane.MANUAL verified_empty.
    prior_doc = register(db, root, "8220672")
    admissible_prior = ResultBundle(
        prior_doc, ExtractionOutcome.NEEDS_REVIEW, bundle(prior_doc, [row()]).rows, None,
        {"artifact_verified": True, "output_schema_version": 4, "page_count": 1,
         "page_outcomes": [{"page_number": 1, "outcome": "transactions"}]},
        detail="quarantined",
    )
    assert ingest(db, admissible_prior, root) == "needs_review"
    assert coordinator._stored_row_reads(db, prior_doc) == 1

    recipe = manual.manual_extraction_recipe("openai/gpt-6-luna", "reader-1", "a" * 64)
    pdf_path = root / "2025/pdfs/8220672.pdf"
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    mwork = coordinator._envelope(
        {"archive_year": 2025, "generation_id": "g", "doc_id": "8220672", "artifact_sha256": digest,
         "first_name": "Jane", "last_name": "Doe", "filing_date": "2025-01-20"},
        root, ExtractionLane.MANUAL, recipe,
    )
    db.work.register(mwork)
    mwork = db.work.claim(mwork.task_id)
    mresult = manual.prepare_manual_result(
        mwork, _schema4_text(), model="openai/gpt-6-luna", reader_id="reader-1",
        prompt_sha256="a" * 64, source_artifact_sha256=digest,
    )
    state, _ = manual.ingest_manual_result(db, root, mwork, mresult)
    assert state == "verified_empty"
    assert db.conn.execute("SELECT status FROM pdf_parse_runs WHERE doc_id='8220672' ORDER BY parsed_at DESC LIMIT 1").fetchone() == ("no_txs",)
    detail = json.loads(db.conn.execute(
        "SELECT detail FROM extraction_results WHERE task_id=? AND state='verified_empty'", [mwork.task_id]
    ).fetchone()[0])
    assert detail["supersedes_stored_row_reads"] == {"admitted_row_count": 1, "superseded_canonical": False}


def test_extract_ticker_blacklist_and_multiparen_and_house_member_key_normalization(env):
    assert ingestion.extract_ticker("DAIKIN INDS LTD UNSPONSORED ADR (JAPAN) (DKILY)") == "DKILY"
    for bad_token in ("JAPAN", "IRA", "CHINA", "ADR", "INDIA", "CORP", "TRUST",
                      "REDEM", "STATUS", "SIGNED", "SYMBOL", "CRYPTO", "SOLANA", "RIPPLE"):
        assert ingestion.extract_ticker(f"Some Asset ({bad_token})") is None

    db, root = env
    work = register(db, root, "dnorm")
    assert ingest(db, bundle(work, [row(asset="DAIKIN INDS LTD UNSPONSORED ADR (JAPAN) (DKILY)")]), root) == "accepted"
    stored = db.conn.execute(
        "SELECT ticker, chamber, member_key, chamber_member_key FROM transactions WHERE doc_id='dnorm'"
    ).fetchone()
    assert stored == ("DKILY", "house", "JANE DOE", "house:JANE DOE")


def test_ticker_overlay_cleanup_on_ocr_replace_and_empty_and_failed_attempt(env, tmp_path):
    db, root = env
    work = register(db, root, "ov1")
    r1 = bundle(work, [row(asset="Unresolved Asset Alpha"), row(asset="Unresolved Asset Beta")])
    assert ingest(db, r1, root) == "accepted"
    tx_rows = db.conn.execute(
        "SELECT id, doc_id, source, chamber, source_record_id, source_row_id, ingestion_generation, "
        "artifact_sha256, transaction_date, asset_description, raw_asset_description, instrument_type "
        "FROM transactions WHERE doc_id='ov1' ORDER BY source_row_id"
    ).fetchall()
    assert len(tx_rows) == 2
    for tx in tx_rows:
        db.conn.execute(
            """INSERT INTO ticker_overlay (
                transaction_id, doc_id, source, chamber, source_record_id, source_row_id,
                ingestion_generation, artifact_sha256, transaction_date, asset_description,
                raw_asset_description, instrument_type, ticker, resolver_provenance,
                resolution_reason, resolution_support
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ALPH', '{}'::JSON, 'test', 1)""",
            list(tx),
        )
    assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay WHERE doc_id='ov1'").fetchone() == (2,)

    # 1) Replacing with 1 updated row removes overlays for both the updated row and the deleted stale row.
    r2_work = register(db, root, "ov1", ExtractionLane.GLM, new_document=False)
    r2 = bundle(r2_work, [row(asset="Updated Asset Alpha")])
    receipt2, pred2 = coordinator._register_receipt(db, r2, publish(r2, root))
    assert coordinator._ingest_registered(db, r2, receipt2, pred2, root, None, replace=True) == "accepted"
    assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay WHERE doc_id='ov1'").fetchone() == (0,)

    # 2) Add overlay again, then verify verified_empty (no_txs) deletes it.
    tx_id = db.conn.execute("SELECT id FROM transactions WHERE doc_id='ov1'").fetchone()[0]
    db.conn.execute(
        "INSERT INTO ticker_overlay (transaction_id, doc_id, ticker, resolver_provenance, resolution_reason, resolution_support) "
        "VALUES (?, 'ov1', 'ALPH', '{}'::JSON, 'test', 1)",
        [tx_id],
    )
    # Manual work helper: register a manual empty result with replace=True
    m_recipe = manual.manual_extraction_recipe("openai/gpt-6-luna", "r1", "a" * 64)
    m_work = coordinator._envelope(
        {"archive_year": 2025, "generation_id": "g", "doc_id": "ov1", "artifact_sha256": work.artifact_sha256,
         "first_name": "Jane", "last_name": "Doe", "filing_date": "2025-01-20"},
        root, ExtractionLane.MANUAL, m_recipe,
    )
    db.work.register(m_work)
    m_work = db.work.claim(m_work.task_id)
    m_res = manual.prepare_manual_result(
        m_work, _schema4_text(), model="openai/gpt-6-luna", reader_id="r1",
        prompt_sha256="a" * 64, source_artifact_sha256=work.artifact_sha256,
    )
    assert manual.ingest_manual_result(db, root, m_work, m_res, replace=True)[0] == "verified_empty"
    assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay WHERE doc_id='ov1'").fetchone() == (0,)

    # 3) record_failed_ocr_attempt also cleans up ticker_overlay for deleted rows.
    work2 = register(db, root, "ov2")
    assert ingest(db, bundle(work2, [row(asset="Unresolved Gamma")]), root) == "accepted"
    tx2_id = db.conn.execute("SELECT id FROM transactions WHERE doc_id='ov2'").fetchone()[0]
    db.conn.execute(
        "INSERT INTO ticker_overlay (transaction_id, doc_id, ticker, resolver_provenance, resolution_reason, resolution_support) "
        "VALUES (?, 'ov2', 'GAMM', '{}'::JSON, 'test', 1)",
        [tx2_id],
    )
    ingestion.record_failed_ocr_attempt(
        db.conn, "ov2", 2025, 1, "forced error",
        artifact_sha256=work2.artifact_sha256, ingestion_generation="g",
    )
    assert db.conn.execute("SELECT COUNT(*) FROM transactions WHERE doc_id='ov2'").fetchone() == (0,)
    assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay WHERE doc_id='ov2'").fetchone() == (0,)

    # 4) Invalid house_pdf cleanup inside _replace_accepted_ocr_rows cleans up house_pdf ticker_overlay rows too.
    work3 = register(db, root, "ov3")
    local = {
        "doc_id": "ov3", "member": "Jane Doe", "ticker": None, "source_row_id": "local:1",
        "transaction_date": "2025-01-25", "notification_date": "2025-01-25",
        "disclosure_date": "2025-01-20", "official_filing_date": "2025-01-20",
        "transaction_type": "Purchase", "amount_raw": "$1,001 - $15,000",
        "amount_midpoint": 8000.5, "owner_code": "SP", "chamber": "house",
        "source_record_id": "ov3", "ingestion_generation": "g",
        "artifact_sha256": work3.artifact_sha256,
    }
    db.upsert_transactions(pd.DataFrame([local]), source="house_pdf")
    house_id = db.conn.execute("SELECT id FROM transactions WHERE doc_id='ov3' AND source='house_pdf'").fetchone()[0]
    db.conn.execute(
        "INSERT INTO ticker_overlay (transaction_id, doc_id, ticker, resolver_provenance, resolution_reason, resolution_support) "
        "VALUES (?, 'ov3', 'HAAA', '{}'::JSON, 'test', 1)",
        [house_id],
    )
    assert ingest(db, bundle(work3, [row()]), root) == "accepted"
    assert db.conn.execute("SELECT COUNT(*) FROM transactions WHERE doc_id='ov3' AND source='house_pdf'").fetchone() == (0,)
    assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay WHERE doc_id='ov3'").fetchone() == (0,)


def test_gemini_upright_pre_rotation_and_thought_part_filtering():
    import base64
    from PIL import Image, ImageDraw

    # Build a synthetic upright portrait page with horizontal text lines -> stays upright.
    upright = Image.new("L", (400, 600), 255)
    draw_u = ImageDraw.Draw(upright)
    sample_lines = [
        "UNITED STATES HOUSE OF REPRESENTATIVES",
        "Periodic Transaction Report - Filing 2025",
        "Apple Inc. Common Stock (AAPL) Purchase 01/15/2025",
        "Microsoft Corp (MSFT) Sale 01/20/2025 $15,001 - $50,000",
        "Nvidia Corporation (NVDA) Purchase 01/22/2025 $1,001 - $15,000",
    ]
    for idx in range(20):
        draw_u.text((30, 30 + idx * 26), sample_lines[idx % len(sample_lines)], fill=0)
    assert not gemini.is_sideways_portrait(upright)

    # Rotate a landscape text page 90° CW into a portrait canvas -> detected sideways and rotated 90° CCW!
    landscape_src = Image.new("L", (600, 400), 255)
    draw_l = ImageDraw.Draw(landscape_src)
    for idx in range(14):
        draw_l.text((30, 25 + idx * 24), sample_lines[idx % len(sample_lines)], fill=0)
    sideways = landscape_src.transpose(Image.Transpose.ROTATE_270)
    assert sideways.size == (400, 600)
    assert gemini.is_sideways_portrait(sideways)

    # Landscape image is never rotated.
    landscape = sideways.transpose(Image.Transpose.ROTATE_90)
    assert landscape.width > landscape.height
    assert not gemini.is_sideways_portrait(landscape)

    def _to_url(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    upright_url = _to_url(upright)
    assert gemini.orient_page_data_url(upright_url) == upright_url

    rotated_url = gemini.orient_page_data_url(_to_url(sideways))
    rotated_bytes = base64.b64decode(rotated_url.split(",", 1)[1])
    with Image.open(io.BytesIO(rotated_bytes)) as out_img:
        assert out_img.size == (600, 400)

    # Non-PNG mock payload passes through untouched.
    assert gemini.orient_page_data_url("data:image/png;base64,ZmFrZQ==") == "data:image/png;base64,ZmFrZQ=="

    # Thought parts must never be concatenated into the schema-4 completion.
    body = json.dumps({
        "candidates": [{
            "finishReason": "STOP",
            "content": {
                "parts": [
                    {"thought": True, "text": "internal chain of thought"},
                    {"text": "SCHEMA: 4\nMEMBER: Jane Doe\nPAGES: 1\nPAGE: 1\nNO_TRANSACTIONS\n"},
                ]
            },
        }]
    })
    extracted = gemini._extract_response_text(body)
    assert "internal chain of thought" not in extracted
    assert extracted.startswith("SCHEMA: 4")


@pytest.mark.parametrize(("member_read", "expected"), [
    ("Douglas L. Lamborn", "Doug Lamborn"),
    ("Joshua Gottheimer", "Josh Gottheimer"),
    ("DENNIS LYNN HECK", "Denny Heck"),
    ("Alexander M. Crenshaw", "Ander Crenshaw"),
    ("Brad Schneider", "Bradley S. Schneider"),
    ("Nicola S Tsongas", "Niki Tsongas"),
    ("George J. (Mike) Kelly, Jr.", "Mike Kelly"),
    ("GEORGE J (MIKE) KELLY, JR", "Mike Kelly"),
    ("LAURENCE FRANCIS ROONEY", "Francis Rooney"),
    ("James Austin Scott", "Austin Scott"),
    ("Clifford Scott Franklin", "Scott Franklin"),
    ("Congressman Peter Welch", "Peter Welch"),
    ("Congressman Van Hollen", "Chris Van Hollen"),
    ("Congresswoman Laurel Lee", "Laurel Mrs Lee"),
    ("SWALWELL, ERIC", "Eric Swalwell"),
    ("Michael San Nicolas", "Michael Fq San Nicolas"),
])
def test_member_disagreement_accepts_benign_filing_variants(member_read, expected):
    assert common.member_disagreement_reason(member_read, expected) is None
    assert not common.member_reading_disagrees(member_read, expected)


@pytest.mark.parametrize(("member_read", "expected", "expected_reason"), [
    ("Thomas Price", "David E. Price", "distinct_first_name_mismatch"),
    ("Natalia Henriquez", "Ada Norah Henriquez", "distinct_first_name_mismatch"),
    ("Rep. Jamie Van Hollen", "Chris Van Hollen", "distinct_first_name_mismatch"),
    ("Raja Krishnamoorthi", "Rohit Khanna", "member_identity_mismatch"),
    ("David Jolly", "David Kustoff", "member_identity_mismatch"),
    ("WHITNEY GUNNELL", "Vicente Gonzalez", "member_identity_mismatch"),
    ("MICHAEL T. MCCUAL", "Michael T. McCaul", "member_identity_mismatch"),
    ("MICHAEL T. MCCaul, MICHAEL T. MCCAUL", "Michael T. McCaul", "member_identity_mismatch"),
    ("Vierte Gonzalez (illegible signature; likely Vicente Gonzalez)", "Vicente Gonzalez", "distinct_first_name_mismatch"),
    ("John A Smith", "John B Smith", "member_identity_mismatch"),
    ("John Adam Smith", "John Bruce Smith", "member_identity_mismatch"),
])
def test_member_disagreement_keeps_genuine_and_hallucinated_mismatches(member_read, expected, expected_reason):
    assert common.member_disagreement_reason(member_read, expected) == expected_reason
    assert common.member_reading_disagrees(member_read, expected)

