"""Z.AI vision lane (internal name ``glm``): client, page renders, staging record.

OpenAI-compatible chat-completions requests read one document, in chunks of at
most eight pages for the Z.AI low-effort model. Settings come from the environment:

* ``VISION_B_BASE_URL``, ``VISION_B_MODEL`` (required)
* ``VISION_B_API_KEY`` (optional bearer token)
* ``VISION_B_TIMEOUT`` (optional read-timeout seconds; default 120s + 60s per page, capped at 600s)
* ``VISION_B_DPI`` (optional render resolution; default 150), ``VISION_B_PAGES_PER_REQUEST`` (default 8)

Nothing here retries or sleeps: a failed read is classified and returned, and
the coordinator's queue decides whether the document is read again.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Mapping

import requests

from analyzer.ocr.common import (
    PROMPT,
    PROMPT_SHA256,
    GeminiOutputError,
    ParsedGeminiOutput,
    parse_gemini_output,
)

# Written to the ``parser_version`` field of staging records (audit JSON only).
# Canonical parse runs of this lane carry ``row_validated_version(recipe)`` and
# ``engines_attempted = ENGINE_PREFIX + model``; parse_run_source classifies
# them as gemini_ocr from the ``visionb`` prefix.
GLM_PARSER_VERSION = "v1-glm53-vision"
ENGINE_PREFIX = "visionb/"
RENDER_DPI = 150

VISION_B_BASE_URL_ENV = "VISION_B_BASE_URL"
VISION_B_MODEL_ENV = "VISION_B_MODEL"
VISION_B_API_KEY_ENV = "VISION_B_API_KEY"
VISION_B_TIMEOUT_ENV = "VISION_B_TIMEOUT"
VISION_B_DPI_ENV = "VISION_B_DPI"
VISION_B_PAGES_ENV = "VISION_B_PAGES_PER_REQUEST"
VISION_B_LEAN_ENV = "VISION_B_LEAN"
SNIPPET_LIMIT = 300  # bounded non-200/partial body retained in error messages

# Output budget (docs.z.ai chat-completion: max_tokens 1..131072). Reasoning
# tokens share the budget, so the floor keeps headroom over the largest answer.
MAX_TOKENS_FLOOR = 16384
MAX_TOKENS_BASE = 4096
MAX_TOKENS_PER_PAGE = 1500
ZAI_MAX_TOKENS_CEILING = 131072
LOW_EFFORT_MODEL = "glm-5.3-flash"

# One in-flight request carries at most this many page images. Larger single
# requests cannot finish inside the request timeout cap (TIMEOUT_MAX_SECONDS)
# on this endpoint: measured 2026-11-14/15, <=8-page reads complete while
# 9+-page uploads die on the connection or the read timeout every retry.
MAX_PAGES_PER_REQUEST = 8

# The Z.AI account serves about four requests at once (measured 2026-11-17: 16 of 16 requests
# succeed at concurrency 4; at 5 and 6, a quarter get HTTP 429 code 1302). Every request of every
# filing in this process takes one of these slots, so our own concurrency never causes a 1302.
# A 1302 that still arrives (other users of the account) waits and retries the same request
# without using a filing attempt.
REQUEST_SLOTS = 4
RATE_LIMIT_WAITS = (10, 20, 40, 60, 60, 60, 60, 60)  # seconds before each retry of a 1302
_request_slots = threading.BoundedSemaphore(REQUEST_SLOTS)

# requests' read timeout is an idle timeout; long reasoning precedes the body.
# The cap bounds how long one hung connection can hold a worker.
CONNECT_TIMEOUT_SECONDS = 10.0
TIMEOUT_BASE_SECONDS = 120.0
TIMEOUT_PER_PAGE_SECONDS = 60.0
TIMEOUT_MAX_SECONDS = 600.0

# The prompt is shared with the Gemini lane; this lane adds the physical page
# binding and the compact raw_cells transport for LOW_EFFORT_MODEL.
_PAGE_BINDING = (
    "\nInput binding: exactly {pages} page images are supplied in physical PDF order. "
    "Output PAGES: {pages} and PAGE: 1 through PAGE: {pages}, each once. "
    "Use image positions, not printed page numbers; copied sheets still have distinct physical positions. "
    "Every ROW must be one complete valid JSON object on one line. Escape quotes and newlines "
    "inside strings; no trailing commas, Markdown, or prose outside the required format."
    "\nCompact raw_cells transport (schema 4): preserve all named ROW fields and source values. "
    "COLUMNS is page-local, never global or reusable across pages. For every transaction page, "
    "put one COLUMNS declaration before the first ROW that uses it: preferably after PAGE, or "
    "immediately before PAGE as a prelude for that next page only. Never use a document-wide "
    "schema or let a declaration carry across PAGE. Repeat COLUMNS for each page "
    "with rows, even when its headings are identical to the previous page. For another table on "
    "the same page, emit its COLUMNS before the first ROW from that table. Each COLUMNS value is "
    "an ordered JSON list with exactly one entry per physical source column. Use a string for one "
    "literal heading or a JSON array of exact literal heading components from top level to "
    "subheading; repeat merged parent headings in each column path. Never join path components "
    "or infer missing labels from neighboring columns. If a source path is truly blank/unreadable "
    "or duplicated, preserve that exact blank/duplicate path and all cell positions instead of "
    "inventing a unique label; the strict decoder will reject that table. Still emit all rows, "
    "cells, and page markers for review; do not omit the table or claim NO_TRANSACTIONS. Emit each "
    "ROW.raw_cells as an ordered JSON list with "
    "exactly one cell per COLUMNS entry, in the same physical left-to-right order. Preserve every "
    "cell, including genuinely blank cells, nulls, marks, cents, and unreadable values; use empty "
    "string/null only for a genuinely blank cell and `unknown` for unreadable nonblank text. "
    "Never omit, add, pad, truncate, reorder, or shift cells to fit the declared width. Before "
    "output, verify every row's cell count equals its active COLUMNS count; if alignment is "
    "uncertain, do not repair it by guessing. All other ROW fields remain named, including extra "
    "source fields. This overrides only the raw_cells object transport instruction; decoding must "
    "preserve every position and value without inference."
)

# The raw_cells transport tail is shared verbatim by the whole-document and
# chunk bindings.
_RAW_CELLS_TRANSPORT = _PAGE_BINDING[_PAGE_BINDING.index("\nCompact raw_cells transport"):]
_LEAN_BINDING_TAIL = ""
_CHUNK_BINDING_HEAD = (
    "\nInput binding: this request supplies {chunk} page images: physical PDF pages {first} "
    "through {last} of a {total}-page document, in physical PDF order. Output PAGES: {total} "
    "in the header. Output exactly PAGE: {first} through PAGE: {last}, each once, using those "
    "absolute page numbers; never the 1-based position inside this request. "
    "Use image positions, not printed page numbers; copied sheets still have distinct physical positions. "
    "Every ROW must be one complete valid JSON object on one line. Escape quotes and newlines "
    "inside strings; no trailing commas, Markdown, or prose outside the required format."
)


def lean_prompt(prompt: str) -> str:
    """The prompt without the raw_cells transport: typed fields only (far fewer output tokens)."""
    cells_line = next(line for line in prompt.splitlines() if line.startswith("- raw_cells:"))
    lean = prompt.replace(cells_line + "\n", "").replace(" Copy every source column in raw_cells.", "")
    assert "raw_cells" not in lean
    return lean


class ReadErrorKind(str, Enum):
    """Why a read produced no usable transcript; staging ``error_kind`` values."""

    QUOTA = "quota"          # HTTP 429, Z.AI 1302/1113, quota wording
    AUTH = "auth"            # 401/403, expired or insufficient subscription
    CONFIG = "config"        # endpoint settings missing or invalid
    TRUNCATED = "truncated"  # finish_reason=length: output budget exhausted
    TRANSIENT = "transient"  # transport, timeout, 5xx, overload, malformed envelope
    PERMANENT = "permanent"  # other 4xx, filtered or context-exceeded completion
    PARSE = "parse"          # transcript arrived but is not a valid reading


class VisionReadError(Exception):
    """A classified failure of one read; the message keeps a bounded body snippet."""

    def __init__(self, kind: ReadErrorKind, message: str):
        super().__init__(message)
        self.kind = kind


def _snippet(text: str, limit: int = SNIPPET_LIMIT) -> str:
    collapsed = " ".join(str(text or "").split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 3] + "..."


def request_max_tokens(page_count: int, model: str) -> int:
    """Output ceiling for one read: the documented maximum for LOW_EFFORT_MODEL
    (verbose schema-4 raw cells), else ``max(16384, 4096 + 1500 x pages)`` capped."""
    if model.lower() == LOW_EFFORT_MODEL:
        return ZAI_MAX_TOKENS_CEILING
    budget = MAX_TOKENS_BASE + MAX_TOKENS_PER_PAGE * max(page_count, 1)
    return min(max(budget, MAX_TOKENS_FLOOR), ZAI_MAX_TOKENS_CEILING)


def request_timeout(page_count: int, configured: float | None) -> float:
    """Read timeout: ``VISION_B_TIMEOUT`` when set (clamped to the cap), else 120s + 60s per page, at most 600s."""
    if configured is not None:
        return min(float(configured), TIMEOUT_MAX_SECONDS)
    return min(TIMEOUT_BASE_SECONDS + TIMEOUT_PER_PAGE_SECONDS * max(page_count, 1), TIMEOUT_MAX_SECONDS)


@dataclass(frozen=True)
class VisionBConfig:
    """Endpoint settings; ``timeout=None`` uses the per-page budget."""

    base_url: str
    model: str
    api_key: str | None = None
    timeout: float | None = None
    dpi: int = RENDER_DPI
    pages_per_request: int = MAX_PAGES_PER_REQUEST
    lean: bool = False

    def __post_init__(self) -> None:
        if self.pages_per_request < 1 or self.dpi < 1:
            raise VisionReadError(ReadErrorKind.CONFIG, "dpi and pages_per_request must be positive")
        if self.timeout is not None and (
            not math.isfinite(self.timeout) or self.timeout <= 0
        ):
            raise VisionReadError(ReadErrorKind.CONFIG, f"invalid {VISION_B_TIMEOUT_ENV}: must be finite positive seconds")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> VisionBConfig:
        source = os.environ if env is None else env
        base_url = str(source.get(VISION_B_BASE_URL_ENV) or "").strip().rstrip("/")
        model = str(source.get(VISION_B_MODEL_ENV) or "").strip()
        if not base_url or not model:
            raise VisionReadError(
                ReadErrorKind.CONFIG,
                f"visionb is not configured: set {VISION_B_BASE_URL_ENV} and {VISION_B_MODEL_ENV}",
            )
        timeout = None
        raw_timeout = str(source.get(VISION_B_TIMEOUT_ENV) or "").strip()
        if raw_timeout:
            try:
                timeout = float(raw_timeout)
            except ValueError:
                timeout = 0.0
        api_key = str(source.get(VISION_B_API_KEY_ENV) or "").strip() or None
        try:
            dpi = int(source.get(VISION_B_DPI_ENV) or RENDER_DPI)
            pages = int(source.get(VISION_B_PAGES_ENV) or MAX_PAGES_PER_REQUEST)
        except ValueError:
            dpi = pages = 0
        return cls(base_url=base_url, model=model, api_key=api_key, timeout=timeout,
                   dpi=dpi, pages_per_request=pages,
                   lean=str(source.get(VISION_B_LEAN_ENV) or "") == "1")


def read_pages(
    page_data_urls: list[str],
    config: VisionBConfig,
    *,
    response_sink: Callable[[str], None] | None = None,
) -> str:
    """Send page images in order, prompt last; return the raw completion.

    Reads longer than ``config.pages_per_request`` pages are split into
    consecutive chunk requests with absolute page numbering; the chunk outputs
    are merged into one document-shaped completion.

    Only a complete ``finish_reason`` of ``stop`` (or none) is a reading. Every
    failure raises ``VisionReadError`` with its kind. ``response_sink`` receives
    each HTTP body verbatim before classification.
    """
    if not page_data_urls:
        raise VisionReadError(ReadErrorKind.PERMANENT, "visionb requires at least one page image")
    total = len(page_data_urls)
    base = lean_prompt(PROMPT) if config.lean else PROMPT
    tail = _LEAN_BINDING_TAIL if config.lean else _RAW_CELLS_TRANSPORT
    if total <= config.pages_per_request:
        prompt = base + _PAGE_BINDING[:_PAGE_BINDING.index("\nCompact raw_cells transport")].format(pages=total) + tail
        return _read_one_request(page_data_urls, prompt, config, response_sink)
    starts = list(range(0, total, config.pages_per_request))

    def read_chunk(start: int) -> str:
        chunk = page_data_urls[start:start + config.pages_per_request]
        prompt = base + _CHUNK_BINDING_HEAD.format(
            chunk=len(chunk), first=start + 1, last=start + len(chunk), total=total) + tail
        return _absolute_page_numbers(
            _read_one_request(chunk, prompt, config, response_sink), start, len(chunk))

    with ThreadPoolExecutor(min(len(starts), REQUEST_SLOTS)) as pool:
        return _merge_chunk_outputs(list(pool.map(read_chunk, starts)))


def _read_one_request(
    page_data_urls: list[str],
    prompt: str,
    config: VisionBConfig,
    response_sink: Callable[[str], None] | None,
) -> str:
    """One POST: images in order, prompt last, strict completion contract."""
    payload = {
        "model": config.model,
        "temperature": 0,
        "max_tokens": request_max_tokens(len(page_data_urls), config.model),
        "messages": [{
            "role": "user",
            "content": [
                *[{"type": "image_url", "image_url": {"url": url}} for url in page_data_urls],
                {"type": "text", "text": prompt},
            ],
        }],
    }
    if config.model.lower() == LOW_EFFORT_MODEL:
        payload["reasoning_effort"] = "low"
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    for wait in (*RATE_LIMIT_WAITS, None):
        try:
            with _request_slots:
                response = requests.post(
                    f"{config.base_url}/chat/completions", json=payload, headers=headers,
                    timeout=(CONNECT_TIMEOUT_SECONDS, request_timeout(len(page_data_urls), config.timeout)),
                )
            raw_body = response.text
        except requests.RequestException as exc:
            raise VisionReadError(ReadErrorKind.TRANSIENT, f"visionb transport failure: {exc}") from exc
        if response_sink is not None:
            response_sink(raw_body)
        if response.status_code == 200:
            break
        error = classify_http_error(response.status_code, _snippet(raw_body))
        if error.kind is not ReadErrorKind.QUOTA or wait is None or "1302" not in raw_body:
            raise error
        time.sleep(wait)
    try:
        choice = response.json()["choices"][0]
        text = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise VisionReadError(
            ReadErrorKind.TRANSIENT, f"visionb malformed response envelope: {exc}"
        ) from exc
    reason = str(choice.get("finish_reason") or "").strip().lower()
    if reason == "length":
        raise VisionReadError(
            ReadErrorKind.TRUNCATED,
            f"visionb truncated completion (finish_reason=length): {_snippet(text)}",
        )
    if reason in ("model_context_window_exceeded", "sensitive", "content_filter"):
        raise VisionReadError(
            ReadErrorKind.PERMANENT,
            f"visionb rejected completion (finish_reason={reason}): {_snippet(text)}",
        )
    if reason not in ("", "stop"):
        raise VisionReadError(
            ReadErrorKind.TRANSIENT,
            f"visionb abnormal completion (finish_reason={reason}): {_snippet(text)}",
        )
    if not isinstance(text, str) or not text.strip():
        raise VisionReadError(ReadErrorKind.TRANSIENT, "visionb empty completion")
    return text


def _absolute_page_numbers(text: str, offset: int, page_count: int) -> str:
    """Bind every page marker to this chunk, allowing exact 1-based positions."""
    marker = r"(?im)^[ \t]*PAGE:[ \t]*(\d+)[ \t]*$"
    declared = [int(match.group(1)) for match in re.finditer(marker, text)]
    if offset and sorted(declared) == list(range(1, page_count + 1)):
        text = re.sub(marker, lambda match: f"PAGE: {int(match.group(1)) + offset}", text)
        declared = [page + offset for page in declared]
    if sorted(declared) != list(range(offset + 1, offset + page_count + 1)):
        raise VisionReadError(ReadErrorKind.PARSE, "visionb chunk page coverage does not match supplied images")
    return text


def _merge_chunk_outputs(texts: list[str]) -> str:
    """Join chunk completions into one document-shaped completion.

    The first chunk keeps its SCHEMA/MEMBER/PAGES header; later chunks keep
    only their PAGE blocks so the merged output declares each page once.
    """
    merged = texts[0]
    for text in texts[1:]:
        lines = text.splitlines()
        index = 0
        while index < len(lines) and (
            not lines[index].strip()
            or lines[index].strip().split(":", 1)[0].upper() in {"SCHEMA", "MEMBER", "PAGES"}
        ):
            index += 1
        merged += "\n" + "\n".join(lines[index:])
    return merged


def classify_http_error(status_code: int, snippet: str) -> VisionReadError:
    """Map a non-200 response onto its kind (docs.z.ai/api-reference/api-code).

    1305 "temporarily overloaded" is transient. An expired package or a plan
    without the model (1309/1311) never self-heals: auth. Any other 429, code
    1302 and quota/balance wording are quota. 401/403 auth, other 4xx
    permanent, 5xx transient.
    """
    lowered = snippet.lower()
    if "1305" in lowered or "temporarily overloaded" in lowered:
        return VisionReadError(
            ReadErrorKind.TRANSIENT, f"visionb transient overload (http {status_code}): {snippet}")
    if status_code == 429 and ("package has expired" in lowered
                               or "does not yet include access" in lowered):
        return VisionReadError(
            ReadErrorKind.AUTH, f"visionb subscription defect (http {status_code}): {snippet}")
    if status_code == 429 or "1302" in lowered or any(
            marker in lowered for marker in
            ("quota", "rate limit", "throttl", "insufficient balance", "arrears")):
        return VisionReadError(
            ReadErrorKind.QUOTA,
            f"visionb quota/rate-limit exhausted (http {status_code}): {snippet}")
    if status_code in (401, 403):
        return VisionReadError(
            ReadErrorKind.AUTH, f"visionb auth rejected (http {status_code}): {snippet}")
    if 400 <= status_code < 500:
        return VisionReadError(ReadErrorKind.PERMANENT, f"visionb http {status_code}: {snippet}")
    return VisionReadError(ReadErrorKind.TRANSIENT, f"visionb http {status_code}: {snippet}")


def rasterize_page_data_urls(pdf_path: str | Path, dpi: int = RENDER_DPI) -> list[str]:
    """Every page as a base64 PNG data URL, in page order (``pdftoppm -r dpi -png``)."""
    with tempfile.TemporaryDirectory(prefix="glm_render_") as directory:
        result = subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-png", str(pdf_path), str(Path(directory) / "page")],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "pdftoppm failed: " + (result.stderr.strip() or f"exit {result.returncode}"))
        pages = sorted((int(png.stem.rsplit("-", 1)[-1]), png)
                       for png in Path(directory).glob("page-*.png"))
        if not pages:
            raise RuntimeError("pdftoppm produced no page images")
        return ["data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")
                for _, png in pages]


def _rows_sha256(rows) -> str:
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def staging_record_sha256(record: dict) -> str:
    """Content hash of a staging record, ignoring review stamps on older records."""
    retired = {"audit", "audit_severity", "audit_notes", "audited_at_utc",
               "asset_review", "asset_review_reasons"}
    stable = {key: value for key, value in record.items() if key not in retired}
    canonical = json.dumps(stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_to_staging_record(
    work,
    pdf_path: Path,
    *,
    parsed_at_utc: str,
    env: Mapping[str, str] | None = None,
    response_sink: Callable[[str], None] | None = None,
) -> tuple[dict, ParsedGeminiOutput | None]:
    """Read one bound artifact once; return its audit record and parsed reading.

    A failed read is a record with ``parse_status`` ``error``, its
    ``error_kind`` (a ``ReadErrorKind`` value) and any transcript received;
    the parsed reading is then None. Render failures propagate to the caller.
    """
    record = {
        "doc_id": work.doc_id,
        "year": work.archive_year,
        "archive_year": work.archive_year,
        "ingestion_generation": work.generation_id,
        "pdf_sha256": work.artifact_sha256,
        "model": None,
        "prompt_sha256": PROMPT_SHA256,
        "parser_version": GLM_PARSER_VERSION,
        "parsed_at_utc": parsed_at_utc,
        "render_dpi": RENDER_DPI,
        "pages": work.page_count,
        "member": None,
        "rows": [],
        "row_pages": [],
        "raw_output": None,
        "parse_status": "error",
        "error": None,
        "error_kind": None,
        "audit": None,
        "extraction_recipe": work.extraction_recipe,
        "attempt_id": work.attempt_id,
        "output_schema_version": None,
        "legacy_limited": None,
    }
    parsed = None
    try:
        config = VisionBConfig.from_env(env)
        record["model"] = config.model
        record["render_dpi"] = config.dpi
        record["raw_output"] = read_pages(
            rasterize_page_data_urls(pdf_path, config.dpi), config, response_sink=response_sink)
        parsed = parse_gemini_output(record["raw_output"], expected_page_count=work.page_count)
    except VisionReadError as exc:
        record.update(error=str(exc), error_kind=exc.kind.value)
    except GeminiOutputError as exc:
        record.update(error=str(exc), error_kind=ReadErrorKind.PARSE.value)
    else:
        record.update(
            member=parsed.member,
            rows=deepcopy(parsed.transactions),
            row_pages=[tx.get("page_number") for tx in parsed.transactions],
            output_schema_version=parsed.output_schema_version,
            legacy_limited=parsed.legacy_limited,
            parse_status="success" if parsed.transactions else "no_txs",
        )
    record["staged_rows_sha256"] = _rows_sha256(record["rows"])
    return record, parsed
