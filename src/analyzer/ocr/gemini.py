"""Native Gemini vision lane: HTTPS generateContent client and PDF chunking.

Calls ``POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent``
over stdlib ``urllib.request`` with the ``x-goog-api-key`` header (never a URL
query parameter). Key resolution order: ``GEMINI_AI_ULTRA_API_KEY`` then
``GEMINI_API_KEY``. Model resolution: ``GEMINI_MODEL`` env var, defaulting to
``gemini-4-hydrogen``.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
from PIL import Image

from analyzer.ocr import common, glm
from analyzer.ocr.contracts import FailureKind

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_MEDIA_RESOLUTION = "MEDIA_RESOLUTION_HIGH"
DEFAULT_THINKING_LEVEL = "medium"
DEFAULT_PRE_ROTATE_UPRIGHT = True

GEMINI_MODEL_ENV = "GEMINI_MODEL"
GEMINI_AI_ULTRA_API_KEY_ENV = "GEMINI_AI_ULTRA_API_KEY"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GEMINI_TIMEOUT_ENV = "GEMINI_TIMEOUT"
GEMINI_DPI_ENV = "GEMINI_DPI"
GEMINI_PAGES_ENV = "GEMINI_PAGES_PER_REQUEST"
GEMINI_MEDIA_RESOLUTION_ENV = "GEMINI_MEDIA_RESOLUTION"
GEMINI_THINKING_LEVEL_ENV = "GEMINI_THINKING_LEVEL"
GEMINI_UPRIGHT_ROTATE_ENV = "GEMINI_UPRIGHT_ROTATE"

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_SIDEWAYS_VARIANCE_RATIO = 1.15
_DISABLED_ENV_VALUES = frozenset({"0", "false", "no", "off", "none"})

RENDER_DPI = glm.RENDER_DPI
MAX_PAGES_PER_REQUEST = glm.MAX_PAGES_PER_REQUEST
REQUEST_SLOTS = 4
MAX_RETRIES = 3
RETRY_BASE_SECONDS = 2.0
RETRY_MAX_SECONDS = 30.0
SNIPPET_LIMIT = glm.SNIPPET_LIMIT

TIMEOUT_BASE_SECONDS = 120.0
TIMEOUT_PER_PAGE_SECONDS = 60.0
TIMEOUT_MAX_SECONDS = 600.0

_request_slots = threading.BoundedSemaphore(REQUEST_SLOTS)

_BLOCKED_FINISH_REASONS = frozenset({
    "SAFETY",
    "RECITATION",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "IMAGE_SAFETY",
})


class GeminiReadError(Exception):
    """Classified failure from one Gemini vision read."""

    def __init__(
        self,
        kind: FailureKind,
        message: str,
        *,
        raw_response: str | None = None,
    ):
        super().__init__(message)
        self.kind = kind
        self.raw_response = raw_response


def resolve_gemini_api_key(env: Mapping[str, str] | None = None) -> str:
    """Resolve API key: GEMINI_AI_ULTRA_API_KEY -> GEMINI_API_KEY."""
    source = os.environ if env is None else env
    for name in (GEMINI_AI_ULTRA_API_KEY_ENV, GEMINI_API_KEY_ENV):
        value = str(source.get(name) or "").strip()
        if value:
            return value
    raise GeminiReadError(
        FailureKind.PROVIDER_ERROR,
        f"gemini is not configured: set {GEMINI_AI_ULTRA_API_KEY_ENV} or {GEMINI_API_KEY_ENV}",
    )


def resolve_gemini_model(env: Mapping[str, str] | None = None) -> str:
    """Resolve model name from GEMINI_MODEL (default gemini-4-hydrogen)."""
    source = os.environ if env is None else env
    raw = str(source.get(GEMINI_MODEL_ENV) or "").strip()
    if not raw:
        return DEFAULT_GEMINI_MODEL
    for prefix in ("gemini/", "models/"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
    return raw or DEFAULT_GEMINI_MODEL


def resolve_gemini_media_resolution(env: Mapping[str, str] | None = None) -> str | None:
    """Resolve generationConfig.mediaResolution (default MEDIA_RESOLUTION_HIGH; 'none'/'off' disables)."""
    source = os.environ if env is None else env
    raw = str(source.get(GEMINI_MEDIA_RESOLUTION_ENV) or "").strip()
    if not raw:
        return DEFAULT_MEDIA_RESOLUTION
    if raw.lower() in _DISABLED_ENV_VALUES:
        return None
    normalized = raw.upper()
    if not normalized.startswith("MEDIA_RESOLUTION_"):
        normalized = f"MEDIA_RESOLUTION_{normalized}"
    return normalized


def resolve_gemini_thinking_level(env: Mapping[str, str] | None = None) -> str | None:
    """Resolve generationConfig.thinkingConfig.thinkingLevel (default 'medium'; 'none'/'off' disables)."""
    source = os.environ if env is None else env
    raw = str(source.get(GEMINI_THINKING_LEVEL_ENV) or "").strip()
    if not raw:
        return DEFAULT_THINKING_LEVEL
    lowered = raw.lower()
    if lowered in _DISABLED_ENV_VALUES:
        return None
    return lowered


def resolve_gemini_pre_rotate_upright(env: Mapping[str, str] | None = None) -> bool:
    """Resolve whether portrait sideways scans are pre-rotated 90° CCW upright (default True)."""
    source = os.environ if env is None else env
    raw = str(source.get(GEMINI_UPRIGHT_ROTATE_ENV) or "").strip().lower()
    if not raw:
        return DEFAULT_PRE_ROTATE_UPRIGHT
    return raw not in _DISABLED_ENV_VALUES


def _redact(text: str, secret: str | None) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _snippet(text: str, limit: int = SNIPPET_LIMIT, secret: str | None = None) -> str:
    collapsed = " ".join(_redact(str(text or ""), secret).split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 3] + "..."


def request_timeout(page_count: int, configured: float | None) -> float:
    """Bounded per-request timeout."""
    if configured is not None:
        return min(float(configured), TIMEOUT_MAX_SECONDS)
    return min(
        TIMEOUT_BASE_SECONDS + TIMEOUT_PER_PAGE_SECONDS * max(page_count, 1),
        TIMEOUT_MAX_SECONDS,
    )


@dataclass(frozen=True)
class GeminiConfig:
    """Native Gemini REST settings; ``api_key`` is hidden from repr."""

    model: str
    api_key: str = field(repr=False)
    timeout: float | None = None
    dpi: int = RENDER_DPI
    pages_per_request: int = MAX_PAGES_PER_REQUEST
    max_retries: int = MAX_RETRIES
    media_resolution: str | None = DEFAULT_MEDIA_RESOLUTION
    thinking_level: str | None = DEFAULT_THINKING_LEVEL
    pre_rotate_upright: bool = DEFAULT_PRE_ROTATE_UPRIGHT

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise GeminiReadError(FailureKind.PROVIDER_ERROR, "gemini model must be nonempty")
        if not self.api_key or not self.api_key.strip():
            raise GeminiReadError(FailureKind.PROVIDER_ERROR, "gemini API key must be nonempty")
        if self.pages_per_request < 1 or self.dpi < 1:
            raise GeminiReadError(FailureKind.PROVIDER_ERROR, "dpi and pages_per_request must be positive")
        if self.max_retries < 0:
            raise GeminiReadError(FailureKind.PROVIDER_ERROR, "max_retries must be nonnegative")
        if self.timeout is not None and (self.timeout <= 0 or not (self.timeout < float("inf"))):
            raise GeminiReadError(
                FailureKind.PROVIDER_ERROR,
                f"invalid {GEMINI_TIMEOUT_ENV}: must be finite positive seconds",
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> GeminiConfig:
        source = os.environ if env is None else env
        api_key = resolve_gemini_api_key(source)
        model = resolve_gemini_model(source)
        timeout = None
        raw_timeout = str(source.get(GEMINI_TIMEOUT_ENV) or "").strip()
        if raw_timeout:
            try:
                timeout = float(raw_timeout)
            except ValueError:
                timeout = 0.0
        try:
            dpi = int(source.get(GEMINI_DPI_ENV) or RENDER_DPI)
            pages = int(source.get(GEMINI_PAGES_ENV) or MAX_PAGES_PER_REQUEST)
        except ValueError:
            dpi = pages = 0
        return cls(
            model=model,
            api_key=api_key,
            timeout=timeout,
            dpi=dpi,
            pages_per_request=pages,
            media_resolution=resolve_gemini_media_resolution(source),
            thinking_level=resolve_gemini_thinking_level(source),
            pre_rotate_upright=resolve_gemini_pre_rotate_upright(source),
        )


def is_sideways_portrait(image: Image.Image) -> bool:
    """Detect portrait scans of sideways landscape forms via ink-projection variance.

    Upright horizontal text produces stronger row-to-row variance than column-to-column
    variance; 90-degree rotated text produces the opposite. Long solid table rules
    (>=35% ink density) are excluded so grid borders do not skew the ratio.
    """
    if image.width >= image.height:
        return False
    w, h = image.size
    scale = min(1.0, 1000.0 / max(w, h))
    small = (
        image.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        if scale < 1.0
        else image
    )
    gray = np.asarray(small.convert("L"), dtype=np.float32)
    ink = (gray < 200).astype(np.float32)
    row_means = ink.mean(axis=1)
    col_means = ink.mean(axis=0)
    rm = row_means[row_means < 0.35]
    cm = col_means[col_means < 0.35]
    row_var = float(np.var(rm)) if len(rm) else 0.0
    col_var = float(np.var(cm)) if len(cm) else 0.0
    return col_var > row_var * _SIDEWAYS_VARIANCE_RATIO


def orient_page_data_url(data_url: str) -> str:
    """Rotate a sideways portrait PNG data URL 90° CCW upright; pass through upright or non-PNG inputs."""
    prefix = "data:image/png;base64,"
    if data_url.startswith(prefix):
        b64 = data_url[len(prefix):]
    elif data_url.startswith("data:") and ";base64," in data_url:
        header, b64 = data_url.split(";base64,", 1)
        if header[5:] != "image/png":
            return data_url
    else:
        return data_url
    try:
        raw = base64.b64decode(b64, validate=False)
    except ValueError:
        return data_url
    if not raw.startswith(_PNG_SIGNATURE):
        return data_url
    with Image.open(io.BytesIO(raw)) as img:
        if not is_sideways_portrait(img):
            return data_url
        rotated = img.transpose(Image.Transpose.ROTATE_90)
        buf = io.BytesIO()
        rotated.save(buf, format="PNG")
    return prefix + base64.b64encode(buf.getvalue()).decode("ascii")


def _inline_image_part(data_url: str) -> dict:
    prefix = "data:image/png;base64,"
    if data_url.startswith(prefix):
        b64 = data_url[len(prefix):]
        mime_type = "image/png"
    elif data_url.startswith("data:") and ";base64," in data_url:
        header, b64 = data_url.split(";base64,", 1)
        mime_type = header[5:] or "image/png"
    else:
        b64 = data_url
        mime_type = "image/png"
    return {"inline_data": {"mime_type": mime_type, "data": b64}}


def classify_http_error(
    status_code: int,
    raw_body: str,
    *,
    secret: str | None = None,
) -> GeminiReadError:
    """Map Gemini REST HTTP failures onto FailureKind without leaking secrets."""
    snippet = _snippet(raw_body, secret=secret)
    lowered = snippet.lower()
    if status_code == 429 or "resource_exhausted" in lowered or common.is_quota_error(snippet):
        return GeminiReadError(
            FailureKind.RATE_LIMITED,
            f"gemini rate limited (http {status_code}): {snippet}",
            raw_response=_redact(raw_body, secret),
        )
    if status_code in (401, 403):
        return GeminiReadError(
            FailureKind.PROVIDER_ERROR,
            f"gemini auth rejected (http {status_code}): {snippet}",
            raw_response=_redact(raw_body, secret),
        )
    if 400 <= status_code < 500:
        return GeminiReadError(
            FailureKind.PROVIDER_ERROR,
            f"gemini request rejected (http {status_code}): {snippet}",
            raw_response=_redact(raw_body, secret),
        )
    return GeminiReadError(
        FailureKind.TRANSIENT_IO,
        f"gemini transient http {status_code}: {snippet}",
        raw_response=_redact(raw_body, secret),
    )


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _backoff_seconds(attempt: int) -> float:
    base = min(RETRY_MAX_SECONDS, RETRY_BASE_SECONDS * (2 ** attempt))
    return base + random.uniform(0.0, min(1.0, base * 0.25))


def _post_generate_content(
    url: str,
    payload: dict,
    config: GeminiConfig,
    timeout: float,
) -> tuple[int, str]:
    body_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body_bytes,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": config.api_key,
        },
        method="POST",
    )
    try:
        with _request_slots:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = int(getattr(response, "status", 200))
                raw_body = response.read().decode("utf-8", errors="replace")
                return status, raw_body
    except urllib.error.HTTPError as exc:
        try:
            raw_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            raw_body = str(exc)
        return int(exc.code), raw_body
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
        raise GeminiReadError(
            FailureKind.TRANSIENT_IO,
            f"gemini transport failure: {_redact(str(exc), config.api_key)}",
        ) from exc


def _extract_response_text(raw_body: str, *, secret: str | None = None) -> str:
    try:
        envelope = json.loads(raw_body)
    except ValueError as exc:
        raise GeminiReadError(
            FailureKind.TRANSIENT_IO,
            f"gemini malformed JSON envelope: {_snippet(raw_body, secret=secret)}",
            raw_response=raw_body,
        ) from exc
    if not isinstance(envelope, dict):
        raise GeminiReadError(
            FailureKind.TRANSIENT_IO,
            "gemini response envelope is not a JSON object",
            raw_response=raw_body,
        )
    if "error" in envelope and isinstance(envelope["error"], dict):
        err = envelope["error"]
        try:
            code = int(err.get("code"))
        except (TypeError, ValueError):
            code = 500
        raise classify_http_error(code, raw_body, secret=secret)
    candidates = envelope.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        block_reason = (envelope.get("promptFeedback") or {}).get("blockReason")
        if block_reason:
            raise GeminiReadError(
                FailureKind.PROVIDER_ERROR,
                f"gemini prompt blocked ({block_reason})",
                raw_response=raw_body,
            )
        raise GeminiReadError(
            FailureKind.TRANSIENT_IO,
            f"gemini empty candidates: {_snippet(raw_body, secret=secret)}",
            raw_response=raw_body,
        )
    choice = candidates[0] if isinstance(candidates[0], dict) else {}
    reason = str(choice.get("finishReason") or "").strip().upper()
    parts = ((choice.get("content") or {}).get("parts")) or []
    text = "".join(
        part.get("text", "")
        for part in parts
        if isinstance(part, dict)
        and isinstance(part.get("text"), str)
        and not part.get("thought")
    )
    if reason == "MAX_TOKENS":
        raise GeminiReadError(
            FailureKind.PARSE_ERROR,
            f"gemini truncated completion (finishReason=MAX_TOKENS): {_snippet(text, secret=secret)}",
            raw_response=raw_body,
        )
    if reason in _BLOCKED_FINISH_REASONS:
        raise GeminiReadError(
            FailureKind.PROVIDER_ERROR,
            f"gemini rejected completion (finishReason={reason}): {_snippet(text, secret=secret)}",
            raw_response=raw_body,
        )
    if reason and reason != "STOP":
        raise GeminiReadError(
            FailureKind.TRANSIENT_IO,
            f"gemini abnormal completion (finishReason={reason}): {_snippet(text, secret=secret)}",
            raw_response=raw_body,
        )
    if not text.strip():
        raise GeminiReadError(
            FailureKind.TRANSIENT_IO,
            "gemini empty completion",
            raw_response=raw_body,
        )
    return text


def _read_one_request(
    page_data_urls: list[str],
    prompt: str,
    config: GeminiConfig,
    response_sink: Callable[[str], None] | None,
) -> str:
    model_path = urllib.parse.quote(config.model, safe=".-_:")
    url = f"{GEMINI_API_BASE_URL}/models/{model_path}:generateContent"
    generation_config: dict[str, object] = {"temperature": 0}
    if config.media_resolution:
        generation_config["mediaResolution"] = config.media_resolution
    if config.thinking_level:
        generation_config["thinkingConfig"] = {"thinkingLevel": config.thinking_level}
    payload = {
        "contents": [{
            "role": "user",
            "parts": [
                *[_inline_image_part(data_url) for data_url in page_data_urls],
                {"text": prompt},
            ],
        }],
        "generationConfig": generation_config,
    }
    timeout = request_timeout(len(page_data_urls), config.timeout)
    last_error: GeminiReadError | None = None
    for attempt in range(config.max_retries + 1):
        try:
            status, raw_body = _post_generate_content(url, payload, config, timeout)
            if response_sink is not None:
                response_sink(_redact(raw_body, config.api_key))
            if status == 200:
                return _extract_response_text(raw_body, secret=config.api_key)
            err = classify_http_error(status, raw_body, secret=config.api_key)
        except GeminiReadError as exc:
            err = exc
        last_error = err
        if err.kind not in (FailureKind.RATE_LIMITED, FailureKind.TRANSIENT_IO) or attempt >= config.max_retries:
            raise err
        _sleep(_backoff_seconds(attempt))
    assert last_error is not None
    raise last_error


def read_pages(
    page_data_urls: list[str],
    config: GeminiConfig,
    *,
    response_sink: Callable[[str], None] | None = None,
) -> str:
    """Send page PNGs in physical order, prompt last, chunked by pages_per_request."""
    if not page_data_urls:
        raise GeminiReadError(FailureKind.PROVIDER_ERROR, "gemini requires at least one page image")
    total = len(page_data_urls)
    base = glm.lean_prompt(common.PROMPT)
    if total <= config.pages_per_request:
        prompt = base + glm._PAGE_BINDING.format(pages=total)
        return _read_one_request(page_data_urls, prompt, config, response_sink)
    starts = list(range(0, total, config.pages_per_request))

    def read_chunk(start: int) -> str:
        chunk = page_data_urls[start:start + config.pages_per_request]
        prompt = base + glm._CHUNK_BINDING_HEAD.format(
            chunk=len(chunk),
            first=start + 1,
            last=start + len(chunk),
            total=total,
        )
        raw_chunk = _read_one_request(chunk, prompt, config, response_sink)
        try:
            return glm._absolute_page_numbers(raw_chunk, start, len(chunk))
        except glm.VisionReadError as exc:
            raise GeminiReadError(FailureKind.PARSE_ERROR, str(exc), raw_response=raw_chunk) from exc

    with ThreadPoolExecutor(min(len(starts), REQUEST_SLOTS)) as pool:
        return glm._merge_chunk_outputs(list(pool.map(read_chunk, starts)))


def read_pdf(
    work,
    pdf_path: str | Path,
    *,
    env: Mapping[str, str] | None = None,
    response_sink: Callable[[str], None] | None = None,
) -> tuple[str, common.ParsedGeminiOutput, str]:
    """Rasterize ``pdf_path``, orient sideways scans upright, call native Gemini API, and parse schema-4 output."""
    config = GeminiConfig.from_env(env)
    page_data_urls = glm.rasterize_page_data_urls(pdf_path, dpi=config.dpi)
    if config.pre_rotate_upright:
        page_data_urls = [orient_page_data_url(url) for url in page_data_urls]
    raw_output = read_pages(page_data_urls, config, response_sink=response_sink)
    parsed = common.parse_gemini_output(raw_output, expected_page_count=work.page_count)
    return raw_output, parsed, config.model
