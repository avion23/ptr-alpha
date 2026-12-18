"""Bound-artifact extraction. No queue selection or canonical database I/O.

``spool_dir`` is a durable data root: bundles live in ``results`` and Z.AI
readings additionally use the ``staging/glm-backlog`` audit layout. The
coordinator publishes evidence['staging_record'] into the data root's audit
layout; a bundle is never rewritten.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from analyzer.ocr import common
from analyzer.ocr.contracts import (
    RETRY_SECONDS,
    ExtractionLane,
    ExtractionOutcome,
    FailureKind,
    ResultBundle,
    WorkEnvelope,
    failure_outcome,
)


def extraction_recipe(lane: ExtractionLane) -> str:
    """Hash code, prompts, models and extraction options, never credentials."""
    if not isinstance(lane, ExtractionLane):
        raise TypeError("lane must be an ExtractionLane")
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), Path(common.__file__), Path(__file__).with_name("contracts.py")]
    options = {"lane": lane.value}
    if lane == ExtractionLane.LOCAL:
        paths.extend(sorted((root / "parsing").glob("*.py")))
        paths.append(root / "models.py")
        paths.append(root / "download.py")  # tolerant worker/watchdog policy is extraction code
        versions = {}
        for package in ("pdfplumber", "camelot-py"):
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                versions[package] = None
        options["packages"] = versions
    else:
        options.update(prompt_sha256=common.PROMPT_SHA256, temperature=0)
        if lane == ExtractionLane.GEMINI:
            from analyzer.ocr import gemini, glm

            paths.extend([Path(gemini.__file__), Path(glm.__file__)])
            # The model and render options are public recipe data; API keys are NOT recipe material.
            options.update(
                model=gemini.resolve_gemini_model(),
                parser=common.GEMINI_PARSER_VERSION,
                render_dpi=gemini.RENDER_DPI,
                pages_per_request=gemini.MAX_PAGES_PER_REQUEST,
                media_resolution=gemini.resolve_gemini_media_resolution(),
                thinking_level=gemini.resolve_gemini_thinking_level(),
                pre_rotate_upright=gemini.resolve_gemini_pre_rotate_upright(),
            )
        else:
            from analyzer.ocr import glm

            paths.append(Path(glm.__file__))
            # The model is public recipe data; URL/key are NOT recipe material.
            options.update(
                model=os.environ.get(glm.VISION_B_MODEL_ENV, ""),
                render_dpi=glm.RENDER_DPI,
                max_tokens_floor=glm.MAX_TOKENS_FLOOR,
                max_tokens_base=glm.MAX_TOKENS_BASE,
                max_tokens_per_page=glm.MAX_TOKENS_PER_PAGE,
                max_tokens_ceiling=glm.ZAI_MAX_TOKENS_CEILING,
            )
    options["code"] = {
        str(path.relative_to(root)) if path.is_relative_to(root) else path.name:
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    digest = hashlib.sha256(_encode(options)).hexdigest()
    return f"bound-extraction-v1:{lane.value}:{digest}"


def _encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()


def _publish(result: ResultBundle, spool_dir: str) -> str:
    """Same fsynced-temp/hard-link protocol as immutable decision receipts."""
    content = _encode(result.to_dict())
    digest = hashlib.sha256(content).hexdigest()
    directory = Path(spool_dir) / "results"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}.json"
    fd, temporary = tempfile.mkstemp(dir=directory, prefix=".result-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o444)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise RuntimeError("immutable result collision") from None
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        os.unlink(temporary)
    return str(path)


def load_result(path) -> ResultBundle:
    content = Path(path).read_bytes()
    if Path(path).name != f"{hashlib.sha256(content).hexdigest()}.json":
        raise ValueError("result content does not match immutable bundle identity")
    return ResultBundle.from_dict(json.loads(content))


def _pages(work, classification):
    return [{"page_number": n, "outcome": "unknown", "basis": classification}
            for n in range(1, work.page_count + 1)]


def _model_pages(work, parsed):
    if parsed.page_count != work.page_count or parsed.covered_pages != frozenset(range(1, work.page_count + 1)):
        raise _Failed(FailureKind.PARSE_ERROR, "parsed page coverage does not match bound artifact")
    row_pages = {row.get("page_number") for row in parsed.transactions}
    return [
        {"page_number": n,
         "outcome": "transactions" if n in row_pages else "unknown",
         "basis": "model_reported_rows" if n in row_pages else "model_reported_no_transactions"}
        for n in range(1, work.page_count + 1)
    ]


class _Failed(Exception):
    """A classified attempt failure raised inside ``extract_document``."""

    def __init__(
        self,
        kind: FailureKind,
        message: str,
        raw: str | None = None,
        origin: str | None = None,
        detail: str | None = None,
    ):
        super().__init__(message)
        self.kind = kind
        self.raw = raw  # transcript received before the failure, if any
        self.origin = origin
        self.detail = detail


def _read_failure(kind) -> FailureKind:
    """Queue-level kind of a Z.AI read error."""
    from analyzer.ocr.glm import ReadErrorKind

    match kind:
        case ReadErrorKind.QUOTA:
            return FailureKind.RATE_LIMITED
        case ReadErrorKind.TRANSIENT:
            return FailureKind.TRANSIENT_IO
        case ReadErrorKind.AUTH | ReadErrorKind.CONFIG | ReadErrorKind.PERMANENT:
            return FailureKind.PROVIDER_ERROR
        case ReadErrorKind.TRUNCATED | ReadErrorKind.PARSE:
            return FailureKind.PARSE_ERROR
    raise AssertionError(f"unhandled read error kind: {kind!r}")


def _extract(work: WorkEnvelope, spool_dir: str, evidence: dict) -> tuple[list[dict], str | None, str | None]:
    """Read the bound artifact once: (rows, raw source, detail). Raises ``_Failed``."""
    if work.extraction_recipe != extraction_recipe(work.lane):
        raise _Failed(
            FailureKind.WRONG_DOCUMENT,
            "extraction recipe changed",
            detail="extraction recipe changed",
        )
    # Snapshot before subprocesses: hash, page count, rendering and parsing
    # all consume these same bytes, never a mutable original pathname.
    with common.snapshot_pdf(work.artifact_path) as snapshot:
        if snapshot.sha256 != work.artifact_sha256:
            raise _Failed(FailureKind.WRONG_DOCUMENT, "bound artifact SHA-256 mismatch")
        if snapshot.page_count != work.page_count:
            raise _Failed(FailureKind.WRONG_DOCUMENT, "bound artifact page count mismatch")
        evidence["artifact_verified"] = True
        match work.lane:
            case ExtractionLane.LOCAL:
                from analyzer.download import (
                    engine_error_detail,
                    parse_failure_origin,
                    tolerant_parse_pdf_worker,
                )
                from analyzer.parsing.cascade import parse_pdf_worker

                source = subprocess.run(
                    ["pdftotext", "-layout", str(snapshot.path), "-"],
                    capture_output=True, text=True, timeout=60, check=False,
                )
                evidence["text_source"] = {"stdout": source.stdout, "stderr": source.stderr, "returncode": source.returncode}
                _, rows, engines = tolerant_parse_pdf_worker(snapshot.path, parse_worker=parse_pdf_worker)
                # Preserve the exact parser row objects (including raw extras).
                # A str subclass's origin is in-memory metadata, not JSON evidence.
                evidence["engines"] = [str(entry) for entry in engines]
                failure = engine_error_detail(engines)
                if failure is not None:
                    raise _Failed(
                        FailureKind.PARSE_ERROR,
                        failure,
                        origin=parse_failure_origin(engines),
                    )
                if not rows:
                    raise _Failed(FailureKind.PARSE_ERROR, "local parser found no rows")
                evidence["page_outcomes"] = _pages(work, "local_parser_coverage_unattributed")
                # An image-only PDF has no raw text source. Do not substitute
                # normalized parser rows and pretend they were source text.
                return rows, source.stdout if source.stdout.strip("\f\n\r\t ") else None, None
            case ExtractionLane.GEMINI:
                from analyzer.ocr import gemini

                try:
                    raw, parsed, model = gemini.read_pdf(
                        work,
                        snapshot.path,
                        response_sink=evidence["provider_responses"].append,
                    )
                except gemini.GeminiReadError as exc:
                    evidence["provider_error"] = str(exc)
                    raise _Failed(exc.kind, str(exc), raw=exc.raw_response) from exc
                except common.GeminiOutputError as exc:
                    msg = f"invalid_response: {exc}"
                    evidence["provider_error"] = msg
                    raise _Failed(
                        FailureKind.PARSE_ERROR,
                        msg,
                        raw=evidence["provider_responses"][-1] if evidence["provider_responses"] else None,
                    ) from exc
                evidence["model"] = model
            case ExtractionLane.GLM:
                from analyzer.ocr import glm
                from analyzer.ocr.ingestion import publish_glm_staging_record

                record, parsed = glm.read_to_staging_record(
                    work, snapshot.path,
                    parsed_at_utc=datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
                    response_sink=evidence["provider_responses"].append,
                )
                evidence["staging_record"] = record
                stage_path, _ = publish_glm_staging_record(spool_dir, record)
                evidence["staging_path"] = str(stage_path)
                raw = record["raw_output"]
                if parsed is None:
                    raise _Failed(_read_failure(glm.ReadErrorKind(record["error_kind"])),
                                  f"provider extraction failed ({record['error_kind']})", raw)
            case ExtractionLane.MANUAL:
                raise _Failed(FailureKind.WRONG_DOCUMENT, "manual results are supplied, not extracted")
        evidence["page_outcomes"] = _model_pages(work, parsed)
        evidence["member"] = parsed.member
        evidence["output_schema_version"] = parsed.output_schema_version
        evidence["legacy_limited"] = parsed.legacy_limited
        # One reader per filing: a complete read without rows resolves it as empty.
        return parsed.transactions, raw, None if parsed.transactions else "model reported no transactions"


def extract_document(work: WorkEnvelope, spool_dir: str) -> str:
    """Validate one immutable PDF, extract once, durably publish one result.

    No canonical file is opened; all engine caches and staging are spool-local.
    A failed attempt is published with ``evidence["failure_kind"]`` and the
    outcome ``failure_outcome`` assigns; full provider responses and exception
    text stay in the evidence, not in ``detail``.
    """
    evidence = {"page_count": work.page_count,
                "page_outcomes": _pages(work, "not_processed"),
                "output_schema_version": None, "legacy_limited": None,
                "provider_responses": []}
    rows, raw, retry_after = [], None, None
    try:
        rows, raw, detail = _extract(work, spool_dir, evidence)
        outcome = ExtractionOutcome.CANDIDATE
    except Exception as exc:  # noqa: BLE001 -- the worker's durable output is the classified failure
        # Unclassified exceptions can contain complete model bodies; their text
        # is stored only in the evidence.
        if isinstance(exc, _Failed):
            kind, raw = exc.kind, exc.raw
            detail = exc.detail if exc.detail is not None else f"{exc.kind.value}: {exc}"
        elif isinstance(exc, (OSError, subprocess.SubprocessError)):
            kind = FailureKind.TRANSIENT_IO
            detail = f"{kind.value}: {type(exc).__name__}; see result evidence"
        else:
            kind = FailureKind.UNEXPECTED
            detail = f"{kind.value}: {type(exc).__name__}; see result evidence"
        evidence["failure"] = {
            "type": getattr(exc, "origin", None) or type(exc).__name__,
            "message": str(exc),
        }
        evidence["failure_kind"] = kind.value
        outcome = failure_outcome(kind)
        retry_after = RETRY_SECONDS if outcome is ExtractionOutcome.RETRY_WAIT else None
    if raw is None:
        # A failed local read still binds its artifact's text, under the same
        # non-blank guard as the success path; an image-only PDF has none.
        stdout = (evidence.get("text_source") or {}).get("stdout")
        if isinstance(stdout, str) and stdout.strip("\f\n\r\t "):
            raw = stdout
    if raw is None and evidence["provider_responses"]:
        raw = evidence["provider_responses"][-1]
    try:
        result = ResultBundle(work, outcome, rows, raw, evidence, detail, retry_after)
    except ValueError as exc:
        # Backend data is not trusted JSON. Preserve the original source and
        # an opaque diagnostic representation; never coerce bad row values
        # into admissible numbers, or let one document abort sibling work.
        rejected = repr({"rows": rows, "raw_response": raw, "evidence": evidence})
        result = ResultBundle(
            work, ExtractionOutcome.NEEDS_REVIEW, [],
            raw if isinstance(raw, str) else None,
            {"page_count": work.page_count,
             "page_outcomes": _pages(work, "invalid_backend_result"),
             "artifact_verified": evidence.get("artifact_verified") is True,
             "failure_kind": FailureKind.PARSE_ERROR.value,
             "contract_failure": {"type": type(exc).__name__, "message": str(exc)},
             "rejected_candidate_repr": rejected},
            "backend result violates the result contract; see retained source evidence",
        )
    return _publish(result, spool_dir)


def admission_decision(result: ResultBundle) -> dict:
    """Result-level preconditions only; per-row validation is ``normalize_candidate``."""
    refused = {"allowed": False, "reason": result.detail or result.outcome.value}
    if result.outcome not in (ExtractionOutcome.CANDIDATE, ExtractionOutcome.VERIFIED_EMPTY):
        return refused
    if result.evidence.get("artifact_verified") is not True:
        return {**refused, "reason": "artifact verification evidence missing"}
    if (result.work.lane == ExtractionLane.LOCAL
            and result.work.extraction_recipe != extraction_recipe(result.work.lane)):
        return {**refused, "reason": "extraction recipe changed"}
    return {"allowed": True, "reason": "candidate; writer validation required"}


def row_validated_version(extraction_recipe: str) -> str:
    """Parse-run version of rows admitted by per-row validation, without document review."""
    prefix = "bound-extraction-v1:"
    if not extraction_recipe.startswith(prefix):
        raise ValueError("unexpected extraction recipe format")
    return "row-validated-v1:" + extraction_recipe[len(prefix):]
