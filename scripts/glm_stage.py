#!/usr/bin/env python3
"""Build durable GLM staging records for House OCR work.

The coordinator and explicit stage command share the schema-4 parser, artifact
binding, retry, and publication paths. Staged results remain available for the
coordinator's row-level admission; this module does not admit whole documents.
"""


from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, TypedDict, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for _path in (str(REPO_ROOT), str(REPO_ROOT / "src")):
        if _path not in sys.path:
            sys.path.insert(0, _path)

from analyzer.ocr.common import (
    PROMPT_SHA256,
    GeminiOutputError,  # noqa: F401  (re-exported for callers/tests)
    is_quota_error,
    parse_gemini_output,
    pdf_page_count,
    pdf_sha256,  # noqa: F401 (re-exported for callers/tests)
)
from analyzer.vision_engines import (
    GoogleVisionBRateLimitError,
    GoogleVisionBServiceUnavailableError,
    TransientVisionBError,
    TruncatedCompletion,
    VisionBConfig,
    classify_visionb_error,
    is_google_api_host,
    read_document_with_vision_b,
)

GLM_PARSER_VERSION = "v1-glm53-vision"
GLM_ENGINES_ATTEMPTED = "visionb"
RENDER_DPI = 150
MAX_READ_RETRIES = 2  # bounded in-process retries for transient failures
BACKOFF_BASE_SECONDS = 2.0  # jittered exponential backoff base
GOOGLE_RETRY_MIN_SECONDS = 60.0
GOOGLE_RETRY_MAX_SECONDS = 90.0
GOOGLE_429_CONSECUTIVE_STOP_THRESHOLD = 5
# Match the 429 stop threshold, but track a distinct saturation streak.
GOOGLE_503_CONSECUTIVE_STOP_THRESHOLD = 5
# Five failed docs tolerate short bursts while stopping before likely daily
# exhaustion can write transient error records across the rest of a manifest.
MAX_WORKERS = 2  # Z.AI subscription allows 2 concurrent vision streams
CLI_COOLDOWN = 3.0  # seconds between endpoint requests (mirrors ocr_zero_rows)
WORK_MANIFEST_SCHEMA = "glm-work-manifest-v1"


def _ocr_ingestion():
    # Single import boundary for the production OCR ownership migration.
    from analyzer.ocr import ingestion

    return ingestion


class StagingRecord(TypedDict):
    """JSON evidence, retained verbatim so historical content hashes stay valid."""

    doc_id: str
    year: int
    pdf_sha256: str | None
    prompt_sha256: str
    parsed_at_utc: str
    rows: list[dict | list]
    member: str | None
    parse_status: str
    model: str | None
    parser_version: str
    pages: int | None
    raw_output: str | None
    error: str | None
    audit: str | None
    archive_year: NotRequired[int]
    artifact_sha256: NotRequired[str | None]  # legacy alias, never overrides pdf_sha256
    ingestion_generation: NotRequired[str | None]
    render_dpi: NotRequired[int]
    row_pages: NotRequired[list[int | None]]
    staged_rows_sha256: NotRequired[str | None]
    error_kind: NotRequired[str | None]
    asset_review: NotRequired[bool]
    asset_review_reasons: NotRequired[list[str]]
    promotion: NotRequired[dict]
    extraction_recipe: NotRequired[str]
    attempt_id: NotRequired[str]
    output_schema_version: NotRequired[int | None]
    legacy_limited: NotRequired[bool | None]


def decode_staging_record(raw: str | bytes) -> StagingRecord:
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError("staging record must be a JSON object")

    # TypedDict is only a static description; every live JSON record is a
    # trust boundary. These fields are shared by the original and current
    # staging writers. Provenance and opaque legacy metadata stay optional so
    # old and failed attempts remain readable without fabricated defaults.
    required = (
        "doc_id", "year", "pdf_sha256", "model", "prompt_sha256",
        "parsed_at_utc", "rows", "member", "parse_status", "parser_version",
        "pages", "raw_output", "error", "audit",
    )
    missing = [field for field in required if field not in record]
    if missing:
        raise ValueError(
            "staging record is missing required fields: " + ", ".join(missing)
        )

    doc_id = record["doc_id"]
    if (
        not isinstance(doc_id, str)
        or not doc_id.strip()
        or doc_id in (".", "..")
        or Path(doc_id).name != doc_id
    ):
        raise ValueError("staging record doc_id must be a non-empty filename")
    year = record["year"]
    if type(year) is not int or not 1000 <= year <= 9999:
        raise ValueError("staging record year must be an integer from 1000 to 9999")
    status = record["parse_status"]
    if status not in ("success", "no_txs", "error"):
        raise ValueError(
            "staging record parse_status must be success, no_txs, or error"
        )

    for field in ("prompt_sha256", "parsed_at_utc", "parser_version"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise ValueError(f"staging record {field} must be a non-empty string")
    for field in ("pdf_sha256", "model", "member", "raw_output", "error"):
        value = record[field]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"staging record {field} must be a string or null")
    if record["pdf_sha256"] is not None and not record["pdf_sha256"].strip():
        raise ValueError("staging record pdf_sha256 cannot be empty")
    pages = record["pages"]
    if pages is not None and (type(pages) is not int or pages <= 0):
        raise ValueError("staging record pages must be a positive integer or null")
    if record["audit"] not in (None, "pass", "fail"):
        raise ValueError("staging record audit must be pass, fail, or null")

    rows = record["rows"]
    if not isinstance(rows, list):
        raise ValueError("staging record rows must be a list")
    for row in rows:
        if isinstance(row, dict):
            required_row_fields = {"asset", "type", "date", "notif_date", "amount_raw", "owner", "account", "instrument_type", "raw_cells", "page_number"}
            if (record.get("output_schema_version") != 4
                    or record.get("legacy_limited") is not False
                    or not required_row_fields <= row.keys()
                    or not isinstance(row["raw_cells"], dict)
                    or type(row["page_number"]) is not int
                    or pages is None or not 1 <= row["page_number"] <= pages):
                raise ValueError("named staging rows require explicit schema 4 provenance and page attribution")
        elif (not isinstance(row, list) or len(row) != 5
              or any(not isinstance(row[index], str) or not row[index].strip() for index in (0, 1, 2, 4))
              or (row[3] is not None and not isinstance(row[3], str))):
            raise ValueError("legacy staging rows must have five string fields")
        elif record.get("output_schema_version", 3) >= 4 or record.get("legacy_limited") is False:
            raise ValueError("five-field staging rows cannot claim full schema provenance")
    if status in ("success", "no_txs"):
        if bool(rows) != (status == "success"):
            raise ValueError(f"{status} staging record has inconsistent rows")
        if (
            not isinstance(record["pdf_sha256"], str)
            or not record["pdf_sha256"].strip()
        ):
            raise ValueError(f"{status} staging record must have pdf_sha256")
        if not isinstance(record["member"], str) or not record["member"].strip():
            raise ValueError(f"{status} staging record must have member")
        if pages is None:
            raise ValueError(f"{status} staging record must have a page count")
        if record["error"] is not None:
            raise ValueError(f"{status} staging record cannot carry an error")
    elif rows or not isinstance(record["error"], str) or not record["error"].strip():
        raise ValueError(
            "error staging record must have no rows and a non-empty error"
        )

    if "row_pages" in record:
        row_pages = record["row_pages"]
        if (
            not isinstance(row_pages, list)
            or len(row_pages) != len(rows)
            or any(
                page is not None and (type(page) is not int or page <= 0)
                for page in row_pages
            )
        ):
            raise ValueError("staging record row_pages must align with rows")
    for field in ("artifact_sha256", "ingestion_generation", "error_kind"):
        if (
            field in record
            and record[field] is not None
            and not isinstance(record[field], str)
        ):
            raise ValueError(f"staging record {field} must be a string or null")
    if "archive_year" in record and record["archive_year"] is not None:
        archive_year = record["archive_year"]
        if type(archive_year) is not int or not 1000 <= archive_year <= 9999:
            raise ValueError("staging record archive_year must be an integer year or null")
    if "asset_review" in record and not isinstance(record["asset_review"], bool):
        raise ValueError("staging record asset_review must be boolean")
    if "staged_rows_sha256" in record:
        row_hash = record["staged_rows_sha256"]
        if row_hash is not None and not isinstance(row_hash, str):
            raise ValueError("staging record staged_rows_sha256 must be a string or null")
        if row_hash is not None and row_hash != staged_rows_sha256(rows):
            raise ValueError("staging record rows do not match staged_rows_sha256")

    # Do not inject legacy defaults into content-bound evidence.
    return cast(StagingRecord, record)


@dataclass(frozen=True)
class ArtifactRequest:
    """Only the identity constraints understood by the artifact resolver."""

    doc_id: str
    year: int
    archive_year: int | None = None
    artifact_sha256: str | None = None
    ingestion_generation: str | None = None

    @classmethod
    def from_manifest(cls, item: dict) -> ArtifactRequest:
        artifact_hash = item.get("artifact_sha256")
        pdf_hash = item.get("pdf_sha256")
        if artifact_hash is not None and pdf_hash is not None and artifact_hash != pdf_hash:
            raise RuntimeError("conflicting artifact_sha256 and pdf_sha256")
        return cls(
            doc_id=str(item["doc_id"]), year=int(item["year"]),
            archive_year=item.get("archive_year"),
            artifact_sha256=artifact_hash if artifact_hash is not None else pdf_hash,
            ingestion_generation=item.get("ingestion_generation"),
        )

    @classmethod
    def from_record(cls, record: StagingRecord) -> ArtifactRequest:
        legacy_hash = record.get("artifact_sha256")
        if legacy_hash is not None and legacy_hash != record["pdf_sha256"]:
            raise RuntimeError("conflicting artifact_sha256 and pdf_sha256")
        return cls(
            doc_id=record["doc_id"], year=record["year"],
            archive_year=record.get("archive_year"),
            artifact_sha256=record["pdf_sha256"],
            ingestion_generation=record.get("ingestion_generation"),
        )

    def resolver_fields(self) -> dict:
        # Narrow adapter to the current OCR API; never forward record metadata.
        return {
            "doc_id": self.doc_id, "year": self.year,
            "archive_year": self.archive_year,
            "artifact_sha256": self.artifact_sha256,
            "ingestion_generation": self.ingestion_generation,
        }


def staging_root(data_dir: str | Path = "data") -> Path:
    return _ocr_ingestion().glm_staging_root(data_dir)


@contextmanager
def document_publication_lock(data_dir: str | Path, year: int, doc_id: str):
    """Compatibility alias for the OCR-owned reentrant document lock."""
    with _ocr_ingestion().staging_document_lock(data_dir, year, doc_id):
        yield


def default_db_path(data_dir: str | Path = "data") -> Path:
    return Path(data_dir) / "congress.duckdb"


def default_pdf_path(data_dir: str | Path, year: int, doc_id: str) -> Path:
    return Path(data_dir) / str(year) / "pdfs" / f"{doc_id}.pdf"


def utc_now_iso() -> str:
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def atomic_write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def staging_record_path(data_dir: str | Path, year: int, doc_id: str) -> Path:
    return _ocr_ingestion().glm_staging_record_path(data_dir, year, doc_id)


def attempts_dir(data_dir: str | Path, year: int) -> Path:
    """Archived staging attempts, kept outside the live ``<year>/*.json`` set."""
    return _ocr_ingestion().glm_staging_attempts_dir(data_dir, year)


def archived_attempts(data_dir: str | Path, year: int, doc_id: str) -> list[tuple[int, Path]]:
    """(attempt_number, path) for a doc's archived attempts, oldest first."""
    return _ocr_ingestion().archived_glm_staging_attempts(data_dir, year, doc_id)


def staged_rows_sha256(rows) -> str:
    """Hash extracted rows using canonical JSON serialization."""
    canonical = json.dumps(
        rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# Used by the coordinator to avoid republishing unchanged GLM staging records.
# Ignore review stamps left on older records; they are opaque legacy metadata.
def audit_staged_record_sha256(record: dict) -> str:
    retired_review_fields = {
        "audit", "audit_severity", "audit_notes", "audited_at_utc",
        "asset_review", "asset_review_reasons",
    }
    stable = {
        key: value
        for key, value in record.items()
        if key not in retired_review_fields
    }
    canonical = json.dumps(
        stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def archive_current_attempt(
    data_dir: str | Path, year: int, doc_id: str
) -> Path | None:
    """Archive a superseded live record before publishing a replacement.

    The nested attempts directory preserves history without entering live-record
    enumeration. Exclusive hard-link publication avoids overwriting a concurrent
    archive; attempts are not automatically pruned.
    """
    return _ocr_ingestion().archive_glm_staging_attempt(data_dir, year, doc_id)


def write_staging_record(data_dir: str | Path, record: StagingRecord) -> Path:
    return _ocr_ingestion().replace_glm_staging_record(data_dir, record)


def publish_staging_record(
    data_dir: str | Path, record: StagingRecord
) -> tuple[Path, Path | None]:
    """Publish a producer attempt and archive any existing live record."""
    return _ocr_ingestion().publish_glm_staging_record(data_dir, record)


def load_staging_record(data_dir: str | Path, year: int, doc_id: str) -> StagingRecord | None:
    path = staging_record_path(data_dir, year, doc_id)
    if not path.exists():
        return None
    return decode_staging_record(path.read_text(encoding="utf-8"))


def iter_staging_records(data_dir: str | Path) -> list[tuple[int, StagingRecord]]:
    """Read live ``<year>/*.json`` records, ordered (year, doc_id).

    Root metadata and ``<year>/attempts/`` history are outside this set. Every
    JSON file directly in a year directory is a live document record and must
    be readable before selection or status counts can proceed.
    """
    records = []
    root = staging_root(data_dir)
    for year_dir in sorted(root.glob("[0-9]" * 4), key=lambda p: p.name):
        for path in sorted(year_dir.glob("*.json")):
            try:
                record = decode_staging_record(path.read_text(encoding="utf-8"))
                if (
                    record["year"] != int(year_dir.name)
                    or record["doc_id"] != path.stem
                ):
                    raise ValueError(
                        "staging record identity does not match its live path"
                    )
            except (OSError, ValueError) as exc:
                raise ValueError(f"unreadable staging record {path}: {exc}") from exc
            records.append((int(year_dir.name), record))
    return records


# --------------------------------------------------------------------------
# stage
# --------------------------------------------------------------------------


def rasterize_page_data_urls(pdf_path: str | Path, dpi: int = RENDER_DPI) -> list[str]:
    """Rasterize every page to a base64 PNG data URL with pdftoppm -r 150 -png."""
    with tempfile.TemporaryDirectory(prefix="glm_stage_render_") as directory:
        prefix = Path(directory) / "page"
        result = subprocess.run(
            [
                "pdftoppm",
                "-r",
                str(dpi),
                "-png",
                str(pdf_path),
                str(prefix),
            ],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "pdftoppm failed: " + (result.stderr.strip() or f"exit {result.returncode}")
            )
        pages = []
        for png in Path(directory).glob("page-*.png"):
            suffix = png.stem.rsplit("-", 1)[-1]
            pages.append((int(suffix), png))
        pages.sort()
        if not pages:
            raise RuntimeError("pdftoppm produced no page images")
        return [
            "data:image/png;base64,"
            + base64.b64encode(png.read_bytes()).decode("ascii")
            for _, png in pages
        ]


def read_document(
    pdf_path: str | Path,
    config: VisionBConfig,
    *,
    read_fn=None,
    page_count: int | None = None,
    max_retries: int = MAX_READ_RETRIES,
    backoff_seconds: float = BACKOFF_BASE_SECONDS,
    sleep_fn=None,
    jitter_fn=None,
) -> str:
    """Render pages once and read the whole document with retries.

    Uses the shared PROMPT via ``read_document_with_vision_b`` (never
    forked). Transient engine failures (``TransientVisionBError``: 5xx,
    timeout/transport, malformed envelope) are
    retried up to ``max_retries`` times with jittered exponential backoff,
    reusing the SAME rendered page images. Google's rate-shaped 429s use a
    60–90s jittered delay for Google-host 429/503 responses; other transient
    failures keep the shorter backoff.
    Quota errors stop immediately; auth/config/permanent failures are raised
    untouched (no retry — the same request would fail again).
    Truncated completions also stop: repeating the same document and output
    budget spends more inference without addressing the exhausted budget.

    ``read_fn(pdf_path, page_count)`` replaces the render+read pair (tests,
    alternate engines); it gets the same bounded retries.
    """
    sleep_fn = time.sleep if sleep_fn is None else sleep_fn
    jitter_fn = random.uniform if jitter_fn is None else jitter_fn
    renders: list[str] | None = None

    def _attempt() -> str:
        nonlocal renders
        if read_fn is not None:
            pages = (
                page_count
                if page_count is not None
                else pdf_page_count(pdf_path)
            )
            return read_fn(pdf_path, pages)
        if renders is None:
            renders = rasterize_page_data_urls(pdf_path)
        return read_document_with_vision_b(renders, config)

    for attempt in range(max_retries + 1):
        try:
            return _attempt()
        except TruncatedCompletion:
            raise
        except TransientVisionBError as exc:
            if attempt >= max_retries:
                raise
            if isinstance(
                exc,
                (GoogleVisionBRateLimitError, GoogleVisionBServiceUnavailableError),
            ):
                delay = GOOGLE_RETRY_MIN_SECONDS + jitter_fn(
                    0.0,
                    GOOGLE_RETRY_MAX_SECONDS - GOOGLE_RETRY_MIN_SECONDS,
                )
                sleep_fn(
                    min(
                        max(delay, GOOGLE_RETRY_MIN_SECONDS),
                        GOOGLE_RETRY_MAX_SECONDS,
                    )
                )
            else:
                sleep_fn(backoff_seconds * (2 ** attempt) + jitter_fn(0.0, 1.0))
    raise RuntimeError("unreachable")  # pragma: no cover


def build_staging_record(
    doc_id: str,
    year: int,
    pdf_path: str | Path,
    config: VisionBConfig | None,
    *,
    read_fn=None,
    artifact_identity: dict | None = None,
    data_dir: str | Path | None = None,
) -> StagingRecord:
    """Read one document and build its staging record. Never raises.

    Artifact bytes are snapshotted once so ``pdf_sha256``, page count, and
    rendering refer to the same input. ``render_dpi`` and per-row page
    attribution are recorded at stage time; ``raw_output`` is retained even
    for error records.

    Parse/validation failures become ``parse_status: "error"`` records with
    ``error_kind`` carrying the classified failure (quota/auth/config/
    truncated/transient/permanent/parse) so the batch loop can distinguish
    a per-doc defect from a batch-wide stop. The W3 correction to finding 6
    stands: historical "not configured" records were real config-missing
    (``model: null``) — an unconfigured endpoint is an error record, never
    a silent skip.
    """
    from analyzer.ocr.contracts import ExtractionLane
    from analyzer.ocr.workers import _extraction_recipe

    record: StagingRecord = {
        "doc_id": str(doc_id),
        "year": int(year),
        "pdf_sha256": None,
        "model": getattr(config, "model", None),
        "prompt_sha256": PROMPT_SHA256,
        "parser_version": GLM_PARSER_VERSION,
        "parsed_at_utc": utc_now_iso(),
        "render_dpi": RENDER_DPI,
        "pages": None,
        "member": None,
        "rows": [],
        "staged_rows_sha256": None,
        "row_pages": [],
        "raw_output": None,
        "parse_status": "error",
        "error": None,
        "error_kind": None,
        "audit": None,
        "extraction_recipe": _extraction_recipe(ExtractionLane.GLM, model=getattr(config, "model", None)),
        "output_schema_version": None,
        "legacy_limited": None,
    }
    raw_output = None
    try:
        # One artifact snapshot feeds sha256, page count, and the render.
        ocr = _ocr_ingestion()

        if artifact_identity is not None and "pdf_bytes" in artifact_identity:
            pdf_bytes = artifact_identity["pdf_bytes"]
        else:
            pdf_bytes = ocr.read_work_artifact(data_dir if data_dir is not None else Path(pdf_path).parent, pdf_path)
        record["pdf_sha256"] = hashlib.sha256(pdf_bytes).hexdigest()
        if artifact_identity is not None:
            if record["pdf_sha256"] != artifact_identity["artifact_sha256"]:
                raise RuntimeError("artifact changed after manifest selection")
            record["archive_year"] = artifact_identity["archive_year"]
            record["ingestion_generation"] = artifact_identity["ingestion_generation"]
        with tempfile.TemporaryDirectory(prefix="glm_stage_snapshot_") as snapshot_dir:
            snapshot = Path(snapshot_dir) / f"{Path(pdf_path).stem}.pdf"
            snapshot.write_bytes(pdf_bytes)
            page_count = pdf_page_count(snapshot)
            record["pages"] = page_count
            if config is None and read_fn is None:
                raise RuntimeError("GLM vision endpoint is not configured")
            raw_output = read_document(
                snapshot, config, read_fn=read_fn, page_count=page_count
            )
            parsed = parse_gemini_output(raw_output, expected_page_count=page_count)
        record.update(
            member=parsed.member,
            rows=deepcopy(parsed.transactions) if not parsed.legacy_limited else [
                [
                    tx["asset"],
                    tx["type"],
                    tx["date"],
                    tx["notif_date"],
                    tx["amount_letter"],
                ]
                for tx in parsed.transactions
            ],
            row_pages=[tx.get("page_number") for tx in parsed.transactions],
            output_schema_version=parsed.output_schema_version,
            legacy_limited=parsed.legacy_limited,
            raw_output=raw_output,
            parse_status="success" if parsed.transactions else "no_txs",
            error=None,
            error_kind=None,
        )
    except Exception as exc:  # one bad doc must never kill the batch
        record["parse_status"] = "error"
        record["error"] = str(exc) or type(exc).__name__
        record["error_kind"] = classify_visionb_error(exc)
        if raw_output is not None:
            # The response text exists but failed the schema/transport gate:
            # retain it. Invalid responses are evidence, not noise.
            record["raw_output"] = raw_output
    record["staged_rows_sha256"] = staged_rows_sha256(record["rows"])
    return record


@contextmanager
def _metadata_connection(db_path, conn=None):
    """Borrow the owner, otherwise pin the published read path for this scope."""
    if conn is not None:
        yield conn
        return
    import duckdb
    from analyzer.persistence.ownership import resolve_read_path

    path = resolve_read_path(db_path)
    with duckdb.connect(str(path), read_only=True) if path.exists() else nullcontext(None) as owned:
        yield owned


def canonical_parsed_doc_ids(db_path: str | Path) -> set[str]:
    """Doc ids with ANY successful/no_txs canonical parse run (best effort)."""
    with _metadata_connection(db_path) as conn:
        if conn is None:
            return set()
        rows = conn.execute(
            """
            SELECT DISTINCT CAST(doc_id AS VARCHAR)
            FROM pdf_parse_runs
            WHERE status IN ('success', 'no_txs')
            """
        ).fetchall()
    return {row[0] for row in rows}


def canonical_terminal_artifacts(db_path: str | Path) -> set[tuple[str, str, str]]:
    """Current acquired PTR identities passing the existing terminal contract."""
    from analyzer.persistence.database import Database

    db = Database(db_path, read_only=True)
    try:
        complete = set()
        years = db.conn.execute("SELECT DISTINCT archive_year FROM house_archive_generations").fetchall()
        for (year,) in years:
            generation = db.get_latest_house_generation(year)
            unresolved = set(db.get_unresolved_house_doc_ids(year, generation))
            rows = db.conn.execute(
                """
                SELECT a.doc_id, a.artifact_sha256, a.generation_id
                FROM house_pdf_artifacts a
                JOIN house_generation_metadata m
                  USING (archive_year, generation_id, doc_id)
                WHERE a.archive_year = ? AND a.generation_id = ?
                  AND m.filing_type = 'P' AND a.artifact_sha256 IS NOT NULL
                """, [year, generation],
            ).fetchall()
            complete.update(tuple(row) for row in rows if row[0] not in unresolved)
        return complete
    finally:
        db.close()


def manifest_artifact(request: ArtifactRequest, data_dir: str | Path, db_path: str | Path | None = None, *, conn=None):
    """Return a verified byte snapshot and identity; path is naming only.

    Consumers use identity['pdf_bytes']/['artifact_sha256'], never reopen the
    returned display path after verification.
    """
    ocr = _ocr_ingestion()

    if not isinstance(data_dir, ocr.ApprovedDataRoot):
        with ocr.approved_data_root(data_dir) as root:
            return manifest_artifact(request, root, db_path, conn=conn)

    path = Path(db_path or default_db_path(data_dir))
    with _metadata_connection(path, conn) as metadata:
        return ocr.local_work_artifact(metadata, data_dir, request.resolver_fields())


def select_candidates(
    year: int,
    limit: int,
    data_dir: str | Path = "data",
    *,
    check_canonical: bool = False,
    db_path: str | Path | None = None,
) -> list[str]:
    """PDFs in data/<year>/pdfs with no staging record yet (sorted).

    Explicit manual-mode selection (``stage --year``). Manifest mode is
    preferred: this directory scan includes
    text-born docs and cannot see canonical dispositions (finding 8).
    """
    root = staging_root(data_dir)
    already_staged = {
        path.stem for path in (root / str(year)).glob("*.json")
    } if (root / str(year)).exists() else set()
    skip = set(already_staged)
    if check_canonical:
        skip |= canonical_parsed_doc_ids(db_path or default_db_path(data_dir))
    pdfs_dir = Path(data_dir) / str(year) / "pdfs"
    candidates = [
        pdf.stem for pdf in sorted(pdfs_dir.glob("*.pdf")) if pdf.stem not in skip
    ]
    return candidates[: max(limit, 0)]


def load_work_manifest_items(path: str | Path) -> tuple[list[dict], str | None]:
    """(items, error) from an ``ocr_zero_rows --export-work-manifest`` file.

    Fail-closed: an absent, unreadable, malformed, or foreign-schema
    manifest is an error, never an empty queue (draining nothing must be a
    loud operator decision, not a silent no-op).
    """
    manifest_path = Path(path)
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [], f"unreadable work manifest {manifest_path}: {exc}"
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == WORK_MANIFEST_SCHEMA
        and isinstance(payload.get("items"), list)
    ):
        return [], (
            f"{manifest_path} is not a {WORK_MANIFEST_SCHEMA} work manifest "
            "(regenerate it: ocr_zero_rows.py --export-work-manifest)"
        )
    for index, item in enumerate(payload["items"]):
        if not isinstance(item, dict) or "doc_id" not in item or "year" not in item:
            return [], f"{manifest_path}: malformed manifest item at index {index}"
    return payload["items"], None


def manifest_years(items: list[dict]) -> tuple[list[int], str | None]:
    """Distinct backlog years from the authoritative manifest, newest first."""
    years = set()
    for index, item in enumerate(items):
        year = item.get("year") if isinstance(item, dict) else None
        if (
            not isinstance(year, int)
            or isinstance(year, bool)
            or not 1000 <= year <= 9999
        ):
            return [], f"malformed manifest year at item {index}: {year!r}"
        years.add(year)
    return sorted(years, reverse=True), None


def select_candidates_from_manifest(
    items: list[dict],
    year: int,
    limit: int,
    data_dir: str | Path = "data",
    *,
    check_canonical: bool = False,
    db_path: str | Path | None = None,
    resolved_artifacts: dict | None = None,
    config: VisionBConfig | None = None,
    conn=None,
) -> tuple[list[str], list[str]]:
    """Authoritative-queue candidate selection (finding 8).

    The manifest IS the unresolved queue; PDF directories are not scanned,
    so text-born docs cannot leak into the pixel pipeline. Returns
    ``(doc_ids, notes)``: entries for other years are ignored; an entry
    without a local PDF is skipped WITH A NOTE (the artifact vanished after
    export — never silently); an entry whose live staging record is
    compatible success/no_txs is skipped to avoid repeating a paid read; an
    entry whose live record is an
    ERROR record IS retried — the authoritative queue still lists the doc
    as unresolved, and the re-stage archives the failed attempt as
    versioned evidence instead of overwriting it. Canonical skips require the
    current artifact/generation's verified terminal disposition, not a historic
    doc-ID success. Old filing-year groups resolve through House archive
    metadata and recorded acquisitions; explicit hash/generation mismatches
    are refused, never replaced with another same-ID artifact.
    """
    ocr = _ocr_ingestion()

    if not isinstance(data_dir, ocr.ApprovedDataRoot):
        with ocr.approved_data_root(data_dir) as root:
            return select_candidates_from_manifest(items, year, limit, root,
                check_canonical=check_canonical, db_path=db_path,
                resolved_artifacts=resolved_artifacts, config=config, conn=conn)

    # A frozen old manifest may stage under filing year, then a new export
    # groups the same artifact under archive year. Reuse that reading, not a
    # second staging/canonical identity for the same document and bytes.
    from analyzer.ocr.contracts import ExtractionLane
    from analyzer.ocr.workers import _extraction_recipe

    recipe = _extraction_recipe(ExtractionLane.GLM, model=getattr(config, "model", None))
    staged: dict[str, list[tuple[int, dict]]] = {}
    for group_year, record in iter_staging_records(data_dir):
        if isinstance(record, dict) and record.get("doc_id") and record.get("parse_status") in ("success", "no_txs"):
            staged.setdefault(str(record["doc_id"]), []).append((group_year, record))
    canonical = canonical_terminal_artifacts(db_path or default_db_path(data_dir)) if check_canonical else set()
    candidates: list[str] = []
    notes: list[str] = []
    seen: set[str] = set()
    path = Path(db_path or default_db_path(data_dir))
    with _metadata_connection(path, conn) as conn:
        for item in items:
            try:
                item_year = int(item["year"])
            except (KeyError, TypeError, ValueError):
                continue
            if item_year != int(year):
                continue
            doc_id = str(item["doc_id"])
            if doc_id in seen:
                continue
            seen.add(doc_id)
            try:
                request = ArtifactRequest.from_manifest(item)
                pdf_path, identity = ocr.local_work_artifact(conn, data_dir, request.resolver_fields())
            except (OSError, RuntimeError) as exc:
                notes.append(f"[{doc_id}] artifact binding refused ({exc}); skipped")
                continue
            if identity["artifact_sha256"] is None:
                notes.append(f"[{doc_id}] manifest entry has no local PDF ({pdf_path}); skipped")
                continue
            if (doc_id, identity["artifact_sha256"], identity["ingestion_generation"]) in canonical:
                continue
            records = staged.get(doc_id, [])
            if any(
                identity["ingestion_generation"] is not None
                and record.get("pdf_sha256") == identity["artifact_sha256"]
                and record.get("archive_year", group_year) == identity["archive_year"]
                and record.get("ingestion_generation") == identity["ingestion_generation"]
                and record.get("extraction_recipe") == recipe
                for group_year, record in records
            ):
                continue
            if records and (identity["ingestion_generation"] is None or not all(
                record.get("pdf_sha256") == identity["artifact_sha256"]
                and record.get("archive_year", group_year) == identity["archive_year"]
                and record.get("ingestion_generation") == identity["ingestion_generation"]
                for group_year, record in records
            )):
                notes.append(f"[{doc_id}] artifact binding refused (staged identity is incompatible; evidence reconciliation required); skipped")
                continue
            candidates.append(doc_id)
            if resolved_artifacts is not None and len(candidates) <= max(limit, 0):
                resolved_artifacts[doc_id] = (pdf_path, identity)
    return candidates[: max(limit, 0)], notes


def stage_batch(
    year: int,
    limit: int,
    *,
    data_dir: str | Path = "data",
    check_canonical: bool = False,
    db_path: str | Path | None = None,
    config: VisionBConfig | None = None,
    read_fn=None,
    cooldown: float = 0.0,
    workers: int = 1,
    manifest: list[dict] | None = None,
    dry_run: bool = False,
) -> dict:
    """Stage up to ``limit`` docs for ``year``. Never raises for endpoint states.

    Batch-wide stops: non-Google quota exhaustion, five consecutive Google
    rate-shaped 429 docs, or five consecutive Google 503 docs (``quota_stop``,
    clean, exit 0 — the current doc stays unstaged), and auth/config defects
    (``fatal_stop``, alerted — every remaining doc would fail the same way).
    The 429 and 503 streaks are separate; successes reset both, and any
    non-503 doc resets only the 503 streak.

    ``workers`` reads docs concurrently (the GLM call is I/O-bound, so
    threads overlap network latency); a batch-wide stop halts new
    submissions and lets in-flight docs finish. Per-document publication is
    serialized after inference, so the vision calls remain concurrent.

    Concurrency caps (finding 11): ``workers`` above MAX_WORKERS (2) raises
    ValueError — the Z.AI subscription allows two concurrent vision
    streams, and an operator override above that is a quota-budget
    violation, not a tuning knob. A per-document publication
    lock also protects direct invocations and serializes archive-plus-live
    replacement without holding a lock during inference.

    ``manifest`` (``ocr_zero_rows.export_work_manifest`` items) replaces
    the PDF-directory scan with the authoritative unresolved selection
    (finding 8): see ``select_candidates_from_manifest``. A doc whose live
    record is an error record is re-staged; the superseded record is
    archived (``archive_current_attempt``) before the new one is written.
    """
    ocr = _ocr_ingestion()

    if not isinstance(data_dir, ocr.ApprovedDataRoot):
        with ocr.approved_data_root(data_dir) as root:
            return stage_batch(year, limit, data_dir=root, check_canonical=check_canonical,
                db_path=db_path, config=config, read_fn=read_fn, cooldown=cooldown,
                workers=workers, manifest=manifest, dry_run=dry_run)
    if not 1 <= int(workers) <= MAX_WORKERS:
        raise ValueError(
            f"workers={workers} refused: the Z.AI subscription allows "
            f"{MAX_WORKERS} concurrent vision streams; values above "
            f"{MAX_WORKERS} violate the quota budget and are not accepted"
        )
    resolved_artifacts = {}
    if config is None and read_fn is None and not dry_run:
        config = VisionBConfig.from_env()
    if manifest is None:
        candidates = select_candidates(
            year, limit, data_dir, check_canonical=check_canonical, db_path=db_path
        )
        notes = []
    else:
        candidates, notes = select_candidates_from_manifest(
            manifest,
            year,
            limit,
            data_dir,
            check_canonical=check_canonical,
            db_path=db_path,
            resolved_artifacts=resolved_artifacts,
            config=config,
        )
    for note in notes:
        print(f"  {note}", flush=True)
    missing_pdfs = sum("manifest entry has no local PDF" in note for note in notes)
    blocked_artifacts = len(notes) - missing_pdfs
    pdfs_dir = Path(data_dir) / str(year) / "pdfs"
    has_year_items = any(str(item.get("year")) == str(year) for item in manifest or [])
    missing_dirs = int(not pdfs_dir.is_dir() and (not has_year_items or missing_pdfs > 0))
    if missing_dirs:
        print(
            f"SKIP: missing PDF directory {pdfs_dir}; "
            f"year {year} selection is not an empty-success (missing_dirs=1)",
            flush=True,
        )
    if dry_run:
        print(
            f"DRY RUN year={year}: manifest_candidates={len(candidates)} "
            f"missing_pdfs={missing_pdfs} missing_dirs={missing_dirs} "
            f"blocked_artifacts={blocked_artifacts}",
            flush=True,
        )
        return {
            "year": year,
            "candidates": len(candidates),
            "staged": 0,
            "errors": 0,
            "quota_stop": False,
            "google_quota_dead": False,
            "google_endpoint_saturated": False,
            "fatal_stop": False,
            "remaining": 0,
            "missing_pdfs": missing_pdfs,
            "missing_dirs": missing_dirs,
            "blocked_artifacts": blocked_artifacts,
            "dry_run": True,
        }
    if config is None and read_fn is None:
        config = VisionBConfig.from_env()
        if config is None:
            raise RuntimeError(
                "GLM vision endpoint is not configured: set VISION_B_BASE_URL, "
                "VISION_B_MODEL (and VISION_B_API_KEY / VISION_B_TIMEOUT)"
            )
    staged = errors = 0
    quota_stop = False
    google_quota_dead = False
    google_endpoint_saturated = False
    fatal_stop = False
    remaining = 0
    consecutive_google_429s = 0
    consecutive_google_503s = 0
    batch_state_lock = threading.Lock()
    stop = threading.Event()

    def _stage_one(doc_id: str) -> str:
        nonlocal consecutive_google_429s, consecutive_google_503s
        nonlocal google_quota_dead, google_endpoint_saturated
        if stop.is_set():
            return "skipped"
        pdf_path = default_pdf_path(data_dir, year, doc_id)
        identity = None
        if manifest is not None:
            # Selection's owner already resolved metadata and snapshotted bytes.
            # Worker threads never reopen the canonical database per document.
            pdf_path, identity = resolved_artifacts[doc_id]
        record = build_staging_record(
            doc_id,
            year,
            pdf_path,
            config,
            read_fn=read_fn,
            artifact_identity=identity,
            data_dir=data_dir,
        )
        error = record.get("error") or ""
        google_rate_limited = bool(
            config is not None
            and is_google_api_host(config.base_url)
            and record.get("error_kind") == "transient"
            and "google rate limit transient (http 429)" in error.lower()
        )
        google_service_unavailable = bool(
            config is not None
            and is_google_api_host(config.base_url)
            and record.get("error_kind") == "transient"
            and "google endpoint unavailable transient (http 503)" in error.lower()
        )
        if record["parse_status"] == "error" and (
            record.get("error_kind") == "quota"
            or (is_quota_error(error) and not google_rate_limited)
        ):
            # Quota exhaustion: not a doc defect. Write nothing, stop the
            # batch cleanly; the doc stays unstaged for the next run.
            return "quota"
        if record["parse_status"] == "error" and record.get("error_kind") in (
            "auth",
            "config",
        ):
            # Credentials/configuration are batch-wide defects: alert loudly
            # and stop. Write nothing — the operator must fix the setup.
            print(
                f"ALERT: GLM endpoint {record.get('error_kind')} defect: "
                f"{error}; fix the configuration and re-run",
                flush=True,
            )
            return "fatal"
        with batch_state_lock:
            if stop.is_set():
                return "skipped"
            if google_rate_limited:
                consecutive_google_503s = 0
                consecutive_google_429s += 1
                if consecutive_google_429s >= GOOGLE_429_CONSECUTIVE_STOP_THRESHOLD:
                    # Five consecutive 429 docs exceed a short burst; stop
                    # before daily-quota errors can fill the manifest.
                    google_quota_dead = True
                    stop.set()
                    return "google_quota_dead"
            elif google_service_unavailable:
                consecutive_google_503s += 1
                if consecutive_google_503s >= GOOGLE_503_CONSECUTIVE_STOP_THRESHOLD:
                    google_endpoint_saturated = True
                    stop.set()
                    return "google_endpoint_saturated"
            elif record["parse_status"] in ("success", "no_txs"):
                consecutive_google_429s = 0
                consecutive_google_503s = 0
            else:
                consecutive_google_503s = 0
        _, archived = publish_staging_record(data_dir, record)
        if archived is not None:
            print(
                f"  [{doc_id}] prior staging record archived: "
                f"attempts/{archived.name}",
                flush=True,
            )
        if record["parse_status"] == "error":
            print(f"  [{doc_id}] ERROR: {error}", flush=True)
            return "error"
        print(
            f"  [{doc_id}] {record['parse_status']} rows={len(record['rows'])}",
            flush=True,
        )
        return "staged"

    if workers <= 1:
        for index, doc_id in enumerate(candidates):
            if cooldown and index:
                time.sleep(cooldown)
            outcome = _stage_one(doc_id)
            if outcome in (
                "quota",
                "google_quota_dead",
                "google_endpoint_saturated",
            ):
                quota_stop = True
                remaining = len(candidates) - index
                break
            if outcome == "fatal":
                fatal_stop = True
                remaining = len(candidates) - index
                break
            if outcome == "error":
                errors += 1
            elif outcome == "staged":
                staged += 1
        return {
            "year": year,
            "candidates": len(candidates),
            "staged": staged,
            "errors": errors,
            "quota_stop": quota_stop,
            "google_quota_dead": google_quota_dead,
            "google_endpoint_saturated": google_endpoint_saturated,
            "fatal_stop": fatal_stop,
            "remaining": remaining,
            "missing_pdfs": missing_pdfs,
            "missing_dirs": missing_dirs,
            "blocked_artifacts": blocked_artifacts,
        }

    from concurrent.futures import (
        FIRST_COMPLETED,
        ThreadPoolExecutor,
        wait as futures_wait,
    )

    lock = threading.Lock()
    processed = 0

    def _worker(doc_id: str, index: int) -> str:
        if stop.is_set():
            return "skipped"
        if cooldown and index:
            time.sleep(cooldown)
        outcome = _stage_one(doc_id)
        if outcome in (
            "quota",
            "google_quota_dead",
            "google_endpoint_saturated",
            "fatal",
        ):
            stop.set()
        return outcome

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_worker, doc_id, index): index
            for index, doc_id in enumerate(candidates)
        }
        pending = set(futures)
        while pending:
            done, pending = futures_wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                index = futures[fut]
                try:
                    outcome = fut.result()
                except Exception as exc:  # a worker crash must not kill the batch
                    outcome = "error"
                    print(f"  worker crash at index {index}: {exc}", flush=True)
                with lock:
                    processed += 1
                    if outcome == "error":
                        errors += 1
                    elif outcome == "staged":
                        staged += 1
                if outcome in (
                    "quota",
                    "google_quota_dead",
                    "google_endpoint_saturated",
                    "fatal",
                ):
                    with lock:
                        remaining = len(candidates) - processed
                        if outcome in (
                            "quota",
                            "google_quota_dead",
                            "google_endpoint_saturated",
                        ):
                            quota_stop = True
                            if outcome == "google_quota_dead":
                                google_quota_dead = True
                            if outcome == "google_endpoint_saturated":
                                google_endpoint_saturated = True
                        else:
                            fatal_stop = True
                    for other in pending:
                        other.cancel()
                    pending = {f for f in pending if not f.cancelled()}
        if quota_stop or fatal_stop:
            with lock:
                remaining = max(remaining, len(candidates) - processed)
    return {
        "year": year,
        "candidates": len(candidates),
        "staged": staged,
        "errors": errors,
        "quota_stop": quota_stop,
        "google_quota_dead": google_quota_dead,
        "google_endpoint_saturated": google_endpoint_saturated,
        "fatal_stop": fatal_stop,
        "remaining": remaining,
        "missing_pdfs": missing_pdfs,
        "missing_dirs": missing_dirs,
        "blocked_artifacts": blocked_artifacts,
    }


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------


def staging_status(data_dir: str | Path = "data") -> list[dict]:
    """Per-year staged / success / no_txs / error counts. No DB access."""
    years: dict[int, dict] = {}
    for year, record in iter_staging_records(data_dir):
        row = years.setdefault(
            year, {"year": year, "staged": 0, "success": 0, "no_txs": 0, "errors": 0}
        )
        row["staged"] += 1
        status = "errors" if record["parse_status"] == "error" else record["parse_status"]
        row[status] += 1
    return [years[year] for year in sorted(years)]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glm_stage.py",
        description="Stage GLM OCR readings or inspect staged records.",
    )
    parser.add_argument("--data-dir", default="data", help="data directory (default: data)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_stage = subparsers.add_parser("stage", help="GLM-read selected PDFs into staging records")
    p_stage.add_argument("--year", type=int, required=True)
    p_stage.add_argument("--limit", type=int, default=25, help="max docs this batch")
    p_stage.add_argument(
        "--from-manifest", default=None, metavar="PATH",
        help="drain the unresolved-work manifest instead of scanning the PDF directory",
    )
    p_stage.add_argument(
        "--check-canonical", action="store_true",
        help="also skip docs with a successful canonical parse run",
    )
    p_stage.add_argument("--dry-run", action="store_true",
                        help="show selection and skip counts without GLM calls")
    p_stage.add_argument("--cooldown", type=float, default=CLI_COOLDOWN,
                         help="seconds between docs")
    p_stage.add_argument("--workers", type=int, default=MAX_WORKERS,
                         help=f"concurrent vision reads (maximum {MAX_WORKERS})")
    subparsers.add_parser("status", help="per-year staged/success/no_txs/error counts")

    args = parser.parse_args(argv)
    data_dir = args.data_dir
    if args.command == "stage":
        manifest_items = None
        if args.from_manifest:
            manifest_items, manifest_error = load_work_manifest_items(args.from_manifest)
            if manifest_error:
                print(f"ERROR: {manifest_error}", file=sys.stderr)
                return 2
        try:
            result = stage_batch(
                args.year, args.limit, data_dir=data_dir,
                check_canonical=args.check_canonical, cooldown=args.cooldown,
                workers=args.workers, manifest=manifest_items, dry_run=args.dry_run,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(
            f"\n=== {'STAGE DRY RUN' if result.get('dry_run') else 'STAGE DONE'} "
            f"year={result['year']} candidates={result['candidates']} "
            f"staged={result['staged']} errors={result['errors']} "
            f"missing_pdfs={result.get('missing_pdfs', 0)} "
            f"missing_dirs={result.get('missing_dirs', 0)} "
            f"blocked_artifacts={result.get('blocked_artifacts', 0)} ==="
        )
        if result.get("missing_dirs") or result.get("blocked_artifacts"):
            return 2
        if result["quota_stop"]:
            if result.get("google_endpoint_saturated"):
                print(
                    "google endpoint saturated — stopping cleanly; error records "
                    f"remain for the next explicit run. Remaining unstaged candidates: "
                    f"{result['remaining']}"
                )
            elif result.get("google_quota_dead"):
                print(
                    "Google quota dead for the session; stopping batch cleanly. "
                    f"Remaining unstaged candidates: {result['remaining']}"
                )
            else:
                print(f"Quota exhausted; stopping batch cleanly. Remaining unstaged candidates: {result['remaining']}")
        if result.get("fatal_stop"):
            print(
                "ALERT: auth/config defect stopped the batch; fix the GLM "
                f"endpoint configuration. Remaining candidates: {result['remaining']}"
            )
            return 1
        return 0

    rows = staging_status(data_dir)
    print(f"{'year':>6}  {'staged':>6}  {'success':>7}  {'no_txs':>6}  {'errors':>6}")
    for row in rows:
        print(
            f"{row['year']:>6}  {row['staged']:>6}  {row['success']:>7}  "
            f"{row['no_txs']:>6}  {row['errors']:>6}"
        )
    if not rows:
        print("(no staging records)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
