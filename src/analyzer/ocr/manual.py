"""Parent-writer intake for one artifact-bound, single-reader schema-4 result."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from analyzer.ocr.contracts import (
    ExtractionLane,
    ExtractionOutcome,
    ResultBundle,
    WorkEnvelope,
)

# The original v1 hash included this value. It is part of immutable reading
# identity, not the version of the admission rules used to replay that reading.
_V1_IDENTITY_NORMALIZATION = "house-ocr-normalization-v6"


def manual_extraction_recipe(model: str, reader_id: str, prompt_sha256: str) -> str:
    """Stable result identity; this labels a manual read, not a provider lane."""
    for name, value in (("model", model), ("reader_id", reader_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be nonempty")
    if not isinstance(prompt_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", prompt_sha256
    ):
        raise ValueError("prompt_sha256 must be a lowercase SHA-256 digest")
    material = json.dumps(
        {
            "contract": "manual-schema4-v1",
            "model": model,
            "normalization_recipe": _V1_IDENTITY_NORMALIZATION,
            "reader_id": reader_id,
            "prompt_sha256": prompt_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    # Keep the actual model visible in parser_version: current canonical-source
    # projection identifies generic OCR rows from parser/model provenance.
    return f"bound-extraction-v1:manual:{model}:" + hashlib.sha256(material).hexdigest()


def prepare_manual_result(
    work: WorkEnvelope,
    raw_output: str,
    *,
    model: str,
    reader_id: str,
    prompt_sha256: str,
    source_artifact_sha256: str,
) -> ResultBundle:
    """Bind a human/Luna transcript to the parent's work and parse schema 4 only.

    ``source_artifact_sha256`` is the hash of the exact frozen input delivered
    to the reader. The coordinator checks that binding again against current
    source metadata before any canonical write.
    """
    if work.lane is not ExtractionLane.MANUAL:
        raise ValueError("manual result requires the manual lane")
    recipe = manual_extraction_recipe(model, reader_id, prompt_sha256)
    if work.extraction_recipe != recipe:
        raise ValueError("manual work recipe does not match model, reader and prompt")
    if source_artifact_sha256 != work.artifact_sha256:
        raise ValueError("reader input artifact hash does not match the bound work")
    if not isinstance(raw_output, str) or not raw_output.strip():
        raise ValueError("manual transcript must be nonempty schema-4 text")
    parsed = _parse_manual_output(work, raw_output)
    detail = (
        None
        if parsed.transactions
        else "manual model reported no transactions; absence is unverified"
    )
    result = ResultBundle(
        work=work,
        outcome=ExtractionOutcome.CANDIDATE,
        rows=parsed.transactions,
        raw_response=raw_output,
        detail=detail,
        evidence={
            "artifact_verified": True,
            "artifact_sha256": source_artifact_sha256,
            "member": parsed.member,
            "page_count": work.page_count,
            "page_outcomes": _page_outcomes(work, parsed),
            "output_schema_version": 4,
            "legacy_limited": False,
            "model": model,
            "reader_id": reader_id,
            "prompt_sha256": prompt_sha256,
            "transcript_sha256": hashlib.sha256(raw_output.encode("utf-8")).hexdigest(),
        },
    )
    validate_manual_result(result)
    return result


def _parse_manual_output(work: WorkEnvelope, raw_output: str):
    from analyzer.ocr.common import parse_gemini_output

    parsed = parse_gemini_output(raw_output, expected_page_count=work.page_count)
    if parsed.output_schema_version != 4 or parsed.legacy_limited:
        raise ValueError("manual intake accepts schema 4 only")
    return parsed


def _page_outcomes(work: WorkEnvelope, parsed) -> list[dict]:
    rows_on_page = {row["page_number"] for row in parsed.transactions}
    return [
        {
            "page_number": page,
            "outcome": "transactions" if page in rows_on_page else "unknown",
            "basis": "manual_model_rows"
            if page in rows_on_page
            else "manual_no_transactions_unverified",
        }
        for page in range(1, work.page_count + 1)
    ]


def validate_manual_result(result: ResultBundle) -> None:
    """Fail closed on manual provenance, schema, rows or page-evidence drift."""
    work = result.work
    evidence = result.evidence
    if work.lane is not ExtractionLane.MANUAL:
        raise ValueError("manual result requires the manual lane")
    model, reader_id = evidence.get("model"), evidence.get("reader_id")
    prompt_sha256 = evidence.get("prompt_sha256")
    if work.extraction_recipe != manual_extraction_recipe(
        model, reader_id, prompt_sha256
    ):
        raise ValueError("manual evidence does not match its bound model/reader/prompt")
    if (
        evidence.get("artifact_verified") is not True
        or evidence.get("artifact_sha256") != work.artifact_sha256
        or evidence.get("page_count") != work.page_count
    ):
        raise ValueError("manual evidence is not bound to the current work")
    if result.outcome is not ExtractionOutcome.CANDIDATE or not result.raw_response:
        raise ValueError("manual result must retain a candidate schema-4 transcript")
    if not result.rows and evidence.get("absence_verified") is True:
        raise ValueError("a model no-transactions claim cannot verify document absence")
    if not result.rows and "absence is unverified" not in (result.detail or ""):
        raise ValueError("manual empty result lacks its unverified-absence reason")
    if (
        evidence.get("transcript_sha256")
        != hashlib.sha256(result.raw_response.encode("utf-8")).hexdigest()
    ):
        raise ValueError("manual transcript hash mismatch")
    parsed = _parse_manual_output(work, result.raw_response)
    if (
        parsed.transactions != result.rows
        or parsed.member != evidence.get("member")
        or evidence.get("output_schema_version") != 4
        or evidence.get("legacy_limited") is not False
        or evidence.get("page_outcomes") != _page_outcomes(work, parsed)
    ):
        raise ValueError("manual result rows/page evidence do not match schema-4 text")


def ingest_manual_result(
    db,
    data_dir: str | Path,
    work: WorkEnvelope,
    result: ResultBundle,
) -> tuple[str, Path]:
    """Persist and admit a saved manual result using the parent-owned connection.

    Does not construct a Database, acquire another writer lock, call a model,
    or publish a snapshot. Re-submitting the exact saved result is idempotent;
    another manual task for the same filing/artifact is refused.
    """
    from analyzer.ocr.coordinator import (
        _current_binding,
        _ingest,
        _stored_result_blocker,
    )
    from analyzer.ocr.workers import _publish, load_result

    if result.work != work or work.lane is not ExtractionLane.MANUAL:
        raise ValueError("manual result does not match its bound work")
    validate_manual_result(result)
    if not _current_binding(db, work):
        raise ValueError("manual result artifact/generation is no longer current")

    stored_work = db.conn.execute(
        "SELECT envelope, lane, attempt_id, status FROM extraction_work WHERE task_id = ?",
        [work.task_id],
    ).fetchone()
    if (
        stored_work is None
        or stored_work[1] != ExtractionLane.MANUAL.value
        or stored_work[2] != work.attempt_id
        or json.loads(stored_work[0]) != work.to_dict()
    ):
        raise ValueError("manual work is not the parent's active bound attempt")
    if (
        db.conn.execute(
            "SELECT 1 FROM extraction_attempts WHERE task_id = ? AND attempt_id = ?",
            [work.task_id, work.attempt_id],
        ).fetchone()
        is None
    ):
        raise ValueError("manual work attempt was not registered by the parent")

    manual_work = db.conn.execute(
        """SELECT task_id, envelope FROM extraction_work
           WHERE lane = 'manual'
             AND json_extract_string(envelope, '$.doc_id') = ?
             AND json_extract_string(envelope, '$.archive_year') = ?
             AND json_extract_string(envelope, '$.generation_id') = ?
             AND json_extract_string(envelope, '$.artifact_sha256') = ?""",
        [work.doc_id, str(work.archive_year), work.generation_id, work.artifact_sha256],
    ).fetchall()
    if any(task_id != work.task_id for task_id, _ in manual_work):
        raise ValueError("a manual read is already assigned for this filing/artifact")

    saved = db.conn.execute(
        """SELECT result_id, path FROM extraction_results
           WHERE task_id = ? ORDER BY received_at, result_id""",
        [work.task_id],
    ).fetchall()
    result_path = None
    for result_id, path in saved:
        prior = load_result(path)
        if (
            prior != result
            or result_id
            != hashlib.sha256(
                json.dumps(
                    result.to_dict(),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
            ).hexdigest()
        ):
            raise ValueError(
                "a different manual reading is already saved for this attempt"
            )
        result_path = Path(path)
    if result_path is None:
        if stored_work[3] != "running":
            raise ValueError(
                "manual work is not running and has no saved idempotent result"
            )
        blocked = _stored_result_blocker(db, work.doc_id)
        if blocked:
            raise ValueError(blocked)
        result_path = Path(_publish(result, str(Path(data_dir) / "pipeline")))

    state = _ingest(db, result, result_path, Path(data_dir), source=None)
    return state, result_path
