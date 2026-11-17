"""Append-only decision receipts for the ``recommend`` serving boundary.

Receipts are integrity-anchored, not offline scorer replays: a content-addressed
``decision_id``, one receipt file per distinct decision, and an append-only
``receipts.log`` hash chain (``prev_line_hash`` links to the previous
line's canonical hash) written with O_APPEND + fsync under an exclusive
``flock`` on ``receipts.log.lock``. An identical rerun is a true no-op; a
genuinely different decision on the same date gets its own receipt file and
ledger line, and is logged as recorded — never swallowed as a conflict.

Residual risk (documented honestly): the process owner can rewrite both
files. The ledger does not provide cryptographic immutability; it forces
any tampering to rewrite detectable chain history — a much louder,
detectable forgery.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import math
import os
import tempfile
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analyzer.price_snapshot import get_git_sha

logger = logging.getLogger(__name__)


class DecisionConflict(ValueError):
    """A different decision claims an already-published receipt identity."""


class LedgerError(ValueError):
    """The receipt ledger is missing, unreadable or its chain is broken."""


LEDGER_NAME = "receipts.log"
GENESIS_HASH = "0" * 64
LEDGER_KEYS = (
    "decision_date",
    "decision_id",
    "manifest_hash",
    "prev_line_hash",
    "published_at",
    "git_sha",
)
SCORER_NAME = "analyzer.member_score.stock_signal"
SCORER_VERSION = "3"  # 2026-11-17: benchmark option (sector ETF default), terminal exits
PARSER_NAME = "analyzer.decision_receipts"
PARSER_VERSION = "1"


def _freeze(value):
    if value is pd.NA:
        return {"$scalar": "NA"}
    if value is pd.NaT:
        return {"$scalar": "NaT"}
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _freeze(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_freeze(v) for v in value]
    if hasattr(value, "item"):
        return _freeze(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"$scalar": str(value)}
    return value


def _json(value):
    return json.dumps(_freeze(value), indent=2, sort_keys=True, allow_nan=False) + "\n"


def _canonical_line(entry):
    return (
        json.dumps(_freeze(entry), sort_keys=True, separators=(",", ":"),
                   allow_nan=False)
        + "\n"
    )


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _line_hash(entry):
    return hashlib.sha256(_canonical_line(entry).encode()).hexdigest()


def _frame(frame):
    return _freeze({"columns": list(frame.columns), "rows": frame.values.tolist()})


# --------------------------------------------------------------------------
# Append-only receipt ledger (the anchor outside the writer-controlled file)
# --------------------------------------------------------------------------


def _ledger_path(recommendations):
    return Path(recommendations) / LEDGER_NAME


def _ledger_lock_path(recommendations):
    return Path(recommendations) / (LEDGER_NAME + ".lock")


@contextmanager
def _ledger_lock(recommendations):
    """Exclusive interprocess lock held across one publication's whole cycle.

    O_APPEND serializes byte placement, not predecessor selection: without
    this lock two writers can read the same tail and both append a line whose
    ``prev_line_hash`` points at it, breaking the chain. Closing the
    descriptor (on any exit path, including a crash) releases the lock, so a
    dead writer can never wedge later publications.
    """
    fd = os.open(
        str(_ledger_lock_path(recommendations)), os.O_WRONLY | os.O_CREAT, 0o600
    )
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _load_ledger(recommendations):
    """Return [(entry, line_hash), ...]; raise LedgerError on any defect.

    The whole chain is verified on every read: each line must parse, carry
    exactly the ledger keys, and link to the previous line's canonical hash.
    A missing ledger yields an empty chain; publication then creates the
    first ledger entry.
    """
    path = _ledger_path(recommendations)
    entries = []
    previous = GENESIS_HASH
    try:
        # Do not normalize CR to LF: only a physical LF terminates an append.
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return entries
    except (OSError, UnicodeError) as exc:
        raise LedgerError(f"ledger unreadable: {exc}") from None
    if text and not text.endswith("\n"):
        raise LedgerError("ledger ends with an unterminated line")
    for number, line in enumerate(text.split("\n")[:-1], 1):
        if not line.strip():
            raise LedgerError(f"ledger line {number} is blank")
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerError(f"ledger line {number} is not JSON: {exc}") from None
        if not isinstance(entry, dict) or set(entry) != set(LEDGER_KEYS):
            raise LedgerError(f"ledger line {number} has unexpected fields")
        # Content addressing makes decision_id and manifest_hash one and the
        # same value; a line where they diverge has been rewritten.
        if entry["decision_id"] != entry["manifest_hash"]:
            raise LedgerError(
                f"ledger line {number} decision_id does not match its manifest_hash"
            )
        if entry["prev_line_hash"] != previous:
            raise LedgerError(f"ledger line {number} breaks the hash chain")
        previous = _line_hash(entry)
        entries.append((entry, previous))
    return entries


def _append_ledger_entry(recommendations, ledger, manifest, decision_id):
    entry = {
        "decision_date": manifest["decision_date"],
        "decision_id": decision_id,
        "manifest_hash": manifest["manifest_hash"],
        "prev_line_hash": ledger[-1][1] if ledger else GENESIS_HASH,
        "published_at": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "git_sha": manifest.get("git_sha"),
    }
    line = _canonical_line(entry).encode()
    fd = os.open(
        str(_ledger_path(recommendations)), os.O_WRONLY | os.O_CREAT | os.O_APPEND,
        0o600,
    )
    try:
        remaining = memoryview(line)
        while remaining:
            written = os.write(fd, remaining)
            if written == 0:
                raise LedgerError("ledger append wrote no bytes")
            remaining = remaining[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    _fsync_directory(recommendations)
    return entry


def _fsync_directory(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_receipt(path, content):
    """Hard-link a complete, fsynced temporary file; never replace a receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _fsync_directory(path.parent.parent)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".decision-")
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_text() != content:
                raise DecisionConflict(f"receipt collision: {path}") from None
        else:
            os.chmod(path, 0o444)
        _fsync_directory(path.parent)
    finally:
        os.unlink(temporary)


def _publish(data_dir, manifest):
    """Content-addressed publication shared by every decision boundary.

    ``decision_id`` is the hash of the canonical payload EXCLUDING
    ``manifest_hash``; identical reruns resolve to the same id and are a
    true no-op. Different decisions on a date each get their own receipt
    file and ledger line. The whole cycle runs under the interprocess
    ledger lock, because O_APPEND does not serialize predecessor selection
    between writers.
    """
    payload = {key: value for key, value in manifest.items() if key != "manifest_hash"}
    decision_id = _hash(payload)
    manifest = {**payload, "manifest_hash": decision_id}
    content = _json(manifest)
    recommendations = Path(data_dir) / "recommendations"
    recommendations.mkdir(parents=True, exist_ok=True)
    _fsync_directory(recommendations.parent)
    with _ledger_lock(recommendations):
        ledger = _load_ledger(recommendations)
        already = [
            entry
            for entry, _ in ledger
            if entry.get("decision_id") == decision_id
            and entry.get("decision_date") == manifest["decision_date"]
        ]
        path = recommendations / manifest["decision_date"] / f"{decision_id}.json"
        if path.exists():
            if path.read_text() != content:
                raise DecisionConflict(f"receipt collision: {path}")
        else:
            _write_receipt(path, content)
        if already:
            logger.debug("Decision %s already recorded; idempotent no-op", decision_id)
            return _verify_published(path)
        _append_ledger_entry(recommendations, ledger, manifest, decision_id)
        siblings = {
            entry.get("decision_id")
            for entry, _ in ledger
            if entry.get("decision_date") == manifest["decision_date"]
        }
        logger.info(
            "Recorded decision %s for %s; %d distinct decisions now recorded for this date",
            decision_id,
            manifest["decision_date"],
            len(siblings) + 1,
        )
        return _verify_published(path)


def _verify_published(path):
    result = verify_decision(path)
    if not result["agreement"]:
        raise LedgerError(
            "published receipt failed verification: " + ", ".join(result["mismatches"])
        )
    return path


# --------------------------------------------------------------------------
# Decision boundary: recommend
# --------------------------------------------------------------------------


def record_recommend_decision(
    data_dir: str | Path,
    as_of: str | date,
    ranked: pd.DataFrame,
    header: dict[str, Any],
) -> Path:
    """Record one recommend decision as an immutable, self-contained receipt.

    ``ranked`` is the served table (exactly the rows the CLI printed);
    ``header`` carries the decision context (hyperparameters, funnel,
    snapshot path, active counts). All rows are frozen, not just winners.
    Identical content is an idempotent no-op; different content on the same
    date is recorded separately and visibly. The receipt claims no offline
    replay: the scorer reads the database, so the receipt is integrity
    anchored only.
    """
    as_of = date.fromisoformat(str(as_of))
    ranked_frame = _frame(ranked)
    frozen_header = _freeze(header)
    manifest = {
        "schema_version": 4,
        "kind": "recommend",
        "decision_date": as_of.isoformat(),
        "git_sha": get_git_sha(),
        "scope": {},
        "inputs": {"ranked": ranked_frame, "header": frozen_header},
        "input_rows_hash": _hash(ranked_frame),
        "recipe": {
            "scorer": {"name": SCORER_NAME, "version": SCORER_VERSION},
            "parser": {"name": PARSER_NAME, "version": PARSER_VERSION},
            "replay": "none",
            "frame": {
                "input_hash": _hash(ranked_frame),
                "columns": list(ranked.columns),
                "row_count": len(ranked),
            },
        },
    }
    return _publish(data_dir, manifest)


def record_recommend_safely(*args: Any, **kwargs: Any) -> Path:
    """Log publication failures and propagate them to the serving boundary."""
    try:
        return record_recommend_decision(*args, **kwargs)
    except Exception:
        logging.getLogger(__name__).exception("Decision receipt was not recorded")
        raise


def date_index(data_dir: str | Path, as_of: str | date) -> list[str]:
    """Every decision_id recorded in the ledger for a date, in ledger order."""
    day = date.fromisoformat(str(as_of)).isoformat()
    return [
        entry["decision_id"]
        for entry, _ in _load_ledger(Path(data_dir) / "recommendations")
        if entry["decision_date"] == day
    ]


def verify_decision(path: str | Path) -> dict[str, Any]:
    """Integrity check: content hash, ledger membership, row hash.

    ``recommend`` receipts claim no offline replay (the scorer needs the
    database), so ``replay.status`` is always ``"integrity-only"``.
    """
    integrity_mismatches = []
    manifest = json.loads(Path(path).read_text())
    digest = manifest.pop("manifest_hash")
    if _hash(manifest) != digest:
        integrity_mismatches.append("manifest_hash")
    try:
        ledger = _load_ledger(Path(path).parent.parent)
    except LedgerError as exc:
        integrity_mismatches.append(f"ledger: {exc}")
    else:
        entries = [entry for entry, _ in ledger if entry.get("decision_id") == digest]
        if not entries:
            integrity_mismatches.append("receipt_not_in_ledger")
        else:
            if any(entry.get("manifest_hash") != digest for entry in entries):
                integrity_mismatches.append("ledger_manifest_hash")
            if not any(
                entry.get("decision_date") == manifest.get("decision_date")
                for entry in entries
            ):
                integrity_mismatches.append("ledger_decision_date")
    if manifest.get("kind") == "recommend":
        if _hash(manifest["inputs"]["ranked"]) != manifest["input_rows_hash"]:
            integrity_mismatches.append("input_rows_hash")
    integrity_ok = not integrity_mismatches
    return {
        "agreement": integrity_ok,
        "mismatches": integrity_mismatches,
        "integrity": {"agreement": integrity_ok, "mismatches": integrity_mismatches},
        "replay": {"status": "integrity-only", "mismatches": []},
    }
