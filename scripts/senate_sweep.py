"""Live Senate eFD full-member sweep producing staged artifacts only.

Drives the accepted ``SenateEFDSource`` code (fetch/normalize/classify) for
every PTR filing listed by efdsearch in the sweep window and stages the
results under ``.staging/senate/<generation>/`` without touching any database:

  * ``report_inventory.jsonl`` — one record per listed filing with the accepted
    outcome enum (parsed/paper_only/unavailable/failed), artifact SHA-256s and
    raw/accepted/rejected row counts.
  * ``transactions.jsonl`` — the accepted normalized transaction rows for every
    parsed filing (same columns as the production persistence schema).
  * ``papers/<source_record_id>.pdf`` — the paper-only artifact bytes, byte
    verified against the accepted paper_artifact_sha256.
  * ``manifest.json`` — generation id, window, outcome counts, per-artifact
    SHA-256 + byte size, canary results, and quarantine record when the sweep
    is incomplete.

Fail-closed rules (mirroring the staged rebuild driver):
  * A sweep with any unavailable/failed filing is quarantined: nothing is
    claimed complete, the exact missing counts and per-report outcome rows are
    staged, and the exit code is 2.  No report is ever fabricated.
  * Katie Britt (1 transaction) and Rick Scott (12 transactions) live canaries
    must classify ``parsed`` with the expected accepted row counts.

Exit codes: 0 = complete, 2 = quarantined (artifacts staged, sweep incomplete),
1 = hard failure (e.g. efdsearch blocked before an inventory existed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for _entry in (str(REPO_ROOT), str(REPO_ROOT / "src")):
        if _entry not in sys.path:
            sys.path.insert(0, _entry)

import pandas as pd  # noqa: E402

from analyzer.member_names import canonical_member_key  # noqa: E402
from analyzer.models import ReportOutcome  # noqa: E402
from analyzer.senate_efd import (  # noqa: E402
    SenateEFDError,
    SenateEFDSource,
    SenateReportFetchResult,
)

GENERATION = "gen-live-20260809"
_PAPER_URL_RE = re.compile(r"/search/view/paper(?:-filing)?/|\.pdf", re.I)
_CANARY_EXPECTED = {
    "KATIE BRITT": {"accepted_row_count": 1},
    "RICK SCOTT": {"accepted_row_count": 12},
}
# Frozen-window contract: both members must have at least one parsed report
# in the window; the exact 1/12 counts belong to the 2026 live canary filings.
_CANARY_EXPECTED_ANY = {
    "KATIE BRITT": None,
    "RICK SCOTT": None,
}


class SenateSweepError(Exception):
    """Hard failure before a complete inventory could be staged."""


class _NullDB:
    """Database stub: the sweep stages artifacts and never persists."""

    def close(self) -> None:  # pragma: no cover - trivial stub
        return None


class _StagingSenateSource(SenateEFDSource):
    """Accepted SenateEFDSource that also retains per-report fetch results.

    Only the private hooks are shadowed to capture what the accepted fetch
    loop already produces; every classification, normalization and hash comes
    from the unmodified accepted implementation.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.staged_results: dict[str, SenateReportFetchResult] = {}
        self.paper_bytes: dict[str, bytes] = {}

    def _request_with_retry(self, method: str, url: str, **kwargs: Any):
        response = super()._request_with_retry(method, url, **kwargs)
        if method == "GET" and _PAPER_URL_RE.search(str(url)):
            self.paper_bytes[str(response.url)] = response.content
        return response

    def _fetch_report_transactions(self, report_path: str) -> SenateReportFetchResult:
        result = super()._fetch_report_transactions(report_path)
        self.staged_results[report_path] = result
        return result


def _json_ready(value: Any) -> Any:
    """Convert pandas/numpy scalars to JSON-native values."""
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return value.isoformat()
    if isinstance(value, float):
        import math

        if math.isnan(value):
            return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            return str(value)
    return value


def inventory_records(inventory: list[dict]) -> list[dict]:
    """JSON-ready report inventory records (timestamps as ISO strings)."""
    records = []
    for row in inventory:
        record = dict(row)
        record["official_filing_date"] = _json_ready(row.get("official_filing_date"))
        records.append(record)
    return records


def write_inventory_jsonl(inventory: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in inventory_records(inventory):
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def write_transactions_jsonl(transactions: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in transactions.to_dict("records"):
            handle.write(
                json.dumps(
                    {key: _json_ready(value) for key, value in record.items()},
                    sort_keys=True,
                )
                + "\n"
            )


def rebuild_normalized_transactions(
    source: SenateEFDSource, inventory: list[dict]
) -> pd.DataFrame:
    """Rebuild accepted normalized rows from the retained per-report results.

    Used only when the sweep is quarantined and the accepted loop raised
    before returning its DataFrame.  Row construction mirrors the accepted
    ``fetch_all_trades`` loop exactly; normalization is the accepted
    ``_normalize``.
    """
    report_rows: list[dict] = []
    for row in inventory:
        if row["outcome"] != ReportOutcome.PARSED.value:
            continue
        result = source.staged_results.get(row["report_path"])
        if result is None:
            raise SenateSweepError(
                f"missing staged parse result for parsed report {row['report_path']}"
            )
        doc_id = source._path_to_doc_id(row["report_path"])
        source_record_id = source._path_to_source_record_id(row["report_path"])
        filed_date = row.get("official_filing_date")
        for transaction in result.transactions:
            report_rows.append(
                {
                    "doc_id": doc_id,
                    "source_record_id": source_record_id,
                    "source_report_path": row["report_path"],
                    "senator": row["member"],
                    "filed_date": filed_date,
                    "official_filing_date": filed_date,
                    "available_date": filed_date,
                    "amends_source_record_id": None,
                    "artifact_sha256": result.transaction_artifact_sha256,
                    "ingestion_generation": source.ingestion_generation,
                    **transaction,
                }
            )
    return source._normalize(report_rows)


def stage_paper_artifacts(
    source: SenateEFDSource,
    inventory: list[dict],
    papers_dir: Path,
) -> list[dict]:
    """Stage paper-only PDF bytes and byte-verify them against accepted SHA."""
    staged = []
    papers_dir.mkdir(parents=True, exist_ok=True)
    for row in inventory:
        if row["outcome"] != ReportOutcome.PAPER_ONLY.value:
            continue
        url = row.get("paper_artifact_url")
        expected_sha = row.get("paper_artifact_sha256")
        if not url or not expected_sha:
            raise SenateSweepError(
                f"paper_only report {row['report_path']} lacks paper artifact metadata"
            )
        content = source.paper_bytes.get(str(url))
        if content is None:
            response = source._request_with_retry("GET", str(url))
            content = response.content
        actual_sha = hashlib.sha256(content).hexdigest()
        if actual_sha != expected_sha:
            raise SenateSweepError(
                f"paper artifact SHA mismatch for {row['report_path']}: "
                f"staged={actual_sha[:16]} expected={expected_sha[:16]}"
            )
        target = papers_dir / f"{row['source_record_id']}.pdf"
        target.write_bytes(content)
        staged.append(
            {
                "source_record_id": row["source_record_id"],
                "file": target.relative_to(papers_dir.parent).as_posix(),
                "sha256": actual_sha,
                "bytes": len(content),
            }
        )
    return staged


def verify_canaries(inventory: list[dict], expected: dict | None = None) -> dict:
    """Verify Katie Britt and Rick Scott canaries classify parsed.

    ``expected`` maps canonical member key to either an ``accepted_row_count``
    (at least one parsed report must match exactly) or ``None`` (at least one
    parsed report must exist; the exact 1/12 counts belong to the 2026 live
    canary filings, absent from the frozen 2021-2025 window).  Defaults to the
    live-window expectations.
    """
    if expected is None:
        expected = _CANARY_EXPECTED
    by_member: dict[str, list[dict]] = {}
    for row in inventory:
        key = canonical_member_key(row.get("member") or "")
        by_member.setdefault(key, []).append(row)

    results: dict[str, dict] = {}
    failures: list[str] = []
    for key, spec in sorted(expected.items()):
        expected_count = None if spec is None else spec["accepted_row_count"]
        rows = by_member.get(key, [])
        parsed_rows = [r for r in rows if r["outcome"] == ReportOutcome.PARSED.value]
        if expected_count is None:
            matching = parsed_rows
        else:
            matching = [
                r for r in parsed_rows if int(r["accepted_row_count"]) == expected_count
            ]
        result = {
            "member_key": key,
            "reports_found": len(rows),
            "parsed_reports": len(parsed_rows),
            "accepted_row_counts": sorted(
                int(r["accepted_row_count"]) for r in parsed_rows
            ),
            "canary_matches": [
                {
                    "source_record_id": r["source_record_id"],
                    "official_filing_date": _json_ready(r.get("official_filing_date")),
                    "accepted_row_count": int(r["accepted_row_count"]),
                }
                for r in matching
            ],
            "outcomes": sorted({r["outcome"] for r in rows}),
        }
        if not rows:
            failures.append(f"{key}: no report listed in sweep window")
        elif not matching:
            if expected_count is None:
                failures.append(f"{key}: no parsed report in sweep window")
            else:
                failures.append(
                    f"{key}: no parsed report with accepted_row_count "
                    f"{expected_count}; counts={result['accepted_row_counts']}"
                )
        results[key] = result
    return {"results": results, "failures": failures, "passed": not failures}


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest(), path.stat().st_size


def _attempt_id(prefix: str) -> str:
    """Return an unbackdated id unique to this staging attempt."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    return f"{prefix}-{stamp}-{uuid4().hex[:8]}"


def _bundle_target(staging_root: Path, generation: str) -> Path:
    if (
        not generation
        or Path(generation).name != generation
        or generation in {".", ".."}
    ):
        raise SenateSweepError(f"generation must be a single fresh ID: {generation!r}")
    target = staging_root / generation
    if os.path.lexists(target):
        raise SenateSweepError(
            f"generation target already exists: {target}; choose a fresh --generation"
        )
    return target


def _publish_bundle(staged: Path, target: Path) -> None:
    """Atomically expose a complete staged bundle without replacing an identity."""
    if os.path.lexists(target):
        raise SenateSweepError(
            f"generation target already exists: {target}; choose a fresh --generation"
        )
    try:
        staged.rename(target)
    except OSError as exc:
        if os.path.lexists(target):
            raise SenateSweepError(
                f"generation target already exists: {target}; choose a fresh --generation"
            ) from exc
        raise


def write_manifest(
    generation_dir: Path,
    *,
    generation: str,
    start_date: date,
    end_date: date,
    inventory: list[dict],
    summary: dict,
    transactions_file: Path | None,
    papers: list[dict],
    canaries: dict,
    quarantine: dict | None,
    canary_expect: str = "exact",
) -> Path:
    def artifact(path: Path) -> dict:
        sha, size = sha256_file(path)
        return {
            "file": path.relative_to(generation_dir).as_posix(),
            "sha256": sha,
            "bytes": size,
        }

    inventory_file = generation_dir / "report_inventory.jsonl"
    artifacts = {
        "report_inventory.jsonl": artifact(inventory_file),
    }
    if transactions_file is not None:
        artifacts["transactions.jsonl"] = artifact(transactions_file)
    for paper in papers:
        artifacts[paper["file"]] = {
            "file": paper["file"],
            "sha256": paper["sha256"],
            "bytes": paper["bytes"],
        }

    manifest = {
        "generation": generation,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "senate_efd",
        "window": {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
        },
        "outcome_counts": {
            outcome.value: sum(
                1 for row in inventory if row["outcome"] == outcome.value
            )
            for outcome in ReportOutcome
        },
        "reports_found": len(inventory),
        "summary": summary,
        "artifacts": artifacts,
        "canaries": canaries,
        "canary_expect": canary_expect,
        "status": (
            "quarantined"
            if quarantine is not None
            else "canary_failed"
            if canary_expect != "none" and canaries.get("passed") is not True
            else "complete"
        ),
        "quarantine": quarantine,
    }
    manifest_path = generation_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


def run_sweep(
    generation: str,
    staging_root: Path,
    start_date: date,
    end_date: date,
    canary_expect: str = "exact",
) -> int:
    staging_root.mkdir(parents=True, exist_ok=True)
    target_dir = _bundle_target(staging_root, generation)
    with tempfile.TemporaryDirectory(
        prefix=".senate-sweep-", dir=staging_root
    ) as temp:
        generation_dir = Path(temp)
        papers_dir = generation_dir / "papers"

        source = _StagingSenateSource(
            data_dir=str(generation_dir / "cache"),
            read_only=False,
            db=_NullDB(),
            ingestion_generation=generation,
        )
        summary: dict | None = None
        inventory: list[dict] = []
        transactions = pd.DataFrame()
        quarantine: dict | None = None
        try:
            try:
                transactions = source.fetch_all_trades(start_date, end_date)
            except SenateEFDError as exc:
                summary_obj = source.last_refresh_summary
                inventory = list(source.report_inventory)
                summary = (
                    None
                    if summary_obj is None
                    else {
                        "found": summary_obj.found,
                        "parsed": summary_obj.parsed,
                        "paper_only": summary_obj.paper_only,
                        "unavailable": summary_obj.unavailable,
                        "failed": summary_obj.failed,
                    }
                )
                quarantine = {
                    "error": str(exc),
                    "missing": {
                        "unavailable": summary_obj.unavailable if summary_obj else None,
                        "failed": summary_obj.failed if summary_obj else None,
                    },
                    "reports_found": len(inventory),
                    "inventory": [
                        {
                            "source_record_id": row.get("source_record_id"),
                            "member": row.get("member"),
                            "outcome": row.get("outcome"),
                            "error_message": row.get("error_message"),
                        }
                        for row in inventory
                    ],
                }
            else:
                summary_obj = source.last_refresh_summary
                inventory = list(source.report_inventory)
                summary = (
                    None
                    if summary_obj is None
                    else {
                        "found": summary_obj.found,
                        "parsed": summary_obj.parsed,
                        "paper_only": summary_obj.paper_only,
                        "unavailable": summary_obj.unavailable,
                        "failed": summary_obj.failed,
                    }
                )
        finally:
            source.close()

        if not inventory:
            raise SenateSweepError(
                f"no Senate report inventory produced for {start_date}..{end_date}"
            )

        # Stage the report inventory always.
        write_inventory_jsonl(inventory, generation_dir / "report_inventory.jsonl")

        # Stage normalized transactions (accepted df on success; rebuilt otherwise).
        transactions_file = generation_dir / "transactions.jsonl"
        if len(transactions):
            write_transactions_jsonl(transactions, transactions_file)
        else:
            rebuilt = rebuild_normalized_transactions(source, inventory)
            write_transactions_jsonl(rebuilt, transactions_file)

        # Stage paper-only PDFs, byte-verified against the accepted SHA.
        papers = stage_paper_artifacts(source, inventory, papers_dir)

        if canary_expect == "any":
            canary_expected = _CANARY_EXPECTED_ANY
        else:
            canary_expected = _CANARY_EXPECTED
        canaries = verify_canaries(inventory, expected=canary_expected)

        # Quarantine evidence is part of the staged attempt; publish the
        # manifest only after every bundle file has been written.
        if quarantine is not None:
            (generation_dir / "quarantine.json").write_text(
                json.dumps(quarantine, indent=2, sort_keys=True) + "\n"
            )
        manifest_path = write_manifest(
            generation_dir,
            generation=generation,
            start_date=start_date,
            end_date=end_date,
            inventory=inventory,
            summary=summary,
            transactions_file=transactions_file,
            papers=papers,
            canaries=canaries,
            canary_expect=canary_expect,
            quarantine=quarantine,
        )

        if quarantine is not None:
            exit_code = 2
            completion = (
                "sweep QUARANTINED — see quarantine.json for exact missing counts"
            )
        elif canary_expect == "none":
            exit_code = 0
            completion = "sweep COMPLETE — canary results recorded (no gate)"
        elif not canaries["passed"]:
            exit_code = 2
            completion = "sweep INCOMPLETE — canary verification FAILED:"
        else:
            exit_code = 0
            completion = "sweep COMPLETE — all canaries passed"

        _publish_bundle(generation_dir, target_dir)

    counts = {} if summary is None else summary
    print(
        f"senate sweep {generation}: found={counts.get('found')} "
        f"parsed={counts.get('parsed')} paper_only={counts.get('paper_only')} "
        f"unavailable={counts.get('unavailable')} failed={counts.get('failed')}"
    )
    print(f"staged artifacts in {target_dir}")
    print(f"manifest: {target_dir / manifest_path.name}")
    for key, result in canaries["results"].items():
        print(f"canary {key}: {result}")
    print(completion)
    if exit_code == 2 and quarantine is None and canary_expect != "none":
        for failure in canaries["failures"]:
            print(f"  {failure}")
    return exit_code


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _verify_artifact_files(manifest: dict, base: Path) -> dict:
    """Verify every artifact path in a sibling manifest against its sha256."""
    results = {"files_checked": 0, "mismatches": []}
    if not isinstance(manifest, dict):
        return results
    artifacts = (
        manifest.get("artifacts")
        or manifest.get("files")
        or manifest.get("staged_files_sha256")
        or {}
    )
    if not isinstance(artifacts, dict):
        return results
    if manifest.get("staged_files_sha256") and not (
        manifest.get("artifacts") or manifest.get("files")
    ):
        # staged_files_sha256 maps relative path -> sha256 string.
        artifacts = {
            name: {"path": name, "sha256": value}
            for name, value in artifacts.items()
        }
    _HEX64 = re.compile(r"^[0-9a-f]{64}$")
    for name, meta in artifacts.items():
        if isinstance(meta, str):
            if _HEX64.fullmatch(meta):
                expected_sha = meta
                path = base / name
            else:
                # Filename reference without a per-file hash claim; verify
                # existence only (value hashes are checked by the ingester).
                path = base / meta
                results["files_checked"] += 1
                if not path.exists():
                    results["mismatches"].append(f"{name}: missing ({meta})")
                continue
        elif isinstance(meta, dict):
            expected_sha = meta.get("sha256")
            path = base / (meta.get("path") or name)
        else:
            continue
        if not expected_sha or not isinstance(expected_sha, str):
            continue
        if not path.exists():
            results["mismatches"].append(f"{name}: missing")
            continue
        actual = sha256_file(path)[0]
        results["files_checked"] += 1
        if actual != expected_sha:
            results["mismatches"].append(f"{name}: sha {actual[:16]} != {expected_sha[:16]}")
    return results


def _verify_senate_artifact_files(manifest: dict, base: Path) -> dict:
    """Require the Senate bundle's file-hash claims before consuming it.

    The generic sibling verifier intentionally tolerates diagnostic manifests
    without file hashes. Senate persistence is different: its inventory and
    normalized transactions must always have source-declared byte hashes, and
    staged paper PDFs must remain bound to their inventory rows.
    """
    results = {"files_checked": 0, "mismatches": []}
    if not isinstance(manifest, dict):
        results["mismatches"].append("Senate manifest is not an object")
        return results
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        results["mismatches"].append("Senate manifest has no artifact claims")
        return results

    required = {"report_inventory.jsonl", "transactions.jsonl"}
    malformed = False
    for name in sorted(required - artifacts.keys()):
        results["mismatches"].append(f"{name}: missing required Senate hash claim")
        malformed = True
    for name, meta in artifacts.items():
        if (
            not isinstance(name, str)
            or not isinstance(meta, dict)
            or meta.get("file") != name
            or not isinstance(meta.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", meta["sha256"]) is None
            or isinstance(meta.get("bytes"), bool)
            or not isinstance(meta.get("bytes"), int)
            or meta["bytes"] < 0
        ):
            results["mismatches"].append(
                f"{name!r}: malformed Senate artifact hash claim"
            )
            malformed = True
            continue
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or relative.as_posix() != name
            or "\\" in name
            or any(part in ("", ".", "..") for part in relative.parts)
        ):
            results["mismatches"].append(f"{name}: unsafe Senate artifact path")
            malformed = True
            continue
        path = base.joinpath(*relative.parts)
        current = base
        path_invalid = False
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                results["mismatches"].append(f"{name}: symlink Senate artifact path")
                malformed = True
                path_invalid = True
                break
        if path_invalid:
            continue
        if path.exists() and not path.is_file():
            results["mismatches"].append(f"{name}: Senate artifact is not a file")
            malformed = True

    if malformed:
        return results

    # Hash verification is deliberately reused; only the Senate-specific
    # required-claim and raw-paper binding contract is stricter here.
    results = _verify_artifact_files(manifest, base)
    if results["mismatches"]:
        return results
    for name, meta in artifacts.items():
        if (base / name).stat().st_size != meta["bytes"]:
            results["mismatches"].append(f"{name}: byte-size mismatch")

    paper_files: set[str] = set()
    try:
        for line in (base / "report_inventory.jsonl").read_text().splitlines():
            if not line:
                raise ValueError("blank report inventory line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("report inventory row is not an object")
            if row.get("outcome") != "paper_only":
                if row.get("paper_artifact_sha256") is not None:
                    raise ValueError("nonpaper row declares a paper artifact hash")
                continue
            source_record_id = row.get("source_record_id")
            paper_sha = row.get("paper_artifact_sha256")
            if (
                not isinstance(source_record_id, str)
                or not source_record_id
                or source_record_id in (".", "..")
                or "/" in source_record_id
                or "\\" in source_record_id
                or not isinstance(paper_sha, str)
                or re.fullmatch(r"[0-9a-f]{64}", paper_sha) is None
            ):
                raise ValueError("paper-only row has malformed raw artifact binding")
            name = f"papers/{source_record_id}.pdf"
            claim = artifacts.get(name)
            if not isinstance(claim, dict) or claim["sha256"] != paper_sha:
                raise ValueError(f"{name}: paper hash claim does not match inventory")
            if name in paper_files:
                raise ValueError(f"{name}: duplicate paper inventory binding")
            paper_files.add(name)
    except (OSError, ValueError) as exc:
        results["mismatches"].append(f"report_inventory.jsonl: invalid paper binding ({exc})")
        return results

    declared_papers = {name for name in artifacts if name.startswith("papers/")}
    if declared_papers != paper_files:
        results["mismatches"].append(
            "Senate paper artifact claims do not match paper-only inventory rows"
        )
    papers_dir = base / "papers"
    if papers_dir.is_symlink() or (papers_dir.exists() and not papers_dir.is_dir()):
        results["mismatches"].append("papers: invalid Senate artifact directory")
    elif papers_dir.is_dir():
        actual_papers = {
            path.relative_to(base).as_posix() for path in papers_dir.glob("*.pdf")
        }
        if actual_papers != paper_files:
            results["mismatches"].append(
                "staged Senate paper files do not match declared inventory bindings"
            )
    return results


def merge_window(window_dir: Path, generation: str | None = None) -> int:
    """Consolidate ``chunk-*`` subdirectory sweeps into one window staging.

    The frozen 2021-2025 window is fetched per calendar-year chunk; this
    merges chunk inventories, normalized transactions and paper artifacts into
    a fresh sibling bundle with a combined manifest, per-chunk references, and
    window-level canary verification (Britt/Scott at least one parsed report).
    Any quarantined chunk keeps the window quarantined with exact missing
    counts. The input chunk directory is never modified.
    """
    if not window_dir.is_dir():
        raise SenateSweepError(f"merge window directory not found: {window_dir}")
    chunks = sorted(window_dir.glob("chunk-*"))
    if not chunks:
        raise SenateSweepError(f"no chunk-* subdirectories under {window_dir}")

    if generation is None:
        generation = _attempt_id("window-merge")
    output_dir = _bundle_target(window_dir.parent, generation)

    with tempfile.TemporaryDirectory(
        prefix=".senate-merge-", dir=window_dir.parent
    ) as temp:
        bundle_dir = Path(temp)
        inventory: list[dict] = []
        transactions: list[dict] = []
        papers: list[dict] = []
        quarantines: list[dict] = []
        seen_paths: dict[str, dict] = {}
        seen_rows: dict[tuple, dict] = {}
        chunk_generations: set[str] = set()
        window_start: date | None = None
        window_end: date | None = None

        for chunk_dir in chunks:
            manifest_path = chunk_dir / "manifest.json"
            if not manifest_path.is_file():
                raise SenateSweepError(f"chunk {chunk_dir.name} missing manifest.json")
            chunk_manifest = json.loads(manifest_path.read_text())
            verification = _verify_senate_artifact_files(chunk_manifest, chunk_dir)
            if verification["mismatches"]:
                raise SenateSweepError(
                    f"chunk {chunk_dir.name} Senate artifact verification failed: "
                    f"{verification['mismatches']}"
                )
            chunk_generation = chunk_manifest.get("generation")
            if not isinstance(chunk_generation, str) or not chunk_generation:
                raise SenateSweepError(
                    f"chunk {chunk_dir.name} missing generation provenance"
                )
            chunk_generations.add(chunk_generation)
            chunk_start = date.fromisoformat(chunk_manifest["window"]["start_date"])
            chunk_end = date.fromisoformat(chunk_manifest["window"]["end_date"])
            window_start = (
                chunk_start
                if window_start is None or chunk_start < window_start
                else window_start
            )
            window_end = (
                chunk_end
                if window_end is None or chunk_end > window_end
                else window_end
            )
            if chunk_manifest.get("status") == "quarantined":
                quarantines.append(
                    {
                        "chunk": chunk_dir.name,
                        **chunk_manifest.get("quarantine", {}),
                    }
                )

            inv_path = chunk_dir / "report_inventory.jsonl"
            for line in inv_path.read_text().splitlines():
                row = json.loads(line)
                if row.get("ingestion_generation") != chunk_generation:
                    raise SenateSweepError(
                        f"unsupported multi-generation Senate aggregate: chunk "
                        f"{chunk_dir.name} report generation "
                        f"{row.get('ingestion_generation')!r} does not match "
                        f"chunk manifest {chunk_generation!r}"
                    )
                report_path = row["report_path"]
                if report_path in seen_paths:
                    if seen_paths[report_path] != row:
                        raise SenateSweepError(
                            f"conflicting duplicate Senate report_path {report_path!r}"
                        )
                    continue
                seen_paths[report_path] = row
                inventory.append(row)

            tx_path = chunk_dir / "transactions.jsonl"
            for line in tx_path.read_text().splitlines():
                row = json.loads(line)
                if row.get("ingestion_generation") != chunk_generation:
                    raise SenateSweepError(
                        f"unsupported multi-generation Senate aggregate: chunk "
                        f"{chunk_dir.name} transaction generation "
                        f"{row.get('ingestion_generation')!r} does not match "
                        f"chunk manifest {chunk_generation!r}"
                    )
                key = (row["source_record_id"], row["source_row_id"])
                if key in seen_rows:
                    if seen_rows[key] != row:
                        raise SenateSweepError(
                            "conflicting duplicate Senate transaction key "
                            f"{key!r}"
                        )
                    continue
                seen_rows[key] = row
                transactions.append(row)

            papers_dir = chunk_dir / "papers"
            if papers_dir.is_dir():
                for pdf in sorted(papers_dir.glob("*.pdf")):
                    target = bundle_dir / "papers" / pdf.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    content = pdf.read_bytes()
                    if not target.exists():
                        target.write_bytes(content)
                    elif target.read_bytes() != content:
                        raise SenateSweepError(
                            f"paper artifact collision for {pdf.name} across chunks"
                        )
                    papers.append(
                        {
                            "source_record_id": pdf.stem,
                            "file": f"papers/{pdf.name}",
                            "sha256": hashlib.sha256(content).hexdigest(),
                            "bytes": len(content),
                        }
                    )

        if chunk_generations != {generation}:
            raise SenateSweepError(
                "unsupported multi-generation Senate aggregate: child chunk "
                f"generations={sorted(chunk_generations)!r} output={generation!r}; "
                "no sealed aggregate authority exists"
            )

        inventory.sort(key=lambda r: str(r.get("official_filing_date", "")))
        transactions.sort(
            key=lambda r: (
                str(r.get("source_record_id", "")),
                str(r.get("source_row_id", "")),
            )
        )
        write_inventory_jsonl(inventory, bundle_dir / "report_inventory.jsonl")
        tx_file = bundle_dir / "transactions.jsonl"
        with tx_file.open("w", encoding="utf-8") as handle:
            for row in transactions:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

        summary = {
            "found": len(inventory),
            "parsed": sum(1 for r in inventory if r["outcome"] == "parsed"),
            "paper_only": sum(1 for r in inventory if r["outcome"] == "paper_only"),
            "unavailable": sum(1 for r in inventory if r["outcome"] == "unavailable"),
            "failed": sum(1 for r in inventory if r["outcome"] == "failed"),
        }
        canaries = verify_canaries(inventory, expected=_CANARY_EXPECTED_ANY)
        quarantine = None
        if quarantines:
            quarantine = {
                "error": "one or more chunks quarantined",
                "missing": {
                    "unavailable": sum(
                        q.get("missing", {}).get("unavailable") or 0
                        for q in quarantines
                    ),
                    "failed": sum(
                        q.get("missing", {}).get("failed") or 0 for q in quarantines
                    ),
                },
                "chunks": quarantines,
            }

        (bundle_dir / "chunks.json").write_text(
            json.dumps(
                {
                    "chunks": [c.name for c in chunks],
                    "manifests": [
                        {
                            "chunk": c.name,
                            "file": os.path.relpath(c / "manifest.json", bundle_dir),
                            "sha256": sha256_file(c / "manifest.json")[0],
                        }
                        for c in chunks
                    ],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        write_manifest(
            bundle_dir,
            generation=generation,
            start_date=window_start or date.today(),
            end_date=window_end or date.today(),
            inventory=inventory,
            summary=summary,
            transactions_file=tx_file,
            papers=papers,
            canaries=canaries,
            canary_expect="any",
            quarantine=quarantine,
        )
        _publish_bundle(bundle_dir, output_dir)

    print(
        f"merge {generation}: found={summary['found']} parsed={summary['parsed']} "
        f"paper_only={summary['paper_only']} unavailable={summary['unavailable']} "
        f"failed={summary['failed']} transactions={len(transactions)}"
    )
    print(f"merged artifacts in {output_dir}")
    for key, result in canaries["results"].items():
        print(f"canary {key}: {result}")
    if quarantine is not None:
        print("window QUARANTINED — see manifest quarantine for exact missing counts")
        return 2
    if not canaries["passed"]:
        print("merge INCOMPLETE — canary verification FAILED:")
        for failure in canaries["failures"]:
            print(f"  {failure}")
        return 2
    print("merge COMPLETE — all window canaries passed")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generation",
        default=None,
        help="Fresh staging generation id (default: unique current attempt id)",
    )
    parser.add_argument(
        "--staging-root",
        type=Path,
        default=Path(".staging") / "senate",
        help="Staging root directory (default: .staging/senate)",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="Sweep start date YYYY-MM-DD (default: one year before end)",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="Sweep end date YYYY-MM-DD (default: today)",
    )
    parser.add_argument(
        "--canary-expect",
        choices=("exact", "any", "none"),
        default="exact",
        help=(
            "exact: Britt=1/Scott=12 parsed row counts gate the run (live "
            "canaries); any: at least one parsed report per canary member "
            "gates (frozen window); none: record canary results, no gate "
            "(per-chunk runs)"
        ),
    )
    parser.add_argument(
        "--merge-window",
        default=None,
        help=(
            "Read chunk-* subdirectories under this input directory and publish "
            "a fresh sibling window bundle (relative to --staging-root)"
        ),
    )
    args = parser.parse_args(argv)

    if args.merge_window:
        try:
            return merge_window(
                args.staging_root / args.merge_window,
                args.generation or _attempt_id("window-merge"),
            )
        except SenateSweepError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

    end_date = _parse_date(args.end) if args.end else date.today()
    if args.start:
        start_date = _parse_date(args.start)
    else:
        try:
            start_date = end_date.replace(year=end_date.year - 1)
        except ValueError:
            start_date = end_date.replace(year=end_date.year - 1, day=28)
    if start_date > end_date:
        print("error: --start must be on or before --end", file=sys.stderr)
        return 1

    try:
        return run_sweep(
            args.generation or _attempt_id("gen-live"),
            args.staging_root,
            start_date,
            end_date,
            canary_expect=args.canary_expect,
        )
    except SenateSweepError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except SenateEFDError as exc:
        print(f"error: efdsearch sweep failed hard: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
