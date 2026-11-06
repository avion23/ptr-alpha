"""Fail-loud freshness doctor for the canonical database and cron artifacts.

Exits nonzero when the pipeline has silently stopped feeding canonical:
stale prices, empty dividends, dead form4/receipt feeds, stale House
ingestion, silent OCR staging, cron artifacts (staging/temp databases)
older than the grace window, a dead daily-doctor heartbeat, or a live crontab
that drifted from the tracked contract (cron/crontab.txt). Read-only on every database and directory it opens;
safe to run any time, designed for a daily cron.

End-product freshness lives in src/analyzer/freshness.py so the operator's
``health`` command and this cron share one implementation. Missing evidence is
reported UNKNOWN (counts as a failure), never green.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for _entry in (str(REPO), str(REPO / "src")):
        if _entry not in sys.path:
            sys.path.insert(0, _entry)

from analyzer.freshness import FreshnessCheck, monitoring_checks  # noqa: E402
from analyzer.persistence.ownership import (  # noqa: E402
    OwnershipError,
    publication_state,
    resolve_read_path,
)
from scripts.audit_sample import doc_fail_severity, verdict_of  # noqa: E402

CANONICAL = Path(os.environ.get("DOCTOR_CANONICAL", str(REPO / "data" / "congress.duckdb")))
RECEIPTS = REPO / "data" / "recommendations" / "receipts.log"
PRICES_CRON = REPO / "data" / "logs" / "prices-cron"
# Active GLM staging root (data/staging/glm-backlog). The retired Gemini
# staging DBs (data/.staging/rescrape) are gone; that scan was dropped with
# them (review finding 12).
STAGING_ROOT = Path(
    os.environ.get("DOCTOR_STAGING_ROOT", str(REPO / "data" / "staging" / "glm-backlog"))
)
HEARTBEAT = Path(
    os.environ.get("DOCTOR_HEARTBEAT", str(REPO / "data" / "alerts" / "doctor-last-run"))
)
CRONTAB_CONTRACT = REPO / "cron" / "crontab.txt"

# Weekly prices cadence: tolerate one missed week before failing.
MAX_PRICE_LAG_SESSIONS = 8
ARTIFACT_MAX_AGE_DAYS = 10
# Daily doctor cadence plus slack before "the monitor itself is dead".
HEARTBEAT_MAX_AGE_HOURS = 36
# Staging error records must be retried nightly; one week of an unchanged
# error record means the retry path is starved (finding 12).
OCR_ERROR_MAX_AGE_DAYS = 7
# Staged successes await the pixel audit; two weeks at audit:null means the
# sampler/auditor is not running (finding 12).
OCR_AUDIT_MAX_AGE_DAYS = 14

def check(
    canonical,
    staging_root: Path | None = None,
) -> list[FreshnessCheck]:
    staging_root = staging_root or STAGING_ROOT
    quality_hold = _publication_quality_hold()
    results: list[FreshnessCheck] = [
        *([quality_hold] if quality_hold is not None else []),
        *monitoring_checks(canonical, receipts_path=RECEIPTS, staging_root=staging_root),
        # 5. No unconsumed cron artifacts older than the grace window.
        _stale_artifacts(),
        # 6. GLM staging observability: counts + retry/audit starvation.
        _ocr_staging_check(staging_root),
        # 9. Dead-man switch: the daily doctor cron must be beating. Catches a
        # broken/edited-away wrapper while doctor itself still runs.
        _heartbeat(),
        # 10. Deployment drift: the live crontab must match the tracked contract.
        _crontab_contract(),
    ]
    return results


def _publication_quality_hold() -> FreshnessCheck | None:
    """Freshness of a readable snapshot does not clear an operator hold."""
    name = "publication.quality_hold"
    try:
        state = publication_state(CANONICAL)
    except (OwnershipError, OSError, ValueError, KeyError, TypeError) as exc:
        return FreshnessCheck.unknown(name, f"cannot inspect publication state: {exc}")
    if "quality_hold" not in state:
        return None
    return FreshnessCheck(
        name,
        f"OPERATOR HOLD: {state['quality_hold']}; new admission/publication blocked; "
        "the pinned snapshot remains readable, not approved for new admission",
        False,
    )


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def _stale_artifacts() -> FreshnessCheck:
    stale_artifacts: list[str] = []
    cutoff = time.time() - ARTIFACT_MAX_AGE_DAYS * 86_400
    if PRICES_CRON.exists():
        for temp in PRICES_CRON.glob("*/prices.duckdb"):
            if temp.stat().st_mtime < cutoff:
                stale_artifacts.append(str(temp.relative_to(REPO)))
    detail = (
        f"{len(stale_artifacts)} unconsumed artifacts older than "
        f"{ARTIFACT_MAX_AGE_DAYS}d" + (": " + ", ".join(stale_artifacts[:4]))
        if stale_artifacts
        else "no stale cron artifacts"
    )
    return FreshnessCheck("artifacts.consumed", detail, not stale_artifacts)


def _heartbeat() -> FreshnessCheck:
    if HEARTBEAT.exists():
        age_h = (time.time() - HEARTBEAT.stat().st_mtime) / 3600
        return FreshnessCheck(
            "doctor.alive",
            f"heartbeat {age_h:.1f}h old (limit {HEARTBEAT_MAX_AGE_HOURS}h)",
            age_h <= HEARTBEAT_MAX_AGE_HOURS,
        )
    return FreshnessCheck(
        "doctor.alive",
        f"no heartbeat at {_rel(HEARTBEAT)}: the daily "
        "doctor cron has never fired here",
        False,
    )


# --------------------------------------------------------------------------
# GLM OCR staging observability (review finding 12)
# --------------------------------------------------------------------------


def _parse_stamp(value) -> float | None:
    """Parsed an ISO-8601 Z/offset stamp to an epoch, or None."""
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _ocr_staging_check(
    staging_root: Path, now: float | None = None
) -> FreshnessCheck:
    """Scan data/staging/glm-backlog/<year>/*.json.

    Reports disposition counts (success / no_txs / error / audit pass /
    critical-fail / cosmetic-fail / unaudited / promoted-consumed-absent) and
    FAILs on the two starvation modes an exit-0 stage run can hide: error
    records that no nightly retry has touched for a week, and staged successes
    still audit:null after two weeks (the pixel-audit sampler is not running).
    Unreadable records are an evidence gap and fail loudly with the file named.
    """
    name = "staging.ocr.backlog"
    if not staging_root.exists():
        return FreshnessCheck.unknown(
            name,
            f"no staging root at {_rel(staging_root)}: GLM OCR staging has "
            "never run here (create it: scripts/glm_stage.py stage)",
        )
    now = now if now is not None else time.time()
    counts = {"success": 0, "no_txs": 0, "error": 0, "other": 0}
    audit_pass = audit_critical_fail = audit_cosmetic_fail = audit_none = 0
    asset_review_unaudited = 0
    starved_errors: list[str] = []
    audit_starved: list[str] = []
    unreadable: list[str] = []

    # Match audit_sample.report's sticky, per-document worst-fail semantics.
    # Its helper is the source of truth for severity and legacy handling.
    audit_entries_by_doc: dict[str, list[dict]] = {}
    try:
        results = json.loads(
            (staging_root / "audit-results.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        results = []
    if isinstance(results, list):
        for entry in results:
            if (
                isinstance(entry, dict)
                and "doc_id" in entry
                and verdict_of(entry) in ("pass", "fail")
            ):
                audit_entries_by_doc.setdefault(str(entry["doc_id"]), []).append(entry)

    for path in sorted(staging_root.glob("[0-9][0-9][0-9][0-9]/*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            unreadable.append(_rel(path))
            continue
        if not isinstance(record, dict):
            unreadable.append(_rel(path))
            continue
        status = record.get("parse_status")
        counts[status if status in ("success", "no_txs", "error") else "other"] += 1
        audit = record.get("audit")
        doc_id = record.get("doc_id")
        audit_entries = (
            audit_entries_by_doc.get(str(doc_id), []) if doc_id is not None else []
        )
        fail_entries = [
            entry for entry in audit_entries if verdict_of(entry) == "fail"
        ]
        if (
            status == "success"
            and record.get("asset_review") is True
            and audit not in ("pass", "fail")
            and not audit_entries
        ):
            asset_review_unaudited += 1
        if fail_entries:
            severity, _ = doc_fail_severity(fail_entries)
            if severity == "cosmetic":
                audit_cosmetic_fail += 1
            else:
                audit_critical_fail += 1
        elif audit == "fail":
            # Staging is stamped before the results history is appended. If a
            # process stopped between those writes, honor the staged verdict;
            # absent/invalid severity remains critical like a legacy result.
            severity, _ = doc_fail_severity(
                [{"verdict": "fail", "severity": record.get("audit_severity")}]
            )
            if severity == "cosmetic":
                audit_cosmetic_fail += 1
            else:
                audit_critical_fail += 1
        elif audit == "pass" or any(
            verdict_of(entry) == "pass" for entry in audit_entries
        ):
            audit_pass += 1
        else:
            audit_none += 1
        stamp = _parse_stamp(record.get("parsed_at_utc"))
        age_days = None if stamp is None else (now - stamp) / 86_400
        if status == "error" and (age_days is None or age_days > OCR_ERROR_MAX_AGE_DAYS):
            starved_errors.append(_rel(path))
        if status == "success" and audit is None and (
            age_days is None or age_days > OCR_AUDIT_MAX_AGE_DAYS
        ):
            audit_starved.append(_rel(path))

    consumed_absent, promoted_journal_error = _promoted_consumed_absent(staging_root)

    summary = (
        f"{counts['success']} success / {counts['no_txs']} no_txs / "
        f"{counts['error']} error"
        + (f" / {counts['other']} other" if counts["other"] else "")
        + f"; audit pass/critical-fail/cosmetic-fail/unaudited "
        f"{audit_pass}/{audit_critical_fail}/{audit_cosmetic_fail}/{audit_none}"
        + "; cosmetic fails are tracked, not blocking"
        + (
            f"; promoted-consumed-absent {consumed_absent}"
            if consumed_absent is not None
            else "; promoted-consumed-absent UNKNOWN"
        )
    )
    asset_review_info = (
        f"\n    INFO: asset_review flagged, unaudited: {asset_review_unaudited} "
        "(audit sampler draws these first)"
    )
    problems: list[str] = []
    if unreadable:
        problems.append(
            f"{len(unreadable)} unreadable staging record(s) (evidence gap): "
            + ", ".join(unreadable[:3])
            + " — inspect or remove them"
        )
    if starved_errors:
        problems.append(
            f"{len(starved_errors)} error record(s) older than "
            f"{OCR_ERROR_MAX_AGE_DAYS}d — nightly retry starved; delete the "
            "record to re-stage it (select_candidates skips existing "
            "records): " + ", ".join(starved_errors[:3])
        )
    if audit_starved:
        problems.append(
            f"{len(audit_starved)} staged success record(s) older than "
            f"{OCR_AUDIT_MAX_AGE_DAYS}d still audit:null — pixel-audit "
            "sampler not running (scripts/audit_sample.py sample / record): "
            + ", ".join(audit_starved[:3])
        )
    if promoted_journal_error is not None:
        details = [f"promoted journal evidence unavailable: {promoted_journal_error}"]
        details.extend(problems)
        return FreshnessCheck.unknown(
            name, summary + "; " + "; ".join(details) + asset_review_info
        )
    if problems:
        return FreshnessCheck(
            name, summary + "; " + "; ".join(problems) + asset_review_info, False
        )
    return FreshnessCheck(name, summary + asset_review_info, True)


def _promoted_consumed_absent(
    staging_root: Path,
) -> tuple[int | None, str | None]:
    """Return consumed count, or an evidence error for an unusable journal."""
    journal = staging_root / "promoted.jsonl"
    try:
        lines = journal.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        try:
            journal.lstat()
        except FileNotFoundError:
            # append_promoted_journal creates this optional file on the first
            # successful promotion; before then, the contractually empty history is 0.
            return 0, None
        except OSError as exc:
            return None, f"cannot inspect {_rel(journal)} ({type(exc).__name__}: {exc})"
        return None, f"cannot read {_rel(journal)} (FileNotFoundError: broken link)"
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"cannot read {_rel(journal)} ({type(exc).__name__}: {exc})"
    consumed = 0
    for line_number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            return None, (
                f"invalid JSON in {_rel(journal)} line {line_number} ({exc.msg})"
            )
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("year"), (int, str))
            or isinstance(entry.get("year"), bool)
            or not str(entry["year"]).isdecimal()
            or not isinstance(entry.get("doc_id"), str)
            or not entry["doc_id"].strip()
        ):
            return None, (
                f"invalid promotion entry in {_rel(journal)} line {line_number} "
                "(expected year and doc_id)"
            )
        staged_record = staging_root / str(entry["year"]) / f"{entry['doc_id']}.json"
        try:
            staged_record.lstat()
        except FileNotFoundError:
            consumed += 1
        except OSError as exc:
            return None, (
                f"cannot inspect {_rel(staged_record)} "
                f"({type(exc).__name__}: {exc})"
            )
    return consumed, None


def _active_repo_crontab_lines(text: str, repo_prefix: str) -> list[str]:
    lines = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line or line.startswith("#"):
            continue
        if repo_prefix in line:
            lines.append(line)
    return sorted(lines)


def _crontab_contract() -> FreshnessCheck:
    expected = _active_repo_crontab_lines(
        CRONTAB_CONTRACT.read_text().replace("@REPO@", str(REPO)), str(REPO)
    ) if CRONTAB_CONTRACT.exists() else None
    if expected is None:
        return FreshnessCheck(
            "crontab.contract", f"missing {CRONTAB_CONTRACT.relative_to(REPO)}", False
        )
    try:
        probe = subprocess.run(
            ["crontab", "-l"], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return FreshnessCheck.unknown(
            "crontab.contract",
            f"live crontab unavailable ({type(exc).__name__}); deployment not verified",
        )
    if probe.returncode != 0:
        return FreshnessCheck.unknown(
            "crontab.contract",
            f"live crontab unavailable ({probe.stderr.strip()}); deployment not verified",
        )
    live = _active_repo_crontab_lines(probe.stdout, str(REPO))
    if live == expected:
        return FreshnessCheck(
            "crontab.contract", f"{len(live)} repo cron lines match cron/crontab.txt", True
        )
    missing = [line for line in expected if line not in live]
    extra = [line for line in live if line not in expected]
    return FreshnessCheck(
        "crontab.contract",
        f"live crontab drifted from cron/crontab.txt; missing={missing} extra={extra}",
        False,
    )


def main() -> int:
    try:
        read_path = resolve_read_path(CANONICAL)
    except OwnershipError as exc:
        print(f"doctor: read publication unavailable: {exc}; request owner publication")
        return 1
    if not read_path.exists():
        print(f"doctor: canonical database missing: {CANONICAL}")
        return 1
    import duckdb

    canonical = duckdb.connect(str(read_path), read_only=True)
    try:
        results = check(canonical)
    finally:
        canonical.close()

    failed = 0
    print(f"doctor ({date.today().isoformat()}):")
    for row in results:
        print(f"  [{row.mark}] {row.name}: {row.detail}")
        failed += not row.ok
    print(f"doctor: {'ALL PASS' if not failed else f'{failed} CHECK(S) FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
