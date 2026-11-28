"""Fail-loud freshness doctor for the canonical database and cron artifacts.

Exits nonzero when the pipeline has silently stopped feeding canonical:
stale or frozen served prices, stale House ingestion, a drop in comparable
price generations, a dead daily-doctor heartbeat, or a live crontab that
drifted from the tracked contract (cron/crontab.txt). Read-only on the
database; writes the comparable-count baseline file on passing comparable
checks, and writes the heartbeat file after checks run when invoked with
``--write-heartbeat``.

End-product freshness lives in src/analyzer/freshness.py so the operator's
``health`` command and this cron share one implementation. Missing evidence is
reported UNKNOWN (counts as a failure), never green.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for _entry in (str(REPO), str(REPO / "src")):
        if _entry not in sys.path:
            sys.path.insert(0, _entry)

from analyzer.freshness import FreshnessCheck, monitoring_checks  # noqa: E402
from analyzer.persistence.price_repository import Comparability  # noqa: E402
from analyzer.persistence.ownership import OwnershipError, resolve_read_path  # noqa: E402

CANONICAL = Path(os.environ.get("DOCTOR_CANONICAL", str(REPO / "data" / "congress.duckdb")))
HEARTBEAT = Path(
    os.environ.get("DOCTOR_HEARTBEAT", str(REPO / "data" / "alerts" / "doctor-last-run"))
)
COMPARABLE_STATE = Path(
    os.environ.get("DOCTOR_COMPARABLE_STATE", str(REPO / "data" / "alerts" / "doctor-comparable.json"))
)
CRONTAB_CONTRACT = REPO / "cron" / "crontab.txt"

# Daily doctor cadence plus slack before "the monitor itself is dead".
HEARTBEAT_MAX_AGE_HOURS = 36
COMPARABLE_MAX_DROP = 0.10

def check(canonical, today: date) -> list[FreshnessCheck]:
    return [
        *monitoring_checks(canonical, today),
        _comparable_prices(canonical),
        _heartbeat(),
        _crontab_contract(),
    ]


def _comparable_prices(conn, state_path: Path | None = None) -> FreshnessCheck:
    """Fail when comparable price generations fall >10% below the last good run.

    Measured failure: a weekly cron took comparable from 2323 to 840. The
    baseline advances only on a passing run, so a regression stays red until it
    recovers or the operator deletes the state file.
    """
    name = "prices.comparable"
    state_path = state_path or COMPARABLE_STATE
    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM price_generation_state WHERE comparability = ?",
            [Comparability.COMPARABLE.value],
        ).fetchone()[0]
    except Exception as exc:
        return FreshnessCheck.unknown(name, f"unavailable: {type(exc).__name__}: {exc}")
    previous = None
    if state_path.exists():
        previous = json.loads(state_path.read_text())["comparable"]
    if previous is not None and count < previous * (1 - COMPARABLE_MAX_DROP):
        return FreshnessCheck(
            name,
            f"comparable {count} is more than {COMPARABLE_MAX_DROP:.0%} below last good "
            f"{previous}; delete {_rel(state_path)} to accept the new level",
            False,
        )
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({"comparable": count}))
    return FreshnessCheck(
        name, f"comparable {count} (last good {previous if previous is not None else 'none'})", True
    )


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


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


def _active_repo_crontab_lines(text: str, repo_prefix: str) -> list[str]:
    lines = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line or line.startswith("#"):
            continue
        if repo_prefix in line:
            lines.append(line)
    return sorted(lines)


def installed_checkout(repo: Path) -> Path:
    """The checkout the cron jobs are installed for: the main checkout of ``repo``.

    In a linked git worktree ``.git`` is a file naming
    ``<main checkout>/.git/worktrees/<name>``; cron/install.sh is run from the
    main checkout, so the live crontab carries that path. Measured 2026-11-17:
    the doctor run from a worktree reported all three jobs missing while the
    live crontab held them under the main checkout's path.
    """
    marker = repo / ".git"
    if not marker.is_file():
        return repo
    gitdir = Path(marker.read_text().split("gitdir:", 1)[1].strip())
    if gitdir.parent.name != "worktrees":
        return repo
    return gitdir.parent.parent.parent


def _crontab_contract() -> FreshnessCheck:
    root = installed_checkout(REPO)
    expected = _active_repo_crontab_lines(
        CRONTAB_CONTRACT.read_text().replace("@REPO@", str(root)), str(root)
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
    live = _active_repo_crontab_lines(probe.stdout, str(root))
    if live == expected:
        return FreshnessCheck(
            "crontab.contract",
            f"{len(live)} cron lines of {root} match cron/crontab.txt",
            True,
        )
    missing = [line for line in expected if line not in live]
    extra = [line for line in live if line not in expected]
    return FreshnessCheck(
        "crontab.contract",
        f"live crontab drifted from cron/crontab.txt for {root}; missing={missing} extra={extra}",
        False,
    )


def _write_heartbeat(path: Path | None = None) -> None:
    target = path or HEARTBEAT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{int(time.time())}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-loud freshness doctor")
    parser.add_argument(
        "--write-heartbeat",
        action="store_true",
        help="update the heartbeat file after checks run",
    )
    args = parser.parse_args(argv if argv is not None else [])
    try:
        read_path = resolve_read_path(CANONICAL)
    except OwnershipError as exc:
        print(f"doctor: read publication unavailable: {exc}; request owner publication")
        return 1
    if not read_path.exists():
        print(f"doctor: canonical database missing: {CANONICAL}")
        return 1
    import duckdb

    today = date.today()
    canonical = duckdb.connect(str(read_path), read_only=True)
    try:
        results = check(canonical, today)
    finally:
        canonical.close()

    failed = 0
    print(f"doctor ({today.isoformat()}):")
    for row in results:
        print(f"  [{row.mark}] {row.name}: {row.detail}")
        failed += not row.ok
    print(f"doctor: {'ALL PASS' if not failed else f'{failed} CHECK(S) FAILED'}")
    if args.write_heartbeat:
        _write_heartbeat()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
