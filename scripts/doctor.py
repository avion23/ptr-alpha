"""On-demand fail-loud freshness doctor for the canonical database.

Exits nonzero when the pipeline has stopped feeding canonical: stale or frozen
served prices, stale House ingestion, or a drop in comparable price
generations. Read-only on the database; writes only the comparable-count
baseline file on passing comparable checks.

End-product freshness lives in src/analyzer/freshness.py so the operator's
``health`` command and this script share one implementation. Missing evidence is
reported UNKNOWN (counts as a failure), never green.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for _entry in (str(REPO), str(REPO / "src")):
        if _entry not in sys.path:
            sys.path.insert(0, _entry)

from analyzer.freshness import FreshnessCheck, data_health_warnings, monitoring_checks  # noqa: E402
from analyzer.persistence.price_repository import Comparability  # noqa: E402
from analyzer.persistence.ownership import OwnershipError, resolve_read_path  # noqa: E402

CANONICAL = Path(os.environ.get("DOCTOR_CANONICAL", str(REPO / "data" / "congress.duckdb")))
COMPARABLE_STATE = Path(
    os.environ.get("DOCTOR_COMPARABLE_STATE", str(REPO / "data" / "alerts" / "doctor-comparable.json"))
)

COMPARABLE_MAX_DROP = 0.10


def check(canonical, today: date) -> list[FreshnessCheck]:
    return [
        *monitoring_checks(canonical, today),
        _comparable_prices(canonical),
    ]


def health_warnings(canonical) -> list[FreshnessCheck]:
    return data_health_warnings(canonical)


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-loud freshness doctor")
    parser.parse_args(argv if argv is not None else [])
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
        warnings = health_warnings(canonical)
    finally:
        canonical.close()

    failed = 0
    print(f"doctor ({today.isoformat()}):")
    for row in results:
        print(f"  [{row.mark}] {row.name}: {row.detail}")
        failed += not row.ok
    warn_rows = [row for row in warnings if not row.ok]
    if warn_rows:
        print("warnings (non-blocking data health):")
        for row in warn_rows:
            print(f"  [WARN] {row.name}: {row.detail}")
    print(f"doctor: {'ALL PASS' if not failed else f'{failed} CHECK(S) FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
