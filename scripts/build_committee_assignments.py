"""Build quarterly committee assignments from the public congress-legislators git history.

Source: https://github.com/unitedstates/congress-legislators (public domain, CC0),
file ``committee-membership-current.yaml``. For every quarter start from 2014-01-01
the file is read at the last commit before that day, so an assignment row
was public before the quarter it is used in.

Usage:
    python scripts/build_committee_assignments.py --repo <clone dir> [--clone]

Writes ``src/analyzer/resources/committee_assignments.csv.gz`` and
``committee_assignments.provenance.json`` (upstream head, per-quarter commit,
sha256 of the output).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import subprocess
from datetime import date
from pathlib import Path

import yaml

UPSTREAM = "https://github.com/unitedstates/congress-legislators"
MEMBERSHIP_FILE = "committee-membership-current.yaml"
COMMITTEE_FILES = ("committees-current.yaml", "committees-historical.yaml")
RESOURCES = Path(__file__).resolve().parents[1] / "src" / "analyzer" / "resources"
FIRST_QUARTER = date(2014, 1, 1)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def quarter_starts(first: date, last: date) -> list[date]:
    quarters, day = [], first
    while day <= last:
        quarters.append(day)
        day = date(day.year + (day.month == 10), (day.month + 3 - 1) % 12 + 1, 1)
    return quarters


def membership_rows(text: str) -> list[tuple[str, str, str]]:
    """(bioguide, committee id, parent committee id) from one membership file."""
    rows = set()
    for committee_id, members in (yaml.safe_load(text) or {}).items():
        # Thomas ids: four characters name a full committee, two more a subcommittee.
        parent = committee_id[:4]
        for member in members or []:
            bioguide = member.get("bioguide")
            if bioguide:
                rows.add((bioguide, committee_id, parent))
    return sorted(rows)


def committee_names(repo: Path) -> dict[str, str]:
    names: dict[str, str] = {}
    for file_name in COMMITTEE_FILES:
        for committee in yaml.safe_load((repo / file_name).read_text()) or []:
            thomas_id = committee.get("thomas_id")
            if not thomas_id:
                continue
            names.setdefault(thomas_id, committee.get("name", ""))
            for sub in committee.get("subcommittees") or []:
                names.setdefault(thomas_id + sub["thomas_id"], sub.get("name", ""))
    return names


def build(repo: Path, last: date) -> tuple[bytes, dict]:
    names = committee_names(repo)
    head = _git(repo, "rev-parse", "HEAD").strip()
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["quarter_start", "bioguide", "committee", "parent", "committee_name"])
    quarters = {}
    for quarter in quarter_starts(FIRST_QUARTER, last):
        found = _git(
            repo, "log", "-1", "--format=%H %cI",
            f"--before={quarter.isoformat()}T00:00:00Z", "--", MEMBERSHIP_FILE,
        ).split()
        if not found:
            quarters[quarter.isoformat()] = None
            continue
        commit, committed = found
        rows = membership_rows(_git(repo, "show", f"{commit}:{MEMBERSHIP_FILE}"))
        for bioguide, committee_id, parent in rows:
            writer.writerow(
                [quarter.isoformat(), bioguide, committee_id, parent, names.get(committee_id, "")]
            )
        quarters[quarter.isoformat()] = {"commit": commit, "committed": committed, "rows": len(rows)}
    raw = buffer.getvalue().encode()
    payload = gzip.compress(raw, mtime=0)
    provenance = {
        "source": UPSTREAM,
        "file": MEMBERSHIP_FILE,
        "license": "CC0 1.0 (public domain dedication, see upstream LICENSE)",
        "upstream_head": head,
        "rule": "file content at the last commit strictly before each quarter start (UTC)",
        "semantics": "a quarter with no row for a member means no assignment was listed; "
        "a quarter mapped to null had no upstream file yet",
        "quarters": quarters,
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
    }
    return payload, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--clone", action="store_true", help="clone upstream into --repo first")
    parser.add_argument("--last", type=date.fromisoformat, default=date.today())
    args = parser.parse_args()
    if args.clone:
        subprocess.run(["git", "clone", "--quiet", UPSTREAM, str(args.repo)], check=True)
    payload, provenance = build(args.repo, args.last)
    RESOURCES.mkdir(parents=True, exist_ok=True)
    (RESOURCES / "committee_assignments.csv.gz").write_bytes(payload)
    (RESOURCES / "committee_assignments.provenance.json").write_text(
        json.dumps(provenance, indent=1, sort_keys=True) + "\n"
    )
    known = [q for q, v in provenance["quarters"].items() if v]
    print(json.dumps({"quarters": len(known), "first": known[0], "last": known[-1],
                      "rows": sum(v["rows"] for v in provenance["quarters"].values() if v),
                      "upstream_head": provenance["upstream_head"]}))


if __name__ == "__main__":
    main()
