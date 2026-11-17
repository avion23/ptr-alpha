"""Committee assignments by calendar quarter, from the packaged public resource.

Built by ``scripts/build_committee_assignments.py`` from the congress-legislators
git history: each quarter holds the membership file as it stood at the last
upstream commit before the quarter began, so every answer was public before the
date it is asked for.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from datetime import date
from functools import lru_cache
from importlib import resources

_FILE = "committee_assignments.csv.gz"
_PROVENANCE = "committee_assignments.provenance.json"


def quarter_start(day: date) -> date:
    return date(day.year, 3 * ((day.month - 1) // 3) + 1, 1)


@lru_cache(maxsize=1)
def _assignments() -> dict[tuple[date, str], frozenset[str]]:
    folder = resources.files("analyzer") / "resources"
    raw = gzip.decompress((folder / _FILE).read_bytes())
    pinned = json.loads((folder / _PROVENANCE).read_text())["csv_sha256"]
    actual = hashlib.sha256(raw).hexdigest()
    if actual != pinned:
        raise ValueError(f"committee assignments hash mismatch: {actual} != pinned {pinned}")
    grouped: dict[tuple[date, str], set[str]] = {}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        key = (date.fromisoformat(row["quarter_start"]), row["bioguide"])
        grouped.setdefault(key, set()).add(row["committee"])
    return {key: frozenset(value) for key, value in grouped.items()}


def committee_assignments(bioguide: str, day: date) -> frozenset[str] | None:
    """Committee and subcommittee ids (Thomas ids, e.g. ``HSAP``, ``HSAP02``) of a member.

    The answer is the membership list published before the quarter containing
    ``day``. ``None`` means the list of that quarter has no row for the member:
    the upstream file is emptied and refilled at the start of each Congress, so
    absence is unknown, not "sits on no committee".
    """
    return _assignments().get((quarter_start(day), bioguide))
