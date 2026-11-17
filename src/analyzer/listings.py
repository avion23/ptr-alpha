"""Directory of US listed securities, including delisted ones, with dated close ranges.

Packaged by ``scripts/build_listing_directory.py`` from the public DoltHub
database ``post-no-preference/stocks``. It answers two questions the SEC ticker
file cannot: which symbols existed that are gone today, and on which dates a
symbol had closes.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from importlib import resources

_FILE = "listed_securities.csv.gz"
_PROVENANCE = "listed_securities.provenance.json"

# Where the issuer name ends and the description of the security begins.
_SECURITY_PART = re.compile(
    r"\s+-\s+|\s+(?=(?:Class\s+[A-Z]\b|Series\s+[A-Z]\b|Common\s+(?:Stock|Shares?|Units?)|"
    r"Ordinary\s+Shares?|Capital\s+Stock|American\s+Depositary|Depositary\s+(?:Shares?|Receipts?)|"
    r"Shares\s+of\s+Beneficial|Subordinate\s+Voting|Limited\s+Voting|Units?\b|Warrants?\b|"
    r"Rights?\b|ADS\b|ADR\b|\d+(?:\.\d+)?\s*%))",
    re.IGNORECASE,
)
_KINDS = (
    ("warrant", re.compile(r"\bwarrants?\b", re.IGNORECASE)),
    ("right", re.compile(r"\brights?\b(?!\s+reserved)", re.IGNORECASE)),
    ("preferred", re.compile(r"\bpreferred\b|\bpfd\b|\d\s*%|\bpreference\b", re.IGNORECASE)),
    ("note", re.compile(r"\bnotes?\b|\bdebentures?\b|\bbonds?\b", re.IGNORECASE)),
    ("unit", re.compile(r"\bunits?\b(?!\s+representing)(?<!common\sunit)(?<!common\sunits)", re.IGNORECASE)),
    ("adr", re.compile(r"\bamerican\s+depositary\b|\bADSs?\b|\bADRs?\b|\bdepositary\s+(?:shares?|receipts?)\b", re.IGNORECASE)),
    ("fund", re.compile(r"\bfund\b", re.IGNORECASE)),
)
_CLASS = re.compile(r"\b(?:Class|Series)\s+([A-Z])\b", re.IGNORECASE)


def issuer_part(name: str) -> str:
    """The issuer name at the front of a listing name (``Apple Inc. - Common Stock`` -> ``Apple Inc.``)."""
    return _SECURITY_PART.split(name, maxsplit=1)[0].strip(" ,-")


def security_kind(name: str, *, is_etf: bool) -> str:
    """``etf``, ``warrant``, ``right``, ``preferred``, ``note``, ``unit``, ``adr``, ``fund`` or ``common``."""
    if is_etf:
        return "etf"
    for kind, pattern in _KINDS:
        if pattern.search(name):
            return kind
    return "common"


def share_class(name: str) -> str:
    """The class or series letter named in a listing name, else ``""``."""
    found = _CLASS.search(name)
    return found.group(1).upper() if found else ""


@dataclass(frozen=True, slots=True)
class ListedSecurity:
    symbol: str
    name: str
    issuer_name: str
    kind: str
    share_class: str
    last_seen: date | None
    close_ranges: tuple[tuple[date, date], ...]

    def has_closes_on(self, day: date) -> bool:
        """Whether ``day`` falls inside a date range the symbol has closes for."""
        return any(start <= day <= end for start, end in self.close_ranges)

    def named_on(self, day: date) -> bool:
        """Whether the stored name can be trusted for ``day``.

        The name is the last one the exchange published, so it describes the
        symbol's last close range only; an earlier range may be another company.
        """
        return bool(self.close_ranges) and self.close_ranges[-1][0] <= day <= self.close_ranges[-1][1]


@lru_cache(maxsize=1)
def listed_securities() -> dict[str, ListedSecurity]:
    """Every packaged security by symbol (class shares spelled ``BRK-B``)."""
    folder = resources.files("analyzer") / "resources"
    raw = gzip.decompress((folder / _FILE).read_bytes())
    pinned = json.loads((folder / _PROVENANCE).read_text())["csv_sha256"]
    actual = hashlib.sha256(raw).hexdigest()
    if actual != pinned:
        raise ValueError(f"listed securities hash mismatch: {actual} != pinned {pinned}")
    securities = {}
    for row in csv.DictReader(io.StringIO(raw.decode())):
        ranges = tuple(
            (date.fromisoformat(start), date.fromisoformat(end))
            for start, end in (part.split(":") for part in row["close_ranges"].split(";") if part)
        )
        securities[row["symbol"]] = ListedSecurity(
            symbol=row["symbol"],
            name=row["name"],
            issuer_name=row["issuer_name"],
            kind=row["kind"],
            share_class=row["share_class"],
            last_seen=date.fromisoformat(row["last_seen"]) if row["last_seen"] else None,
            close_ranges=ranges,
        )
    return securities
