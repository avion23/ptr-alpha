"""Build the packaged ticker -> SIC table used for sector benchmarks.

A ticker with a current SEC registrant takes that registrant's SIC code
(``sec_issuers.csv.gz``). A delisted symbol has no SEC ticker any more: its
listing name is matched to exactly one EDGAR registrant name
(https://www.sec.gov/Archives/edgar/cik-lookup-data.txt, current and former
names) and takes the SIC code of that registrant's submissions record.

Usage:
    python scripts/build_ticker_sic.py --cache <dir>     (same cache as build_sec_issuers.py)

Writes ``src/analyzer/resources/ticker_sic.csv.gz`` and its provenance file.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from analyzer.listings import listed_securities
from analyzer.name_directory import name_tokens
if __package__:
    from .build_sec_issuers import CIK_LOOKUP_URL, RESOURCES, _get, fetch_submissions
else:
    if str(_REPO_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    from build_sec_issuers import CIK_LOOKUP_URL, RESOURCES, _get, fetch_submissions


def _joined(name: str) -> str:
    return "".join(name_tokens(name)[0])


def delisted_ciks(lookup_file: Path, have: set[str]) -> dict[str, int]:
    """Symbol -> CIK for listed equities without a current SEC ticker, by unique name."""
    wanted: dict[str, list[str]] = defaultdict(list)
    for security in listed_securities().values():
        if security.symbol not in have and security.kind in {"common", "adr"}:
            key = _joined(security.issuer_name)
            if key:
                wanted[key].append(security.symbol)
    found: dict[str, set[int]] = defaultdict(set)
    with lookup_file.open(encoding="latin-1") as lines:
        for line in lines:
            parts = line.rstrip("\n").rsplit(":", 2)
            if len(parts) == 3 and parts[0]:
                key = _joined(parts[0])
                if key in wanted:
                    found[key].add(int(parts[1]))
    return {
        symbol: next(iter(ciks))
        for key, ciks in found.items() if len(ciks) == 1
        for symbol in wanted[key]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    lookup_file = args.cache / "cik-lookup-data.txt"
    if not lookup_file.exists():
        lookup_file.write_bytes(_get(CIK_LOOKUP_URL) or b"")
    issuers = list(csv.DictReader(io.StringIO(
        gzip.decompress((RESOURCES / "sec_issuers.csv.gz").read_bytes()).decode()
    )))
    rows = {}
    for issuer in issuers:
        for ticker in issuer["tickers"].split():
            if issuer["sic"]:
                rows[ticker] = (ticker, int(issuer["cik"]), int(issuer["sic"]), "sec_ticker")
    current = {ticker for issuer in issuers for ticker in issuer["tickers"].split()}
    # An old symbol of a registrant that still files (FB of Meta): its listing name is
    # one of the registrant's current or former names.
    registrants: dict[str, set[int]] = defaultdict(set)
    for issuer in issuers:
        for name in [issuer["name"]] + [item[0] for item in json.loads(issuer["former_names"] or "[]")]:
            registrants[_joined(name)].add(int(issuer["cik"]))
    sic_of = {int(issuer["cik"]): issuer["sic"] for issuer in issuers}
    renamed = 0
    for security in listed_securities().values():
        ciks = registrants.get(_joined(security.issuer_name), ())
        if security.symbol not in rows and security.kind in {"common", "adr"} and len(ciks) == 1:
            cik = next(iter(ciks))
            if sic_of[cik]:
                rows[security.symbol] = (security.symbol, cik, int(sic_of[cik]), "registrant_name")
                renamed += 1
    matched = delisted_ciks(lookup_file, current | set(rows))
    submissions = fetch_submissions(sorted(set(matched.values())), args.cache / "submissions.jsonl")
    for symbol, cik in matched.items():
        sic = (submissions.get(cik) or {}).get("sic")
        if sic:
            rows[symbol] = (symbol, cik, int(sic), "listing_name")
    frame = pd.DataFrame(sorted(rows.values()), columns=["ticker", "cik", "sic", "source"])
    raw = frame.to_csv(index=False, lineterminator="\n").encode()
    (RESOURCES / "ticker_sic.csv.gz").write_bytes(gzip.compress(raw, mtime=0))
    provenance = {
        "sources": ["sec_issuers.csv.gz", "listed_securities.csv.gz", CIK_LOOKUP_URL,
                    "https://data.sec.gov/submissions/CIK##########.json"],
        "retrieved": date.today().isoformat(),
        "sic_point_in_time": False,
        "tickers": len(frame),
        "by_source": frame["source"].value_counts().to_dict(),
        "delisted_symbols_name_matched": len(matched),
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
    }
    (RESOURCES / "ticker_sic.provenance.json").write_text(
        json.dumps(provenance, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps({k: provenance[k] for k in ("tickers", "by_source", "delisted_symbols_name_matched")}))


if __name__ == "__main__":
    main()
