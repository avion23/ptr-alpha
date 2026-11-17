"""Build the packaged SEC issuer table: tickers, dated names and SIC code per CIK.

Sources (official, public): https://www.sec.gov/files/company_tickers.json,
https://data.sec.gov/submissions/CIK##########.json and, to count how many
registrants have carried a former name,
https://www.sec.gov/Archives/edgar/cik-lookup-data.txt. EDGAR asks for a contact
in the User-Agent; it is read from ``SEC_USER_AGENT``. Requests are paced at
five per second, half of EDGAR's limit.

Usage:
    python scripts/build_sec_issuers.py --cache <dir> [--extra-ciks <file>]

``--cache`` keeps the ticker file and one JSON line per fetched CIK, so a rerun
only fetches what is missing. ``--extra-ciks`` adds CIKs that have no current
ticker (delisted issuers) so their SIC code is packaged too. Writes
``src/analyzer/resources/sec_issuers.csv.gz`` and its provenance file.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from analyzer.name_directory import name_tokens

RESOURCES = _REPO_ROOT / "src" / "analyzer" / "resources"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
CIK_LOOKUP_URL = "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
_KEPT = ("name", "tickers", "exchanges", "sic", "sicDescription", "entityType", "formerNames")


def _get(url: str) -> bytes | None:
    request = Request(url, headers={"User-Agent": os.environ["SEC_USER_AGENT"]})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=30) as response:
                return response.read()
        except HTTPError as error:
            if error.code == 404:
                return None
            time.sleep(3 * (attempt + 1))
        except OSError:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"EDGAR request failed four times: {url}")


def fetch_submissions(ciks: list[int], cache: Path) -> dict[int, dict]:
    """Submissions fields per CIK; fetched once and appended to the cache file."""
    known: dict[int, dict] = {}
    if cache.exists():
        with cache.open() as lines:
            for line in lines:
                record = json.loads(line)
                known[record["cik"]] = record
    with cache.open("a") as out:
        for cik in ciks:
            if cik in known:
                continue
            started = time.monotonic()
            payload = _get(SUBMISSIONS_URL.format(cik=cik))
            record = {"cik": cik, "missing": True}
            if payload is not None:
                body = json.loads(payload)
                record = {"cik": cik, **{key: body.get(key) for key in _KEPT}}
            known[cik] = record
            out.write(json.dumps(record) + "\n")
            out.flush()
            time.sleep(max(0.0, 0.2 - (time.monotonic() - started)))
    return known


def name_owners(lookup_file: Path, names: set[str]) -> dict[str, set[int]]:
    """CIKs of every EDGAR registrant (current or former name) per normalised name."""
    wanted = {"".join(name_tokens(name)[0]) for name in names}
    owners: dict[str, set[int]] = defaultdict(set)
    with lookup_file.open(encoding="latin-1") as lines:
        for line in lines:
            parts = line.rstrip("\n").rsplit(":", 2)
            if len(parts) == 3 and parts[0]:
                key = "".join(name_tokens(parts[0])[0])
                if key in wanted:
                    owners[key].add(int(parts[1]))
    return owners


def issuer_rows(
    tickers: dict, submissions: dict[int, dict], extra: list[int], lookup_file: Path
) -> pd.DataFrame:
    listed: dict[int, list[str]] = {}
    titles: dict[int, str] = {}
    for entry in tickers.values():
        cik = int(entry["cik_str"])
        listed.setdefault(cik, []).append(entry["ticker"].upper())
        titles.setdefault(cik, entry["title"])
    owners = name_owners(lookup_file, {
        item["name"] for record in submissions.values() for item in record.get("formerNames") or []
    })
    rows = []
    for cik in sorted(set(listed) | set(extra)):
        record = submissions.get(cik) or {}
        # Fourth field: how many other EDGAR registrants have carried the same name.
        former = [
            [item["name"], (item.get("from") or "")[:10], (item.get("to") or "")[:10],
             len(owners.get("".join(name_tokens(item["name"])[0]), set()) - {cik})]
            for item in record.get("formerNames") or []
        ]
        rows.append({
            "cik": cik,
            "tickers": " ".join(listed.get(cik, [])),
            "name": record.get("name") or titles.get(cik, ""),
            # The current name came into use when the last former name ended.
            "name_since": max((item[2] for item in former if item[2]), default=""),
            "sic": record.get("sic") or "",
            "sic_description": record.get("sicDescription") or "",
            "former_names": json.dumps(former, separators=(",", ":")),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--extra-ciks", type=Path)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    tickers_file = args.cache / "company_tickers.json"
    if not tickers_file.exists():
        tickers_file.write_bytes(_get(TICKERS_URL) or b"")
    tickers_bytes = tickers_file.read_bytes()
    tickers = json.loads(tickers_bytes)
    extra = [int(x) for x in args.extra_ciks.read_text().split()] if args.extra_ciks else []
    ciks = sorted({int(entry["cik_str"]) for entry in tickers.values()} | set(extra))
    submissions = fetch_submissions(ciks, args.cache / "submissions.jsonl")
    lookup_file = args.cache / "cik-lookup-data.txt"
    if not lookup_file.exists():
        lookup_file.write_bytes(_get(CIK_LOOKUP_URL) or b"")
    frame = issuer_rows(tickers, submissions, extra, lookup_file)
    raw = frame.to_csv(index=False, lineterminator="\n").encode()
    (RESOURCES / "sec_issuers.csv.gz").write_bytes(gzip.compress(raw, mtime=0))
    provenance = {
        "sources": [TICKERS_URL, SUBMISSIONS_URL, CIK_LOOKUP_URL],
        "retrieved": date.today().isoformat(),
        "company_tickers_sha256": hashlib.sha256(tickers_bytes).hexdigest(),
        "issuers": len(frame),
        "with_ticker": int(frame["tickers"].ne("").sum()),
        "with_sic": int(frame["sic"].ne("").sum()),
        "sic_point_in_time": False,
        "note": "sic is the code EDGAR reports today; names are dated by EDGAR's formerNames",
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
    }
    (RESOURCES / "sec_issuers.provenance.json").write_text(
        json.dumps(provenance, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps({k: provenance[k] for k in ("issuers", "with_ticker", "with_sic")}))


if __name__ == "__main__":
    main()
