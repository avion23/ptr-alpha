"""Hunt research: 8-K filing dates and items for traded tickers, from EDGAR submissions.

Input: ``trades.parquet`` (tickers) and a ticker -> CIK table built from the
datacapture ``submissions.jsonl`` cache. Output: ``<out>/eightk.jsonl``, one
line per CIK: {cik, tickers, filings: [[filingDate, items], ...]} for forms
8-K and 8-K/A filed since 2014-01-01. Resumable. Paced below 10 requests/s.

Usage: python scripts/hunt_fetch_8k.py --out DIR --submissions PATH
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

_UA = os.environ.get("SEC_USER_AGENT") or "ptr-alpha research contact@example.com"
_SINCE = "2014-01-01"
_PACE = 0.13


def _get(session: requests.Session, url: str):
    for attempt in range(4):
        started = time.time()
        try:
            response = session.get(url, timeout=30)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            time.sleep(max(0.0, _PACE - (time.time() - started)))
            return response.json()
        except (requests.RequestException, ValueError):
            time.sleep(3 * (attempt + 1))
    return None


def _eightks(block: dict) -> list[list[str]]:
    return [
        [day, items]
        for form, day, items in zip(block["form"], block["filingDate"], block["items"])
        if form in ("8-K", "8-K/A") and day >= _SINCE
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--submissions", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    traded = set(pd.read_parquet(out / "trades.parquet", columns=["ticker"])["ticker"])
    ciks: dict[int, list[str]] = {}
    for line in Path(args.submissions).open():
        record = json.loads(line)
        hit = sorted(traded & {t.upper().replace(".", "-") for t in record.get("tickers") or []})
        if hit:
            ciks[record["cik"]] = hit
    target = out / "eightk.jsonl"
    done = {json.loads(line)["cik"] for line in target.open()} if target.exists() else set()
    todo = [cik for cik in sorted(ciks) if cik not in done]
    print(len(ciks), "ciks", len(todo), "todo", flush=True)
    session = requests.Session()
    session.headers["User-Agent"] = _UA
    with target.open("a") as handle:
        for count, cik in enumerate(todo):
            payload = _get(session, f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
            if payload is None:
                handle.write(json.dumps({"cik": cik, "tickers": ciks[cik], "missing": True}) + "\n")
                continue
            filings = _eightks(payload["filings"]["recent"])
            for older in payload["filings"].get("files", []):
                if older.get("filingTo", "9999") < _SINCE:
                    continue
                block = _get(session, f"https://data.sec.gov/submissions/{older['name']}")
                if block is not None:
                    filings.extend(_eightks(block))
            handle.write(json.dumps({"cik": cik, "tickers": ciks[cik], "filings": sorted(filings)}) + "\n")
            if count % 200 == 0:
                handle.flush()
                print(count, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
