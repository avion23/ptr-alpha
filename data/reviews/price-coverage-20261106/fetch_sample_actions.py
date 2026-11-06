"""Bounded primary-source action audit of the already-fixed 40-episode sample."""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import requests


def fetch(row):
    provider = {"FB": "META", "BK": "BNY", "BLL": "BALL", "SQ": "XYZ", "ANTM": "ELV", "WLTW": "WTW", "MMC": "MRSH", "UTX": "RTX"}.get(row["ticker"], row["ticker"])
    entry = datetime.fromisoformat(row["entry_date"]).replace(tzinfo=UTC)
    exit_date = datetime.fromisoformat(row["exit_date"]).replace(tzinfo=UTC)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{provider}"
    parameters = {"period1": int((entry-timedelta(days=7)).timestamp()), "period2": int((exit_date+timedelta(days=2)).timestamp()), "interval": "1d", "events": "div,splits"}
    base = {"episode_id": row["episode_id"], "ticker": row["ticker"], "provider": provider,
            "entry_date": row["entry_date"], "exit_date": row["exit_date"], "source": "Yahoo (same primary source, not independent)"}
    try:
        response = requests.get(url, params=parameters, headers={"User-Agent": "agent-local market-data audit"}, timeout=45)
        base.update(url=response.url, http_status=response.status_code)
        response.raise_for_status()
        chart = response.json()["chart"]
        if chart.get("error") or not chart.get("result"):
            return dict(base, error=chart.get("error") or "no chart result")
        result = chart["result"][0]
        events = []
        for kind, items in result.get("events", {}).items():
            for item in items.values():
                day = datetime.fromtimestamp(item["date"], UTC).date().isoformat()
                if row["entry_date"] <= day <= row["exit_date"]:
                    events.append({"type": kind, "date": day, **item})
        quote = result["indicators"]["quote"][0]["close"]
        adjusted = result["indicators"].get("adjclose", [{}])[0].get("adjclose", [])
        endpoints = {}
        for index, stamp in enumerate(result.get("timestamp", [])):
            day = datetime.fromtimestamp(stamp, UTC).date().isoformat()
            if day in {row["entry_date"], row["exit_date"]}:
                endpoints[day] = {"split_adjusted_close": quote[index], "adjusted_close": adjusted[index] if index < len(adjusted) else None}
        return dict(base, events=events, endpoints=endpoints, currency=result.get("meta", {}).get("currency"), name=result.get("meta", {}).get("longName"))
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        return dict(base, error=f"{type(exc).__name__}: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with args.sample.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 40:
        raise ValueError("Expected the fixed 40-row sample")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch, rows))
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"sampled": len(results), "primary_source_reachable": sum("error" not in r for r in results), "errors": sum("error" in r for r in results), "independent_source": False}))


if __name__ == "__main__":
    main()
