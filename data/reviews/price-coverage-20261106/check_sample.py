#!/usr/bin/env python3
"""Select and check a deterministic recovered-episode sample using CSV only.

Input columns: person_id,ticker,transaction_date,q1,entry_date,exit_date,
entry_adjusted_close,exit_adjusted_close,generation,recovery_cause. An optional
episode_id is preferred; otherwise person_id+ticker+transaction_date form the
unique stable key. q1 accepts true/false, 1/0, yes/no, or Q1/not-Q1.

Optional --actions CSV columns: person_id,ticker,transaction_date,status,
action_date,action_type,action_value,source,source_url,window_start,window_end,
note. Each confirmed event is one row with status=verified; a checked no-action
window is one row with status=verified_none and window_start/window_end matching
the episode's actual entry/exit dates. Yahoo/yfinance evidence is not
independent. If the input uses episode_id, include that same episode_id in each
sidecar.

Optional --second-source CSV columns: person_id,ticker,transaction_date,
status,source,source_url,basis,basis_source_url,entry_date,
entry_adjusted_close,exit_date,exit_adjusted_close,note. status=available is
comparable only when basis is total_return_adjusted, basis_source_url documents
that basis, dates match, and source is not Yahoo/yfinance. Returns are compared
rounded to four decimal places. A failed public-source attempt can be recorded
with status=unreachable; without evidence the result is source_unverified,
never an assumed match. Do not put keyed/paid sources or credentials in sidecars.

The SHA256 sample rank depends only on the episode key, seed and Q1 membership.
Prices, returns, actions and source evidence are read only after IDs are fixed.
SEED=40 and SAMPLE_SIZE=40 are fixed in code; there is no sweep option. No
network or database access is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import date
from pathlib import Path
from urllib.parse import urlparse


SEED = 40
SAMPLE_SIZE = 40
INPUT_FIELDS = {
    "person_id", "ticker", "transaction_date", "q1", "entry_date", "exit_date",
    "entry_adjusted_close", "exit_adjusted_close", "generation", "recovery_cause",
}
KEY_FIELDS = ("person_id", "ticker", "transaction_date")
TRUE = {"1", "true", "t", "yes", "y", "q1"}
FALSE = {"0", "false", "f", "no", "n", "not-q1", ""}
OUT_FIELDS = [
    "seed", "sample_rank", "sample_size", "candidate_count", "population_sha256",
    "episode_id", "selection_sha256", "person_id", "ticker", "transaction_date", "q1", "entry_date",
    "entry_adjusted_close", "exit_date", "exit_adjusted_close", "generation",
    "recovery_cause", "return_status", "adjusted_90d_return", "abs_return_gt_100pct",
    "actions_status", "actions_json", "actions_note", "second_source_status",
    "second_source", "second_source_basis", "second_source_url",
    "second_source_basis_url", "second_source_entry_date",
    "second_source_entry_adjusted_close", "second_source_exit_date",
    "second_source_exit_adjusted_close", "second_source_return",
    "second_source_return_delta", "second_source_note",
]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: missing CSV header")
        return list(reader)


def _key(row: dict[str, str]) -> str:
    if row.get("episode_id", "").strip():
        return row["episode_id"].strip()
    values = [row.get(field, "").strip() for field in KEY_FIELDS]
    if not all(values):
        raise ValueError("episode key requires episode_id or person_id,ticker,transaction_date")
    values[1] = values[1].upper()
    values[2] = date.fromisoformat(values[2]).isoformat()
    return json.dumps(values, ensure_ascii=True, separators=(",", ":"))


def _is_q1(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in TRUE:
        return True
    if normalized in FALSE:
        return False
    raise ValueError(f"unsupported q1 value {value!r}; use true/false, 1/0, yes/no, or Q1/not-Q1")


def _rank(seed: int, episode_id: str) -> str:
    payload = f"price-coverage/v1/seed={seed}\0{episode_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def _select(rows: list[dict[str, str]], seed: int, size: int):
    """Select using only stable IDs and Q1 membership; do not inspect outcomes."""
    indexed = []
    seen = set()
    for row in rows:
        episode_id = _key(row)
        if episode_id in seen:
            raise ValueError(f"duplicate episode key: {episode_id}")
        seen.add(episode_id)
        if _is_q1(row.get("q1", "")):
            indexed.append(( _rank(seed, episode_id), episode_id, row))
    indexed.sort(key=lambda item: (item[0], item[1]))
    population_hash = hashlib.sha256(
        "\n".join(sorted(item[1] for item in indexed)).encode()
    ).hexdigest()
    return indexed[:size], len(indexed), population_hash


def _price(value: str, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive finite number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be a positive finite number, got {value!r}")
    return number


def _date(value: str, label: str) -> str:
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError as exc:
        raise ValueError(f"{label} must be YYYY-MM-DD, got {value!r}") from exc


def _independent_url(source: str, source_url: str) -> bool:
    parsed = urlparse(source_url)
    host = parsed.hostname or ""
    label = source.lower().replace("-", "").replace("_", "")
    query = parsed.query.lower()
    if any(
        part.split("=", 1)[0] in {"key", "apikey", "api_key", "token", "auth", "signature"}
        for part in query.split("&") if part
    ):
        return False
    if "alphavantage" in label or host.endswith("alphavantage.co") or host == "data.nasdaq.com":
        return False
    return (
        parsed.scheme == "https"
        and bool(host)
        and not ("yahoo" in label or "yfinance" in label)
        and not _is_yahoo(source, source_url)
    )


def _is_yahoo(source: str, source_url: str) -> bool:
    host = urlparse(source_url).hostname or ""
    label = source.lower()
    return (
        "yahoo" in label or "yfinance" in label or host == "yahoo.com"
        or host.endswith(".yahoo.com") or host.endswith(".yahooapis.com")
    )


def _sidecar(path: Path | None) -> dict[str, list[dict[str, str]]]:
    if path is None:
        return {}
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in _read_csv(path):
        grouped.setdefault(_key(row), []).append(row)
    return grouped


def _actions(episode_id: str, evidence: dict[str, list[dict[str, str]]],
             entry_date: str, exit_date: str):
    rows = evidence.get(episode_id, [])
    if not rows:
        return "source_unverified", "[]", "No independent issuer/exchange action evidence supplied"
    states = {row.get("status", "").strip().lower() for row in rows}
    if states == {"unreachable"}:
        return "unreachable", "[]", "; ".join(filter(None, (r.get("note", "").strip() for r in rows)))
    if states == {"verified_none"}:
        row = rows[0]
        try:
            window = (_date(row.get("window_start", ""), "actions window_start"),
                      _date(row.get("window_end", ""), "actions window_end"))
        except ValueError:
            return "source_unverified", "[]", "No-action claim lacks a valid checked window"
        if window != (entry_date, exit_date):
            return "source_unverified", "[]", "No-action evidence window differs from episode window"
        if _independent_url(row.get("source", ""), row.get("source_url", "")):
            evidence = [{
                "type": "verified_none",
                "source": row.get("source", "").strip(),
                "source_url": row.get("source_url", "").strip(),
            }]
            return "verified_none", json.dumps(evidence, separators=(",", ":")), row.get("note", "").strip()
        return "source_unverified", "[]", "No-action claim lacks an allowed independent HTTPS source"
    if states == {"verified"}:
        if all(_independent_url(r.get("source", ""), r.get("source_url", "")) for r in rows):
            try:
                actions = [{
                    "date": _date(r.get("action_date", ""), "action_date"),
                    "type": r.get("action_type", "").strip(),
                    "value": r.get("action_value", "").strip(),
                    "source": r.get("source", "").strip(),
                    "source_url": r.get("source_url", "").strip(),
                } for r in rows]
            except ValueError:
                return "source_unverified", "[]", "Verified action row has an invalid action_date"
            if not all(action["type"] for action in actions):
                return "source_unverified", "[]", "Verified action row is missing action_type"
            if any(not entry_date <= action["date"] <= exit_date for action in actions):
                return "source_unverified", "[]", "Verified action falls outside the episode window"
            return "verified", json.dumps(actions, separators=(",", ":")), ""
        if any(_is_yahoo(r.get("source", ""), r.get("source_url", "")) for r in rows):
            return "same_source_only", "[]", "Yahoo/yfinance action evidence is not independent"
        return "source_unverified", "[]", "Action evidence lacks an allowed independent HTTPS source"
    return "source_unverified", "[]", "Action evidence has incomplete or unsupported status"


def _second_source(episode_id: str, row: dict[str, str], evidence, input_return):
    source_rows = evidence.get(episode_id, [])
    if not source_rows:
        return {
            "second_source_status": "source_unverified", "second_source": "",
            "second_source_basis": "", "second_source_url": "",
            "second_source_basis_url": "", "second_source_entry_date": "",
            "second_source_entry_adjusted_close": "", "second_source_exit_date": "",
            "second_source_exit_adjusted_close": "", "second_source_return": "",
            "second_source_return_delta": "",
            "second_source_note": "No independent second-source observations supplied",
        }
    if len(source_rows) != 1:
        return {
            "second_source_status": "source_unverified", "second_source": "",
            "second_source_basis": "", "second_source_url": "",
            "second_source_basis_url": "", "second_source_entry_date": "",
            "second_source_entry_adjusted_close": "", "second_source_exit_date": "",
            "second_source_exit_adjusted_close": "", "second_source_return": "",
            "second_source_return_delta": "",
            "second_source_note": "Expected one second-source row per episode",
        }
    source = source_rows[0]
    name = source.get("source", "").strip()
    url = source.get("source_url", "").strip()
    basis = source.get("basis", "").strip().lower()
    result = {
        "second_source_status": "source_unverified", "second_source": name,
        "second_source_basis": basis,
        "second_source_url": url if _independent_url(name, url) else "",
        "second_source_basis_url": source.get("basis_source_url", "").strip()
        if _independent_url(name, source.get("basis_source_url", "").strip()) else "",
        "second_source_entry_date": source.get("entry_date", "").strip(),
        "second_source_entry_adjusted_close": source.get("entry_adjusted_close", "").strip(),
        "second_source_exit_date": source.get("exit_date", "").strip(),
        "second_source_exit_adjusted_close": source.get("exit_adjusted_close", "").strip(),
        "second_source_return": "", "second_source_return_delta": "",
        "second_source_note": source.get("note", "").strip(),
    }
    status = source.get("status", "").strip().lower()
    if status == "unreachable":
        result["second_source_status"] = "unreachable"
        return result
    if status != "available":
        return result
    if _is_yahoo(name, url):
        result["second_source_status"] = "same_source_only"
        result["second_source_note"] = "Yahoo/yfinance is not an independent second source"
        return result
    if not _independent_url(name, url):
        result["second_source_status"] = "source_unverified"
        result["second_source_note"] = "Source URL is not an allowed credential-free public HTTPS source"
        return result
    if basis != "total_return_adjusted" or not _independent_url(
        name, source.get("basis_source_url", "").strip()
    ):
        result["second_source_status"] = "basis_unverified"
        result["second_source_note"] = result["second_source_note"] or "Basis is not documented by an independent HTTPS source"
        return result
    try:
        entry_date = _date(source["entry_date"], "second-source entry_date")
        exit_date = _date(source["exit_date"], "second-source exit_date")
        entry = _price(source["entry_adjusted_close"], "second-source entry close")
        exit_ = _price(source["exit_adjusted_close"], "second-source exit close")
    except (KeyError, ValueError) as exc:
        result["second_source_status"] = "source_unverified"
        result["second_source_note"] = str(exc)
        return result
    if entry_date != _date(row["entry_date"], "entry_date") or exit_date != _date(row["exit_date"], "exit_date"):
        result["second_source_status"] = "mismatch"
        result["second_source_note"] = "Second-source endpoint dates differ"
        return result
    second_return = exit_ / entry - 1
    result["second_source_return"] = f"{second_return:.8f}"
    if input_return is None:
        result["second_source_status"] = "source_unverified"
        result["second_source_note"] = "Input adjusted return is unavailable"
        return result
    delta = second_return - input_return
    result["second_source_return_delta"] = f"{delta:.8f}"
    result["second_source_status"] = "match" if round(second_return, 4) == round(input_return, 4) else "mismatch"
    return result


def build_sample(input_path: Path, output_path: Path, *,
                 actions_path: Path | None = None, second_source_path: Path | None = None,
                 second_source_unreachable: str | None = None) -> dict[str, int]:
    rows = _read_csv(input_path)
    missing = INPUT_FIELDS - set(rows[0] if rows else [])
    if missing:
        raise ValueError(f"input CSV missing columns: {', '.join(sorted(missing))}")

    # Selection is frozen before parsing any price, return, action or source field.
    selected, candidate_count, population_hash = _select(rows, SEED, SAMPLE_SIZE)
    action_evidence = _sidecar(actions_path)
    second_evidence = _sidecar(second_source_path)
    output = []
    for rank, (rank_hash, episode_id, row) in enumerate(selected, 1):
        entry_date = _date(row["entry_date"], "entry_date")
        exit_date = _date(row["exit_date"], "exit_date")
        entry = _price(row["entry_adjusted_close"], "entry_adjusted_close")
        exit_ = _price(row["exit_adjusted_close"], "exit_adjusted_close")
        if exit_date < entry_date:
            raise ValueError(f"{episode_id}: exit_date precedes entry_date")
        adjusted_return = exit_ / entry - 1
        action_status, actions_json, action_note = _actions(
            episode_id, action_evidence, entry_date, exit_date
        )
        second = _second_source(episode_id, row, second_evidence, adjusted_return)
        if second_source_unreachable and not second_evidence.get(episode_id):
            second["second_source_status"] = "unreachable"
            second["second_source_note"] = second_source_unreachable
        output.append({
            "seed": SEED, "sample_rank": rank, "sample_size": len(selected),
            "candidate_count": candidate_count, "population_sha256": population_hash,
            "episode_id": episode_id, "selection_sha256": rank_hash,
            "person_id": row["person_id"].strip(),
            "ticker": row["ticker"].strip().upper(),
            "transaction_date": _date(row["transaction_date"], "transaction_date"),
            "q1": row["q1"].strip(), "entry_date": entry_date,
            "entry_adjusted_close": f"{entry:.10g}", "exit_date": exit_date,
            "exit_adjusted_close": f"{exit_:.10g}",
            "generation": row["generation"].strip(),
            "recovery_cause": row["recovery_cause"].strip(),
            "return_status": "priced", "adjusted_90d_return": f"{adjusted_return:.8f}",
            "abs_return_gt_100pct": str(abs(adjusted_return) > 1).lower(),
            "actions_status": action_status, "actions_json": actions_json,
            "actions_note": action_note, **second,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUT_FIELDS)
        writer.writeheader()
        writer.writerows(output)
    return {
        "q1_candidates": candidate_count, "sampled": len(selected),
        "matches": sum(r["second_source_status"] == "match" for r in output),
        "mismatches": sum(r["second_source_status"] == "mismatch" for r in output),
        "unreachable": sum(r["second_source_status"] == "unreachable" for r in output),
        "source_unverified": sum(r["second_source_status"] in {"source_unverified", "basis_unverified", "same_source_only"} for r in output),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="recovered episode CSV; no DB access")
    parser.add_argument("--output", required=True, type=Path, help="sample CSV output")
    parser.add_argument("--actions", type=Path, help="optional independently sourced action-evidence CSV")
    parser.add_argument("--second-source", type=Path, help="optional independent price-evidence CSV")
    parser.add_argument("--second-source-unreachable", help="explicit failed-source note when no quote sidecar exists")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must not overwrite --input")
    try:
        summary = build_sample(
            args.input, args.output,
            actions_path=args.actions, second_source_path=args.second_source,
            second_source_unreachable=args.second_source_unreachable,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({**summary, "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
