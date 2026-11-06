#!/usr/bin/env python3
"""Compare price-coverage episode parquet files without changing either.

The before file needs person_id, ticker, transaction_date, q1, q1_status,
q1_exit, and q1_entry_close. The after file needs those plus q1_exit_close,
q1_terminal, and q1_cause. Recovery counts group prior q1_status with the
after q1_cause. An after episode is scoreable only when q1 is finite and
q1_status is explicitly "ok" or "terminal"; q1_terminal alone is not enough.
Optional action explanations are CSV rows keyed by
person_id,ticker,transaction_date with an explanation column.

The reported security return is (q1_exit_close / q1_entry_close - 1) * 100,
before benchmark subtraction. Its close basis is whatever the input series
provides; it is not represented as an as-traded/raw-close return and is never
clipped.

Example from the repository root:
  python3 data/reviews/price-coverage-20261106/check_preservation.py \
    --after path/to/episodes-after.parquet \
    [--action-explanations path/to/actions.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

import pandas as pd

KEY_COLUMNS = ("person_id", "ticker", "transaction_date")
BEFORE_COLUMNS = (*KEY_COLUMNS, "q1", "q1_status", "q1_exit", "q1_entry_close")
AFTER_COLUMNS = (*BEFORE_COLUMNS, "q1_exit_close", "q1_terminal", "q1_cause")
DEFAULT_BEFORE = Path(__file__).resolve().parent / "artifacts" / "episodes-before.parquet"
Q4 = Decimal("0.0001")


def _key_values(person_id, ticker, transaction_date) -> tuple[str, str, str]:
    if pd.isna(person_id) or not str(person_id).strip():
        raise ValueError("person_id contains a null or empty key")
    if pd.isna(ticker) or not str(ticker).strip():
        raise ValueError("ticker contains a null or empty key")
    day = pd.to_datetime(transaction_date, errors="coerce")
    if pd.isna(day):
        raise ValueError(f"invalid transaction_date in key: {transaction_date!r}")
    return str(person_id).strip(), str(ticker).strip().upper(), pd.Timestamp(day).strftime("%Y-%m-%d")


def _key(row) -> tuple[str, str, str]:
    return _key_values(row["person_id"], row["ticker"], row["transaction_date"])


def _records(frame: pd.DataFrame, source: str) -> dict[tuple[str, str, str], dict]:
    rows = {}
    for row in frame.to_dict("records"):
        key = _key(row)
        if key in rows:
            raise ValueError(f"duplicate {source} episode key: {key}")
        rows[key] = row
    return rows


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _q4(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Q4, rounding=ROUND_HALF_UP)


def _status(value) -> str:
    return "(missing)" if pd.isna(value) else str(value).strip().lower()


def _text(value, missing="(unspecified)") -> str:
    return missing if pd.isna(value) or not str(value).strip() else str(value).strip()


def _terminal(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y", "terminal"}


def _after_valid(row: dict) -> bool:
    return (
        _finite(row.get("q1")) is not None
        and _status(row.get("q1_status")) in {"ok", "terminal"}
    )


def _episode_key(key: tuple[str, str, str]) -> dict:
    return dict(zip(KEY_COLUMNS, key))


def _load_actions(path: Path | None) -> dict[tuple[str, str, str], str]:
    if path is None:
        return {}
    result = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {*KEY_COLUMNS, "explanation"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                "action CSV requires person_id,ticker,transaction_date,explanation"
            )
        for row in reader:
            key = _key(row)
            if key in result:
                raise ValueError(f"duplicate action explanation key: {key}")
            text = row["explanation"].strip()
            if text:
                result[key] = text
    return result


def compare_frames(
    before: pd.DataFrame,
    after: pd.DataFrame,
    explanations: dict[tuple[str, str, str], str] | None = None,
) -> dict:
    """Return the preservation, recovery, and raw-return audit report."""
    explanations = explanations or {}
    before_rows = _records(before, "before")
    after_rows = _records(after, "after")
    violations = []
    invalid_before = []
    unchanged = 0
    recovery_counts = defaultdict(lambda: {"episodes": 0, "candidates": 0, "recovered": 0})
    recovered = []

    for key, old in before_rows.items():
        old_status = _status(old["q1_status"])
        new = after_rows.get(key)
        cause = _text(new.get("q1_cause")) if new else "(no_after_row)"
        group = recovery_counts[(old_status, cause)]
        group["episodes"] += 1
        valid_after = new is not None and _after_valid(new)

        if old_status == "ok":
            old_q1 = _finite(old["q1"])
            if old_q1 is None:
                invalid_before.append({**_episode_key(key), "reason": "status ok but q1 is not finite"})
                continue
            if not valid_after:
                violations.append({
                    **_episode_key(key),
                    "kind": "lost",
                    "reason": "missing after row or after q1 is not scoreable",
                    "before_q1_4dp": f"{_q4(old_q1):.4f}",
                    "after_status": _status(new.get("q1_status")) if new else None,
                    "after_q1": _finite(new.get("q1")) if new else None,
                })
                continue
            new_q1 = _finite(new["q1"])
            if _q4(old_q1) != _q4(new_q1):
                violations.append({
                    **_episode_key(key),
                    "kind": "changed",
                    "before_q1_4dp": f"{_q4(old_q1):.4f}",
                    "after_q1_4dp": f"{_q4(new_q1):.4f}",
                    "before_q1": old_q1,
                    "after_q1": new_q1,
                })
            else:
                unchanged += 1
            continue

        group["candidates"] += 1
        if valid_after:
            group["recovered"] += 1
            recovered.append((key, new))

    outliers = []
    missing_endpoint_closes = []
    for key, row in recovered:
        entry = _finite(row.get("q1_entry_close"))
        exit_close = _finite(row.get("q1_exit_close"))
        if entry is None or entry <= 0 or exit_close is None or exit_close <= 0:
            missing_endpoint_closes.append({
                **_episode_key(key),
                "q1_entry_close": entry,
                "q1_exit_close": exit_close,
            })
            continue
        security_return_pct = (exit_close / entry - 1.0) * 100.0
        if abs(security_return_pct) > 100.0:
            outliers.append({
                **_episode_key(key),
                "q1_entry_close": entry,
                "q1_exit_close": exit_close,
                "pre_benchmark_adjusted_security_return_pct": round(security_return_pct, 4),
                "terminal": _terminal(row.get("q1_terminal")),
                "cause": _text(row.get("q1_cause")),
                "action_explanation": explanations.get(key, "UNEXPLAINED"),
            })

    groups = [
        {
            "before_q1_status": status,
            "after_q1_cause": cause,
            **counts,
            "not_recovered": counts["candidates"] - counts["recovered"],
        }
        for (status, cause), counts in sorted(recovery_counts.items())
    ]
    missing_from_after = sorted(before_rows.keys() - after_rows.keys())
    added_after = sorted(after_rows.keys() - before_rows.keys())
    same_cohort = not missing_from_after and not added_after
    return {
        "before_episodes": len(before_rows),
        "after_episodes": len(after_rows),
        "same_episode_keyset": same_cohort,
        "missing_from_after": [_episode_key(key) for key in missing_from_after],
        "added_after": [_episode_key(key) for key in added_after],
        "prior_status_ok": sum(_status(row["q1_status"]) == "ok" for row in before_rows.values()),
        "prior_status_ok_unchanged_q1_4dp": unchanged,
        "changed_or_lost_prior_priced": violations,
        "invalid_prior_status_ok_rows": invalid_before,
        "recovery_counts_by_before_status_and_after_cause": groups,
        "recovered_episodes": len(recovered),
        "recovered_pre_benchmark_adjusted_security_returns_abs_over_100_pct": outliers,
        "recovered_missing_valid_endpoint_closes": missing_endpoint_closes,
        "after_only_episodes": len(after_rows.keys() - before_rows.keys()),
        "passes_preservation": (
            same_cohort and not violations and not invalid_before and not missing_endpoint_closes
        ),
    }


def _read_parquet(path: Path, required: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing required columns: {', '.join(missing)}")
    return frame


def self_test() -> None:
    before = pd.DataFrame([
        {"person_id": "P1", "ticker": "AAA", "transaction_date": "2024-01-02", "q1": 10.00001, "q1_status": "ok", "q1_exit": "2024-04-02", "q1_entry_close": 100.0},
        {"person_id": "P2", "ticker": "BBB", "transaction_date": "2024-01-03", "q1": 5.0, "q1_status": "ok", "q1_exit": "2024-04-03", "q1_entry_close": 100.0},
        {"person_id": "P3", "ticker": "CCC", "transaction_date": "2024-01-04", "q1": None, "q1_status": "missing_price", "q1_exit": None, "q1_entry_close": 100.0},
        {"person_id": "P4", "ticker": "DDD", "transaction_date": "2024-01-05", "q1": None, "q1_status": "noncomparable", "q1_exit": None, "q1_entry_close": None},
        {"person_id": "P5", "ticker": "EEE", "transaction_date": "2024-01-06", "q1": 7.0, "q1_status": "ok", "q1_exit": "2024-04-06", "q1_entry_close": 100.0},
        {"person_id": "P6", "ticker": "FFF", "transaction_date": "2024-01-07", "q1": None, "q1_status": "noncomparable", "q1_exit": None, "q1_entry_close": 100.0},
    ])
    after = pd.DataFrame([
        {"person_id": "P1", "ticker": "AAA", "transaction_date": "2024-01-02", "q1": 10.00004, "q1_status": "ok", "q1_exit": "2024-04-02", "q1_entry_close": 100.0, "q1_exit_close": 102.0, "q1_terminal": False, "q1_cause": "existing"},
        {"person_id": "P2", "ticker": "BBB", "transaction_date": "2024-01-03", "q1": 5.0001, "q1_status": "ok", "q1_exit": "2024-04-03", "q1_entry_close": 100.0, "q1_exit_close": 105.0, "q1_terminal": False, "q1_cause": "existing"},
        {"person_id": "P3", "ticker": "CCC", "transaction_date": "2024-01-04", "q1": 101.0, "q1_status": "terminal", "q1_exit": "2024-02-01", "q1_entry_close": 100.0, "q1_exit_close": 201.0, "q1_terminal": True, "q1_cause": "acquired"},
        {"person_id": "P6", "ticker": "FFF", "transaction_date": "2024-01-07", "q1": 25.0, "q1_status": "noncomparable", "q1_exit": "2024-04-07", "q1_entry_close": 100.0, "q1_exit_close": 125.0, "q1_terminal": True, "q1_cause": "still_noncomparable"},
    ])
    report = compare_frames(before, after)
    assert report["prior_status_ok_unchanged_q1_4dp"] == 1
    assert [(row["ticker"], row["kind"]) for row in report["changed_or_lost_prior_priced"]] == [
        ("BBB", "changed"), ("EEE", "lost")
    ]
    assert report["recovered_episodes"] == 1
    outliers = report["recovered_pre_benchmark_adjusted_security_returns_abs_over_100_pct"]
    assert outliers[0]["pre_benchmark_adjusted_security_return_pct"] == 101.0
    assert outliers[0]["action_explanation"] == "UNEXPLAINED"
    assert not any(row["ticker"] == "FFF" for row in outliers)
    keyed = _key_values("P3", "CCC", "2024-01-04")
    explained = compare_frames(before, after, {keyed: "Synthetic supplied action"})
    assert explained["recovered_pre_benchmark_adjusted_security_returns_abs_over_100_pct"][0]["action_explanation"] == "Synthetic supplied action"

    frozen_before = before.iloc[[0, 2]].copy()
    frozen_after = after.iloc[[0]].copy()
    added = after.iloc[[0]].copy()
    added.loc[:, "person_id"] = "P7"
    added.loc[:, "ticker"] = "GGG"
    cohort = compare_frames(frozen_before, pd.concat([frozen_after, added], ignore_index=True))
    assert cohort["changed_or_lost_prior_priced"] == []
    assert cohort["missing_from_after"] == [_episode_key(_key(frozen_before.iloc[1]))]
    assert cohort["added_after"] == [_episode_key(_key(added.iloc[0]))]
    assert not cohort["passes_preservation"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=DEFAULT_BEFORE)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--action-explanations", type=Path)
    parser.add_argument("--self-test", action="store_true", help="run synthetic assertions; read no parquet")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        print("self-test: passed")
        return 0
    if args.after is None:
        parser.error("--after is required unless --self-test is used")
    try:
        before = _read_parquet(args.before, BEFORE_COLUMNS)
        after = _read_parquet(args.after, AFTER_COLUMNS)
        report = compare_frames(before, after, _load_actions(args.action_explanations))
    except (OSError, ValueError, InvalidOperation) as exc:
        print(f"preservation check failed to run: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passes_preservation"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
