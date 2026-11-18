#!/usr/bin/env python3
"""Adjust served DoltHub price series for spin-offs the split table does not carry.

DoltHub rebuilds (``analyzer.dolthub_prices``) apply splits and cash dividends
only. A spin-off drops the parent's raw close by the value of the distributed
child shares, so the served series shows a false loss on the ex-date (DWDP,
2019-04-02: -33%, five scoring episodes). Yahoo folds spin-offs into ``Close``
like splits; DoltHub-served tickers have no Yahoo series, so the same factor is
derived from the parent's ex-date return net of SPY (``analyzer.price_source.spinoff_factor``)
and applied to the earlier sessions and to the earlier dividends of the parent.
The adjusted series is stored as a new generation, certified by the store's own
certification, and served; the old generation stays stored. Dry-run unless
``--apply``; rerunning is a no-op (a served ``dolthub-spinoff:`` generation is
skipped).

    python scripts/adjust_spinoffs_2026-11-18.py --db-path <db> [--apply] [--publish]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from analyzer.persistence.database import Database
from analyzer.persistence.ownership import resolve_read_path
from analyzer.persistence.price_repository import PRICE_BASIS, Comparability
from analyzer.price_source import (
    apply_spinoff,
    certify_adjusted_price_generations,
    ensure_price_generation_schema,
    served_generations,
    set_generation_states,
    spinoff_factor,
    store_generations,
)

# (parent, ex-date = first session at the post-spin-off level, child)
# DWDP: Dow Inc. distribution 2019-04-02 (Yahoo's DD history, which spans it, gives the check value).
# KAR: IAA Inc. distribution 2019-06-28.
SPINOFFS = (
    ("DWDP", "2019-04-02", "DOW"),
    ("KAR", "2019-06-28", "IAA"),
)
BENCHMARK = "SPY"


def adjusted_record(conn, parent: str, ex_date: str, child: str) -> dict | None:
    """The spin-off-adjusted series of ``parent``; None when it is already served."""
    served = served_generations(conn, [parent, BENCHMARK])
    if parent not in served or BENCHMARK not in served:
        raise SystemExit(f"{parent}/{BENCHMARK}: no served series")
    current = served[parent]
    if current.generation.startswith("dolthub-spinoff:"):
        return None
    ex = pd.Timestamp(ex_date)
    frame = current.frame
    raw = frame["close"] / frame["adjustment_factor"]
    market = served[BENCHMARK].frame["close"]
    if ex not in raw.index or ex not in market.index:
        raise SystemExit(f"{parent}: {ex_date} is not a session of both series")
    before_day = raw.index[raw.index < ex][-1]
    factor = spinoff_factor(
        float(raw.loc[before_day]), float(raw.loc[ex]),
        float(market.loc[ex] / market.loc[before_day]),
    )
    adjusted = apply_spinoff(frame, ex, factor)
    dividends = conn.execute(
        "SELECT ex_date, cash_amount FROM dividends WHERE ticker = ? ORDER BY ex_date", [parent]
    ).fetchdf()
    dividends["ex_date"] = pd.to_datetime(dividends["ex_date"])
    scaled = dividends.copy()
    old = scaled["ex_date"] < ex
    scaled.loc[old, "cash_amount"] = scaled.loc[old, "cash_amount"] * factor
    certification = certify_adjusted_price_generations(
        {"candidate": adjusted.rename_axis("date").reset_index()},
        scaled.loc[scaled["ex_date"] > adjusted.index[0]],
    )
    digest = hashlib.sha256(f"{parent}\t{ex_date}\t{factor.hex()}\t{current.generation}".encode())
    shown = adjusted.loc[(adjusted.index >= ex - pd.Timedelta(days=5)) & (adjusted.index <= ex + pd.Timedelta(days=3)), "close"]
    return {
        "ticker": parent, "generation": f"dolthub-spinoff:{digest.hexdigest()[:24]}",
        "from_generation": current.generation, "ex_date": ex_date, "child": child,
        "factor": factor, "frame": adjusted, "scaled_dividends": scaled,
        "dividends_scaled": int(old.sum()), "certification": certification,
        "closes_around_ex_date": {str(d.date()): round(float(v), 4) for d, v in shown.items()},
        "ex_day_return": float(adjusted["close"].loc[ex] / adjusted["close"].loc[adjusted.index < ex].iloc[-1] - 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=Path("data/congress.duckdb"))
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    db = Database(args.db_path if args.apply else resolve_read_path(args.db_path), read_only=not args.apply)
    report = []
    try:
        records = []
        for parent, ex_date, child in SPINOFFS:
            record = adjusted_record(db.conn, parent, ex_date, child)
            if record is None:
                report.append({"ticker": parent, "status": "already adjusted"})
                continue
            if not record["certification"]["certified"]:
                raise SystemExit(f"{parent}: not certified: {record['certification']['reason']}")
            records.append(record)
            report.append({k: record[k] for k in (
                "ticker", "generation", "from_generation", "ex_date", "child", "factor",
                "dividends_scaled", "ex_day_return", "closes_around_ex_date")}
                | {"certification": record["certification"]["reason"]})
        if args.apply and records:
            db.conn.execute("BEGIN TRANSACTION")
            try:
                ensure_price_generation_schema(db)
                store_generations(db, [
                    (r["ticker"], r["generation"], r["frame"]["close"], r["frame"]["adjustment_factor"], PRICE_BASIS)
                    for r in records
                ])
                for r in records:
                    old = r["scaled_dividends"]["ex_date"] < pd.Timestamp(r["ex_date"])
                    for day, cash in zip(r["scaled_dividends"].loc[old, "ex_date"], r["scaled_dividends"].loc[old, "cash_amount"]):
                        db.conn.execute(
                            "UPDATE dividends SET cash_amount = ? WHERE ticker = ? AND ex_date = ?",
                            [float(cash), r["ticker"], day.date()],
                        )
                set_generation_states(db, [
                    (r["ticker"], r["generation"], Comparability.COMPARABLE, None,
                     f"spin-off of {r['child']} on {r['ex_date']} (factor {r['factor']:.6f}) applied to "
                     f"{r['from_generation']}; {r['certification']['reason']}")
                    for r in records
                ])
                db.conn.execute("COMMIT")
            except Exception:
                db.conn.execute("ROLLBACK")
                raise
            if args.publish:
                report.append({"snapshot": db.publish_snapshot()})
    finally:
        db.close()
    print(json.dumps({"applied": args.apply, "spinoffs": report}, indent=1, default=str))


if __name__ == "__main__":
    main()
