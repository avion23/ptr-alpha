"""Build the packaged directory of US listed securities from a DoltHub clone.

Source: the public Dolt database ``post-no-preference/stocks``
(https://www.dolthub.com/repositories/post-no-preference/stocks): Nasdaq Trader
symbol directory rows kept after delisting (``symbol``) and daily closes since
2011 (``ohlcv``). Get it with ``dolt clone --depth 1 post-no-preference/stocks``.

Usage:
    python scripts/build_listing_directory.py --dolt-bin <dolt> --dolt-repo <clone dir>

Writes ``src/analyzer/resources/listed_securities.csv.gz`` (one row per symbol:
name, issuer name, kind, share class, and the date ranges it has closes for)
and ``listed_securities.provenance.json``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from analyzer.dolthub_prices import dolt_query
from analyzer.listings import security_kind, issuer_part, share_class

RESOURCES = _REPO_ROOT / "src" / "analyzer" / "resources"
# A symbol silent for longer than this is treated as delisted and possibly
# reissued to another company: the next closes start a new range.
RANGE_GAP_DAYS = 45


def close_ranges(days: pd.Series) -> str:
    """``start:end;start:end`` over sorted session dates, split at long gaps."""
    days = pd.to_datetime(days).sort_values().reset_index(drop=True)
    breaks = days.diff().dt.days.gt(RANGE_GAP_DAYS)
    groups = breaks.cumsum()
    return ";".join(
        f"{group.iloc[0].date()}:{group.iloc[-1].date()}" for _, group in days.groupby(groups)
    )


def build(dolt_bin: str, repo: str) -> tuple[bytes, dict]:
    head = dolt_query(dolt_bin, repo, "select commit_hash, date from dolt_log limit 1").iloc[0]
    symbols = dolt_query(
        dolt_bin, repo,
        "select act_symbol, security_name, is_etf, last_seen from symbol where is_test_issue = 0",
    )
    closes = dolt_query(dolt_bin, repo, "select act_symbol, date from ohlcv")
    ranges = closes.groupby("act_symbol")["date"].agg(close_ranges)
    rows = []
    for row in symbols.itertuples(index=False):
        name = " ".join(row.security_name.split())
        rows.append({
            "symbol": row.act_symbol.replace(".", "-"),
            "name": name,
            "issuer_name": issuer_part(name),
            "kind": security_kind(name, is_etf=row.is_etf == "1"),
            "share_class": share_class(name),
            "last_seen": row.last_seen,
            "close_ranges": ranges.get(row.act_symbol, ""),
        })
    frame = pd.DataFrame(rows).sort_values("symbol")
    raw = frame.to_csv(index=False, lineterminator="\n").encode()
    provenance = {
        "source": "https://www.dolthub.com/repositories/post-no-preference/stocks",
        "tables": ["symbol", "ohlcv"],
        "dolt_commit": head["commit_hash"],
        "dolt_commit_date": head["date"],
        "range_gap_days": RANGE_GAP_DAYS,
        "symbols": len(frame),
        "symbols_with_closes": int(frame["close_ranges"].ne("").sum()),
        "kinds": frame["kind"].value_counts().to_dict(),
        "csv_sha256": hashlib.sha256(raw).hexdigest(),
    }
    return gzip.compress(raw, mtime=0), provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dolt-bin", default="dolt")
    parser.add_argument("--dolt-repo", required=True)
    args = parser.parse_args()
    payload, provenance = build(args.dolt_bin, args.dolt_repo)
    (RESOURCES / "listed_securities.csv.gz").write_bytes(payload)
    (RESOURCES / "listed_securities.provenance.json").write_text(
        json.dumps(provenance, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps({k: provenance[k] for k in ("dolt_commit", "symbols", "symbols_with_closes", "kinds")}))


if __name__ == "__main__":
    main()
