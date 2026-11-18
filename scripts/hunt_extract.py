"""Hunt research, step 0: published snapshot -> flat trade and price files.

Reads the published snapshot read-only and writes, under ``--out``:

- ``trades.parquet``: one row per (person, ticker, transaction date, kind,
  direction) for purchases and sales that pass ``prepare_trades`` (the same
  rows the member score and the stock signal use), with the earliest disclosure
  date, the summed amount midpoint, owner codes, option and scanned flags.
- ``prices.parquet``: date-by-ticker matrix of served, comparable adjusted closes.
- ``extract.json``: snapshot version and counts.

No outcome is computed here. Usage:
    PYTHONPATH=src python scripts/hunt_extract.py --data-dir /home/ubuntu/insider-trading/data --out DIR
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from analyzer.member_names import MemberResolver
from analyzer.member_score import MEMBER_SOURCES, is_scanned_house_row
from analyzer.member_score_data import load_roster
from analyzer.models import TransactionType
from analyzer.persistence.database import Database
from analyzer.persistence.price_repository import PRICE_BASIS, Comparability
from analyzer.trade_eligibility import prepare_trades

_END = date(2100, 1, 1)
_KEY = ["person_id", "ticker", "transaction_date", "kind", "direction"]


def _rows(prepared: pd.DataFrame, kind: str, resolver: MemberResolver) -> pd.DataFrame:
    usable = prepared.loc[prepared["_exclusion_reason"].isna()]
    tx = pd.to_datetime(usable["transaction_date"], errors="coerce")
    disclosed = pd.to_datetime(usable["disclosure_date"], errors="coerce")
    usable = usable.loc[tx.notna() & disclosed.notna() & (tx <= disclosed)]
    cache: dict = {}
    person = []
    for member, source, chamber, day in zip(
        usable["member"],
        usable["source"],
        usable["chamber"],
        pd.to_datetime(usable["transaction_date"]).dt.date,
    ):
        chamber = chamber if isinstance(chamber, str) else None
        key = (member, source, chamber, day)
        if key not in cache:
            cache[key] = resolver.resolve(member, source, chamber, day).person_id
        person.append(cache[key])
    return pd.DataFrame(
        {
            "person_id": person,
            "ticker": usable["_resolved_symbol"].to_numpy(),
            "transaction_date": pd.to_datetime(usable["transaction_date"]).to_numpy(),
            "disclosure_date": pd.to_datetime(usable["disclosure_date"]).to_numpy(),
            "kind": kind,
            "direction": usable["_direction"].to_numpy(dtype=int),
            "option": usable["_is_option"].to_numpy(dtype=bool),
            "amount": usable["amount_midpoint"].to_numpy(dtype=float),
            "owner": usable["owner_code"].fillna("").to_numpy(),
            "scanned": [
                is_scanned_house_row(source, doc_id)
                for source, doc_id in zip(usable["source"], usable["doc_id"])
            ],
            "senate": usable["source"].eq("senate_efd").to_numpy(),
        }
    ).dropna(subset=["person_id", "ticker"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    published = json.loads((Path(args.data_dir) / "congress.duckdb.published.json").read_text())
    db = Database(Path(published["path"]), read_only=True)
    people, roster_label = load_roster()
    resolver = MemberResolver(people)
    with db.canonical_as_of(date.today()):
        trades = db.get_transactions_by_date_range(date.min, _END, sources=MEMBER_SOURCES)
    buys = prepare_trades(trades, include_below_floor=True, keep_excluded=True)
    sales = prepare_trades(trades, keep_excluded=True, transaction_type=TransactionType.SALE)
    rows = pd.concat([_rows(buys, "buy", resolver), _rows(sales, "sale", resolver)], ignore_index=True)
    episodes = (
        rows.groupby(_KEY, as_index=False)
        .agg(
            disclosure_date=("disclosure_date", "min"),
            option=("option", "all"),
            amount=("amount", "sum"),
            owner=("owner", lambda values: ",".join(sorted(set(values)))),
            scanned=("scanned", "all"),
            senate=("senate", "all"),
            rows=("ticker", "size"),
        )
        .sort_values(_KEY, ignore_index=True)
    )
    names = {
        person["id"]["bioguide"] if isinstance(person["id"], dict) else person["id"]: person["name"].get("official_full")
        or f"{person['name'].get('first', '')} {person['name']['last']}"
        for person in people
    }
    episodes["name"] = episodes["person_id"].map(names)
    episodes.to_parquet(out / "trades.parquet")

    prices = db.conn.execute(
        "SELECT v.ticker, v.date, v.close FROM price_generation_values v "
        "JOIN price_generation_state s ON s.ticker=v.ticker AND s.served_generation=v.generation "
        "JOIN price_generations g ON g.ticker=v.ticker AND g.generation=v.generation AND g.basis=v.basis "
        "WHERE s.comparability = ? AND g.basis = ? AND v.close > 0 AND v.date >= DATE '2011-01-01'",
        [Comparability.COMPARABLE.value, PRICE_BASIS],
    ).fetchdf()
    prices = prices.loc[np.isfinite(prices["close"])]
    matrix = prices.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index()
    matrix.index = pd.to_datetime(matrix.index)
    matrix.astype("float32").to_parquet(out / "prices.parquet")
    summary = {
        "snapshot": published["version"],
        "roster": roster_label,
        "episodes": int(len(episodes)),
        "by_kind": episodes["kind"].value_counts().to_dict(),
        "scanned": int(episodes["scanned"].sum()),
        "members": int(episodes["person_id"].nunique()),
        "tickers_traded": int(episodes["ticker"].nunique()),
        "tickers_priced": int(matrix.shape[1]),
        "sessions": int(matrix.shape[0]),
        "price_first": str(matrix.index.min().date()),
        "price_last": str(matrix.index.max().date()),
    }
    (out / "extract.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
