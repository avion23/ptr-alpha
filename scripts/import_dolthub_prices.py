"""Import adjusted closes from a DoltHub clone for tickers the price store lacks.

Yahoo drops a symbol's history when it is delisted, so trades in acquired or
delisted companies have no price series. The public Dolt database
``post-no-preference/stocks`` keeps raw closes of delisted symbols since 2011.
For every ticker named by a canonical Congress trade that has no served price
generation, this script rebuilds the adjusted close (``analyzer.dolthub_prices``),
checks it with the store's own certification, and serves it as a generation
whose id starts with ``dolthub:``. Tickers that already have a served
generation are never touched, and symbols still listed are left to the Yahoo
refresh, so run ``scripts/refresh_prices.py`` first. Dry-run unless ``--apply``; rerunning is a no-op.

    dolt clone --depth 1 post-no-preference/stocks <clone dir>
    python scripts/import_dolthub_prices.py --db-path <db> --dolt-repo <clone dir> [--apply] [--publish]
    python scripts/import_dolthub_prices.py --db-path <db> --dolt-repo <clone dir> --validate

``--validate`` prints how far the rebuilt series are from the stored Yahoo
series for the tickers both sources hold (difference of 63-session returns).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from analyzer.dolthub_prices import adjusted_history, dolt_query, dolt_symbol_rows
from analyzer.persistence.database import Database
from analyzer.persistence.ownership import resolve_read_path
from analyzer.persistence.price_repository import (
    PRICE_BASIS,
    Comparability,
    PriceRepository,
)
from analyzer.price_source import (
    certify_adjusted_price_generations,
    ensure_price_generation_schema,
    set_generation_states,
    store_generations,
    upsert_dividends,
)

FIRST_SESSION = pd.Timestamp("2014-01-01")  # the price store starts here
_TICKER = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
_SOURCES = ("house_pdf", "gemini_ocr", "senate_efd")


def missing_tickers(conn) -> list[str]:
    """Canonical Congress tickers with no usable served price generation.

    Includes tickers absent from ``price_generation_state`` as well as
    ``unknown`` tickers whose served generation is structurally uncertifiable
    (1-day delisted stubs or NULL/invalid ``adjustment_factor`` on
    ``PRICE_BASIS``), so DoltHub can backfill delisted histories over broken
    Yahoo stubs.
    """
    repo = PriceRepository(conn)
    ensure = repo.has_generation_store()
    served = (
        {row[0] for row in conn.execute("SELECT ticker FROM price_generation_state").fetchall()}
        if ensure else set()
    )
    broken_unknown = set(repo.invalid_unknown_tickers()) if ensure else set()
    named = conn.execute(
        "SELECT DISTINCT upper(trim(ticker)) FROM canonical_transactions "
        "WHERE ticker IS NOT NULL AND source IN (?, ?, ?)", list(_SOURCES)
    ).fetchall()
    return sorted(
        {t.replace(".", "-") for (t,) in named if _TICKER.fullmatch(t)}
        - (served - broken_unknown)
    )


def delisted(dolt_bin: str, repo: str, tickers: list[str]) -> list[str]:
    """The tickers whose symbol the exchange directory stopped listing.

    A symbol still listed is left to the Yahoo refresh: once a DoltHub series is
    served, a Yahoo series that differs from it is stored as an alternate and
    never served. ``last_seen`` is the last day the symbol was in the directory;
    two weeks before the newest ``last_seen`` counts as gone.
    """
    seen = dolt_query(dolt_bin, repo, "select act_symbol, last_seen from symbol")
    seen["last_seen"] = pd.to_datetime(seen["last_seen"], errors="coerce")
    cutoff = seen["last_seen"].max() - pd.Timedelta(days=14)
    gone = set(seen.loc[seen["last_seen"] < cutoff, "act_symbol"].str.replace(".", "-", regex=False))
    return [ticker for ticker in tickers if ticker in gone]


def dolt_frames(dolt_bin: str, repo: str, tickers: list[str]):
    """Raw closes, splits and dividends of the given tickers, keyed by ticker."""
    symbols = [ticker.replace("-", ".") for ticker in tickers]
    closes = dolt_symbol_rows(dolt_bin, repo, "ohlcv", "date, close", symbols)
    splits = dolt_symbol_rows(dolt_bin, repo, "split", "ex_date, to_factor, for_factor", symbols)
    dividends = dolt_symbol_rows(dolt_bin, repo, "dividend", "ex_date, amount", symbols)
    for frame in (closes, splits, dividends):
        frame["ticker"] = frame["act_symbol"].str.replace(".", "-", regex=False)
    closes["date"] = pd.to_datetime(closes["date"])
    closes["close"] = pd.to_numeric(closes["close"], errors="coerce")
    closes = closes.loc[closes["close"] > 0]
    splits["ratio"] = pd.to_numeric(splits["to_factor"]) / pd.to_numeric(splits["for_factor"])
    dividends["amount"] = pd.to_numeric(dividends["amount"], errors="coerce")
    return (
        {t: g.set_index("date")["close"] for t, g in closes.groupby("ticker")},
        {t: g for t, g in splits.groupby("ticker")},
        {t: g for t, g in dividends.groupby("ticker")},
    )


def build_generations(tickers: list[str], dolt_bin: str, repo: str) -> list[dict]:
    """One record per ticker DoltHub has closes for: prices, dividends, certification."""
    closes, splits, dividends = dolt_frames(dolt_bin, repo, tickers)
    no_splits = pd.DataFrame(columns=["ex_date", "ratio"])
    no_dividends = pd.DataFrame(columns=["ex_date", "amount"])
    records = []
    for ticker in tickers:
        if ticker not in closes:
            continue
        prices, applied = adjusted_history(
            closes[ticker], splits.get(ticker, no_splits), dividends.get(ticker, no_dividends)
        )
        prices = prices.loc[prices.index >= FIRST_SESSION]
        if len(prices) < 2:
            continue
        applied = applied.loc[applied["ex_date"] > prices.index[0]]
        digest = hashlib.sha256()
        for day, row in prices.iterrows():
            digest.update(f"{ticker}\t{day.date()}\t{float(row.close).hex()}\t{float(row.adjustment_factor).hex()}\n".encode())
        generation = f"dolthub:{digest.hexdigest()[:24]}"
        certification = certify_adjusted_price_generations(
            {generation: prices.rename_axis("date").reset_index()}, applied
        )
        records.append({
            "ticker": ticker, "generation": generation, "prices": prices,
            "dividends": applied.assign(ticker=ticker), "certification": certification,
        })
    return records


def import_prices(db_path: Path, dolt_bin: str, repo: str, *, apply: bool, publish: bool = False) -> dict:
    """Report what DoltHub adds; with ``apply`` write it under the database owner lock."""
    read_path = db_path if apply else resolve_read_path(db_path)
    db = Database(read_path, read_only=not apply)
    try:
        missing = missing_tickers(db.conn)
        tickers = delisted(dolt_bin, repo, missing)
        records = build_generations(tickers, dolt_bin, repo)
        certified = [r for r in records if r["certification"]["certified"]]
        report = {
            "tickers_without_served_prices": len(missing),
            "of_which_delisted_symbols": len(tickers),
            "found_in_dolthub": len(records),
            "certified": len(certified),
            "not_certified": {r["ticker"]: r["certification"]["reason"] for r in records
                              if not r["certification"]["certified"]},
            "price_rows": int(sum(len(r["prices"]) for r in records)),
            "applied": False,
        }
        if not apply or not records:
            return report
        db.conn.execute("BEGIN TRANSACTION")
        try:
            ensure_price_generation_schema(db)
            store_generations(db, [
                (r["ticker"], r["generation"], r["prices"]["close"],
                 r["prices"]["adjustment_factor"], PRICE_BASIS) for r in records
            ])
            dividends = pd.concat([r["dividends"] for r in records], ignore_index=True)
            if not dividends.empty:
                upsert_dividends(db, dividends[["ticker", "ex_date", "cash_amount"]])
            set_generation_states(db, [
                (
                    r["ticker"], r["generation"],
                    Comparability.COMPARABLE if r["certification"]["certified"] else Comparability.UNKNOWN,
                    None,
                    "DoltHub post-no-preference/stocks raw closes, confirmed splits and "
                    f"dividends rebuilt as adjusted closes; {r['certification']['reason']}",
                ) for r in records
            ])
            PriceRepository(db.conn).prune_unserved_price_generations(
                [r["ticker"] for r in records], _in_transaction=True
            )
            db.conn.execute("COMMIT")
        except Exception:
            db.conn.execute("ROLLBACK")
            raise
        report["applied"] = True
        if publish:
            report["snapshot"] = db.publish_snapshot()
        return report
    finally:
        db.close()


def validate(db_path: Path, dolt_bin: str, repo: str, sample: int) -> dict:
    """Agreement of rebuilt series with stored Yahoo series over shared tickers."""
    db = Database(resolve_read_path(db_path), read_only=True)
    try:
        stored = db.conn.execute(
            "SELECT v.ticker, v.date, v.close FROM price_generation_values v "
            "JOIN price_generation_state s ON s.ticker=v.ticker AND s.served_generation=v.generation "
            "WHERE s.comparability='comparable' AND v.generation LIKE 'yahoo:%'"
        ).df()
    finally:
        db.close()
    stored["date"] = pd.to_datetime(stored["date"])
    tickers = sorted(stored["ticker"].unique())
    if sample and sample < len(tickers):
        tickers = sorted(np.random.default_rng(0).choice(tickers, size=sample, replace=False))
    yahoo = {t: g.set_index("date")["close"] for t, g in stored.loc[stored["ticker"].isin(tickers)].groupby("ticker")}
    closes, splits, dividends = dolt_frames(dolt_bin, repo, tickers)
    differences = []
    for ticker, raw in closes.items():
        prices, _ = adjusted_history(
            raw, splits.get(ticker, pd.DataFrame(columns=["ex_date", "ratio"])),
            dividends.get(ticker, pd.DataFrame(columns=["ex_date", "amount"])),
        )
        shared = prices.index.intersection(yahoo[ticker].index)
        if len(shared) < 64:
            continue
        ours, theirs = prices.loc[shared, "close"].to_numpy(), yahoo[ticker].loc[shared].to_numpy()
        differences.append(np.abs(ours[63:] / ours[:-63] - theirs[63:] / theirs[:-63]) * 100)
    values = np.concatenate(differences)
    return {
        "tickers_compared": len(differences),
        "windows_63_sessions": int(len(values)),
        **{f"share_differing_over_{t}pp": round(float((values > t).mean()), 5) for t in (0.1, 1, 5, 20)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", type=Path, default=Path("data/congress.duckdb"))
    parser.add_argument("--dolt-bin", default="dolt")
    parser.add_argument("--dolt-repo", required=True)
    parser.add_argument("--apply", action="store_true", help="write generations (default: dry-run)")
    parser.add_argument("--publish", action="store_true", help="publish one reader snapshot after --apply")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--sample", type=int, default=0, help="--validate on this many tickers (0: all)")
    args = parser.parse_args()
    if args.validate:
        print(json.dumps(validate(args.db_path, args.dolt_bin, args.dolt_repo, args.sample), indent=1))
        return
    report = import_prices(
        args.db_path, args.dolt_bin, args.dolt_repo, apply=args.apply, publish=args.publish
    )
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
