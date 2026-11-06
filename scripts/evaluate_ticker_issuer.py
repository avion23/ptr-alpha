"""Second, pre-registered issuer experiment. Never evaluate the v1 holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from statistics import NormalDist

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import duckdb

from analyzer.asset_ticker_map import _without_account_metadata, asset_reason
from analyzer.issuer_resolution import IssuerCatalog, IssuerNameResolver, symbol_key
from analyzer.member_names import MemberResolver
from scripts.evaluate_ticker_identity import (
    OFFICIAL,
    official_pairs,
    price_coverage,
    save_csv,
    save_json,
    write_enrichment,
)

SEED = "ticker-issuer-v2|20261106|"
DESIGN = {
    "seed": SEED, "train_fraction": .8, "precision_min": .995, "wilson_lower_min": .99,
    "unit": "same SEC CIK or explicit true rename; unknown issuers use exact symbol identity",
    "truth_filter": "dated lifetime plus positive finite close at previous NYSE session; no resolver predictions",
    "share_class": "named class only; otherwise most positive finite closes in fixed snapshot; lexical tie",
    "ordinary_share_inventory": "fixed registry or positive source common-share type evidence; abstain if an unclassified sibling could outrank the verified class",
    "spent_holdout": "exclude all v1 holdout descriptions entirely before the independent truth filter and new split",
}


def load_catalog(conn, sec):
    days = dict(conn.execute("""SELECT ticker,
        list(CAST(date - DATE '1970-01-01' AS INTEGER) ORDER BY date)
        FROM prices WHERE isfinite(close) AND close > 0 GROUP BY ticker""").fetchall())
    return IssuerCatalog(json.loads(sec.read_text()).values(), days)


def filter_truth(pairs, catalog):
    kept, removed = [], []
    for pair in pairs:
        day = date.fromisoformat(pair["day"]) if pair["day"] else None
        reason = catalog.reference_reason(pair["ticker"], day)
        if reason:
            removed.append(dict(pair, removal_reason=reason))
        else:
            kept.append(pair)
    return kept, removed


def prepare(snapshot, sec, previous, output):
    output.mkdir(parents=True, exist_ok=True)
    # Record the rule before querying labels or price data. Existing experiments
    # cannot be silently overwritten, and the old holdout file is never opened.
    with (output / "design.json").open("x") as f:
        json.dump(DESIGN, f, indent=2)
    old = json.loads((previous / "split.json").read_text())
    if str(snapshot.resolve()) != old["snapshot"]:
        raise ValueError("Use the same pinned published snapshot as v1")
    (output / "sec-company-tickers.json").write_bytes(sec.read_bytes())
    with duckdb.connect(str(snapshot), read_only=True, config={"threads": 2}) as conn:
        pairs = official_pairs(conn)
        descriptions = sorted({r["description"] for r in pairs}, key=lambda d: hashlib.sha256((old["salt"] + d).encode()).hexdigest())
        if len(descriptions) != old["descriptions"]:
            raise ValueError("Cannot reconstruct the spent holdout membership")
        spent = set(descriptions[old["train_descriptions"]:])
        eligible = [r for r in pairs if r["description"] not in spent]
        catalog = load_catalog(conn, output / "sec-company-tickers.json")
        truth, removed = filter_truth(eligible, catalog)
    descriptions = sorted({r["description"] for r in truth}, key=lambda d: hashlib.sha256((SEED + d).encode()).hexdigest())
    boundary = len(descriptions) * 80 // 100
    train = set(descriptions[:boundary])
    save_json(output / "train.json", [r for r in truth if r["description"] in train])
    save_json(output / "holdout.json", [r for r in truth if r["description"] not in train])
    save_csv(output / "removed-reference-rows.csv", removed)
    counts = Counter((r["ticker"], r["removal_reason"]) for r in removed)
    save_csv(output / "removed-reference-labels.csv", [{"ticker": t, "reason": reason, "rows": n} for (t, reason), n in sorted(counts.items())])
    metadata = {"snapshot": str(snapshot.resolve()), "sec_sha256": hashlib.sha256(sec.read_bytes()).hexdigest(),
                "v1_spent_rows_excluded": len(pairs) - len(eligible), "v1_spent_descriptions": len(spent),
                "eligible_rows": len(eligible), "removed_rows": len(removed), "truth_rows": len(truth),
                "removal_reasons": dict(Counter(r["removal_reason"] for r in removed)),
                "train_descriptions": boundary, "holdout_descriptions": len(descriptions) - boundary,
                "no_v1_holdout_overlap": not (set(descriptions) & spent)}
    save_json(output / "split.json", metadata)
    print(json.dumps(metadata, indent=2))


def wilson_lower(successes, total):
    if not total:
        return 0.0
    z = NormalDist().inv_cdf(.975)
    p = successes / total
    return (p + z*z/(2*total) - z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))) / (1 + z*z/total)


def fit_resolver(train, catalog):
    return IssuerNameResolver(((r["description"], r["ticker"], date.fromisoformat(r["day"]) if r.get("day") else None, r["instrument"] or "") for r in train
                               if asset_reason(_without_account_metadata(r["description"]), r["instrument"] or "") is None), catalog)


def evaluate(resolver, holdout):
    predictions = []
    for row in holdout:
        day = date.fromisoformat(row["day"])
        result = resolver.resolve(row["description"], day, row["instrument"])
        correct = bool(result.ticker) and resolver.catalog.same_issuer(result.ticker, row["ticker"], day)
        predictions.append(dict(row, predicted=result.ticker, reason=result.reason, issuer_correct=correct,
                                class_correct=bool(result.ticker) and symbol_key(result.ticker) == symbol_key(row["ticker"])))
    resolved = [r for r in predictions if r["predicted"]]
    correct = sum(r["issuer_correct"] for r in resolved)
    precision = correct / len(resolved) if resolved else 0.0
    lower = wilson_lower(correct, len(resolved))
    metrics = {"rows": len(holdout), "resolved": len(resolved), "issuer_correct": correct,
               "issuer_precision": precision, "wilson_lower_95": lower,
               "recall": correct / len(holdout) if holdout else 0.0,
               "class_precision": sum(r["class_correct"] for r in resolved) / len(resolved) if resolved else 0.0,
               "passed": precision >= DESIGN["precision_min"] and lower >= DESIGN["wilson_lower_min"]}
    return metrics, predictions


def apply_copy(snapshot, output, scratch, resolver, roster):
    scratch.mkdir(parents=True, exist_ok=True)
    copy = scratch / "congress.duckdb"
    if copy.exists():
        raise ValueError("Scratch copy already exists")
    subprocess.run(["cp", "--reflink=always", str(snapshot), str(copy)], check=True)
    copy.chmod(0o600)
    people = MemberResolver(json.loads(roster.read_text()))
    with duckdb.connect(str(copy), config={"threads": 2}) as conn:
        conn.execute("CREATE TEMP TABLE before_canonical AS SELECT * FROM canonical_transactions")
        conn.execute("CREATE TEMP TABLE before_transactions AS SELECT * FROM transactions")
        conn.execute("SELECT * FROM canonical_transactions ORDER BY id")
        columns = [c[0] for c in conn.description]
        records = [dict(zip(columns, row)) for row in conn.fetchall()]
        rows = [r for r in records if r["source"] in OFFICIAL]
        enrichment = []
        for r in rows:
            result = resolver.resolve(r["asset_description"] or "", r["transaction_date"], r["instrument_type"] or "")
            person = people.resolve(r["member"], r["source"], r["chamber"], r["transaction_date"])
            fill = result.ticker if r["ticker"] is None else None
            r.update(after_ticker=r["ticker"] if r["ticker"] is not None else fill, person_id=person.person_id)
            enrichment.append((r["id"], fill, person.person_id, result.reason, result.support, person.reason))
        # Project only the price lookup keys; retain every filed ticker below.
        priced = [dict(r, ticker=resolver.catalog.price_symbol(r["ticker"], r["transaction_date"]) if r["ticker"] else None,
                       after_ticker=resolver.catalog.price_symbol(r["after_ticker"], r["transaction_date"]) if r["after_ticker"] else None) for r in rows]
        price_coverage(conn, priced)
        for r, p in zip(rows, priced):
            r.update(before_price=p["before_price"], after_price=p["after_price"])
        conn.execute("BEGIN TRANSACTION")
        try:
            write_enrichment(conn, enrichment, accept_tickers=True)
            proof = {
                "canonical_rows_lost_or_changed": conn.execute("SELECT count(*) FROM (SELECT * FROM before_canonical EXCEPT ALL SELECT * FROM canonical_transactions)").fetchone()[0],
                "canonical_rows_added_or_changed": conn.execute("SELECT count(*) FROM (SELECT * FROM canonical_transactions EXCEPT ALL SELECT * FROM before_canonical)").fetchone()[0],
                "raw_rows_lost_or_changed": conn.execute("SELECT count(*) FROM (SELECT * FROM before_transactions EXCEPT ALL SELECT * FROM transactions)").fetchone()[0],
                "raw_rows_added_or_changed": conn.execute("SELECT count(*) FROM (SELECT * FROM transactions EXCEPT ALL SELECT * FROM before_transactions)").fetchone()[0],
                "existing_tickers_changed": conn.execute("""SELECT count(*) FROM enriched_congress_transactions e JOIN before_canonical b USING(id)
                    WHERE b.ticker IS NOT NULL AND e.ticker IS DISTINCT FROM b.ticker""").fetchone()[0],
                "enriched_rows_added_or_removed": conn.execute("""SELECT count(*) FROM (
                    (SELECT id FROM enriched_congress_transactions EXCEPT ALL SELECT id FROM before_canonical)
                    UNION ALL (SELECT id FROM before_canonical EXCEPT ALL SELECT id FROM enriched_congress_transactions))""").fetchone()[0],
            }
            if any(proof.values()):
                raise ValueError(f"Preservation failed: {proof}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    groups = defaultdict(list)
    for r in rows:
        if r["transaction_type"] != "Purchase":
            continue
        kind = "Senate" if r["source"] == "senate_efd" else "scanned" if str(r["doc_id"]).startswith(("8", "9")) else "electronic" if str(r["doc_id"]).startswith("20") else "unknown"
        groups[r["transaction_date"].year if r["transaction_date"] else None, kind].append(r)
    coverage = []
    for (year, kind), group in sorted(groups.items(), key=lambda item: str(item[0])):
        coverage.append({"year": year, "filing_kind": kind, "purchase_rows": len(group),
                         "before": sum(bool(r["person_id"]) and r["before_price"] for r in group),
                         "after": sum(bool(r["person_id"]) and r["after_price"] for r in group),
                         "tickers_gained": sum(not r["ticker"] and bool(r["after_ticker"]) for r in group)})
    save_csv(output / "purchase-coverage-by-year-kind.csv", coverage)
    save_csv(output / "fills.csv", [{"id": r["id"], "doc_id": r["doc_id"], "description": r["asset_description"],
                                     "trade_date": r["transaction_date"], "ticker": r["after_ticker"]} for r in rows if not r["ticker"] and r["after_ticker"]])
    summary = {"scratch": str(copy), "rows": len(records), "preservation": proof,
               "fills": sum(not r["ticker"] and bool(r["after_ticker"]) for r in rows),
               "purchases": sum(r["purchase_rows"] for r in coverage),
               "before": sum(r["before"] for r in coverage), "after": sum(r["after"] for r in coverage)}
    save_json(output / "copy-result.json", summary)
    print(json.dumps(summary, indent=2))


def measure(snapshot, output, scratch, roster):
    split = json.loads((output / "split.json").read_text())
    if str(snapshot.resolve()) != split["snapshot"]:
        raise ValueError("Snapshot differs from prepared experiment")
    with duckdb.connect(str(snapshot), read_only=True, config={"threads": 2}) as conn:
        catalog = load_catalog(conn, output / "sec-company-tickers.json")
    train = json.loads((output / "train.json").read_text())
    resolver = fit_resolver(train, catalog)
    with (output / "holdout-consumed.json").open("x") as f:
        json.dump({"time": str(datetime.now(UTC)), "seed": SEED}, f)
    holdout = json.loads((output / "holdout.json").read_text())
    if {r["description"] for r in train} & {r["description"] for r in holdout}:
        raise ValueError("Description leakage")
    metrics, predictions = evaluate(resolver, holdout)
    save_json(output / "holdout-result.json", metrics)
    save_csv(output / "holdout-predictions.csv", predictions)
    errors = [dict(r, cause="wrong_issuer") for r in predictions if r["predicted"] and not r["issuer_correct"]]
    save_csv(output / "issuer-errors.csv", errors)
    print(json.dumps(metrics, indent=2), flush=True)
    if not metrics["passed"]:
        print("Failed decision rule. No retuning, copy or fills.")
        return 1
    apply_copy(snapshot, output, scratch, resolver, roster)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "measure"])
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--sec", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--roster", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        if args.sec is None or args.previous is None:
            parser.error("prepare requires --sec and --previous")
        prepare(args.snapshot, args.sec, args.previous, args.output)
        return 0
    if args.scratch is None or args.roster is None:
        parser.error("measure requires --scratch and --roster")
    return measure(args.snapshot, args.output, args.scratch, args.roster)


if __name__ == "__main__":
    raise SystemExit(main())
