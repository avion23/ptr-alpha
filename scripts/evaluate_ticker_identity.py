"""Reproduce the ticker/identity experiment; write enrichment only to a new reflink.

prepare fixes an 80/20 description split without examining holdout labels.
measure consumes that holdout once. No production writer or provider is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import duckdb
import pandas as pd

from analyzer.asset_ticker_map import (
    AssetNameResolver,
    _without_account_metadata,
    asset_reason,
)
from analyzer.member_names import (
    MemberResolver,
    canonical_member_key,
    member_identity_groups,
)
from analyzer.persistence.price_repository import (
    next_nyse_session,
    previous_nyse_session,
)
from analyzer.ticker_resolver import TickerResolver

OFFICIAL = {"house_pdf", "gemini_ocr", "senate_efd"}
SALT = "ticker-identity-v1|"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def save_csv(path, rows):
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def official_pairs(conn):
    """Require a printed symbol, not an existing name-based inference.

    House legacy rows lack origin metadata: the exact parenthesized ticker must
    occur in the asset cell before account annotations. Senate/vision official
    rows must retain the identical raw_ticker. Never use Form 4/13F as members.
    """
    import re

    rows = conn.execute("""
        SELECT id, source, asset_description, ticker, raw_ticker,
               ticker_origin, transaction_date, instrument_type
        FROM canonical_transactions
        WHERE source IN ('house_pdf','gemini_ocr','senate_efd')
          AND ticker IS NOT NULL AND asset_description IS NOT NULL
        ORDER BY id
    """).fetchall()
    result = []
    for row_id, source, description, ticker, raw, origin, day, instrument in rows:
        printed = re.findall(r"\(([A-Za-z][A-Za-z0-9.\-]{0,5})\)", _without_account_metadata(description))
        if source == "house_pdf":
            evidence = ticker.upper() in [s.upper() for s in printed] and origin in {None, "official"}
        else:
            evidence = origin == "official" and raw == ticker
        if evidence:
            # Mask printed tokens before splitting and learning. A held-out
            # symbol embedded in its description cannot reveal the answer.
            masked = re.sub(r"\([A-Za-z][A-Za-z0-9.\-]{0,5}\)", "", description)
            result.append({"id": row_id, "description": masked, "ticker": ticker.upper().replace(".", "-"),
                           "day": str(day) if day else None, "instrument": instrument or ""})
    return result


def download_roster(output, snapshot):
    import time

    import requests
    from defusedxml import ElementTree as ET

    api = "https://api.github.com/repos/unitedstates/congress-legislators/commits/gh-pages"
    existing = output / "roster-provenance.json"
    previous = json.loads(existing.read_text()) if existing.exists() else {}
    if existing.exists():
        revision = previous["revision"]
    else:
        response = requests.get(api, timeout=60)
        response.raise_for_status()
        revision = response.json()["sha"]
    people = []
    wikidata_ids = {}
    provenance = {"revision": revision, "sources": [s for s in previous.get("sources", []) if "wikidata.org/" in s["url"]]}
    for kind in ("current", "historical"):
        url = f"https://raw.githubusercontent.com/unitedstates/congress-legislators/{revision}/legislators-{kind}.json"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        provenance["sources"].append({"url": url, "sha256": hashlib.sha256(response.content).hexdigest()})
        for person in response.json():
            terms = [{k: t[k] for k in ("type", "start", "end", "state")}
                     for t in person["terms"] if t["end"] >= "2010-01-01" and t["type"] in {"rep", "sen"}]
            if terms:
                people.append({"id": person["id"]["bioguide"], "name": person["name"], "terms": terms,
                               "other_names": person.get("other_names", [])})
                if person["id"].get("wikidata"):
                    wikidata_ids[person["id"]["bioguide"]] = person["id"]["wikidata"]
    url = "https://clerk.house.gov/xml/lists/MemberData.xml"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    by_id = {p["id"]: p for p in people}
    verified = []
    for member in root.findall(".//member-info"):
        pid = member.findtext("bioguideID")
        if pid in by_id:
            verified.append(pid)
            names = [member.findtext("official-name"), " ".join(member.findtext(k) or "" for k in ("firstname", "middlename", "lastname"))]
            by_id[pid]["aliases"] = [name for name in names if name]
    provenance["sources"].append({"url": url, "sha256": hashlib.sha256(response.content).hexdigest(),
                                  "publish_date": root.attrib.get("publish-date"), "verified_ids": verified})
    # Roster-linked Wikidata aliases corroborate full legal names that the
    # congressional roster abbreviates. These are secondary name evidence;
    # the person ID and service terms still come from the Bioguide crosswalk.
    # Fetch only aliases needed by this snapshot, rather than every legislator
    # since 2010. A roster surname narrows a fetch, never resolves an identity.
    primary = MemberResolver(people)
    with duckdb.connect(str(snapshot), read_only=True, config={"threads": 2}) as conn:
        names = conn.execute("SELECT DISTINCT member, source, chamber FROM canonical_transactions WHERE source IN ('house_pdf','gemini_ocr','senate_efd')").fetchall()
    unmatched_surnames = {token for name, source, chamber in names
                         if name and not primary.resolve(name, source, chamber).person_id
                         for token in canonical_member_key(name).split()[-2:]}
    relevant = {pid for surname in unmatched_surnames for pid in primary.by_surname.get(surname, set())}
    ids = sorted({qid for pid, qid in wikidata_ids.items() if pid in relevant})
    aliases_path = output / "wikidata-aliases.json"
    aliases = json.loads(aliases_path.read_text()) if aliases_path.exists() else {}
    ids = [qid for qid in ids if qid not in aliases]
    for offset in range(0, len(ids), 50):
        response = requests.get("https://www.wikidata.org/w/api.php", params={
            "action": "wbgetentities", "ids": "|".join(ids[offset:offset + 50]),
            "props": "labels|aliases", "languages": "en", "format": "json",
        }, headers={"User-Agent": "PTR-Alpha/0.1 (public congressional identity research; agent-local)"}, timeout=60)
        response.raise_for_status()
        payload = response.json()
        if "entities" not in payload:
            raise ValueError(f"Wikidata did not return entities: {payload.get('error', {}).get('code')}")
        for qid, entity in payload["entities"].items():
            aliases[qid] = sorted({a["value"] for a in entity.get("aliases", {}).get("en", [])}
                                 | {a["value"] for a in entity.get("labels", {}).values()})
        provenance["sources"].append({"url": response.url, "sha256": hashlib.sha256(response.content).hexdigest()})
        save_json(aliases_path, aliases)
        time.sleep(5)
    for pid, qid in wikidata_ids.items():
        by_id[pid].setdefault("aliases", []).extend(aliases.get(qid, []))
    save_json(output / "wikidata-aliases.json", aliases)
    save_json(output / "roster.json", people)
    save_json(output / "roster-provenance.json", provenance)


def prepare(snapshot, output):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "split.json").exists():
        raise ValueError("Split already exists; do not replace the experiment")
    with duckdb.connect(str(snapshot), read_only=True, config={"threads": 2}) as conn:
        pairs = official_pairs(conn)
    descriptions = sorted({r["description"] for r in pairs},
                          key=lambda d: hashlib.sha256((SALT + d).encode()).hexdigest())
    boundary = len(descriptions) * 80 // 100
    train = set(descriptions[:boundary])
    save_json(output / "train.json", [r for r in pairs if r["description"] in train])
    save_json(output / "holdout.json", [r for r in pairs if r["description"] not in train])
    metadata = {"snapshot": str(snapshot.resolve()), "salt": SALT, "descriptions": len(descriptions),
                "train_descriptions": boundary, "holdout_descriptions": len(descriptions) - boundary,
                "pairs": len(pairs)}
    save_json(output / "split.json", metadata)
    download_roster(output, snapshot)
    print(json.dumps(metadata))


def write_enrichment(conn, rows, *, accept_tickers):
    """Add derived columns, without changing any accepted source row or receipt."""
    conn.execute("""CREATE TABLE congress_row_enrichment (
        id INTEGER PRIMARY KEY, inferred_ticker VARCHAR, person_id VARCHAR,
        ticker_reason VARCHAR, ticker_support INTEGER, person_reason VARCHAR)""")
    if rows:
        frame = pd.DataFrame(rows, columns=["id", "inferred_ticker", "person_id", "ticker_reason", "ticker_support", "person_reason"])
        conn.register("enrichment_input", frame)
        try:
            conn.execute("INSERT INTO congress_row_enrichment SELECT * FROM enrichment_input")
        finally:
            conn.unregister("enrichment_input")
    conn.execute(f"""CREATE VIEW enriched_congress_transactions AS
        SELECT c.* REPLACE(COALESCE(c.ticker,
            CASE WHEN {str(accept_tickers).upper()} THEN e.inferred_ticker END) AS ticker),
               e.inferred_ticker AS proposed_ticker,
               e.person_id, e.ticker_reason, e.ticker_support, e.person_reason
        FROM canonical_transactions c LEFT JOIN congress_row_enrichment e USING (id)""")


def price_symbol(ticker):
    if not ticker:
        return None
    ticker = ticker.upper().replace(".", "-")
    # A true rename shares history; an acquisition never does. The displayed
    # trade ticker remains contemporaneous even when the price store uses its
    # successor's backfilled history.
    return TickerResolver.RENAME_MAP.get(ticker, (ticker, ""))[0]


def price_coverage(conn, records):
    """Require actual positive closes at both 90d windows' entry/exit and SPY.

    This is endpoint coverage, not a claim that generation provenance is certified.
    Price generation certification remains the scoring implementation's job.
    """
    needed = set()
    by_id = {}
    windows = {}
    for r in records:
        days = (r["transaction_date"], r["disclosure_date"])
        if any(day is None for day in days):
            by_id[r["id"]] = ()
            continue
        for day in days:
            if day not in windows:
                windows[day] = (next_nyse_session(day).date(), previous_nyse_session(day + timedelta(days=90)).date())
        endpoints = set(windows[days[0]] + windows[days[1]])
        old, new = price_symbol(r["ticker"]), price_symbol(r["after_ticker"])
        by_id[r["id"]] = (old, new, endpoints)
        needed.update((symbol, day) for symbol in {old, new, "SPY"} if symbol for day in endpoints)
    wanted = pd.DataFrame(sorted(needed), columns=["ticker", "date"])
    conn.register("wanted_endpoints", wanted)
    try:
        valid = set(conn.execute("""SELECT p.ticker, p.date FROM prices p
            JOIN wanted_endpoints w USING (ticker, date)
            WHERE isfinite(p.close) AND p.close > 0""").fetchall())
    finally:
        conn.unregister("wanted_endpoints")
    for r in records:
        values = by_id[r["id"]]
        if not values:
            r["before_price"] = r["after_price"] = False
            continue
        old, new, endpoints = values
        equity = asset_reason(_without_account_metadata(r["asset_description"] or ""), r["instrument_type"] or "") is None
        r["before_price"] = equity and bool(old) and all((s, d) in valid for s in {old, "SPY"} for d in endpoints)
        r["after_price"] = equity and bool(new) and all((s, d) in valid for s in {new, "SPY"} for d in endpoints)


def simple_merge(first, second):
    from analyzer.member_names import _same_person

    a, b = canonical_member_key(first).split(), canonical_member_key(second).split()
    if a == b:
        return True
    if len(a) < 2 or len(b) < 2 or a[-1] != b[-1] or not _same_person(a[0].lower(), b[0].lower()):
        return False
    return all(len(token) == 1 for token in a[1:-1] + b[1:-1])


def measure(snapshot, output, scratch):
    split = json.loads((output / "split.json").read_text())
    if str(snapshot.resolve()) != split["snapshot"]:
        raise ValueError("Snapshot differs from fixed experiment")
    # Exclusive receipt is created BEFORE loading labels: accidental reruns
    # cannot produce a second claimed final-block evaluation.
    with (output / "holdout-consumed.json").open("x") as receipt:
        json.dump({"snapshot": str(snapshot), "date": str(datetime.now(UTC))}, receipt)
    train = json.loads((output / "train.json").read_text())
    resolver = AssetNameResolver((r["description"], r["ticker"]) for r in train)
    holdout = json.loads((output / "holdout.json").read_text())
    predictions = []
    for r in holdout:
        prediction = resolver.resolve(r["description"], date.fromisoformat(r["day"]) if r["day"] else None, r["instrument"])
        predictions.append(dict(r, predicted=prediction.ticker, reason=prediction.reason, support=prediction.support))
    resolved = [r for r in predictions if r["predicted"]]
    correct = sum(r["predicted"] == r["ticker"] for r in resolved)
    holdout_result = {"rows": len(holdout), "resolved": len(resolved), "correct": correct,
                      "precision": correct / len(resolved) if resolved else None,
                      "recall": correct / len(holdout) if holdout else None,
                      "description_disjoint": not ({r['description'] for r in train} & {r['description'] for r in holdout})}
    save_json(output / "holdout-result.json", holdout_result)
    save_csv(output / "holdout-predictions.csv", predictions)
    print("Holdout: " + json.dumps(holdout_result), flush=True)
    # Precision is an actual acceptance criterion, not a sweep target.
    if not resolved or correct / len(resolved) < .99:
        raise ValueError("Holdout precision <99%; do not apply this resolver")
    enrich(snapshot, output, scratch)


def enrich(snapshot, output, scratch):
    """Continue proof/reporting from the saved result; NEVER re-evaluate labels.

    A failed holdout permits candidate audits and the independent identity proof,
    but leaves every ticker in the enriched view unchanged.
    """
    split = json.loads((output / "split.json").read_text())
    if str(snapshot.resolve()) != split["snapshot"]:
        raise ValueError("Snapshot differs from fixed experiment")
    holdout_result = json.loads((output / "holdout-result.json").read_text())
    accept_tickers = bool(holdout_result["resolved"]) and holdout_result["precision"] >= .99
    train = json.loads((output / "train.json").read_text())
    resolver = AssetNameResolver((r["description"], r["ticker"]) for r in train)
    scratch.mkdir(parents=True, exist_ok=True)
    copy = scratch / "congress.duckdb"
    if copy.exists():
        raise ValueError("Scratch database already exists")
    subprocess.run(["cp", "--reflink=always", str(snapshot), str(copy)], check=True)
    # Published snapshots are 0444; cp deliberately retains that mode.
    # Only this new scratch copy becomes writable, never the source snapshot.
    copy.chmod(0o600)
    people = MemberResolver(json.loads((output / "roster.json").read_text()))
    with duckdb.connect(str(copy), config={"threads": 2}) as conn:
        conn.execute("CREATE TEMP TABLE before_canonical AS SELECT * FROM canonical_transactions")
        conn.execute("CREATE TEMP TABLE before_transactions AS SELECT * FROM transactions")
        conn.execute("SELECT * FROM canonical_transactions ORDER BY id")
        columns = [c[0] for c in conn.description]
        # Native date/None scalars, not pandas NaT/nan sentinels.
        records = [dict(zip(columns, row)) for row in conn.fetchall()]
        official = [r for r in records if r["source"] in OFFICIAL]
        enrichments, gains, unmatched = [], [], []
        names_by_person = defaultdict(set)
        for r in official:
            inferred = resolver.resolve(r["asset_description"] or "", r["transaction_date"], r["instrument_type"] or "")
            person = people.resolve(r["member"], r["source"], r["chamber"], r["transaction_date"])
            r.update(after_ticker=r["ticker"] or inferred.ticker, person_id=person.person_id,
                     ticker_reason="already_reported" if r["ticker"] else inferred.reason,
                     ticker_support=inferred.support, person_reason=person.reason)
            enrichments.append((r["id"], None if r["ticker"] else inferred.ticker, person.person_id,
                                r["ticker_reason"], inferred.support, person.reason))
            if person.person_id:
                names_by_person[person.person_id].add(r["member"])
            else:
                unmatched.append(r)
            if not r["ticker"] and inferred.ticker:
                gains.append(r)
        price_coverage(conn, official)
        conn.execute("BEGIN TRANSACTION")
        try:
            write_enrichment(conn, enrichments, accept_tickers=accept_tickers)
            proof = {}
            for table, baseline in [("canonical_transactions", "before_canonical"), ("transactions", "before_transactions")]:
                proof[table + "_lost_or_changed"] = conn.execute(f"SELECT count(*) FROM (SELECT * FROM {baseline} EXCEPT ALL SELECT * FROM {table})").fetchone()[0]
                proof[table + "_added_or_changed"] = conn.execute(f"SELECT count(*) FROM (SELECT * FROM {table} EXCEPT ALL SELECT * FROM {baseline})").fetchone()[0]
            proof["filings_with_lower_count"] = conn.execute("""SELECT count(*) FROM
                (SELECT doc_id, count(*) n FROM before_canonical GROUP BY doc_id) b
                LEFT JOIN (SELECT doc_id,count(*) n FROM canonical_transactions GROUP BY doc_id) a
                ON a.doc_id IS NOT DISTINCT FROM b.doc_id WHERE coalesce(a.n,0) < b.n""").fetchone()[0]
            proof["enrichment_join_row_delta"] = conn.execute("SELECT (SELECT count(*) FROM enriched_congress_transactions) - (SELECT count(*) FROM canonical_transactions)").fetchone()[0]
            proof["corporate_person_ids"] = conn.execute("SELECT count(*) FROM enriched_congress_transactions WHERE source IN ('form4','13f') AND person_id IS NOT NULL").fetchone()[0]
            if any(proof.values()):
                raise ValueError(f"Preservation failed: {proof}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    before_groups = member_identity_groups(r["member"] for r in official)
    purchase = [r for r in official if r["transaction_type"] == "Purchase"]
    summary = {"snapshot": str(snapshot), "scratch": str(copy), "canonical_rows": len(records),
               "official_rows": len(official), "purchases": len(purchase),
               "name_strings": len({r["member"] for r in official}),
               "persons_before": len(set(before_groups.values()) - {""}),
               "bioguide_persons_after": len(names_by_person),
               "unmatched_rows": len(unmatched), "unmatched_names": len({r["member"] for r in unmatched}),
               "person_matched_rows": sum(bool(r["person_id"]) for r in official),
               "legacy_member_key_rows": sum(bool(r["member_key"]) for r in official),
               "ticker_before": sum(bool(r["ticker"]) for r in official),
               "ticker_after": sum(bool(r["after_ticker"] if accept_tickers else r["ticker"]) for r in official),
               "proposed_ticker_after": sum(bool(r["after_ticker"]) for r in official),
               "ticker_holdout_passed": accept_tickers,
               "accepted_gains": len(gains) if accept_tickers else 0,
               "gained": len(gains), "gained_with_price": sum(r["after_price"] for r in gains),
               "purchase_ticker_before": sum(bool(r["ticker"]) for r in purchase),
               "purchase_ticker_after": sum(bool(r["after_ticker"] if accept_tickers else r["ticker"]) for r in purchase),
               "proposed_purchase_ticker_after": sum(bool(r["after_ticker"]) for r in purchase),
               "headline_before": sum(bool(r["member_key"]) and r["before_price"] for r in purchase),
               "headline_after": sum(bool(r["person_id"]) and r["after_price" if accept_tickers else "before_price"] for r in purchase),
               "proposed_headline_after": sum(bool(r["person_id"]) and r["after_price"] for r in purchase),
               "holdout": holdout_result, "preservation": proof,
               "person_reasons": dict(Counter(r["person_reason"] for r in official)),
               "untickered_reasons": dict(Counter(r["ticker_reason"] for r in official if not r["ticker"]))}
    groups = defaultdict(list)
    for r in official:
        year = r["transaction_date"].year if r["transaction_date"] else None
        kind = "senate" if r["source"] == "senate_efd" else "scanned" if str(r["doc_id"]).startswith(("8", "9")) else "electronic"
        groups[year, r["source"], kind].append(r)
    by_source = []
    for (year, source, kind), rows in sorted(groups.items(), key=lambda item: str(item[0])):
        gained = [r for r in rows if not r["ticker"] and r["after_ticker"]]
        by_source.append({"year": year, "source": source, "filing_kind": kind, "total": len(rows),
                          "ticker_before": sum(bool(r["ticker"]) for r in rows),
                          "ticker_after": sum(bool(r["after_ticker"] if accept_tickers else r["ticker"]) for r in rows),
                          "proposed_ticker_after": sum(bool(r["after_ticker"]) for r in rows), "gained": len(gained),
                          "gained_with_price": sum(r["after_price"] for r in gained)})
    save_csv(output / "coverage-by-year-source.csv", by_source)
    audit_fields = ["id", "doc_id", "source", "member", "transaction_date", "asset_description", "after_ticker", "ticker_support", "after_price", "person_id"]
    audit = [{k: r[k] for k in audit_fields} for r in gains]
    rng = random.Random(20261106)
    save_csv(output / "newly-resolved-random-30.csv", rng.sample(audit, min(30, len(audit))))
    save_csv(output / "newly-resolved-lowest-30.csv", sorted(audit, key=lambda r: (r["ticker_support"], r["id"]))[:30])
    save_csv(output / "all-gains.csv", audit)
    counts = Counter((r["member"], r["source"], r["person_reason"]) for r in unmatched)
    save_csv(output / "unmatched-names.csv", [{"member": name, "source": source, "reason": reason, "rows": n}
                                              for (name, source, reason), n in sorted(counts.items())])
    merges = [{"person_id": pid, "first": a, "second": b, "simple": simple_merge(a, b)}
              for pid, names in sorted(names_by_person.items())
              for a, b in itertools.combinations(sorted(names), 2)]
    save_csv(output / "merges-random-20.csv", rng.sample(merges, min(20, len(merges))))
    save_csv(output / "merges-nontrivial.csv", [r for r in merges if not r["simple"]])
    save_csv(output / "all-merges.csv", merges)
    save_json(output / "metrics.json", summary)
    print(json.dumps(summary, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "roster", "measure", "enrich"])
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.snapshot, args.output)
    elif args.phase == "roster":
        download_roster(args.output, args.snapshot)
    elif args.scratch is None:
        parser.error("measure requires --scratch")
    elif args.phase == "measure":
        measure(args.snapshot, args.output, args.scratch)
    else:
        enrich(args.snapshot, args.output, args.scratch)


if __name__ == "__main__":
    main()
