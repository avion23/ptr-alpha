#!/usr/bin/env python3
"""Rank scanned filings for re-reading by expected error.

expected_wrong = rows * p_err(lane) + uncovered_pages * rows_per_covered_page
p_err(lane) is the share of audited rows with a wrong field (ocraudit sample,
per_row_comparison.csv) in that lane; unaudited lanes fall back to the pooled share.
Page coverage comes from source_row_id ``doc:page:N:row:M``; rows without it
(first-generation reads) count as uncovered. Read-only on --db.
Usage: rank_ocr_rereads_2026-11-17.py --db PATH --audit per_row_comparison.csv --out ranking.csv
"""

import argparse
import csv
import re
from collections import defaultdict

import duckdb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    conn = duckdb.connect(args.db, read_only=True)
    lane_of = dict(conn.execute(
        "SELECT doc_id, any_value(read_lane) FROM transactions WHERE source = 'gemini_ocr' GROUP BY 1").fetchall())
    stats = defaultdict(lambda: [0, 0])
    for row in csv.DictReader(open(args.audit)):
        if row["status"] != "matched":
            continue
        lane = lane_of.get(row["doc_id"]) or "unknown"
        stats[lane][0] += 1
        stats[lane][1] += bool(row["error_fields_DATMO"])
    pooled = sum(v[1] for v in stats.values()) / max(sum(v[0] for v in stats.values()), 1)
    p_err = {lane: (e / n if n >= 30 else pooled) for lane, (n, e) in stats.items()}
    print("p_err by lane (audited rows):", {k: (round(p_err[k], 3), stats[k][0]) for k in p_err}, "pooled", round(pooled, 3))

    pages = {}
    for doc_id, year in conn.execute(
            "SELECT json_extract_string(envelope,'$.doc_id'), json_extract_string(envelope,'$.page_count') "
            "FROM extraction_work GROUP BY 1, 2").fetchall():
        pages[doc_id] = int(year) if year else None
    rows = defaultdict(list)
    for doc_id, source_row_id, ticker, asset in conn.execute(
            "SELECT doc_id, source_row_id, ticker, asset_description FROM canonical_transactions "
            "WHERE source = 'gemini_ocr' AND (doc_id LIKE '8%' OR doc_id LIKE '9%')").fetchall():
        rows[doc_id].append((source_row_id, ticker, asset))
    out = []
    for doc_id, items in rows.items():
        lane = lane_of.get(doc_id) or "unknown"
        covered = {int(m[1]) for sid, _, _ in items if sid and (m := re.search(r":page:(\d+):", sid))}
        total = pages.get(doc_id)
        paged = [sid for sid, _, _ in items if sid and ":page:" in sid]
        per_page = len(paged) / len(covered) if covered else 0
        uncovered = max(total - len(covered), 0) if total else 0
        unpaged = len(items) - len(paged)
        # Rows with no page identity cannot be located on the form; treat all as suspect.
        expected = len(paged) * p_err.get(lane, pooled) + unpaged + uncovered * per_page
        out.append((doc_id, lane, len(items), total, len(covered), unpaged, round(expected, 1)))
    out.sort(key=lambda r: -r[-1])
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["doc_id", "lane", "rows", "pages", "pages_with_rows", "rows_without_page_identity", "expected_wrong_rows"])
        writer.writerows(out)
    print("filings ranked:", len(out), "total expected wrong rows:", round(sum(r[-1] for r in out)))
    for r in out[:15]:
        print(r)


if __name__ == "__main__":
    main()
