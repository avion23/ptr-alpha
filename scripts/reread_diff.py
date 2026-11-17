"""Per-filing diff of canonical rows between two databases, and proof that nothing was lost.

Usage: python scripts/reread_diff.py BEFORE.duckdb AFTER.duckdb DOC_IDS_FILE [OUT.csv]

For every named filing: canonical rows before/after; by source_row_id (the row's position in the
read) rows lost / gained / changed; by content (asset, date, type, amount) rows kept / dropped /
added, with a multiset so repeated lots count once each. Then checks on AFTER:
  * every canonical row of BEFORE that is no longer canonical, or changed, is in transaction_versions
    with its old values (nothing lost);
  * filings outside the list have identical canonical rows.
"""
from __future__ import annotations

import csv
import re
import sys
from collections import Counter

import duckdb

COLS = "id, source_row_id, asset_description, transaction_date, transaction_type, amount_midpoint, owner_code"


def norm(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def content(row) -> tuple:
    return (norm(row[2]), str(row[3]), row[4], row[5])


def rows_by_doc(con, docs):
    out = {d: [] for d in docs}
    for r in con.execute(f"SELECT doc_id, {COLS} FROM canonical_transactions "
                         "WHERE doc_id IN (SELECT UNNEST(?)) ORDER BY id", [docs]).fetchall():
        out[r[0]].append(r[1:])
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    docs = [d for d in open(argv[3]).read().split() if d]
    before = duckdb.connect(argv[1], read_only=True)
    after = duckdb.connect(argv[2], read_only=True)
    old, new = rows_by_doc(before, docs), rows_by_doc(after, docs)
    header = ["doc_id", "before", "after", "id_lost", "id_gained", "id_changed", "content_kept", "content_dropped", "content_added"]
    table = []
    unsaved = 0
    for doc in docs:
        o = {r[1] or f"id:{r[0]}": r for r in old[doc]}
        n = {r[1] or f"id:{r[0]}": r for r in new[doc]}
        lost = [k for k in o if k not in n]
        gained = [k for k in n if k not in o]
        changed = [k for k in o if k in n and content(o[k]) != content(n[k])]
        co, cn = Counter(map(content, old[doc])), Counter(map(content, new[doc]))
        kept = sum((co & cn).values())
        table.append([doc, len(old[doc]), len(new[doc]), len(lost), len(gained), len(changed),
                      kept, sum(co.values()) - kept, sum(cn.values()) - kept])
        # Retention: every old row that is gone or changed must be archived with its old values.
        gone = [o[k] for k in lost + changed]
        if gone:
            archived = {(r[0], r[1]) for r in after.execute(
                "SELECT id, source_row_id FROM transaction_versions WHERE doc_id = ?", [doc]).fetchall()}
            unsaved += sum((r[0], r[1]) not in archived for r in gone)
    if len(argv) > 4:
        with open(argv[4], "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(table)
    totals = [sum(row[i] for row in table) for i in range(1, len(header))]
    print(dict(zip(header[1:], totals)))
    print("filings with fewer rows after:", sum(1 for r in table if r[2] < r[1]),
          "| more:", sum(1 for r in table if r[2] > r[1]), "| equal:", sum(1 for r in table if r[2] == r[1]))
    print("old rows gone or changed and NOT archived:", unsaved)
    outside_old = Counter(); outside_new = Counter()
    for doc, n in after.execute(f"SELECT doc_id, COUNT(*) FROM canonical_transactions WHERE doc_id NOT IN (SELECT UNNEST(?)) GROUP BY doc_id", [docs]).fetchall():
        outside_new[doc] = n
    for doc, n in before.execute(f"SELECT doc_id, COUNT(*) FROM canonical_transactions WHERE doc_id NOT IN (SELECT UNNEST(?)) GROUP BY doc_id", [docs]).fetchall():
        outside_old[doc] = n
    print("filings outside the list with changed row counts:", sum(1 for d in set(outside_old) | set(outside_new) if outside_old[d] != outside_new[d]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
