#!/usr/bin/env python3
"""Read-only congressional data delta audit (current DB vs authoritative sources).

Quantifies exactly what the current congressional disclosure database is
missing relative to the official sources ("the rest" the user asked about):

  * House PTRs - the live official ``{year}FD.ZIP`` metadata archives for
    2015-2026 (reusing the committed ``audit_house_coverage`` fetch/parse
    logic) vs the current main database: ``metadata`` rows, per-archive-year
    ``pdf_parse_runs`` / ``pdf_downloads``, and the
    ``<data_dir>/<year>/pdfs`` artifacts.
  * Senate eFD - the live efdsearch PTR window report list (same search
    machinery as ``senate_sweep``; falls back to the committed staged sweep
    inventory ``.staging/senate/gen-live-20260809/`` when efdsearch blocks
    the client) vs the current senate database transactions.
  * Orphans - DB/artifact doc IDs that no official archive lists.
  * Price coverage - per-ticker price rows in ``prices`` vs the transaction
    date span, with NYSE-session expected coverage.
  * Pinned canaries: 2015-2020 PTR counts, doc 8218519 archive-year, and the
    two live Senate canary filings.

The delta JSON records per-year expected/current/missing counts, missing
Senate filings, orphan lists, and ticker/price gap tables.  This script is
read-only: the databases are opened ``read_only=True`` and the only network
traffic is the public House archive ZIPs and the efdsearch report list.

Usage (system interpreter, src on the path, like the other audit scripts):

    PYTHONPATH=src python3 scripts/audit_delta.py --output /tmp/delta.json

Exit status: 0 = complete and canaries passed; 1 = complete but canary
violation; 2 = an official source could not be fetched (delta still written);
3 = hard failure before a delta could be produced.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import requests

# The scripts/ package lives at the repo root; ``analyzer`` under src/.
_REPO_ROOT = Path(__file__).resolve().parents[1]
for _entry in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from scripts import audit_house_coverage  # noqa: E402

DEFAULT_FIRST_YEAR = 2015
DEFAULT_LAST_YEAR = 2026
DEFAULT_LEGACY_FIRST_YEAR = 2008
DEFAULT_LEGACY_LAST_YEAR = 2014
DEFAULT_SENATE_STAGED_GENERATION = "gen-live-20260809"
DEFAULT_SENATE_WINDOW_DAYS = 365

# Pinned official PTR counts per 2015-2020 House archive.  These archives are
# closed; a mismatch means the live archive changed or the fetch regressed.
PINNED_PTR_COUNTS_2015_2020 = {
    2015: 728,
    2016: 765,
    2017: 801,
    2018: 830,
    2019: 683,
    2020: 733,
}

# Pinned archive-year attribution canary: doc 8218519 (Michael McCaul PTR,
# filed 2022-01-04) is listed in the 2021 archive, not 2022.  The current DB
# has the metadata row but no parse run / PDF artifact - exactly the kind of
# "missing" the audit must surface under the 2021 row.
CANARY_8218519_ARCHIVE_YEAR = 2021

# Live Senate canary filings pinned by the committed sweep (senate_sweep.py):
# Katie Britt (1 accepted row) and Rick Scott (12 accepted rows).  Their
# presence in the current senate DB proves the DB was swept through the last
# complete live generation.
SENATE_CANARY_FILINGS = {
    "37900303-65bf-467d-962b-76555d510b28": {
        "member": "KATIE BRITT",
        "official_filing_date": "2026-01-29",
    },
    "d20def77-73a7-44e0-8be0-b9b05492deed": {
        "member": "RICK SCOTT",
        "official_filing_date": "2026-08-03",
    },
}

_EQUITY_TICKER_RE = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
_LEGACY_SENATE_DOC_ID_RE = re.compile(
    r"^[A-Z][A-Za-z]+_[A-Z][A-Za-z]+_[0-9]{2}_[0-9]{2}_[0-9]{4}$"
)

MAX_DETAIL_LISTS = 500  # cap for JSON detail lists (missing doc IDs etc.)


class AuditDeltaError(Exception):
    """Hard failure before a delta could be produced."""


# --------------------------------------------------------------------------- #
# House: official archives (reuses audit_house_coverage)
# --------------------------------------------------------------------------- #


def fetch_house_archive(year: int, session: requests.Session, timeout: int) -> dict:
    """Fetch one official archive; return PTR doc IDs and provenance."""
    status, content, last_modified = audit_house_coverage.fetch_metadata_archive(
        year, session, timeout
    )
    if status != 200 or content is None:
        raise RuntimeError(f"HTTP {status} fetching {year}FD.ZIP")
    metadata = audit_house_coverage.parse_metadata(content, year)
    ptr_mask = metadata["FilingType"] == "P"
    return {
        "http_status": status,
        "metadata_records": int(len(metadata)),
        "ptr_expected": int(ptr_mask.sum()),
        "ptr_doc_ids": sorted(set(metadata.loc[ptr_mask, "DocID"].astype(str))),
        "last_modified": last_modified,
    }


def fetch_house_archives(
    first_year: int,
    last_year: int,
    *,
    timeout: int,
    session: requests.Session | None = None,
) -> dict[int, dict]:
    """Fetch every audited archive; per-year errors are recorded, not fatal."""
    archives: dict[int, dict] = {}
    own_session = session is None
    session = session or requests.Session()
    try:
        for year in range(first_year, last_year + 1):
            row: dict[str, Any] = {"year": year, "error": None}
            try:
                row.update(fetch_house_archive(year, session, timeout))
            except Exception as exc:  # one broken year must not hide the rest
                row.update(
                    {
                        "http_status": None,
                        "metadata_records": None,
                        "ptr_expected": None,
                        "ptr_doc_ids": [],
                        "last_modified": None,
                    }
                )
                row["error"] = f"{type(exc).__name__}: {exc}"
            archives[year] = row
    finally:
        if own_session:
            session.close()
    return archives


def scan_pdf_inventory(data_dir: Path, first_year: int, last_year: int) -> dict[int, set[str]]:
    """``<data_dir>/<year>/pdfs/<doc_id>.pdf`` -> {year: {doc_ids}}."""
    inventory = audit_house_coverage.scan_local_inventory(data_dir)
    return {
        year: inventory[year]
        for year in range(first_year, last_year + 1)
        if year in inventory
    }


# --------------------------------------------------------------------------- #
# House: current DB state
# --------------------------------------------------------------------------- #


def _table_exists(conn: duckdb.DuckDBPyConnection, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_name = ? AND table_schema = 'main'",
            [table],
        ).fetchone()
        is not None
    )


def read_house_db_sets(conn: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Current House doc sets from the main DB (read-only).

    ``artifacts_by_year`` is authoritative: ``pdf_parse_runs.year`` /
    ``pdf_downloads.year`` are the archive years used at ingestion.  ``meta_p``
    is the doc-level PTR set from ``metadata``; archive-year attribution for
    metadata-only docs happens against the official archives (doc IDs are
    unique across archives, so the attribution is exact).
    """
    artifacts_by_year: dict[int, set[str]] = defaultdict(set)
    if _table_exists(conn, "pdf_parse_runs"):
        for year, doc_id in conn.execute(
            "SELECT year, doc_id FROM pdf_parse_runs"
        ).fetchall():
            artifacts_by_year[int(year)].add(str(doc_id))
    if _table_exists(conn, "pdf_downloads"):
        for year, doc_id in conn.execute(
            "SELECT year, doc_id FROM pdf_downloads"
        ).fetchall():
            artifacts_by_year[int(year)].add(str(doc_id))

    meta_p: set[str] = set()
    meta_rows: dict[str, dict[str, Any]] = {}
    if _table_exists(conn, "metadata"):
        for doc_id, filing_type, filing_date in conn.execute(
            "SELECT doc_id, filing_type, filing_date FROM metadata"
        ).fetchall():
            meta_rows[str(doc_id)] = {
                "filing_type": filing_type,
                "filing_date": filing_date.isoformat() if filing_date else None,
            }
            if filing_type == "P":
                meta_p.add(str(doc_id))

    # Senate-style legacy rows (Last_First_MM_DD_YYYY) imported into the main
    # DB before the UUID eFD era; they are not House docs.
    legacy_senate_doc_ids: set[str] = set()
    if _table_exists(conn, "transactions"):
        for (doc_id,) in conn.execute(
            "SELECT DISTINCT doc_id FROM transactions "
            "WHERE doc_id IS NOT NULL"
        ).fetchall():
            if _LEGACY_SENATE_DOC_ID_RE.match(str(doc_id)):
                legacy_senate_doc_ids.add(str(doc_id))
        legacy_senate_rows = int(
            conn.execute(
                "SELECT COUNT(*) FROM transactions WHERE doc_id IS NOT NULL "
                "AND regexp_matches(doc_id, '^[A-Z][A-Za-z]+_[A-Z][A-Za-z]+_"
                "[0-9]{2}_[0-9]{2}_[0-9]{4}$')"
            ).fetchone()[0]
        )
    else:
        legacy_senate_rows = 0

    return {
        "artifacts_by_year": dict(artifacts_by_year),
        "meta_p": meta_p,
        "meta_rows": meta_rows,
        "legacy_senate_doc_ids": sorted(legacy_senate_doc_ids),
        "legacy_senate_rows": legacy_senate_rows,
    }


def attribute_metadata_to_archives(
    meta_p: set[str], archives: dict[int, dict]
) -> tuple[dict[int, set[str]], set[str]]:
    """Attribute metadata P docs to archive years (exact; doc IDs unique)."""
    doc_to_year: dict[str, int] = {}
    for year, row in archives.items():
        if row.get("error"):
            continue
        for doc_id in row["ptr_doc_ids"]:
            doc_to_year[doc_id] = year
    attributed: dict[int, set[str]] = defaultdict(set)
    unattributed: set[str] = set()
    for doc_id in meta_p:
        year = doc_to_year.get(doc_id)
        if year is None:
            unattributed.add(doc_id)
        else:
            attributed[year].add(doc_id)
    return dict(attributed), unattributed


def build_house_delta(
    archives: dict[int, dict],
    db_sets: dict[str, Any],
    pdf_inventory: dict[int, set[str]],
) -> dict[str, Any]:
    """Per-year expected/current/missing rows plus orphans and summary."""
    expected_by_year = {
        year: set(row["ptr_doc_ids"]) for year, row in archives.items()
    }
    all_official_doc_ids: set[str] = set().union(*expected_by_year.values())

    meta_attributed, meta_unattributed = attribute_metadata_to_archives(
        db_sets["meta_p"], archives
    )

    artifact_docs_all: set[str] = set()
    pdf_docs_all: set[str] = set()
    for year, docs in db_sets["artifacts_by_year"].items():
        artifact_docs_all |= docs
    for docs in pdf_inventory.values():
        pdf_docs_all |= docs

    years: list[dict[str, Any]] = []
    for year in sorted(archives):
        row = archives[year]
        entry: dict[str, Any] = {
            "year": year,
            "error": row.get("error"),
            "metadata_records": row.get("metadata_records"),
            "expected": row.get("ptr_expected"),
        }
        expected = expected_by_year[year]
        current_artifacts = db_sets["artifacts_by_year"].get(year, set())
        current_pdfs = pdf_inventory.get(year, set())
        current_metadata = meta_attributed.get(year, set())
        missing_artifacts = sorted(expected - current_artifacts)
        entry.update(
            {
                "current_metadata": len(current_metadata),
                "missing_metadata": len(expected - current_metadata),
                "current_artifacts": len(current_artifacts),
                "covered_artifacts": len(expected & current_artifacts),
                "missing_artifacts": len(missing_artifacts),
                "missing_artifact_doc_ids": missing_artifacts,
                "current_pdfs": len(current_pdfs),
                "covered_pdfs": len(expected & current_pdfs),
                "missing_pdfs": len(expected - current_pdfs),
                "orphan_pdfs": len(current_pdfs - expected),
                "orphan_pdf_doc_ids": sorted(current_pdfs - expected),
            }
        )
        years.append(entry)

    artifact_orphans = sorted(artifact_docs_all - all_official_doc_ids)
    pdf_orphans = sorted(pdf_docs_all - all_official_doc_ids)
    meta_orphans = sorted(db_sets["meta_p"] - all_official_doc_ids)

    audited = [row for row in years if row["error"] is None]
    summary = {
        "years_audited": len(audited),
        "years_failed": len(years) - len(audited),
        "expected_total": sum(row["expected"] or 0 for row in audited),
        "current_metadata_total": sum(row["current_metadata"] for row in audited),
        "missing_metadata_total": sum(row["missing_metadata"] for row in audited),
        "current_artifacts_total": sum(row["current_artifacts"] for row in audited),
        "missing_artifacts_total": sum(row["missing_artifacts"] for row in audited),
        "current_pdfs_total": sum(row["current_pdfs"] for row in audited),
        "missing_pdfs_total": sum(row["missing_pdfs"] for row in audited),
        "orphan_artifacts_total": len(artifact_orphans),
        "orphan_pdfs_total": len(pdf_orphans),
        "orphan_metadata_total": len(meta_orphans),
        "metadata_unattributed_total": len(meta_unattributed),
    }

    # Docs with no trace at all in the DB (metadata, artifact, or PDF).
    db_trace_docs = (
        artifact_docs_all | db_sets["meta_p"] | pdf_docs_all
    )
    no_trace = sorted(all_official_doc_ids - db_trace_docs)
    summary["official_docs_with_no_db_trace"] = len(no_trace)

    legacy_2015_2020 = {
        "expected": sum(
            PINNED_PTR_COUNTS_2015_2020[y] for y in PINNED_PTR_COUNTS_2015_2020
        ),
        "current_artifacts": sum(
            len(db_sets["artifacts_by_year"].get(y, set()))
            for y in PINNED_PTR_COUNTS_2015_2020
        ),
        "missing_artifacts": sum(
            len(expected_by_year.get(y, set()))
            - len(db_sets["artifacts_by_year"].get(y, set()))
            for y in PINNED_PTR_COUNTS_2015_2020
        ),
        "years": sorted(PINNED_PTR_COUNTS_2015_2020),
    }

    return {
        "years": years,
        "summary": summary,
        "orphans": {
            "artifact_doc_ids": artifact_orphans,
            "pdf_doc_ids": pdf_orphans,
            "metadata_doc_ids": meta_orphans,
            "metadata_unattributed_doc_ids": sorted(meta_unattributed),
        },
        "no_db_trace_doc_ids": no_trace,
        "legacy_2015_2020": legacy_2015_2020,
    }


# --------------------------------------------------------------------------- #
# Senate: official live window list vs current senate DB
# --------------------------------------------------------------------------- #


class _NullDB:
    """DB stub so the eFD search machinery never persists (like senate_sweep)."""

    def close(self) -> None:  # pragma: no cover - trivial stub
        return None


def _live_senate_window(start: date, end: date) -> list[dict]:
    """Fetch the official efdsearch PTR list for [start, end] (read-only)."""
    from analyzer.senate_efd import SenateEFDSource

    with tempfile.TemporaryDirectory(prefix="audit-delta-efd-") as tmp:
        source = SenateEFDSource(
            data_dir=tmp, read_only=False, db=_NullDB(), ingestion_generation=None
        )
        try:
            reports = source._search_reports(start, end)
        finally:
            source.close()
    result = []
    for report in reports:
        path = str(report.get("report_path") or "").rstrip("/")
        source_record_id = path.rsplit("/", 1)[-1] if path else None
        if not source_record_id:
            continue
        result.append(
            {
                "source_record_id": source_record_id,
                "member": report.get("senator"),
                "official_filing_date": (
                    report.get("filed_date").isoformat()
                    if report.get("filed_date")
                    else None
                ),
            }
        )
    result.sort(key=lambda r: r["source_record_id"])
    return result


def _staged_senate_inventory(staging_root: Path, generation: str) -> tuple[list[dict], dict]:
    """Read the committed staged sweep inventory as the official list."""
    inventory_path = (
        staging_root
        / "senate"
        / generation
        / "report_inventory.jsonl"
    )
    manifest_path = staging_root / "senate" / generation / "manifest.json"
    if not inventory_path.is_file():
        raise AuditDeltaError(
            f"no staged senate inventory at {inventory_path} "
            "(run scripts/senate_sweep.py first)"
        )
    records = []
    with inventory_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    window = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        window = manifest.get("window", {})
    official = [
        {
            "source_record_id": str(r["source_record_id"]),
            "member": r.get("member"),
            "official_filing_date": r.get("official_filing_date"),
            "outcome": r.get("outcome"),
        }
        for r in records
        if r.get("source_record_id")
    ]
    official.sort(key=lambda r: r["source_record_id"])
    return official, {
        "generation": generation,
        "window": window,
        "inventory_records": len(records),
    }


def fetch_senate_official(
    start: date,
    end: date,
    *,
    staging_root: Path,
    staged_generation: str,
    live_fetcher: Any = None,
) -> tuple[list[dict], dict]:
    """Official Senate window report list: live efdsearch, staged fallback.

    Returns (official_reports, provenance).  The provenance records which
    source supplied the list and any live-fetch error, so a staged fallback is
    labeled, never silently substituted.
    """
    provenance: dict[str, Any] = {
        "source": None,
        "live_error": None,
        "window": {"start_date": start.isoformat(), "end_date": end.isoformat()},
    }
    fetcher = live_fetcher if live_fetcher is not None else _live_senate_window
    try:
        reports = fetcher(start, end)
        if reports:
            provenance["source"] = "live_efdsearch"
            return reports, provenance
        provenance["live_error"] = "empty live efdsearch window list"
    except Exception as exc:
        provenance["live_error"] = f"{type(exc).__name__}: {exc}"

    reports, staged = _staged_senate_inventory(staging_root, staged_generation)
    provenance["source"] = f"staged:{staged['generation']}"
    provenance["staged"] = staged
    return reports, provenance


def read_senate_db_docs(conn: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Distinct report doc IDs (source record IDs) in the senate DB."""
    if not _table_exists(conn, "transactions"):
        return {"doc_ids": set(), "rows": 0}
    rows = int(conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0])
    doc_ids = {
        str(doc_id)
        for (doc_id,) in conn.execute(
            "SELECT DISTINCT doc_id FROM transactions WHERE doc_id IS NOT NULL"
        ).fetchall()
    }
    return {"doc_ids": doc_ids, "rows": rows}


def build_senate_delta(
    official: list[dict],
    db_docs: dict[str, Any],
    legacy_main_db: dict[str, Any],
) -> dict[str, Any]:
    """Reconcile the official window list against the current senate DB."""
    official_ids = {r["source_record_id"] for r in official}
    current_ids = db_docs["doc_ids"]
    missing = sorted(official_ids - current_ids)
    outside_window = sorted(current_ids - official_ids)
    missing_rows = [r for r in official if r["source_record_id"] in set(missing)]
    return {
        "official_reports": len(official_ids),
        "current_reports": len(current_ids),
        "current_transaction_rows": db_docs["rows"],
        "in_both": len(official_ids & current_ids),
        "missing_in_window": missing_rows,
        "missing_count": len(missing),
        "db_outside_window": outside_window,
        "db_outside_window_count": len(outside_window),
        "legacy_main_db_senate_style_doc_ids": legacy_main_db[
            "legacy_senate_doc_ids"
        ],
        "legacy_main_db_senate_style_rows": legacy_main_db["legacy_senate_rows"],
    }


# --------------------------------------------------------------------------- #
# Price / ticker coverage
# --------------------------------------------------------------------------- #


def _read_ticker_tx(conn: duckdb.DuckDBPyConnection | None, exclude_sources: tuple[str, ...]) -> list[dict]:
    if conn is None or not _table_exists(conn, "transactions"):
        return []
    placeholders = ",".join("?" for _ in exclude_sources)
    if exclude_sources:
        # NULL source (legacy house rows) must be kept: SQL three-valued logic
        # would otherwise drop them (NULL NOT IN (...) is NULL/unknown).
        query = (
            f"SELECT ticker, transaction_date, instrument_type "
            f"FROM transactions WHERE ticker IS NOT NULL AND TRIM(ticker) <> '' "
            f"AND (source IS NULL OR source NOT IN ({placeholders}))"
        )
        params: list[Any] = list(exclude_sources)
    else:
        query = (
            "SELECT ticker, transaction_date, instrument_type FROM transactions "
            "WHERE ticker IS NOT NULL AND TRIM(ticker) <> ''"
        )
        params = []
    return [
        {
            "ticker": str(row[0]),
            "transaction_date": row[1],
            "instrument_type": row[2],
        }
        for row in conn.execute(query, params).fetchall()
    ]


def _read_prices(conn: duckdb.DuckDBPyConnection | None) -> dict[str, set[str]]:
    """ticker -> {iso dates} from the prices table (read-only)."""
    if conn is None or not _table_exists(conn, "prices"):
        return {}
    prices: dict[str, set[str]] = defaultdict(set)
    for ticker, price_date in conn.execute(
        "SELECT ticker, date FROM prices WHERE close > 0 AND isfinite(close)"
    ).fetchall():
        prices[str(ticker)].add(price_date.isoformat())
    return dict(prices)


def build_price_coverage(
    house_conn: duckdb.DuckDBPyConnection | None,
    senate_conn: duckdb.DuckDBPyConnection | None,
) -> dict[str, Any]:
    """Per-chamber ticker price coverage vs the transaction date span.

    House transactions are read from the main DB (capitol_trades excluded,
    they are a third-party reconciliation artifact); senate transactions from
    the senate DB.  Each chamber's tickers are checked against that chamber's
    ``prices`` cache.  Tickers are resolved through the production
    ``TickerResolver`` (renames/class shares) so prices are looked up under
    the symbol production would fetch.  The two chambers are kept in separate
    sections because their windows and price caches legitimately differ.
    """
    from analyzer.persistence.price_repository import nyse_sessions
    from analyzer.ticker_resolver import TickerResolver

    resolver = TickerResolver()

    def coverage_for(label: str, tx_rows: list[dict], prices: dict[str, set[str]]) -> dict:
        by_ticker: dict[str, dict[str, Any]] = {}
        excluded: Counter = Counter()
        for row in tx_rows:
            raw = str(row["ticker"]).strip().upper()
            if not _EQUITY_TICKER_RE.match(raw):
                excluded["non_equity_or_placeholder"] += 1
                continue
            tx_date = row["transaction_date"]
            by_ticker.setdefault(
                raw,
                {
                    "ticker": raw,
                    "chamber": label,
                    "transactions": 0,
                    "untimed_transactions": 0,
                    "first_transaction_date": None,
                    "last_transaction_date": None,
                    "price_rows": 0,
                    "price_first_date": None,
                    "price_last_date": None,
                    "sessions_expected": 0,
                    "sessions_covered": 0,
                    "coverage_ratio": None,
                    "status": "none",
                },
            )
            entry = by_ticker[raw]
            entry["transactions"] += 1
            if tx_date is None:
                entry["untimed_transactions"] += 1
                continue
            tx_date = tx_date.date() if hasattr(tx_date, "date") else tx_date
            if (
                entry["first_transaction_date"] is None
                or tx_date < entry["first_transaction_date"]
            ):
                entry["first_transaction_date"] = tx_date
            if (
                entry["last_transaction_date"] is None
                or tx_date > entry["last_transaction_date"]
            ):
                entry["last_transaction_date"] = tx_date

        for raw, entry in by_ticker.items():
            if entry["first_transaction_date"] is None:
                entry["status"] = "untimed"
                continue
            price_symbol = resolver.resolve(
                raw, entry["first_transaction_date"]
            ).price_symbol
            entry["price_symbol"] = price_symbol
            price_dates = prices.get(price_symbol, set())
            entry["price_rows"] = len(price_dates)
            if price_dates:
                entry["price_first_date"] = min(price_dates)
                entry["price_last_date"] = max(price_dates)
            start = entry["first_transaction_date"]
            end = entry["last_transaction_date"]
            if start > end:
                continue
            sessions = nyse_sessions(start, end)
            entry["sessions_expected"] = int(len(sessions))
            covered = sum(
                1 for s in sessions if s.date().isoformat() in price_dates
            )
            entry["sessions_covered"] = covered
            if entry["sessions_expected"]:
                entry["coverage_ratio"] = round(
                    covered / entry["sessions_expected"], 4
                )
            if entry["price_rows"] == 0:
                entry["status"] = "none"
            elif covered >= entry["sessions_expected"] and entry["sessions_expected"]:
                entry["status"] = "full"
            else:
                entry["status"] = "partial"
            entry["first_transaction_date"] = entry[
                "first_transaction_date"
            ].isoformat()
            entry["last_transaction_date"] = entry[
                "last_transaction_date"
            ].isoformat()
        return by_ticker, excluded

    def section(label: str, conn: duckdb.DuckDBPyConnection | None) -> dict:
        tx_rows = _read_ticker_tx(conn, ("capitol_trades",) if label == "house" else ())
        prices = _read_prices(conn)
        by_ticker, excluded = coverage_for(label, tx_rows, prices)
        full = sorted(t for t, e in by_ticker.items() if e["status"] == "full")
        partial = sorted(t for t, e in by_ticker.items() if e["status"] == "partial")
        none = sorted(t for t, e in by_ticker.items() if e["status"] == "none")
        untimed = sorted(
            t for t, e in by_ticker.items() if e["status"] == "untimed"
        )
        return {
            "tickers_total": len(by_ticker),
            "tickers_full": len(full),
            "tickers_partial": len(partial),
            "tickers_with_no_price_rows": len(none),
            "tickers_untimed": len(untimed),
            "excluded_non_equity_rows": dict(excluded),
            "full_tickers": full,
            "partial_tickers": partial[:MAX_DETAIL_LISTS],
            "no_price_tickers": none[:MAX_DETAIL_LISTS],
            "untimed_tickers": untimed,
            "details": {
                ticker: entry
                for ticker, entry in sorted(by_ticker.items())
            },
        }

    house = section("house", house_conn)
    senate = section("senate", senate_conn)
    return {
        "summary": {
            "chambers": ["house", "senate"],
            "tickers_total": house["tickers_total"] + senate["tickers_total"],
            "tickers_full": house["tickers_full"] + senate["tickers_full"],
            "tickers_partial": house["tickers_partial"] + senate["tickers_partial"],
            "tickers_with_no_price_rows": (
                house["tickers_with_no_price_rows"]
                + senate["tickers_with_no_price_rows"]
            ),
            "tickers_untimed": house["tickers_untimed"] + senate["tickers_untimed"],
            "excluded_non_equity_rows": {
                k: house["excluded_non_equity_rows"].get(k, 0)
                + senate["excluded_non_equity_rows"].get(k, 0)
                for k in set(house["excluded_non_equity_rows"])
                | set(senate["excluded_non_equity_rows"])
            },
        },
        "house": house,
        "senate": senate,
    }


# --------------------------------------------------------------------------- #
# Canaries
# --------------------------------------------------------------------------- #


def run_canaries(
    archives: dict[int, dict],
    house_db: dict[str, Any],
    pdf_inventory: dict[int, set[str]],
    senate_official: list[dict],
    senate_db: dict[str, Any],
) -> dict[str, Any]:
    """Verify the pinned canaries; failures are findings, not script errors."""
    results: dict[str, Any] = {}

    actual_doc_counts = {
        year: len(set(archives.get(year, {}).get("ptr_doc_ids", [])))
        for year in PINNED_PTR_COUNTS_2015_2020
    }
    counts_ok = all(
        archives.get(y, {}).get("error") is None
        and actual_doc_counts[y] == PINNED_PTR_COUNTS_2015_2020[y]
        for y in PINNED_PTR_COUNTS_2015_2020
    )
    results["house_ptr_counts_2015_2020"] = {
        "passed": bool(counts_ok),
        "expected": dict(PINNED_PTR_COUNTS_2015_2020),
        "actual": {str(y): actual_doc_counts[y] for y in PINNED_PTR_COUNTS_2015_2020},
        "failures": sorted(
            f"{y}: expected={PINNED_PTR_COUNTS_2015_2020[y]} "
            f"actual={actual_doc_counts[y]}"
            + (
                f" (archive error: {archives[y].get('error')})"
                if archives.get(y, {}).get("error")
                else ""
            )
            for y in PINNED_PTR_COUNTS_2015_2020
            if archives.get(y, {}).get("error") is not None
            or actual_doc_counts[y] != PINNED_PTR_COUNTS_2015_2020[y]
        ),
    }

    doc_id = "8218519"
    official_years = [
        year
        for year, row in archives.items()
        if row.get("error") is None and doc_id in row.get("ptr_doc_ids", [])
    ]
    meta_row = house_db["meta_rows"].get(doc_id)
    archive_ok = official_years == [CANARY_8218519_ARCHIVE_YEAR]
    meta_ok = meta_row is not None and meta_row["filing_type"] == "P"
    results["house_8218519_archive_year"] = {
        "passed": bool(archive_ok and meta_ok),
        "doc_id": doc_id,
        "expected_archive_year": CANARY_8218519_ARCHIVE_YEAR,
        "actual_archive_years": official_years,
        "db_metadata": meta_row,
        "db_artifact_present": any(
            doc_id in docs for docs in house_db["artifacts_by_year"].values()
        ),
        "db_pdf_present": any(
            doc_id in docs for docs in pdf_inventory.values()
        ),
        "failures": sorted(
            x
            for x in [
                None
                if archive_ok
                else f"official archive years {official_years}, expected {CANARY_8218519_ARCHIVE_YEAR}",
                None if meta_ok else f"metadata row missing/not PTR: {meta_row}",
            ]
            if x
        ),
    }

    official_ids = {r["source_record_id"] for r in senate_official}
    senate_missing = sorted(
        rid
        for rid, spec in SENATE_CANARY_FILINGS.items()
        if rid not in senate_db["doc_ids"]
    )
    results["senate_live_canary_filings_in_db"] = {
        "passed": not senate_missing,
        "expected": {
            rid: spec for rid, spec in SENATE_CANARY_FILINGS.items()
        },
        "present_in_db": sorted(
            rid for rid in SENATE_CANARY_FILINGS if rid in senate_db["doc_ids"]
        ),
        "missing_in_db": senate_missing,
        "in_official_window": sorted(
            rid for rid in SENATE_CANARY_FILINGS if rid in official_ids
        ),
    }

    results["passed"] = all(r["passed"] for r in results.values())
    return results


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def run_audit(
    *,
    data_dir: Path,
    senate_db_path: Path,
    staging_root: Path,
    first_year: int,
    last_year: int,
    senate_start: date,
    senate_end: date,
    timeout: int,
    staged_generation: str,
    live_senate_fetcher: Any = None,
) -> dict[str, Any]:
    main_db_path = data_dir / "congress.duckdb"
    if not main_db_path.is_file():
        raise AuditDeltaError(f"main database not found: {main_db_path}")

    archives = fetch_house_archives(
        first_year, last_year, timeout=timeout
    )
    pdf_inventory = scan_pdf_inventory(data_dir, first_year, last_year)

    senate_official, senate_provenance = fetch_senate_official(
        senate_start,
        senate_end,
        staging_root=staging_root,
        staged_generation=staged_generation,
        live_fetcher=live_senate_fetcher,
    )

    senate_db = {"doc_ids": set(), "rows": 0}
    with duckdb.connect(str(main_db_path), read_only=True) as main_conn:
        house_db = read_house_db_sets(main_conn)
        house_delta = build_house_delta(archives, house_db, pdf_inventory)
        if senate_db_path.is_file():
            with duckdb.connect(str(senate_db_path), read_only=True) as senate_conn:
                senate_db = read_senate_db_docs(senate_conn)
                price_coverage = build_price_coverage(main_conn, senate_conn)
        else:
            price_coverage = build_price_coverage(main_conn, None)

    senate_delta = build_senate_delta(senate_official, senate_db, house_db)

    canaries = run_canaries(
        archives, house_db, pdf_inventory, senate_official, senate_db
    )

    return {
        "audit": "congress_delta",
        "generated_at": datetime.now(UTC).isoformat(),
        "scope": {
            "main_db": str(main_db_path),
            "senate_db": str(senate_db_path),
            "data_dir": str(data_dir),
            "house_archives": f"{first_year}..{last_year}",
            "senate_window": {
                "start_date": senate_start.isoformat(),
                "end_date": senate_end.isoformat(),
            },
        },
        "sources": {
            "house": {
                "metadata_url_template": (
                    audit_house_coverage.METADATA_URL_TEMPLATE
                ),
                "archives": {
                    str(year): {
                        k: row[k]
                        for k in (
                            "http_status",
                            "metadata_records",
                            "ptr_expected",
                            "last_modified",
                            "error",
                        )
                        if k in row
                    }
                    for year, row in archives.items()
                },
            },
            "senate": senate_provenance,
        },
        "house": house_delta,
        "senate": senate_delta,
        "price_coverage": price_coverage,
        "canaries": canaries,
        "exit_code": 0,
    }


def _print_report(payload: dict[str, Any]) -> None:
    house = payload["house"]
    print("HOUSE PTR DELTA (official {year}FD.ZIP vs current DB)")
    print(
        f"{'year':>4} {'exp':>5} {'meta':>5} {'missMeta':>8} "
        f"{'arts':>5} {'missArts':>8} {'pdfs':>5} {'orphPdf':>7}"
    )
    for row in house["years"]:
        if row.get("error"):
            print(f"{row['year']:>4}  ERROR {row['error'][:60]}")
            continue
        print(
            f"{row['year']:>4} {row['expected']:>5} {row['current_metadata']:>5} "
            f"{row['missing_metadata']:>8} {row['current_artifacts']:>5} "
            f"{row['missing_artifacts']:>8} {row['current_pdfs']:>5} "
            f"{row['orphan_pdfs']:>7}"
        )
    s = house["summary"]
    print(
        f"{'total':>4} {s['expected_total']:>5} {s['current_metadata_total']:>5} "
        f"{s['missing_metadata_total']:>8} {s['current_artifacts_total']:>5} "
        f"{s['missing_artifacts_total']:>8} {s['current_pdfs_total']:>5} "
        f"{s['orphan_pdfs_total']:>7}"
    )
    print(f"legacy 2015-2020: expected={house['legacy_2015_2020']['expected']} "
          f"current={house['legacy_2015_2020']['current_artifacts']} "
          f"missing={house['legacy_2015_2020']['missing_artifacts']}")
    print(f"official docs with no DB trace: {s['official_docs_with_no_db_trace']}")
    orphans = house["orphans"]
    print(f"orphans: artifacts={len(orphans['artifact_doc_ids'])} "
          f"pdfs={len(orphans['pdf_doc_ids'])} metadata={len(orphans['metadata_doc_ids'])}")
    if orphans["pdf_doc_ids"]:
        print("  orphan pdfs:", orphans["pdf_doc_ids"])

    senate = payload["senate"]
    prov = payload["sources"]["senate"]
    prov_window = prov.get("window") or {}
    print(f"SENATE eFD DELTA (window {prov_window.get('start_date', '?')}.."
          f"{prov_window.get('end_date', '?')}, source={prov.get('source')})")
    print(f"official={senate['official_reports']} current_db={senate['current_reports']} "
          f"in_both={senate['in_both']} missing_in_window={senate['missing_count']} "
          f"db_outside_window={senate['db_outside_window_count']}")
    if prov.get("live_error"):
        print(f"  live efdsearch unavailable: {prov['live_error']}")

    price = payload["price_coverage"]
    summary = price["summary"]
    print(f"PRICE COVERAGE: tickers={summary['tickers_total']} full="
          f"{summary['tickers_full']} partial={summary['tickers_partial']} "
          f"no_price={summary['tickers_with_no_price_rows']} "
          f"untimed={summary['tickers_untimed']}")
    for chamber in summary["chambers"]:
        section = price[chamber]
        print(f"  {chamber}: tickers={section['tickers_total']} full="
              f"{section['tickers_full']} partial={section['tickers_partial']} "
              f"no_price={section['tickers_with_no_price_rows']}")
        if section["no_price_tickers"]:
            print("    no price rows:", section["no_price_tickers"][:40],
                  "..." if len(section["no_price_tickers"]) > 40 else "")

    canaries = payload["canaries"]
    print("CANARIES")
    for name, result in canaries.items():
        if name == "passed":
            continue
        print(f"  {name}: {'PASS' if result['passed'] else 'FAIL'}"
              + (f" {result['failures']}" if result.get("failures") else ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only delta audit: current congress.duckdb vs official House "
            "PTR archives (2015-2026) and Senate eFD window reports. Never "
            "writes to data/ or the database."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--senate-db",
        type=Path,
        default=None,
        help="Senate database path (default: <data-dir>/senate/congress.duckdb)",
    )
    parser.add_argument("--output", type=Path, default=Path("/tmp/congress_delta.json"))
    parser.add_argument("--first-year", type=int, default=DEFAULT_FIRST_YEAR)
    parser.add_argument("--last-year", type=int, default=DEFAULT_LAST_YEAR)
    parser.add_argument("--senate-start", type=date.fromisoformat, default=None)
    parser.add_argument("--senate-end", type=date.fromisoformat, default=None)
    parser.add_argument(
        "--staging-root",
        type=Path,
        default=Path(".staging"),
        help="Staging root holding senate/ staged sweep artifacts",
    )
    parser.add_argument(
        "--staged-generation",
        default=DEFAULT_SENATE_STAGED_GENERATION,
        help="Staged senate sweep generation used as the official-list fallback",
    )
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args(argv)

    if args.first_year > args.last_year:
        parser.error("--first-year must not exceed --last-year")

    senate_db_path = args.senate_db or (args.data_dir / "senate" / "congress.duckdb")
    senate_end = args.senate_end or date.today()
    senate_start = args.senate_start or (
        senate_end.replace(year=senate_end.year - 1)
        if senate_end.month != 2 or senate_end.day != 29
        else senate_end.replace(year=senate_end.year - 1, day=28)
    )
    if senate_start > senate_end:
        parser.error("--senate-start must not exceed --senate-end")

    try:
        payload = run_audit(
            data_dir=args.data_dir,
            senate_db_path=senate_db_path,
            staging_root=args.staging_root,
            first_year=args.first_year,
            last_year=args.last_year,
            senate_start=senate_start,
            senate_end=senate_end,
            timeout=args.timeout,
            staged_generation=args.staged_generation,
        )
    except AuditDeltaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    years_failed = sum(
        1 for row in payload["house"]["years"] if row.get("error") is not None
    )
    senate_source = payload["sources"]["senate"]["source"]
    if years_failed or senate_source is None:
        payload["exit_code"] = 2
    elif not payload["canaries"]["passed"]:
        payload["exit_code"] = 1
    else:
        payload["exit_code"] = 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    _print_report(payload)
    return payload["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
