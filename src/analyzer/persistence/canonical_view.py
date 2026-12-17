"""The canonical_transactions view: which stored rows count, live or as of a day."""

from __future__ import annotations

import re
from datetime import date

import duckdb
import pandas as pd


def terminal_run_exists(artifact: str, acceptance_filter: str = "") -> str:
    """SQL predicate: the artifact has a terminal parse run that matches its rows.

    ``artifact`` is the alias of a ``house_pdf_artifacts`` row. A run is
    terminal when it is ``no_txs`` with no stored row of its source, ``invalid``
    with no rows of any source, or ``success`` with at least one stored row of
    its source. The rule reads the rows themselves, never the run's stored
    ``transaction_count``: that number is a write-time receipt, and a repair
    that removed rows without re-counting used to hide the whole filing.
    """
    def rowset(row: str) -> str:
        return f"""{row}.doc_id = {artifact}.doc_id
                  AND {row}.artifact_sha256 = {artifact}.artifact_sha256
                  AND {row}.ingestion_generation = {artifact}.generation_id"""

    own_rows = f"""EXISTS (
                      SELECT 1
                      FROM transactions tx_own
                      WHERE {rowset("tx_own")}
                        AND tx_own.source = parse_run.source
                  )"""
    return f"""EXISTS (
                SELECT 1
                FROM pdf_parse_runs parse_run
                WHERE {rowset("parse_run")}
                  AND parse_run.status IN ('success', 'no_txs', 'invalid')
                  {acceptance_filter}
                  AND (
                      (parse_run.status = 'no_txs' AND NOT {own_rows})
                      OR (parse_run.status = 'invalid'
                          AND NOT EXISTS (
                              SELECT 1
                              FROM transactions tx_any
                              WHERE {rowset("tx_any")}
                          ))
                      OR (parse_run.status = 'success' AND {own_rows})
                  )
            )"""


def create_canonical_view(
    conn: duckdb.DuckDBPyConnection, as_of: date | None = None, *, temporary: bool
) -> None:
    """(Re)create ``canonical_transactions``; ``as_of`` is an inclusive day cutoff."""
    view_kind = "TEMP VIEW" if temporary else "VIEW"
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    has_ticker_overlay = "ticker_overlay" in tables
    # Dates are inclusive; normalized ISO literals cannot inject SQL.
    boundary = (
        f"DATE '{pd.Timestamp(as_of).date().isoformat()}' + INTERVAL 1 DAY"
        if as_of is not None else None
    )
    promotion_filter = f"AND generation.promoted_at < {boundary}" if boundary else ""
    fallback_filter = f"AND g2.promoted_at < {boundary}" if boundary else ""
    acceptance_filter = f"AND parse_run.parsed_at < {boundary}" if boundary else ""
    completion_filter = ""
    prefix = ""
    legacy_rowsets = ""
    if boundary:
        run_columns = {r[1] for r in conn.execute("PRAGMA table_info('pdf_parse_runs')").fetchall()}
        # Legacy parsed_at is DuckDB's transaction START, while Python
        # stamped created_at later in that same replacement transaction.
        # Historical interfaces resolve whole days, not intraday order.
        # New runs carry the exact rowset watermark, so a same-day rewrite
        # cannot reuse a previous run's acceptance.
        legacy_watermark = "date_trunc('day', parse_run.parsed_at) + INTERVAL 1 DAY - INTERVAL 1 MICROSECOND"
        if "transaction_versions" in tables:
            # Reconstruct the COMPLETE rowset just before its first repair,
            # not only the retired rows: unchanged rows may be newer than
            # the repaired row. Still never authorize its replacement.
            legacy_watermark = f"""LEAST({legacy_watermark}, (
                SELECT legacy.watermark FROM legacy_watermarks legacy
                WHERE legacy.doc_id = parse_run.doc_id
                  AND legacy.ingestion_generation = parse_run.ingestion_generation
                  AND legacy.artifact_sha256 = parse_run.artifact_sha256
                  AND legacy.source = parse_run.source
                  AND legacy.parsed_at = parse_run.parsed_at))"""
            legacy_only = "AND parse_run.rowset_created_at IS NULL" if "rowset_created_at" in run_columns else ""
            # Compute once per run, not once per output row / predicate.
            legacy_rowsets = f"""legacy_repairs AS (
                SELECT parse_run.doc_id, parse_run.ingestion_generation,
                       parse_run.artifact_sha256, parse_run.parsed_at,
                       parse_run.source AS source,
                       MIN(history.retired_at) AS repaired_at
                FROM asof_parse_runs parse_run
                JOIN transaction_versions history
                  ON history.doc_id = parse_run.doc_id
                 AND history.ingestion_generation = parse_run.ingestion_generation
                 AND history.artifact_sha256 = parse_run.artifact_sha256
                 AND history.source = parse_run.source
                 AND history.retired_at > parse_run.parsed_at
                WHERE parse_run.parsed_at < {boundary} {legacy_only}
                GROUP BY ALL),
            legacy_original_rows AS (
                SELECT repair.*, original.id, original.created_at
                FROM legacy_repairs repair
                JOIN (
                    SELECT *, TIMESTAMPTZ 'infinity' AS retired_at FROM transactions
                    UNION ALL SELECT * FROM transaction_versions
                ) original
                  ON original.doc_id = repair.doc_id
                 AND original.ingestion_generation = repair.ingestion_generation
                 AND original.artifact_sha256 = repair.artifact_sha256
                 AND original.source = repair.source
                 AND original.retired_at >= repair.repaired_at
                 AND (original.created_at < repair.repaired_at
                      OR original.retired_at = repair.repaired_at)
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY repair.doc_id, repair.ingestion_generation,
                        repair.artifact_sha256, repair.source, repair.parsed_at, original.id
                    ORDER BY original.retired_at) = 1),
            legacy_watermarks AS (
                SELECT doc_id, ingestion_generation, artifact_sha256, source,
                       parsed_at, MAX(created_at) AS watermark
                FROM legacy_original_rows GROUP BY ALL), """
        watermark = (f"COALESCE(parse_run.rowset_created_at, {legacy_watermark})"
                     if "rowset_created_at" in run_columns else legacy_watermark)
        tx_versions = (" UNION ALL SELECT * FROM transaction_versions "
                       f"WHERE retired_at >= {boundary}" if "transaction_versions" in tables else "")
        run_versions = (" UNION ALL SELECT * EXCLUDE (retired_at) FROM parse_run_versions "
                        f"WHERE retired_at >= {boundary}" if "parse_run_versions" in tables else "")
        # A row version is valid over [created_at, retired_at). Of the versions
        # of one id that qualify, the earliest retired is the one valid at the
        # boundary: an in-place repair that archived the old version without
        # re-stamping created_at must not show both.
        prefix = ("asof_transactions AS (SELECT * EXCLUDE (retired_at) FROM ("
                  f"SELECT *, TIMESTAMPTZ 'infinity' AS retired_at FROM transactions {tx_versions}) versions "
                  f"WHERE created_at < {boundary} "
                  "QUALIFY ROW_NUMBER() OVER (PARTITION BY id ORDER BY retired_at) = 1), "
                  f"asof_parse_runs AS (SELECT * FROM pdf_parse_runs {run_versions}), {legacy_rowsets}")
        if "house_generation_versions" in tables:
            prefix += f"""asof_generations AS (
                SELECT * EXCLUDE (retired_at) FROM (
                    SELECT *, TIMESTAMPTZ 'infinity' AS retired_at FROM house_archive_generations
                    UNION ALL SELECT * FROM house_generation_versions WHERE retired_at >= {boundary}
                ) QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY archive_year, generation_id ORDER BY retired_at ASC) = 1), """
        columns = {r[1] for r in conn.execute("PRAGMA table_info('house_archive_generations')").fetchall()}
        completion_filter = "AND FALSE"  # historical fallback must bind the row version too
        fallback_filter += (f" AND g2.completed_at < {boundary}"
                            if "completed_at" in columns else " AND FALSE")
        # Completion proves only that some acceptable parser exists, not
        # that every source's rowset was accepted. Require each own run.
        # A run can only authorize the immutable rows actually present at
        # its acceptance time; an old same-count run cannot bless new rows.
        acceptance_filter += f""" AND NOT EXISTS (
            SELECT 1 FROM transactions version
            WHERE version.doc_id = artifact.doc_id
              AND version.ingestion_generation = artifact.generation_id
              AND version.artifact_sha256 = artifact.artifact_sha256
              AND version.source = parse_run.source
              AND (version.created_at IS NULL OR version.created_at > {watermark})
        )"""
    sql = f"""
        CREATE OR REPLACE {view_kind} canonical_transactions AS
        WITH {prefix} accepted_house_artifacts AS (
            -- Rowset acceptance, not generation acceptance: each filing is
            -- judged on its own parse runs and row validity. Generations
            -- stay incremental, so requiring completeness here would hide
            -- every filing older than the latest refresh.
            SELECT artifact.archive_year,
                   artifact.generation_id,
                   artifact.doc_id,
                   artifact.artifact_sha256,
                   generation.promoted_at
            FROM house_pdf_artifacts artifact
            JOIN house_archive_generations generation
              ON generation.archive_year = artifact.archive_year
             AND generation.generation_id = artifact.generation_id
            LEFT JOIN house_generation_metadata scope
              ON scope.archive_year = artifact.archive_year
             AND scope.generation_id = artifact.generation_id
             AND scope.doc_id = artifact.doc_id
            WHERE (scope.doc_id IS NULL OR scope.filing_type = 'P')
              {promotion_filter}
              AND (
                  -- Legacy/synthetic artifacts without scope rows ride on
                  -- generation completeness, as before.
                  (scope.doc_id IS NULL
                   AND generation.parse_status = 'complete' {completion_filter})
                  OR {terminal_run_exists("artifact", acceptance_filter)}
              )
        ),
        latest_accepted_house_docs AS (
            SELECT archive_year, doc_id, generation_id, artifact_sha256
            FROM accepted_house_artifacts
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY archive_year, doc_id
                ORDER BY promoted_at DESC, generation_id DESC
            ) = 1
        )
        SELECT t.* FROM transactions t
        WHERE (
                t.source = 'senate_efd'
                OR t.source IN ('form4', '13f')
                OR (
                t.source IN ('house_pdf', 'gemini_ocr')
                AND (
                    (
                    EXISTS (
                        SELECT 1
                        FROM latest_accepted_house_docs accepted
                        WHERE accepted.doc_id = t.doc_id
                          AND accepted.generation_id = t.ingestion_generation
                          AND accepted.artifact_sha256
                              IS NOT DISTINCT FROM t.artifact_sha256
                    )
                    -- Rowset admission binding: accepting the ARTIFACT via
                    -- one source's parse run does not bless every House/OCR
                    -- row for that artifact. Each admitted row must belong
                    -- to an accepted (source, artifact, generation,
                    -- parse_run) rowset identity: a successful parse run of
                    -- the row's own source family; each row is
                    -- then judged on its own dates. Rows from unaccepted or superseded
                    -- runs stay in transactions/transaction_versions and
                    -- the parse-run records (audit surfaces) but are never
                    -- canonical -- regardless of their engines_attempted
                    -- family.
                    AND EXISTS (
                        SELECT 1
                        FROM pdf_parse_runs parse_run
                        WHERE parse_run.doc_id = t.doc_id
                          AND parse_run.ingestion_generation
                              = t.ingestion_generation
                          AND parse_run.artifact_sha256
                              IS NOT DISTINCT FROM t.artifact_sha256
                          AND parse_run.status = 'success'
                          AND t.source = parse_run.source
                    )
                    -- Row admission is per row: a sibling with an impossible
                    -- date never hides this row (owner rule, per-row admission).
                    AND t.transaction_date IS NOT NULL
                    AND t.disclosure_date IS NOT NULL
                    AND t.transaction_date <= t.disclosure_date
                    -- Deterministic house rows are backfilled with
                    -- official_filing_date = disclosure_date at write time and
                    -- the parse-time gate never required the field, so a
                    -- preserved legacy rowset can legitimately lack it. Only OCR
                    -- rows (the untrusted family) must carry it.
                    AND (t.source <> 'gemini_ocr' OR t.official_filing_date IS NOT NULL)
                    )
                    -- Rows whose generation was never promoted (or is NULL)
                    -- stay visible until their document has an accepted or
                    -- complete generation.
                    OR (
                        NOT EXISTS (
                            SELECT 1 FROM house_archive_generations g
                            WHERE g.generation_id = t.ingestion_generation
                        )
                        AND NOT EXISTS (
                            SELECT 1
                            FROM latest_accepted_house_docs accepted
                            WHERE accepted.doc_id = t.doc_id
                        )
                        AND NOT EXISTS (
                            SELECT 1
                            FROM house_pdf_artifacts a2
                            JOIN house_archive_generations g2
                              ON g2.archive_year = a2.archive_year
                             AND g2.generation_id = a2.generation_id
                            WHERE a2.doc_id = t.doc_id
                              AND g2.parse_status = 'complete'
                              {fallback_filter}
                        )
                        AND NOT (
                            t.source = 'gemini_ocr'
                            AND (
                                t.official_filing_date IS NULL
                                OR t.ingestion_generation IS NULL
                                OR t.artifact_sha256 IS NULL
                            )
                            AND EXISTS (
                                SELECT 1
                                FROM house_pdf_artifacts a3
                                JOIN house_archive_generations g3
                                  ON g3.archive_year = a3.archive_year
                                 AND g3.generation_id = a3.generation_id
                                WHERE a3.doc_id = t.doc_id
                                  {promotion_filter.replace("generation.", "g3.")}
                            )
                        )
                    )
                )
           )
          )
          AND (
              t.transaction_date IS NULL
              OR t.disclosure_date IS NULL
              OR t.transaction_date <= t.disclosure_date
          )
          AND (
              t.transaction_date IS NULL
              OR t.transaction_date >= DATE '2010-01-01'
          )
          AND (
              t.notification_date IS NULL
              OR t.notification_date <= DATE '2030-01-01'
          )
    """
    if boundary:
        # Change only the historical query body, never the live oracle.
        head, body = sql.split("accepted_house_artifacts AS (", 1)
        body = re.sub(r"\btransactions\b", "asof_transactions", body)
        body = re.sub(r"\bpdf_parse_runs\b", "asof_parse_runs", body)
        if "house_generation_versions" in tables:
            body = re.sub(r"\bhouse_archive_generations\b", "asof_generations", body)
        body = body.replace("SELECT t.* FROM asof_transactions t\n        WHERE (",
                            f"SELECT t.* FROM asof_transactions t\n        WHERE t.created_at < {boundary} AND (")
        # The cutoff above is applied by string surgery; a drift in the SQL
        # shape must fail loudly, not silently admit post-cutoff rows.
        if f"WHERE t.created_at < {boundary} AND (" not in body:
            raise AssertionError("Historical row cutoff missing from canonical SQL")
        row_acceptance = f"""
          AND (t.source NOT IN ('house_pdf', 'gemini_ocr')
               OR NOT EXISTS (SELECT 1 FROM house_archive_generations g
                              WHERE g.generation_id = t.ingestion_generation)
               OR EXISTS (SELECT 1 FROM asof_parse_runs parse_run
                          WHERE parse_run.doc_id = t.doc_id
                            AND parse_run.ingestion_generation = t.ingestion_generation
                            AND parse_run.artifact_sha256 = t.artifact_sha256
                            AND parse_run.status = 'success'
                            AND t.source = parse_run.source
                            AND {watermark} >= t.created_at
                            AND parse_run.parsed_at < {boundary}
                            AND NOT EXISTS (
                                SELECT 1 FROM asof_transactions newer_row
                                WHERE newer_row.doc_id = t.doc_id
                                  AND newer_row.ingestion_generation = t.ingestion_generation
                                  AND newer_row.artifact_sha256 = t.artifact_sha256
                                  AND newer_row.source = t.source
                                  AND (newer_row.created_at IS NULL
                                       OR newer_row.created_at > {watermark}))
                            AND t.transaction_date IS NOT NULL
                            AND t.disclosure_date IS NOT NULL
                            AND t.transaction_date <= t.disclosure_date
                            AND (t.source <> 'gemini_ocr' OR t.official_filing_date IS NOT NULL))
               )
        """
        body += row_acceptance
        sql = head + "accepted_house_artifacts AS (" + body

    # Producer preference, applied after all admission predicates: when the
    # deterministic parser has admitted rows for an artifact, they are the
    # filing's rows and a vision rowset of the same artifact and generation is
    # not canonical. The deterministic parser reads the text layer of an
    # electronic filing; the 2026-11-17 hand audit found those parses exact
    # (5 of 5 filings) and about half of the vision rows wrong. Until then the
    # preference ran the other way and vision rows replaced deterministic rows
    # on 321 electronic filings. A scanned filing has no deterministic rowset,
    # so its vision rows are unaffected.
    marker = "\n        SELECT t.* FROM "
    if sql.count(marker) != 1:
        raise AssertionError("Canonical admission SQL shape changed")
    prefix_sql, admitted_sql = sql.split(marker, 1)
    if has_ticker_overlay:
        overlay_join = f"""
        LEFT JOIN ticker_overlay fill
          ON fill.transaction_id = t.id
         {f"AND fill.applied_at < {boundary}" if boundary else ""}
         AND fill.doc_id IS NOT DISTINCT FROM t.doc_id
         AND fill.source IS NOT DISTINCT FROM t.source
         AND fill.chamber IS NOT DISTINCT FROM t.chamber
         AND fill.source_record_id IS NOT DISTINCT FROM t.source_record_id
         AND fill.source_row_id IS NOT DISTINCT FROM t.source_row_id
         AND fill.ingestion_generation IS NOT DISTINCT FROM t.ingestion_generation
         AND fill.artifact_sha256 IS NOT DISTINCT FROM t.artifact_sha256
         AND fill.transaction_date IS NOT DISTINCT FROM t.transaction_date
         AND fill.asset_description IS NOT DISTINCT FROM t.asset_description
         AND fill.raw_asset_description IS NOT DISTINCT FROM t.raw_asset_description
         AND fill.instrument_type IS NOT DISTINCT FROM t.instrument_type
        """
        overlay_qualify = """
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY t.id
            ORDER BY fill.applied_at DESC NULLS LAST, fill.overlay_id DESC NULLS LAST
        ) = 1
        """
        selected_columns = """t.* REPLACE (
            COALESCE(t.ticker, fill.ticker) AS ticker,
            CASE WHEN t.ticker IS NULL AND fill.ticker IS NOT NULL
                 THEN 'resolved_asset_name' ELSE t.ticker_origin END AS ticker_origin
        )"""
    else:
        overlay_join = ""
        overlay_qualify = ""
        selected_columns = "t.*"
    sql = prefix_sql + """,
        priority_admitted AS MATERIALIZED (
            SELECT t.* FROM """ + admitted_sql + """
        )
        SELECT """ + selected_columns + """
        FROM priority_admitted t
        """ + overlay_join + """
        WHERE NOT EXISTS (
            SELECT 1
            FROM priority_admitted g
            JOIN latest_accepted_house_docs a
              ON a.doc_id = g.doc_id
             AND a.generation_id = g.ingestion_generation
             AND a.artifact_sha256 IS NOT DISTINCT FROM g.artifact_sha256
            WHERE t.source = 'gemini_ocr'
              AND g.source = 'house_pdf'
              AND t.doc_id IS NOT NULL
              AND t.ingestion_generation IS NOT NULL
              AND t.artifact_sha256 IS NOT NULL
              AND g.doc_id IS NOT NULL
              AND g.ingestion_generation IS NOT NULL
              AND g.artifact_sha256 IS NOT NULL
              AND g.doc_id = t.doc_id
              AND g.ingestion_generation = t.ingestion_generation
              AND g.artifact_sha256 IS NOT DISTINCT FROM t.artifact_sha256
        )
        """ + overlay_qualify + """
    """
    conn.execute(sql)
