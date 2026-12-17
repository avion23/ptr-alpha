from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum

import duckdb
import pandas as pd


class ParseSource(StrEnum):
    """The transaction source family a House parse run produces rows for."""

    HOUSE_PDF = "house_pdf"
    GEMINI_OCR = "gemini_ocr"


_VISION_PARSER_MARKERS = ("gemini", "ling", "gpt", "openrouter")
_VISION_ENGINE_PREFIXES = ("gemini/", "openrouter/", "gpt-", "gemini+", "visionb")


def parse_run_source(parser_version: str | None, engines_attempted: str | None) -> ParseSource:
    """Classify a run as a vision transcription or the deterministic parser.

    Stored in ``pdf_parse_runs.source`` when the run is written; SQL reads the
    column and never re-derives it.
    """
    parser = (parser_version or "").lower()
    # A manual transcript is a vision transcription regardless of which model
    # the operator read with ("bound-extraction-v1:manual:<model>:<hash>"):
    # the recipe prefix is explicit, so model-name substrings must not run.
    if "bound-extraction-v1:manual:" in parser or parser.startswith("manual"):
        return ParseSource.GEMINI_OCR
    engines = (engines_attempted or "").lower()
    if any(marker in parser for marker in _VISION_PARSER_MARKERS) or engines.startswith(
        _VISION_ENGINE_PREFIXES
    ):
        return ParseSource.GEMINI_OCR
    return ParseSource.HOUSE_PDF


def backfill_parse_run_sources(conn: duckdb.DuckDBPyConnection, table: str) -> None:
    """Idempotent migration: classify rows written before ``source`` existed."""
    pairs = conn.execute(
        f"SELECT DISTINCT parser_version, engines_attempted FROM {table} WHERE source IS NULL"  # nosec B608
    ).fetchall()
    if not pairs:
        return
    conn.register("parse_run_source_backfill", pd.DataFrame(
        [(parser, engines, str(parse_run_source(parser, engines))) for parser, engines in pairs],
        columns=["parser_version", "engines_attempted", "source"],
    ).astype({"parser_version": "string", "engines_attempted": "string"}))
    try:
        conn.execute(
            f"""UPDATE {table} AS run SET source = classified.source
                FROM parse_run_source_backfill classified
                WHERE run.source IS NULL
                  AND run.parser_version IS NOT DISTINCT FROM classified.parser_version
                  AND run.engines_attempted IS NOT DISTINCT FROM classified.engines_attempted"""  # nosec B608
        )
    finally:
        conn.unregister("parse_run_source_backfill")


def shadow_unmigrated_parse_runs(conn: duckdb.DuckDBPyConnection) -> None:
    """Give a read-only snapshot published before ``source`` existed the column.

    A read-only file cannot be migrated, so the classified copy lives in the
    connection's temp catalog, which name resolution searches before ``main``.
    """
    for table, tail in (("pdf_parse_runs", ""), ("parse_run_versions", ", retired_at")):
        columns = {row[0] for row in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'main' AND table_name = ?", [table]).fetchall()}
        if not columns or "source" in columns:
            continue
        exclude = "EXCLUDE (retired_at)" if tail else ""
        conn.execute(
            f"CREATE OR REPLACE TEMP TABLE {table} AS "  # nosec B608
            f"SELECT * {exclude}, CAST(NULL AS VARCHAR) AS source{tail} FROM main.{table}"
        )
        backfill_parse_run_sources(conn, table)


_TERMINAL_STATUSES = ("success", "no_txs", "invalid")
# A deterministic ``zero_rows`` result is ambiguous: it must neither resolve
# a generation nor authorize a verified ``no_txs`` outcome.  Re-running the
# same parser over identical bytes cannot yield new rows, though, so it is
# safe to skip on reparse.  Resolution and upsert protection stay on
# _TERMINAL_STATUSES; only the reparse cache admits ``zero_rows``.
_CACHEABLE_STATUSES = ("success", "no_txs", "zero_rows")
# SQL fragments below contain only code-defined constants and placeholders;
# caller-supplied identity and cache values are always bound parameters.
_TERMINAL_STATUS_PREDICATE = (
    "status IN (" + ", ".join(f"'{status}'" for status in _TERMINAL_STATUSES) + ")"
)
_CACHEABLE_STATUS_PREDICATE = (
    "status IN (" + ", ".join(f"'{status}'" for status in _CACHEABLE_STATUSES) + ")"
)
_IDENTITY_PREDICATE = (
    "doc_id = ? AND parser_version = ? "
    "AND (artifact_sha256 = ? "
    "OR (artifact_sha256 IS NULL AND ? IS NULL)) "
    "AND (ingestion_generation = ? "
    "OR (ingestion_generation IS NULL AND ? IS NULL))"
)
_TERMINAL_REPLACE_PREDICATE = (
    "doc_id = ? "
    "AND source IS NOT DISTINCT FROM ? "
    "AND ingestion_generation IS NOT DISTINCT FROM ? "
    "AND artifact_sha256 IS NOT DISTINCT FROM ?"
)


class ParseRunRepository:
    def __init__(self, conn: duckdb.DuckDBPyConnection) -> None:
        self.conn = conn

    def upsert(
        self,
        *,
        doc_id: str,
        year: int,
        parser_version: str,
        status: str,
        engines_attempted: str,
        raw_row_count: int,
        transaction_count: int,
        error_message: str | None = None,
        artifact_sha256: str | None = None,
        ingestion_generation: str | None = None,
        _in_transaction: bool = False,
    ) -> None:
        identity_params = [
            doc_id,
            parser_version,
            artifact_sha256,
            artifact_sha256,
            ingestion_generation,
            ingestion_generation,
        ]
        if not _in_transaction:
            self.conn.execute("BEGIN TRANSACTION")
        try:
            source = parse_run_source(parser_version, engines_attempted)
            # Bind the run to the source family's actual rowset, independently
            # of whether parsed_at came from a transaction-start clock.
            rowset_created_at = self.conn.execute(
                """SELECT MAX(created_at) FROM transactions
                    WHERE doc_id = ? AND ingestion_generation IS NOT DISTINCT FROM ?
                      AND artifact_sha256 IS NOT DISTINCT FROM ? AND source = ?""",
                [doc_id, ingestion_generation, artifact_sha256, str(source)],
            ).fetchone()[0]
            # A failed reparse must not erase the last terminal provenance for
            # the same immutable artifact and generation.  The transaction
            # rows are deliberately left untouched when a parse attempt
            # fails, so replacing a prior success with ``error`` would leave
            # persisted rows with no terminal run to bind them to.  A later
            # terminal attempt is still allowed to replace a prior failure.
            if status not in _TERMINAL_STATUSES:
                terminal = self.conn.execute(
                    f"""
                    SELECT 1 FROM pdf_parse_runs
                    WHERE {_IDENTITY_PREDICATE}
                      AND {_TERMINAL_STATUS_PREDICATE}
                    LIMIT 1
                    """,  # nosec B608
                    identity_params,
                ).fetchone()
                if terminal:
                    # Keep the historical one-row-per-identity shape even if
                    # a legacy database already contains duplicate terminal
                    # rows.  The newest terminal row is the one retained.
                    self.conn.execute(
                        f"""INSERT INTO parse_run_versions
                        SELECT * EXCLUDE (duplicate_rank), CURRENT_TIMESTAMP FROM (
                            SELECT *, row_number() OVER (
                                ORDER BY parsed_at DESC NULLS LAST, rowid DESC
                            ) AS duplicate_rank FROM pdf_parse_runs
                            WHERE {_IDENTITY_PREDICATE} AND {_TERMINAL_STATUS_PREDICATE}
                        ) WHERE duplicate_rank > 1""",
                        identity_params,
                    )
                    self.conn.execute(
                        f"""
                        DELETE FROM pdf_parse_runs
                        USING (
                            SELECT rowid
                            FROM pdf_parse_runs
                            WHERE {_IDENTITY_PREDICATE}
                              AND {_TERMINAL_STATUS_PREDICATE}
                            QUALIFY row_number() OVER (
                                ORDER BY parsed_at DESC NULLS LAST, rowid DESC
                            ) > 1
                        ) AS duplicates
                        WHERE pdf_parse_runs.rowid = duplicates.rowid
                        """,  # nosec B608
                        identity_params,
                    )
                    if not _in_transaction:
                        self.conn.execute("COMMIT")
                    return

            # Terminal runs replace all prior parser_version runs for the same
            # (doc_id, source, ingestion_generation, artifact_sha256) so parser
            # bumps never accumulate duplicate terminal rows. Non-terminal runs
            # replace only their own parser_version + artifact fingerprint.
            if status in _TERMINAL_STATUSES:
                replace_predicate = _TERMINAL_REPLACE_PREDICATE
                replace_params = [
                    doc_id,
                    str(source),
                    ingestion_generation,
                    artifact_sha256,
                ]
            else:
                replace_predicate = _IDENTITY_PREDICATE
                replace_params = identity_params
            self.conn.execute(
                f"INSERT INTO parse_run_versions SELECT *, CURRENT_TIMESTAMP "
                f"FROM pdf_parse_runs WHERE {replace_predicate}",
                replace_params,
            )
            self.conn.execute(
                f"""
                DELETE FROM pdf_parse_runs
                WHERE {replace_predicate}
                """,  # nosec B608
                replace_params,
            )
            self.conn.execute(
                """
                INSERT INTO pdf_parse_runs (
                    doc_id, year, parser_version, status, engines_attempted,
                    raw_row_count, transaction_count, error_message,
                    artifact_sha256, ingestion_generation, parsed_at, rowset_created_at,
                    source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                [
                    doc_id,
                    year,
                    parser_version,
                    status,
                    engines_attempted,
                    raw_row_count,
                    transaction_count,
                    error_message,
                    artifact_sha256,
                    ingestion_generation,
                    datetime.now(timezone.utc),
                    rowset_created_at,
                    source,
                ],
            )
            if not _in_transaction:
                self.conn.execute("COMMIT")
        except Exception:
            if not _in_transaction:
                self.conn.execute("ROLLBACK")
            raise

    def get_cached_doc_ids(
        self,
        *,
        year: int,
        parser_version: str,
        artifact_hashes: dict[str, str],
        ingestion_generation: str,
    ) -> set[str]:
        """Return skippable runs only when parser and artifact bytes match.

        Deterministic ``zero_rows`` outcomes are included: the same parser
        over identical bytes cannot yield new rows, so reparsing is pure
        waste.  They stay resolution-non-terminal and OCR-eligible via
        ``Database.get_unresolved_house_doc_ids``.
        """
        rows = self.conn.execute(
            f"""
            SELECT doc_id, artifact_sha256 FROM pdf_parse_runs
            WHERE year = ? AND parser_version = ?
              AND ingestion_generation = ?
              AND {_CACHEABLE_STATUS_PREDICATE}
            """,  # nosec B608
            [year, parser_version, ingestion_generation],
        ).fetchall()
        return {
            str(doc_id)
            for doc_id, artifact_sha256 in rows
            if artifact_sha256
            and artifact_hashes.get(str(doc_id)) == str(artifact_sha256)
        }
