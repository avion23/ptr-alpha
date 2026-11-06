from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4

import duckdb
import pandas as pd

from analyzer.exceptions import AnalysisError
from analyzer.member_names import canonical_member_key
from analyzer.persistence.metadata_repository import MetadataRepository
from analyzer.persistence.ownership import (
    assert_publication_allowed,
    database_owner,
    publication_pointer,
    resolve_read_path,
)
from analyzer.persistence.parse_run_repository import ParseRunRepository
from analyzer.persistence.price_repository import PriceRepository
from analyzer.persistence.source_report_repository import SourceReportRepository
from analyzer.persistence.ticker_overlay_repository import TickerOverlayRepository
from analyzer.persistence.transaction_repository import (
    SOURCE_TRANSACTION_COLUMNS,
    TransactionRepository,
)
from analyzer.persistence.work_repository import WorkRepository

# Compatibility export for operational callers; the leaf owns the fragment.
from analyzer.sql_fragments import HOUSE_PARSE_SOURCE as _HOUSE_PARSE_SOURCE
from analyzer.ticker_resolver import TickerResolver


logger = logging.getLogger(__name__)

_SOURCE_REPORTS_COLUMNS = """
    ingestion_generation VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    chamber VARCHAR NOT NULL,
    source_record_id VARCHAR NOT NULL,
    report_path VARCHAR,
    member VARCHAR,
    official_filing_date DATE,
    outcome VARCHAR NOT NULL CHECK (
        outcome IN ('parsed', 'no_txs', 'paper_only', 'unavailable', 'failed')
    ),
    artifact_sha256 VARCHAR,
    landing_sha256 VARCHAR,
    paper_artifact_url VARCHAR,
    paper_artifact_sha256 VARCHAR,
    error_message VARCHAR,
    raw_row_count INTEGER NOT NULL,
    accepted_row_count INTEGER NOT NULL,
    rejected_row_count INTEGER NOT NULL,
    UNIQUE (ingestion_generation, source, chamber, source_record_id)
"""


@dataclass(frozen=True, slots=True)
class TransactionReplacementCounts:
    by_doc_source: dict[str, dict[str, int]]
    by_doc_total: dict[str, int]
    total_current_rows: int | None
    total_raw_rows: int | None


class DatabaseError(AnalysisError):
    pass


class Database:
    def __init__(self, db_path: str | Path, read_only: bool = False):
        self.db_path = Path(db_path)
        self._read_only = read_only
        self._owner = None
        self._closed = False
        try:
            if read_only:
                read_path = resolve_read_path(db_path)
                self.conn = duckdb.connect(str(read_path), read_only=True)
            else:
                self._owner = database_owner(db_path, "Database")
                self._owner.__enter__()
                if str(db_path) != ":memory:":
                    self.db_path = self.db_path.expanduser().resolve()
                self.conn = duckdb.connect(str(self.db_path))
            self._bind_repositories()
            if read_only:
                self._init_canonical_transactions_view()
            else:
                self._ticker_overlay.init_schema()
                self._init_schema()
            if not read_only:
                self.work.init_schema()
        except Exception as error:
            if hasattr(self, "conn"):
                self.conn.close()
            if self._owner is not None:
                self._owner.__exit__(None, None, None)
            self._closed = True
            if isinstance(error, duckdb.Error):
                raise DatabaseError(f"Failed to open database at {self.db_path}: {error}") from error
            raise

    def _bind_repositories(self):
        self._transactions = TransactionRepository(self.conn)
        self._prices = PriceRepository(self.conn)
        self._metadata = MetadataRepository(self.conn)
        self._parse_runs = ParseRunRepository(self.conn)
        self._source_reports = SourceReportRepository(self.conn)
        self._ticker_overlay = TickerOverlayRepository(self.conn)
        self._work = WorkRepository(self.conn)

    @property
    def work(self) -> WorkRepository:
        return self._work

    def publish_snapshot(self) -> dict:
        """Seal a checkpointed COW clone; announce only after writer reopen.

        Requires GNU cp and same-filesystem reflink support. Never fall back to
        full copies: retained snapshots share extents but changed blocks still
        consume storage. Published versions remain available to pinned readers.
        """
        if self._read_only or str(self.db_path) == ":memory:" or self._closed:
            raise DatabaseError("Publication requires an open file-backed writer")
        assert_publication_allowed(self.db_path)
        version = uuid4().hex
        directory = self.db_path.with_suffix(self.db_path.suffix + ".snapshots")
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{version}.duckdb"
        temporary = directory / f".{version}.tmp"
        watermark = datetime.now(timezone.utc).isoformat()
        self.conn.execute("CHECKPOINT")
        self.conn.close()
        try:
            try:
                subprocess.run(
                    ["cp", "--reflink=always", "--", str(self.db_path), str(temporary)],
                    check=True, capture_output=True, text=True,
                )
            except (OSError, subprocess.CalledProcessError) as error:
                raise DatabaseError(
                    "Snapshot publication requires a same-filesystem copy-on-write "
                    "clone using GNU cp --reflink=always; cloning failed and no "
                    "full-copy fallback was attempted"
                ) from error
            with temporary.open("rb") as snapshot:
                os.fsync(snapshot.fileno())
            temporary.chmod(0o444)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
            try:
                self.conn = duckdb.connect(str(self.db_path))
                # Preserve repository references held by the owner/coordinator.
                for repository in (self._transactions, self._prices, self._metadata,
                                   self._parse_runs, self._source_reports,
                                   self._ticker_overlay, self._work):
                    repository.conn = self.conn
            except Exception:
                self.close()
                raise
        state = {"version": version, "path": str(target), "watermark": watermark}
        pointer = publication_pointer(self.db_path)
        pending = pointer.with_name(f".{pointer.name}.{version}.tmp")
        try:
            with pending.open("w") as output:
                json.dump(state, output)
                output.flush()
                os.fsync(output.fileno())
            os.replace(pending, pointer)
            for parent in (directory, pointer.parent):
                descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        finally:
            pending.unlink(missing_ok=True)
        return state

    @property
    def is_read_only(self) -> bool:
        return self._read_only

    # -- repository accessors --------------------------------------------------

    @property
    def transactions(self) -> TransactionRepository:
        return self._transactions

    @property
    def prices(self) -> PriceRepository:
        return self._prices

    @property
    def metadata(self) -> MetadataRepository:
        return self._metadata

    @property
    def parse_runs(self) -> ParseRunRepository:
        return self._parse_runs

    @property
    def source_reports(self) -> SourceReportRepository:
        return self._source_reports

    def apply_ticker_fills(self, manifest: str | Path) -> dict[str, int]:
        """Apply a source-identity-bound ticker manifest under writer ownership.

        Overlay knowledge begins at batch application time. Historical
        ``canonical_as_of`` views never backdate a later resolution.
        """
        if self._read_only or self._closed:
            raise DatabaseError("Ticker fills require an open writer database")
        return self._ticker_overlay.apply_ticker_fills(
            manifest, canonical_as_of=self.canonical_as_of
        )

    # -- schema init (stays here) ---------------------------------------------

    def _init_schema(self):
        self._init_metadata_table()
        self._init_house_archive_tables()
        self._init_pdf_tables()
        self._init_source_reports_table()
        # DuckDB retains a dropped unique index's checks until commit.
        for index in ("idx_tx_unique", "idx_tx_unique_v2", "idx_tx_unique_v3"):
            self.conn.execute(f"DROP INDEX IF EXISTS {index}")
        self.conn.execute("BEGIN TRANSACTION")
        try:
            self._init_transactions_table()
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        self._init_canonical_transactions_view()
        self._init_prices_table()
        self._init_dividends_table()

    def _init_metadata_table(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                doc_id VARCHAR PRIMARY KEY,
                archive_year INTEGER,
                first_name VARCHAR,
                last_name VARCHAR,
                filing_date TIMESTAMP,
                filing_type VARCHAR,
                fetched_at TIMESTAMP
            )
        """)
        columns = {
            row[1] for row in self.conn.execute("PRAGMA table_info('metadata')").fetchall()
        }
        if "archive_year" not in columns:
            self.conn.execute("ALTER TABLE metadata ADD COLUMN archive_year INTEGER")
        # No index on archive_year. metadata is ~33k rows (a seq scan is
        # microseconds), and on DuckDB 1.5.5 the ART index corrupts under the
        # bulk delete/upsert cycle in MetadataRepository.replace_archive: the
        # index silently stops matching rows the table still holds, so
        # `WHERE archive_year = ?` returns fewer rows than `GROUP BY` sees,
        # and replace_archive then reads a stale id set through the same
        # index. Dropping it removes the failure class entirely.
        self.conn.execute("DROP INDEX IF EXISTS idx_metadata_archive_year")

    def _init_house_archive_tables(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS house_archive_generations (
                archive_year INTEGER,
                generation_id VARCHAR,
                metadata_sha256 VARCHAR,
                metadata_http_status INTEGER,
                metadata_etag VARCHAR,
                metadata_last_modified VARCHAR,
                metadata_count INTEGER,
                ptr_count INTEGER,
                parse_status VARCHAR DEFAULT 'incomplete',
                promoted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (archive_year, generation_id)
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS house_generation_metadata (
                archive_year INTEGER,
                generation_id VARCHAR,
                doc_id VARCHAR,
                first_name VARCHAR,
                last_name VARCHAR,
                filing_date TIMESTAMP,
                filing_type VARCHAR,
                fetched_at TIMESTAMP,
                PRIMARY KEY (archive_year, generation_id, doc_id)
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS house_pdf_artifacts (
                archive_year INTEGER,
                doc_id VARCHAR,
                generation_id VARCHAR,
                artifact_sha256 VARCHAR,
                http_status INTEGER,
                etag VARCHAR,
                last_modified VARCHAR,
                content_length BIGINT,
                acquired_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (archive_year, doc_id, generation_id)
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS house_archive_quarantine (
                archive_year INTEGER,
                doc_id VARCHAR,
                generation_id VARCHAR,
                reason VARCHAR,
                artifact_sha256 VARCHAR,
                quarantine_path VARCHAR,
                removed_house_rows INTEGER,
                quarantined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS house_transaction_quarantine (
                archive_year INTEGER,
                doc_id VARCHAR,
                generation_id VARCHAR,
                transaction_id BIGINT,
                transaction_json JSON,
                reason VARCHAR,
                quarantined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        generation_columns = {
            row[1]
            for row in self.conn.execute(
                "PRAGMA table_info('house_archive_generations')"
            ).fetchall()
        }
        if "parse_status" not in generation_columns:
            self.conn.execute(
                "ALTER TABLE house_archive_generations "
                "ADD COLUMN parse_status VARCHAR DEFAULT 'incomplete'"
            )
        if "completed_at" not in generation_columns:
            self.conn.execute("ALTER TABLE house_archive_generations ADD COLUMN completed_at TIMESTAMP")

    def _init_transactions_table(self) -> None:
        self.conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS tx_id_seq START 1
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY DEFAULT nextval('tx_id_seq'),
                doc_id VARCHAR,
                member VARCHAR,
                ticker VARCHAR,
                transaction_date DATE,
                disclosure_date DATE,
                transaction_type VARCHAR,
                owner_code VARCHAR,
                amount_raw VARCHAR,
                amount_midpoint DOUBLE,
                instrument_type VARCHAR,
                strike_price DOUBLE,
                expiry_date VARCHAR,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                chamber VARCHAR,
                source_record_id VARCHAR,
                source_row_id VARCHAR,
                official_filing_date DATE,
                available_date DATE,
                notification_date DATE,
                amends_source_record_id VARCHAR,
                raw_transaction_subtype VARCHAR,
                ticker_origin VARCHAR,
                raw_asset_class VARCHAR,
                raw_asset_description VARCHAR,
                ingestion_generation VARCHAR,
                artifact_sha256 VARCHAR
            )
        """)
        self.conn.execute("DROP INDEX IF EXISTS idx_tx_unique")
        self.conn.execute("DROP INDEX IF EXISTS idx_tx_unique_v2")
        self.conn.execute("DROP INDEX IF EXISTS idx_tx_unique_v3")
        self._ensure_transaction_columns()
        self.conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_tx_source_row_unique "
            "ON transactions(source, chamber, source_record_id, source_row_id, ingestion_generation)"
        )

        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_year ON transactions(EXTRACT(YEAR FROM disclosure_date))"
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_ticker ON transactions(ticker)"
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_member ON transactions(member)"
        )
        self.conn.execute("CREATE TABLE IF NOT EXISTS transaction_versions AS "
                          "SELECT *, CURRENT_TIMESTAMP AS retired_at FROM transactions WHERE FALSE")

    @contextmanager
    def canonical_as_of(self, as_of: date):
        """Select rowsets promoted AND accepted by the end of this day.

        Connection-local, nestable, and restored even on failure. Do not share
        this connection between concurrent historical analyses. Past cutoffs
        use the current row-selection policy; after a policy change, their
        recomputation is counterfactual, not a rewritten historical receipt.
        """
        previous = getattr(self, "_canonical_as_of", None)
        cutoff = pd.Timestamp(as_of).date()
        self._init_canonical_transactions_view(cutoff, temporary=True)
        self._canonical_as_of = cutoff
        try:
            yield
        finally:
            self._init_canonical_transactions_view(previous, temporary=True)
            self._canonical_as_of = previous

    def _init_canonical_transactions_view(
        self, as_of: date | None = None, *, temporary: bool = False
    ) -> None:
        view_kind = "TEMP VIEW" if self._read_only or temporary else "VIEW"
        tables = {r[0] for r in self.conn.execute("SHOW TABLES").fetchall()}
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
            run_columns = {r[1] for r in self.conn.execute("PRAGMA table_info('pdf_parse_runs')").fetchall()}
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
                      AND legacy.source = {_HOUSE_PARSE_SOURCE}
                      AND legacy.parsed_at = parse_run.parsed_at))"""
                legacy_only = "AND parse_run.rowset_created_at IS NULL" if "rowset_created_at" in run_columns else ""
                # Compute once per run, not once per output row / predicate.
                legacy_rowsets = f"""legacy_repairs AS (
                    SELECT parse_run.doc_id, parse_run.ingestion_generation,
                           parse_run.artifact_sha256, parse_run.parsed_at,
                           {_HOUSE_PARSE_SOURCE} AS source,
                           MIN(history.retired_at) AS repaired_at
                    FROM asof_parse_runs parse_run
                    JOIN transaction_versions history
                      ON history.doc_id = parse_run.doc_id
                     AND history.ingestion_generation = parse_run.ingestion_generation
                     AND history.artifact_sha256 = parse_run.artifact_sha256
                     AND history.source = {_HOUSE_PARSE_SOURCE}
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
            tx_versions = (" UNION ALL SELECT * EXCLUDE (retired_at) FROM transaction_versions "
                           f"WHERE retired_at >= {boundary}" if "transaction_versions" in tables else "")
            run_versions = (" UNION ALL SELECT * EXCLUDE (retired_at) FROM parse_run_versions "
                            f"WHERE retired_at >= {boundary}" if "parse_run_versions" in tables else "")
            prefix = (f"asof_transactions AS (SELECT * FROM (SELECT * FROM transactions {tx_versions}) versions WHERE created_at < {boundary}), "
                      f"asof_parse_runs AS (SELECT * FROM pdf_parse_runs {run_versions}), {legacy_rowsets}")
            if "house_generation_versions" in tables:
                prefix += f"""asof_generations AS (
                    SELECT * EXCLUDE (retired_at) FROM (
                        SELECT *, TIMESTAMPTZ 'infinity' AS retired_at FROM house_archive_generations
                        UNION ALL SELECT * FROM house_generation_versions WHERE retired_at >= {boundary}
                    ) QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY archive_year, generation_id ORDER BY retired_at ASC) = 1), """
            columns = {r[1] for r in self.conn.execute("PRAGMA table_info('house_archive_generations')").fetchall()}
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
                  AND version.source = {_HOUSE_PARSE_SOURCE}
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
                      OR EXISTS (
                          SELECT 1
                          FROM pdf_parse_runs parse_run
                          WHERE parse_run.doc_id = artifact.doc_id
                        AND parse_run.artifact_sha256 = artifact.artifact_sha256
                        AND parse_run.ingestion_generation = artifact.generation_id
                        AND parse_run.status IN ('success', 'no_txs', 'invalid')
                        {acceptance_filter}
                        AND COALESCE(parse_run.transaction_count, 0) = (
                            SELECT COUNT(*)
                            FROM transactions tx_count
                            WHERE tx_count.doc_id = artifact.doc_id
                              AND tx_count.artifact_sha256 = artifact.artifact_sha256
                              AND tx_count.ingestion_generation = artifact.generation_id
                              AND tx_count.source = {_HOUSE_PARSE_SOURCE}
                        )
                        AND (
                            (
                                parse_run.status = 'no_txs'
                                AND COALESCE(parse_run.transaction_count, 0) = 0
                            )
                            OR (
                                parse_run.status = 'invalid'
                                AND NOT EXISTS (
                                    SELECT 1
                                    FROM transactions tx_any
                                    WHERE tx_any.doc_id = artifact.doc_id
                                      AND tx_any.artifact_sha256
                                          = artifact.artifact_sha256
                                      AND tx_any.ingestion_generation
                                          = artifact.generation_id
                                )
                            )
                            OR (
                                parse_run.status = 'success'
                                AND COALESCE(parse_run.transaction_count, 0) > 0
                                AND NOT EXISTS (
                                    SELECT 1
                                    FROM transactions tx_invalid
                                    WHERE tx_invalid.doc_id = artifact.doc_id
                                      AND tx_invalid.artifact_sha256 = artifact.artifact_sha256
                                      AND tx_invalid.ingestion_generation = artifact.generation_id
                                       AND tx_invalid.source = {_HOUSE_PARSE_SOURCE}
                                      AND (
                                          tx_invalid.transaction_date IS NULL
                                          OR tx_invalid.disclosure_date IS NULL
                                          OR tx_invalid.transaction_date > tx_invalid.disclosure_date
                                          OR (
                                              tx_invalid.notification_date IS NOT NULL
                                              AND tx_invalid.notification_date < tx_invalid.transaction_date
                                          )
                                          OR tx_invalid.chamber IS NULL
                                          OR TRIM(tx_invalid.chamber) = ''
                                          OR tx_invalid.source_record_id IS NULL
                                          OR TRIM(tx_invalid.source_record_id) = ''
                                          OR tx_invalid.source_row_id IS NULL
                                          OR TRIM(tx_invalid.source_row_id) = ''
                                          OR tx_invalid.official_filing_date IS NULL
                                      )
                                )
                            )
                        )
                  )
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
                        -- parse_run) rowset identity: an accepted parse run of
                        -- the row's own source family whose transaction_count
                        -- matches exactly the family's live rowset, with every
                        -- family row valid. Rows from unaccepted or superseded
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
                              AND t.source = {_HOUSE_PARSE_SOURCE}
                              AND COALESCE(parse_run.transaction_count, 0) = (
                                    SELECT COUNT(*)
                                    FROM transactions tx_count
                                    WHERE tx_count.doc_id = t.doc_id
                                      AND tx_count.artifact_sha256
                                          IS NOT DISTINCT FROM t.artifact_sha256
                                      AND tx_count.ingestion_generation
                                          = t.ingestion_generation
                                      AND tx_count.source = t.source
                              )
                              AND NOT EXISTS (
                                    SELECT 1
                                    FROM transactions tx_invalid
                                    WHERE tx_invalid.doc_id = t.doc_id
                                      AND tx_invalid.artifact_sha256
                                          IS NOT DISTINCT FROM t.artifact_sha256
                                      AND tx_invalid.ingestion_generation
                                          = t.ingestion_generation
                                      AND tx_invalid.source = t.source
                                      AND (
                                          tx_invalid.transaction_date IS NULL
                                          OR tx_invalid.disclosure_date IS NULL
                                          OR tx_invalid.transaction_date > tx_invalid.disclosure_date
                                          OR (
                                              tx_invalid.notification_date IS NOT NULL
                                              AND tx_invalid.notification_date < tx_invalid.transaction_date
                                          )
                                          OR tx_invalid.chamber IS NULL
                                          OR TRIM(tx_invalid.chamber) = ''
                                          OR tx_invalid.source_record_id IS NULL
                                          OR TRIM(tx_invalid.source_record_id) = ''
                                          OR tx_invalid.source_row_id IS NULL
                                          OR TRIM(tx_invalid.source_row_id) = ''
                                          -- Deterministic house rows are backfilled
                                          -- with official_filing_date =
                                          -- disclosure_date at write time and the
                                          -- parse-time gate never required the
                                          -- field, so a preserved legacy rowset can
                                          -- legitimately lack it. Only OCR rowsets
                                          -- (the untrusted family) must be fully
                                          -- field-valid to be admitted.
                                          OR (t.source = 'gemini_ocr'
                                              AND tx_invalid.official_filing_date
                                                  IS NULL)
                                      )
                              )
                        )
                        )
                        OR (
                            t.ingestion_generation IS NOT NULL
                            AND NOT EXISTS (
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
                        )
                        OR (
                            t.ingestion_generation IS NULL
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
                        )
                    )
               )
              )
              AND (
                  t.transaction_date IS NULL
                  OR t.disclosure_date IS NULL
                  OR t.transaction_date <= t.disclosure_date
              )
        """
        if boundary:
            # Change only the historical query body, never the live oracle.
            head, body = sql.split("accepted_house_artifacts AS (", 1)
            body = re.sub(r"\btransactions\b", "asof_transactions", body)
            body = re.sub(r"\bpdf_parse_runs\b", "asof_parse_runs", body)
            if "house_generation_versions" in tables:
                body = re.sub(r"\bhouse_archive_generations\b", "asof_generations", body)
            body = body.replace("SELECT t.* FROM asof_transactions t\n            WHERE (",
                                f"SELECT t.* FROM asof_transactions t\n            WHERE t.created_at < {boundary} AND (")
            row_acceptance = f"""
              AND (t.source NOT IN ('house_pdf', 'gemini_ocr')
                   OR NOT EXISTS (SELECT 1 FROM house_archive_generations g
                                  WHERE g.generation_id = t.ingestion_generation)
                   OR EXISTS (SELECT 1 FROM asof_parse_runs parse_run
                              WHERE parse_run.doc_id = t.doc_id
                                AND parse_run.ingestion_generation = t.ingestion_generation
                                AND parse_run.artifact_sha256 = t.artifact_sha256
                                AND parse_run.status = 'success'
                                AND t.source = {_HOUSE_PARSE_SOURCE}
                                AND parse_run.transaction_count = (
                                    SELECT COUNT(*) FROM asof_transactions tx_count
                                    WHERE tx_count.doc_id = t.doc_id
                                      AND tx_count.ingestion_generation = t.ingestion_generation
                                      AND tx_count.artifact_sha256 = t.artifact_sha256
                                      AND tx_count.source = t.source)
                                AND {watermark} >= t.created_at
                                AND parse_run.parsed_at < {boundary}
                                AND NOT EXISTS (
                                    SELECT 1 FROM asof_transactions invalid_row
                                    WHERE invalid_row.doc_id = t.doc_id
                                      AND invalid_row.ingestion_generation = t.ingestion_generation
                                      AND invalid_row.artifact_sha256 = t.artifact_sha256
                                      AND invalid_row.source = t.source
                                      AND (invalid_row.created_at IS NULL
                                           OR invalid_row.created_at > {watermark}
                                           OR invalid_row.transaction_date IS NULL
                                           OR invalid_row.disclosure_date IS NULL
                                           OR invalid_row.transaction_date > invalid_row.disclosure_date
                                           OR invalid_row.notification_date < invalid_row.transaction_date
                                           OR invalid_row.chamber IS NULL OR TRIM(invalid_row.chamber) = ''
                                           OR invalid_row.source_record_id IS NULL OR TRIM(invalid_row.source_record_id) = ''
                                           OR invalid_row.source_row_id IS NULL OR TRIM(invalid_row.source_row_id) = ''
                                           -- Family-scoped like the live binding: preserved deterministic
                                            -- house rows may lack official_filing_date;
                                            -- OCR rowsets must be fully field-valid.
                                            OR (t.source = 'gemini_ocr'
                                                AND invalid_row.official_filing_date IS NULL))))
                   )
            """
            body += row_acceptance
            sql = head + "accepted_house_artifacts AS (" + body

        # Apply producer preference after all canonical admission predicates.
        marker = "\n            SELECT t.* FROM "
        if sql.count(marker) != 1:
            raise DatabaseError("Canonical admission SQL shape changed")
        prefix_sql, admitted_sql = sql.split(marker, 1)
        if has_ticker_overlay:
            overlay_join = f"""
            LEFT JOIN (
                SELECT * FROM ticker_overlay
                {f"WHERE applied_at < {boundary}" if boundary else ""}
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY transaction_id
                    ORDER BY applied_at DESC, overlay_id DESC
                ) = 1
            ) fill
              ON fill.transaction_id = t.id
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
            selected_columns = """t.* REPLACE (
                COALESCE(t.ticker, fill.ticker) AS ticker,
                CASE WHEN t.ticker IS NULL AND fill.ticker IS NOT NULL
                     THEN 'resolved_asset_name' ELSE t.ticker_origin END AS ticker_origin
            )"""
        else:
            overlay_join = ""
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
                WHERE t.source = 'house_pdf'
                  AND g.source = 'gemini_ocr'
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
        """
        self.conn.execute(sql)

    def _init_prices_table(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS prices (
                ticker VARCHAR,
                date DATE,
                close DOUBLE,
                PRIMARY KEY (ticker, date)
            )
        """)
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_prices_ticker ON prices(ticker)"
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_prices_date ON prices(date)")

    def _init_dividends_table(self) -> None:
        """Cash ex-dividend events for the ex-div entry gate (R9).

        Populated at refresh from provider corporate actions; scoring blocks
        tickers with an ex-div inside the contamination window. Missing rows
        mean unknown, never clean — the gate only fires on known events.
        """
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS dividends (
                ticker VARCHAR,
                ex_date DATE,
                cash_amount DOUBLE,
                PRIMARY KEY (ticker, ex_date)
            )
        """)
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_dividends_ticker ON dividends(ticker)"
        )

    def _init_pdf_tables(self) -> None:
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS pdf_parse_runs (
                doc_id VARCHAR,
                year INTEGER,
                parser_version VARCHAR,
                status VARCHAR,
                engines_attempted VARCHAR,
                raw_row_count INTEGER,
                transaction_count INTEGER,
                error_message VARCHAR,
                artifact_sha256 VARCHAR,
                ingestion_generation VARCHAR,
                parsed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        columns = {
            row[1]
            for row in self.conn.execute(
                "PRAGMA table_info('pdf_parse_runs')"
            ).fetchall()
        }
        if "artifact_sha256" not in columns:
            self.conn.execute(
                "ALTER TABLE pdf_parse_runs ADD COLUMN artifact_sha256 VARCHAR"
            )
        if "ingestion_generation" not in columns:
            self.conn.execute(
                "ALTER TABLE pdf_parse_runs "
                "ADD COLUMN ingestion_generation VARCHAR"
            )
        if "rowset_created_at" not in columns:
            self.conn.execute("ALTER TABLE pdf_parse_runs ADD COLUMN rowset_created_at TIMESTAMP")
            tables = {r[0] for r in self.conn.execute("SHOW TABLES").fetchall()}
            if "parse_run_versions" in tables:
                self.conn.execute("ALTER TABLE parse_run_versions ADD COLUMN rowset_created_at TIMESTAMP")
                # Keep INSERT ... SELECT * archives in base-table column order.
                self.conn.execute("CREATE OR REPLACE TABLE parse_run_versions AS SELECT * EXCLUDE (retired_at), retired_at FROM parse_run_versions")
        self.conn.execute("CREATE TABLE IF NOT EXISTS parse_run_versions AS "
                          "SELECT *, CURRENT_TIMESTAMP AS retired_at FROM pdf_parse_runs WHERE FALSE")

    def _init_source_reports_table(self) -> None:
        self.conn.execute(f"""
            CREATE TABLE IF NOT EXISTS source_reports (
                {_SOURCE_REPORTS_COLUMNS}
            )
        """)
        source_columns = {
            row[1]
            for row in self.conn.execute(
                "PRAGMA table_info('source_reports')"
            ).fetchall()
        }
        if "source" not in source_columns:
            self._migrate_source_reports_source_identity()
        self._migrate_source_reports_outcome_constraint()

    def _migrate_source_reports_source_identity(self) -> None:
        self._rebuild_source_reports(add_source_identity=True)

    def _migrate_source_reports_outcome_constraint(self) -> None:
        """Rebuild source_reports when its outcome CHECK lacks ``no_txs``."""
        checks = self.conn.execute(
            """
            SELECT expression
            FROM duckdb_constraints()
            WHERE table_name = 'source_reports' AND constraint_type = 'CHECK'
            """
        ).fetchall()
        if any("no_txs" in str(expression).lower() for (expression,) in checks):
            return

        self._rebuild_source_reports()

    def _rebuild_source_reports(self, add_source_identity: bool = False) -> None:
        self.conn.execute("BEGIN TRANSACTION")
        try:
            if add_source_identity:
                self.conn.execute(
                    "ALTER TABLE source_reports ADD COLUMN source VARCHAR"
                )
                self.conn.execute(
                    "UPDATE source_reports SET source = 'legacy' WHERE source IS NULL"
                )
            self.conn.execute(f"""
                CREATE TABLE source_reports_migration (
                    {_SOURCE_REPORTS_COLUMNS}
                )
            """)
            self.conn.execute("""
                INSERT INTO source_reports_migration
                SELECT
                    ingestion_generation, source, chamber, source_record_id,
                    report_path, member, official_filing_date, outcome,
                    artifact_sha256, landing_sha256, paper_artifact_url,
                    paper_artifact_sha256, error_message, raw_row_count,
                    accepted_row_count, rejected_row_count
                FROM source_reports
            """)
            self.conn.execute("DROP TABLE source_reports")
            self.conn.execute(
                "ALTER TABLE source_reports_migration RENAME TO source_reports"
            )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    def _ensure_transaction_columns(self) -> None:
        existing_columns = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info('transactions')").fetchall()
        }
        required_columns = {
            "acceptance_datetime": "TIMESTAMP",
            "owner_code": "VARCHAR",
            "amount_raw": "VARCHAR",
            "amount_midpoint": "DOUBLE",
            "instrument_type": "VARCHAR",
            "strike_price": "DOUBLE",
            "expiry_date": "VARCHAR",
            "asset_description": "VARCHAR",
            "source": "VARCHAR",
            "chamber": "VARCHAR",
            "source_record_id": "VARCHAR",
            "source_row_id": "VARCHAR",
            "source_report_path": "VARCHAR",
            "member_key": "VARCHAR",
            "chamber_member_key": "VARCHAR",

            "official_filing_date": "DATE",
            "available_date": "DATE",
            "notification_date": "DATE",
            "amends_source_record_id": "VARCHAR",
            "raw_transaction_subtype": "VARCHAR",
            "ticker_origin": "VARCHAR",
            "raw_ticker": "VARCHAR",
            "ticker_candidate": "VARCHAR",
            "raw_asset_class": "VARCHAR",
            "raw_asset_description": "VARCHAR",
            "raw_owner": "VARCHAR",

            "ingestion_generation": "VARCHAR",
            "artifact_sha256": "VARCHAR",
        }
        for column, column_type in required_columns.items():
            if column not in existing_columns:
                self.conn.execute(
                    f"ALTER TABLE transactions ADD COLUMN {column} {column_type}"
                )
                tables = {r[0] for r in self.conn.execute("SHOW TABLES").fetchall()}
                if "transaction_versions" in tables:
                    self.conn.execute(
                        f"ALTER TABLE transaction_versions ADD COLUMN {column} {column_type}"
                    )
                    # Archives use SELECT *: retired_at must remain last.
                    self.conn.execute(
                        "CREATE OR REPLACE TABLE transaction_versions AS "
                        "SELECT * EXCLUDE (retired_at), retired_at FROM transaction_versions"
                    )

        from analyzer.row_history import archive_rows

        archive_rows(self.conn, "transactions", """source IS NULL AND (doc_id IN (
            SELECT doc_id FROM pdf_parse_runs WHERE parser_version LIKE 'v4-gemini%')
            OR doc_id LIKE 'ct-%')""")
        self.conn.execute("""
            UPDATE transactions
            SET source = 'gemini_ocr', created_at = CURRENT_TIMESTAMP
            WHERE source IS NULL
              AND doc_id IN (
                  SELECT doc_id FROM pdf_parse_runs
                  WHERE parser_version LIKE 'v4-gemini%'
              )
        """)
        self.conn.execute("""
            UPDATE transactions
            SET source = 'capitol_trades', created_at = CURRENT_TIMESTAMP
            WHERE source IS NULL
              AND doc_id LIKE 'ct-%'
        """)

    # -- delegating facade methods (backward compatibility) --------------------

    def upsert_metadata(self, df: pd.DataFrame) -> None:
        self.metadata.upsert(df)

    def get_metadata(self, archive_year: int) -> pd.DataFrame:
        return self.metadata.get_by_archive(archive_year)

    def metadata_exists(self, archive_year: int) -> bool:
        return self.metadata.exists(archive_year)

    def clear_metadata(self, archive_year: int) -> None:
        self.metadata.clear(archive_year)

    def replace_metadata(self, archive_year: int, df: pd.DataFrame) -> None:
        self.metadata.replace_archive(archive_year, df)

    def get_house_artifact_hashes(self, archive_year: int) -> dict[str, str]:
        rows = self.conn.execute(
            """
            SELECT doc_id, artifact_sha256
            FROM house_pdf_artifacts
            WHERE archive_year = ?
            QUALIFY row_number() OVER (
                PARTITION BY doc_id ORDER BY acquired_at DESC, generation_id DESC
            ) = 1
            """,
            [archive_year],
        ).fetchall()
        return {str(doc_id): str(sha256) for doc_id, sha256 in rows if sha256}

    def get_latest_house_generation(self, archive_year: int) -> str | None:
        row = self.conn.execute(
            """
            SELECT generation_id FROM house_archive_generations
            WHERE archive_year = ?
            ORDER BY promoted_at DESC, generation_id DESC LIMIT 1
            """,
            [archive_year],
        ).fetchone()
        return str(row[0]) if row else None

    def get_unresolved_house_doc_ids(
        self, archive_year: int, generation_id: str
    ) -> list[str]:
        """Return every authoritative PTR lacking an acquired, terminal artifact."""
        rows = self.conn.execute(
            f"""
            SELECT m.doc_id
            FROM house_generation_metadata m
            LEFT JOIN house_pdf_artifacts a
              ON a.archive_year = m.archive_year
             AND a.generation_id = m.generation_id
             AND a.doc_id = m.doc_id
            WHERE m.archive_year = ? AND m.generation_id = ?
              AND m.filing_type = 'P'
              AND (
                a.doc_id IS NULL
                OR NOT EXISTS (
                    SELECT 1
                    FROM pdf_parse_runs parse_run
                    WHERE parse_run.doc_id = a.doc_id
                      AND parse_run.artifact_sha256 = a.artifact_sha256
                      AND parse_run.ingestion_generation = a.generation_id
                      AND parse_run.status IN ('success', 'no_txs', 'invalid')
                      AND COALESCE(parse_run.transaction_count, 0) = (
                          SELECT COUNT(*)
                          FROM transactions t
                          WHERE t.doc_id = a.doc_id
                            AND t.artifact_sha256 = a.artifact_sha256
                            AND t.ingestion_generation = a.generation_id
                            AND t.source = {_HOUSE_PARSE_SOURCE}
                      )
                      AND (
                        (
                            parse_run.status = 'no_txs'
                            AND COALESCE(parse_run.transaction_count, 0) = 0
                        )
                        OR (
                            parse_run.status = 'invalid'
                            AND NOT EXISTS (
                                SELECT 1
                                FROM transactions tx_any
                                WHERE tx_any.doc_id = a.doc_id
                                  AND tx_any.artifact_sha256
                                      = a.artifact_sha256
                                  AND tx_any.ingestion_generation
                                      = a.generation_id
                            )
                        )
                        OR (
                            parse_run.status = 'success'
                            AND COALESCE(parse_run.transaction_count, 0) > 0
                              AND NOT EXISTS (
                                  SELECT 1
                                  FROM transactions t
                                  WHERE t.doc_id = a.doc_id
                                    AND t.artifact_sha256 = a.artifact_sha256
                                    AND t.ingestion_generation = a.generation_id
                                    AND t.source = {_HOUSE_PARSE_SOURCE}
                                    AND (
                                        t.transaction_date IS NULL
                                        OR t.disclosure_date IS NULL
                                        OR t.transaction_date > t.disclosure_date
                                        OR (
                                            t.notification_date IS NOT NULL
                                            AND t.notification_date < t.transaction_date
                                        )
                                        OR t.chamber IS NULL OR TRIM(t.chamber) = ''
                                        OR t.source_record_id IS NULL OR TRIM(t.source_record_id) = ''
                                        OR t.source_row_id IS NULL OR TRIM(t.source_row_id) = ''
                                        OR t.official_filing_date IS NULL
                                    )
                              )
                          )
                      )
                )
              )
            ORDER BY m.doc_id
            """,
            [archive_year, generation_id],
        ).fetchall()
        return [str(row[0]) for row in rows]

    def mark_house_doc_invalid(
        self,
        doc_id: str,
        archive_year: int,
        generation_id: str,
        reason: str,
    ) -> None:
        """Terminally retire a human-reviewed, unfixable filing.

        For PTRs whose extracted rows are impossible as stated (filer date
        errors confirmed against the scan): no future parse or OCR run can
        fix them, so they resolve as 'invalid' instead of blocking their
        generation forever. No rows are inserted; the reason is recorded.
        """
        artifact = self.conn.execute(
            """
            SELECT artifact_sha256 FROM house_pdf_artifacts
            WHERE archive_year = ? AND generation_id = ? AND doc_id = ?
            """,
            [archive_year, generation_id, str(doc_id)],
        ).fetchone()
        self.conn.execute(
            """
            INSERT INTO pdf_parse_runs (
                doc_id, year, parser_version, status, engines_attempted,
                raw_row_count, transaction_count, error_message,
                artifact_sha256, ingestion_generation
            ) VALUES (?, ?, 'manual-review', 'invalid', 'human', 0, 0, ?,
                      ?, ?)
            """,
            [
                str(doc_id),
                archive_year,
                reason,
                artifact[0] if artifact else None,
                generation_id,
            ],
        )

    def mark_house_generation_parse_complete(
        self,
        archive_year: int,
        generation_id: str,
        *,
        _in_transaction: bool = False,
    ) -> None:
        if not _in_transaction:
            self.conn.execute("BEGIN TRANSACTION")
        try:
            latest_generation = self.get_latest_house_generation(archive_year)
            if latest_generation != generation_id:
                raise ValueError(
                    f"House archive {archive_year} latest generation changed "
                    f"from {generation_id} to {latest_generation}"
                )
            scope = self.conn.execute(
                """
                SELECT
                    g.ptr_count,
                    (SELECT COUNT(*)
                     FROM house_generation_metadata m
                     WHERE m.archive_year = g.archive_year
                       AND m.generation_id = g.generation_id
                       AND m.filing_type = 'P') AS metadata_ptr_count,
                    (SELECT COUNT(*)
                     FROM house_pdf_artifacts a
                     WHERE a.archive_year = g.archive_year
                       AND a.generation_id = g.generation_id) AS artifact_count,
                    (SELECT COUNT(*)
                     FROM house_pdf_artifacts a
                     LEFT JOIN house_generation_metadata m
                       ON m.archive_year = a.archive_year
                      AND m.generation_id = a.generation_id
                      AND m.doc_id = a.doc_id
                      AND m.filing_type = 'P'
                     WHERE a.archive_year = g.archive_year
                       AND a.generation_id = g.generation_id
                       AND m.doc_id IS NULL) AS unexpected_artifact_count
                FROM house_archive_generations g
                WHERE g.archive_year = ? AND g.generation_id = ?
                """,
                [archive_year, generation_id],
            ).fetchone()
            if scope is None:
                raise ValueError(
                    f"House archive {archive_year} generation {generation_id} is absent"
                )
            ptr_count, metadata_ptr_count, artifact_count, unexpected_count = map(
                int, scope
            )
            if not (
                ptr_count == metadata_ptr_count == artifact_count
                and unexpected_count == 0
            ):
                raise ValueError(
                    f"House archive {archive_year} generation {generation_id} "
                    "artifact inventory does not match authoritative PTR scope: "
                    f"ptr_count={ptr_count} metadata_ptr_count={metadata_ptr_count} "
                    f"artifact_count={artifact_count} "
                    f"unexpected_artifacts={unexpected_count}"
                )
            unresolved = self.get_unresolved_house_doc_ids(
                archive_year, generation_id
            )
            if unresolved:
                raise ValueError(
                    f"House archive {archive_year} generation {generation_id} "
                    f"still has {len(unresolved)} unresolved artifacts"
                )
            from analyzer.row_history import archive_rows

            archive_rows(self.conn, "house_archive_generations",
                         "archive_year = ? AND generation_id = ?", [archive_year, generation_id])
            self.conn.execute(
                """
                UPDATE house_archive_generations SET parse_status = 'complete',
                    completed_at = COALESCE(completed_at, ?)
                WHERE archive_year = ? AND generation_id = ?
                """,
                [datetime.now(), archive_year, generation_id],
            )
            self.conn.execute(
                """
                INSERT INTO transaction_versions
                SELECT *, CURRENT_TIMESTAMP FROM transactions
                WHERE doc_id IN (
                    SELECT doc_id FROM house_archive_quarantine
                    WHERE archive_year = ? AND generation_id = ?
                      AND reason = 'removed_from_authoritative_archive'
                )
                  AND (source = 'house_pdf' OR source = 'gemini_ocr' OR source IS NULL)
                  AND ingestion_generation IS DISTINCT FROM ?
                """,
                [archive_year, generation_id, generation_id],
            )
            self.conn.execute(
                """
                DELETE FROM transactions
                WHERE doc_id IN (
                    SELECT doc_id FROM house_archive_quarantine
                    WHERE archive_year = ? AND generation_id = ?
                      AND reason = 'removed_from_authoritative_archive'
                )
                  AND (source = 'house_pdf' OR source = 'gemini_ocr'
                       OR source IS NULL)
                  AND ingestion_generation IS DISTINCT FROM ?
                """,
                [archive_year, generation_id, generation_id],
            )
            if not _in_transaction:
                self.conn.execute("COMMIT")
        except Exception:
            if not _in_transaction:
                self.conn.execute("ROLLBACK")
            raise

    def promote_house_archive(
        self,
        *,
        archive_year: int,
        metadata_df: pd.DataFrame,
        generation_id: str,
        metadata_sha256: str,
        metadata_http_status: int | None,
        metadata_etag: str | None,
        metadata_last_modified: str | None,
        artifacts: list[dict],
        quarantined_artifacts: list[dict],
    ) -> dict[str, int]:
        """Atomically promote metadata/audit state and hide removed House rows."""
        metadata_df = metadata_df.copy()
        metadata_df["archive_year"] = archive_year
        old_doc_ids = {
            str(row[0])
            for row in self.conn.execute(
                "SELECT doc_id FROM metadata WHERE archive_year = ?",
                [archive_year],
            ).fetchall()
        }
        new_doc_ids = set(metadata_df["doc_id"].astype(str))
        removed_doc_ids = sorted(old_doc_ids - new_doc_ids)
        quarantine_by_doc = {
            str(item["doc_id"]): item for item in quarantined_artifacts
        }
        removed_counts: dict[str, int] = {}

        self.conn.execute("BEGIN TRANSACTION")
        try:
            # Upsert first, then delete only genuinely removed docs. A bulk
            # DELETE + re-INSERT trips a history-dependent DuckDB index
            # maintenance failure on multi-year refresh runs; the targeted
            # delete is semantically identical (removed = old - new).
            self.metadata.upsert(metadata_df)
            if removed_doc_ids:
                self.conn.execute(
                    """
                    DELETE FROM metadata
                    WHERE archive_year = ?
                      AND doc_id IN (SELECT UNNEST(?))
                    """,
                    [archive_year, removed_doc_ids],
                )
            for doc_id in removed_doc_ids:
                removed_count = int(
                    self.conn.execute(
                        """
                        SELECT COUNT(*) FROM transactions
                        WHERE doc_id = ?
                          AND (source IN ('house_pdf', 'gemini_ocr') OR source IS NULL)
                        """,
                        [doc_id],
                    ).fetchone()[0]
                )
                self.conn.execute(
                    """
                    INSERT INTO house_transaction_quarantine (
                        archive_year, doc_id, generation_id, transaction_id,
                        transaction_json, reason
                    )
                    SELECT ?, ?, ?, id, to_json(t), ?
                    FROM transactions t
                    WHERE doc_id = ?
                      AND (source IN ('house_pdf', 'gemini_ocr') OR source IS NULL)
                    """,
                    [
                        archive_year,
                        doc_id,
                        generation_id,
                        "removed_from_authoritative_archive",
                        doc_id,
                    ],
                )
                removed_counts[doc_id] = removed_count
                quarantine = quarantine_by_doc.get(doc_id, {})
                self.conn.execute(
                    """
                    INSERT INTO house_archive_quarantine (
                        archive_year, doc_id, generation_id, reason,
                        artifact_sha256, quarantine_path, removed_house_rows
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        archive_year,
                        doc_id,
                        generation_id,
                        "removed_from_authoritative_archive",
                        quarantine.get("artifact_sha256"),
                        quarantine.get("quarantine_path"),
                        removed_count,
                    ],
                )
            for doc_id, quarantine in quarantine_by_doc.items():
                if doc_id in removed_counts:
                    continue
                self.conn.execute(
                    """
                    INSERT INTO house_archive_quarantine (
                        archive_year, doc_id, generation_id, reason,
                        artifact_sha256, quarantine_path, removed_house_rows
                    ) VALUES (?, ?, ?, ?, ?, ?, 0)
                    """,
                    [
                        archive_year,
                        doc_id,
                        generation_id,
                        "orphan_pdf_not_in_authoritative_archive",
                        quarantine.get("artifact_sha256"),
                        quarantine.get("quarantine_path"),
                    ],
                )
            self.conn.execute(
                """
                INSERT INTO house_archive_generations (
                    archive_year, generation_id, metadata_sha256,
                    metadata_http_status, metadata_etag, metadata_last_modified,
                    metadata_count, ptr_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    archive_year,
                    generation_id,
                    metadata_sha256,
                    metadata_http_status,
                    metadata_etag,
                    metadata_last_modified,
                    len(metadata_df),
                    int((metadata_df["filing_type"] == "P").sum()),
                ],
            )
            generation_metadata_df = metadata_df[
                [
                    "doc_id",
                    "first_name",
                    "last_name",
                    "filing_date",
                    "filing_type",
                    "fetched_at",
                ]
            ].copy()
            generation_metadata_df["archive_year"] = archive_year
            generation_metadata_df["generation_id"] = generation_id
            self.conn.execute("""
                INSERT INTO house_generation_metadata (
                    archive_year, generation_id, doc_id, first_name, last_name,
                    filing_date, filing_type, fetched_at
                )
                SELECT archive_year, generation_id, doc_id, first_name, last_name,
                       filing_date, filing_type, fetched_at
                FROM generation_metadata_df
            """)
            for artifact in artifacts:
                self.conn.execute(
                    """
                    INSERT INTO house_pdf_artifacts (
                        archive_year, doc_id, generation_id, artifact_sha256,
                        http_status, etag, last_modified, content_length
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        archive_year,
                        artifact["doc_id"],
                        generation_id,
                        artifact["artifact_sha256"],
                        artifact.get("http_status"),
                        artifact.get("etag"),
                        artifact.get("last_modified"),
                        artifact.get("content_length"),
                    ],
                )
            previous = self.conn.execute(
                """
                SELECT generation_id FROM house_archive_generations
                WHERE archive_year = ? AND parse_status = 'complete'
                  AND generation_id <> ?
                ORDER BY promoted_at DESC, generation_id DESC LIMIT 1
                """,
                [archive_year, generation_id],
            ).fetchone()
            if previous:
                previous_generation = str(previous[0])
                self.conn.execute(
                    """
                    INSERT INTO transactions BY NAME
                    SELECT
                        t.* EXCLUDE (
                            id, ingestion_generation, artifact_sha256
                        ),
                        nextval('tx_id_seq') AS id,
                        ? AS ingestion_generation,
                        new_artifact.artifact_sha256 AS artifact_sha256
                    FROM transactions t
                    JOIN house_pdf_artifacts old_artifact
                      ON old_artifact.doc_id = t.doc_id
                     AND old_artifact.generation_id = ?
                    JOIN house_pdf_artifacts new_artifact
                      ON new_artifact.doc_id = old_artifact.doc_id
                     AND new_artifact.generation_id = ?
                     AND new_artifact.artifact_sha256 = old_artifact.artifact_sha256
                    JOIN house_generation_metadata old_metadata
                      ON old_metadata.doc_id = old_artifact.doc_id
                     AND old_metadata.archive_year = ?
                     AND old_metadata.generation_id = ?
                    JOIN house_generation_metadata new_metadata
                      ON new_metadata.doc_id = new_artifact.doc_id
                     AND new_metadata.archive_year = old_metadata.archive_year
                     AND new_metadata.generation_id = ?
                     AND new_metadata.first_name IS NOT DISTINCT FROM old_metadata.first_name
                     AND new_metadata.last_name IS NOT DISTINCT FROM old_metadata.last_name
                     AND new_metadata.filing_date IS NOT DISTINCT FROM old_metadata.filing_date
                     AND new_metadata.filing_type IS NOT DISTINCT FROM old_metadata.filing_type
                    WHERE t.source IN ('house_pdf', 'gemini_ocr')
                      AND t.ingestion_generation = ?
                    """,
                    [
                        generation_id,
                        previous_generation,
                        generation_id,
                        archive_year,
                        previous_generation,
                        generation_id,
                        previous_generation,
                    ],
                )
                self.conn.execute(
                    """
                    INSERT INTO pdf_parse_runs (
                        doc_id, year, parser_version, status, engines_attempted,
                        raw_row_count, transaction_count, error_message,
                        artifact_sha256, ingestion_generation
                    )
                    SELECT
                        p.doc_id, p.year, p.parser_version, p.status,
                        p.engines_attempted, p.raw_row_count,
                        p.transaction_count, p.error_message,
                        p.artifact_sha256, ?
                    FROM pdf_parse_runs p
                    JOIN house_pdf_artifacts old_artifact
                      ON old_artifact.doc_id = p.doc_id
                     AND old_artifact.generation_id = ?
                     AND old_artifact.artifact_sha256 = p.artifact_sha256
                    JOIN house_pdf_artifacts new_artifact
                      ON new_artifact.doc_id = old_artifact.doc_id
                     AND new_artifact.generation_id = ?
                     AND new_artifact.artifact_sha256 = old_artifact.artifact_sha256
                    JOIN house_generation_metadata old_metadata
                      ON old_metadata.doc_id = old_artifact.doc_id
                     AND old_metadata.archive_year = ?
                     AND old_metadata.generation_id = ?
                    JOIN house_generation_metadata new_metadata
                      ON new_metadata.doc_id = new_artifact.doc_id
                     AND new_metadata.archive_year = old_metadata.archive_year
                     AND new_metadata.generation_id = ?
                     AND new_metadata.first_name IS NOT DISTINCT FROM old_metadata.first_name
                     AND new_metadata.last_name IS NOT DISTINCT FROM old_metadata.last_name
                     AND new_metadata.filing_date IS NOT DISTINCT FROM old_metadata.filing_date
                     AND new_metadata.filing_type IS NOT DISTINCT FROM old_metadata.filing_type
                    WHERE p.ingestion_generation = ?
                    """,
                    [
                        generation_id,
                        previous_generation,
                        generation_id,
                        archive_year,
                        previous_generation,
                        generation_id,
                        previous_generation,
                    ],
                )
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return removed_counts

    def upsert_transactions(self, df: pd.DataFrame, *, source: str) -> int:
        return self.transactions.upsert(df, source=source)

    def replace_transactions_for_docs(
        self,
        df: pd.DataFrame,
        *,
        source: str,
        attempted_doc_ids: list[str],
        replacement_doc_ids: list[str],
        ingestion_generation: str,
        parse_runs: list[dict] | None = None,
        receipt: dict | None = None,
        include_global_counts: bool = True,
    ) -> TransactionReplacementCounts:
        """Atomically replace attempted documents for one source.

        Attempted IDs drive telemetry. Replacement IDs are independently
        explicit because ambiguous deterministic ``zero_rows`` must preserve
        prior House rows; only nonzero or verified ``no_txs`` outcomes replace.
        OCR and backup-source provenance is always preserved.
        """
        attempted = list(dict.fromkeys(str(doc_id) for doc_id in attempted_doc_ids))
        attempted_set = set(attempted)
        replacements = list(
            dict.fromkeys(str(doc_id) for doc_id in replacement_doc_ids)
        )
        replacement_set = set(replacements)
        unexpected_replacements = sorted(replacement_set - attempted_set)
        if unexpected_replacements:
            raise ValueError(
                "Replacement IDs were not attempted: "
                + ", ".join(unexpected_replacements)
            )
        df_doc_ids = (
            set(df["doc_id"].astype(str))
            if not df.empty and "doc_id" in df.columns
            else set()
        )
        unexpected_df_ids = sorted(df_doc_ids - replacement_set)
        if unexpected_df_ids:
            raise ValueError(
                "Replacement dataframe contains unattempted doc IDs: "
                + ", ".join(unexpected_df_ids)
            )
        unexpected_run_ids = sorted(
            {
                str(parse_run["doc_id"])
                for parse_run in parse_runs or []
                if str(parse_run["doc_id"]) not in attempted_set
            }
        )
        if unexpected_run_ids:
            raise ValueError(
                "Parse runs contain unattempted doc IDs: "
                + ", ".join(unexpected_run_ids)
            )

        self.conn.execute("BEGIN TRANSACTION")
        try:
            replay = False
            if receipt is not None:
                work = self.work.validate_receipt(receipt)
                if attempted_set != {work.doc_id} or ingestion_generation != work.generation_id:
                    raise ValueError("Replacement scope does not match receipt")
                replay = self.work.is_finished(receipt)
            if replay:
                replacements = []
                df = df.iloc[0:0]
                parse_runs = []
            for doc_id in replacements:
                predicate = ("doc_id = ? AND source = ? AND ingestion_generation = ?"
                             if source == "house_pdf" else "doc_id = ? AND source = ?")
                params = [doc_id, source, ingestion_generation] if source == "house_pdf" else [doc_id, source]
                self.conn.execute(
                    f"INSERT INTO transaction_versions SELECT *, CURRENT_TIMESTAMP FROM transactions WHERE {predicate}",
                    params,
                )
                if source == "house_pdf":
                    self.conn.execute(
                        "DELETE FROM transactions "
                        "WHERE doc_id = ? AND source = ? "
                        "AND ingestion_generation = ?",
                        [doc_id, source, ingestion_generation],
                    )
                else:
                    self.conn.execute(
                        "DELETE FROM transactions WHERE doc_id = ? AND source = ?",
                        [doc_id, source],
                    )
            if not df.empty:
                self.transactions.upsert(df, source=source, _in_transaction=True)

            by_doc_source: dict[str, dict[str, int]] = {}
            by_doc_total: dict[str, int] = {}
            for doc_id in attempted:
                source_rows = self.conn.execute(
                    """
                    SELECT COALESCE(source, '<legacy>'), COUNT(*)
                    FROM transactions
                    WHERE doc_id = ? AND ingestion_generation = ?
                    GROUP BY 1 ORDER BY 1
                    """,
                    [doc_id, ingestion_generation],
                ).fetchall()
                counts = {str(row_source): int(count) for row_source, count in source_rows}
                by_doc_source[doc_id] = counts
                by_doc_total[doc_id] = sum(counts.values())

            for parse_run in parse_runs or []:
                doc_id = str(parse_run["doc_id"])
                source_generation_count = 0
                if doc_id in replacement_set:
                    source_generation_count = int(
                        self.conn.execute(
                            """
                            SELECT COUNT(*) FROM transactions
                            WHERE doc_id = ? AND source = ?
                              AND ingestion_generation = ?
                            """,
                            [doc_id, source, ingestion_generation],
                        ).fetchone()[0]
                    )
                persisted_run = {
                    **parse_run,
                    "doc_id": doc_id,
                    "transaction_count": source_generation_count,
                }
                self.parse_runs.upsert(**persisted_run, _in_transaction=True)
            total_current_rows = int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM canonical_transactions"
                ).fetchone()[0]
            ) if include_global_counts else None
            total_raw_rows = int(
                self.conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
            ) if include_global_counts else None
            if receipt is not None and not replay:
                state = receipt.get("state")
                if state is None:
                    statuses = {run["status"] for run in parse_runs or []}
                    if not statuses or not statuses <= {"success", "no_txs"}:
                        raise ValueError("Receipt requires explicit state for nonaccepted parse runs")
                    state = "verified_empty" if statuses == {"no_txs"} else "accepted"
                self.work.finish(receipt, state, detail=receipt.get("detail"),
                                 retry_at=receipt.get("retry_at"), in_transaction=True)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

        return TransactionReplacementCounts(
            by_doc_source=by_doc_source,
            by_doc_total=by_doc_total,
            total_current_rows=total_current_rows,
            total_raw_rows=total_raw_rows,
        )

    def get_transactions(
        self,
        year: int,
        *,
        source: str | None = None,
        sources: tuple[str, ...] | None = None,
    ) -> pd.DataFrame:
        return self.transactions.get_by_year(year, source=source, sources=sources)

    def get_house_transactions(self, year: int) -> pd.DataFrame:
        return self.transactions.get_house_by_year(year)

    def get_transactions_by_date_range(
        self,
        start_date: date,
        end_date: date,
        *,
        source: str | None = None,
        sources: tuple[str, ...] | None = None,
    ) -> pd.DataFrame:
        return self.transactions.get_by_date_range(
            start_date, end_date, source=source, sources=sources
        )

    def delete_transactions_for_doc(self, doc_id: str) -> None:
        self.transactions.delete_for_doc(doc_id)

    def get_transactions_for_doc(self, doc_id: str) -> pd.DataFrame:
        return self.transactions.get_for_doc(doc_id)

    def count_transactions_for_docs(self, doc_ids: list[str]) -> dict[str, int]:
        return self.transactions.count_for_docs(doc_ids)

    def transactions_exist(
        self,
        year: int,
        *,
        source: str | None = None,
        sources: tuple[str, ...] | None = None,
    ) -> bool:
        return self.transactions.exists(year, source=source, sources=sources)

    def house_transactions_exist(self, year: int) -> bool:
        return self.transactions.house_exists(year)

    def upsert_prices(self, df: pd.DataFrame) -> None:
        self.prices.upsert(df)

    def get_prices(
        self, tickers: list[str], start_date: date, end_date: date
    ) -> pd.DataFrame:
        return self.prices.get(tickers, start_date, end_date)

    def get_missing_price_data(
        self, tickers: list[str], start_date: date, end_date: date
    ) -> tuple[list[str], list[pd.Timestamp]]:
        return self.prices.get_missing(tickers, start_date, end_date)

    def get_entry_prices(
        self,
        tickers: list[str],
        start_date: date,
        end_date: date,
        resolver: TickerResolver | None = None,
    ) -> pd.DataFrame:
        return self.prices.get_entry_prices(
            tickers,
            start_date,
            end_date,
            resolver=resolver,
        )

    def upsert_parse_run(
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
    ) -> None:
        self.parse_runs.upsert(
            doc_id=doc_id,
            year=year,
            parser_version=parser_version,
            status=status,
            engines_attempted=engines_attempted,
            raw_row_count=raw_row_count,
            transaction_count=transaction_count,
            error_message=error_message,
            artifact_sha256=artifact_sha256,
            ingestion_generation=ingestion_generation,
        )

    def replace_source_reports(
        self,
        generation: str,
        source: str,
        chamber: str,
        reports_df: pd.DataFrame,
    ) -> None:
        self.source_reports.replace_generation(generation, source, chamber, reports_df)

    def get_source_reports(
        self, generation: str, source: str, chamber: str
    ) -> pd.DataFrame:
        return self.source_reports.get(generation, source, chamber)

    def get_source_report_reconciliation(
        self, generation: str, source: str, chamber: str
    ) -> dict[str, int]:
        return self.source_reports.reconcile(generation, source, chamber)

    def persist_source_refresh(
        self,
        *,
        transactions: pd.DataFrame,
        reports: pd.DataFrame,
        source: str,
        chamber: str,
        ingestion_generation: str,
    ) -> int:
        """Atomically merge transaction facts and replace the report inventory."""
        self.source_reports.validate_replacement(
            ingestion_generation, source, chamber, reports
        )
        self._validate_source_refresh_transactions(
            transactions=transactions,
            reports=reports,
            source=source,
            chamber=chamber,
            ingestion_generation=ingestion_generation,
        )

        self.conn.execute("BEGIN TRANSACTION")
        try:
            inserted = self.transactions.merge_source_refresh(
                transactions,
                source=source,
                chamber=chamber,
                ingestion_generation=ingestion_generation,
                _in_transaction=True,
            )
            self.source_reports.replace_source_refresh(
                ingestion_generation,
                source,
                chamber,
                reports,
                _in_transaction=True,
            )
            self.conn.execute("COMMIT")
            return inserted
        except Exception:
            self.conn.execute("ROLLBACK")
            raise

    @staticmethod
    def _validate_source_refresh_transactions(
        *,
        transactions: pd.DataFrame,
        reports: pd.DataFrame,
        source: str,
        chamber: str,
        ingestion_generation: str,
    ) -> None:
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")

        actual_columns = set(transactions.columns)
        expected_columns = set(SOURCE_TRANSACTION_COLUMNS)
        missing = expected_columns - actual_columns
        unexpected = actual_columns - expected_columns
        if missing or unexpected:
            raise ValueError(
                "source transaction columns must match the persistence schema; "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        if not transactions["chamber"].eq(chamber).all():
            raise ValueError(
                "all source transactions must match the persistence chamber"
            )
        if not transactions["ingestion_generation"].eq(ingestion_generation).all():
            raise ValueError(
                "all source transactions must match the ingestion generation"
            )

        required_values = [
            "doc_id",
            "source_record_id",
            "source_row_id",
            "source_report_path",
            "member",
            "member_key",
            "chamber_member_key",
            "transaction_date",
            "disclosure_date",
            "official_filing_date",
            "available_date",
            "transaction_type",
            "raw_transaction_subtype",
            "amount_raw",
            "raw_asset_description",
            "ticker_origin",
            "artifact_sha256",
        ]
        if transactions[required_values].isna().any().any():
            raise ValueError("source transaction provenance values are incomplete")

        for column in [
            "source_record_id",
            "source_row_id",
            "source_report_path",
            "member",
        ]:
            invalid = transactions[column].map(
                lambda value: not isinstance(value, str) or not value.strip()
            )
            if invalid.any():
                raise ValueError(f"{column} must be a non-empty string")

        duplicate_rows = transactions.duplicated(
            subset=["source_record_id", "source_row_id"], keep=False
        )
        if duplicate_rows.any():
            duplicates = transactions.loc[
                duplicate_rows, ["source_record_id", "source_row_id"]
            ].drop_duplicates()
            rendered = [
                f"{row.source_record_id}/{row.source_row_id}"
                for row in duplicates.itertuples(index=False)
            ]
            raise ValueError(
                "duplicate source row identities are not allowed: "
                + ", ".join(rendered[:10])
            )

        Database._validate_ticker_origin_matrix(transactions)

        report_index = reports.set_index("source_record_id")
        transaction_report_ids = set(transactions["source_record_id"])
        unknown_reports = transaction_report_ids - set(report_index.index)
        if unknown_reports:
            raise ValueError(
                "source transactions have no report inventory entry: "
                + ", ".join(sorted(str(value) for value in unknown_reports)[:10])
            )

        senate_path = re.compile(
            r"^/search/view/ptr/"
            r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/$"
        )
        if source == "senate_efd":
            for report in reports.itertuples(index=False):
                match = senate_path.fullmatch(str(report.report_path))
                if match is None or match.group(1) != report.source_record_id:
                    raise ValueError(
                        "Senate report_path must be the canonical path for "
                        f"source_record_id: {report.source_record_id}"
                    )

        binding_columns = [
            "source_record_id",
            "source_report_path",
            "doc_id",
            "member",
            "member_key",
            "chamber_member_key",
            "artifact_sha256",
            "official_filing_date",
            "available_date",
            "disclosure_date",
        ]
        for row in transactions[binding_columns].itertuples(index=False):
            report = report_index.loc[row.source_record_id]
            if row.source_report_path != report["report_path"]:
                raise ValueError(
                    "source transaction report path does not match inventory: "
                    f"{row.source_record_id}"
                )
            if row.member != report["member"]:
                raise ValueError(
                    "source transaction member does not match report inventory: "
                    f"{row.source_record_id}"
                )
            expected_member_key = canonical_member_key(row.member)
            expected_chamber_key = f"{chamber.strip().lower()}:{expected_member_key}"
            if (
                row.member_key != expected_member_key
                or row.chamber_member_key != expected_chamber_key
            ):
                raise ValueError(
                    "source transaction member keys do not match bound member"
                )
            if source == "senate_efd" and row.doc_id != row.source_record_id:
                raise ValueError(
                    "Senate source transaction doc_id must equal source_record_id"
                )
            if row.artifact_sha256 != report["landing_sha256"]:
                raise ValueError(
                    "source transaction artifact hash does not match report landing hash: "
                    f"{row.source_record_id}"
                )

            report_date = pd.to_datetime(
                report["official_filing_date"], errors="coerce"
            )
            bound_dates = [
                pd.to_datetime(value, errors="coerce")
                for value in (
                    row.official_filing_date,
                    row.available_date,
                    row.disclosure_date,
                )
            ]
            if pd.isna(report_date) or any(pd.isna(value) for value in bound_dates):
                raise ValueError("report-bound dates must be valid dates")
            if any(value.date() != report_date.date() for value in bound_dates):
                raise ValueError(
                    "source transaction dates do not match report inventory: "
                    f"{row.source_record_id}"
                )

        actual_counts = transactions["source_record_id"].value_counts().to_dict()
        for report in reports.itertuples(index=False):
            actual = int(actual_counts.get(report.source_record_id, 0))
            accepted = int(report.accepted_row_count)
            if actual != accepted:
                raise ValueError(
                    "accepted transaction count does not match report inventory: "
                    f"{report.source_record_id} expected={accepted} actual={actual}"
                )
            if actual and report.outcome != "parsed":
                raise ValueError(
                    "transactions may only map to parsed report outcomes: "
                    f"{report.source_record_id}"
                )

    @staticmethod
    def _validate_ticker_origin_matrix(transactions: pd.DataFrame) -> None:
        valid_ticker = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
        reserved = {
            "COUPON",
            "BOND",
            "BONDS",
            "NOTE",
            "NOTES",
            "STOCK",
            "TICKER",
        }
        allowed_origins = {
            "official",
            "asset_description",
            "unverified",
            "non_equity",
            "missing",
            "invalid",
        }

        def is_null(value: object) -> bool:
            return bool(pd.isna(value))

        def is_valid(value: object) -> bool:
            return isinstance(value, str) and valid_ticker.fullmatch(value) is not None

        for row in transactions[
            ["ticker", "ticker_candidate", "ticker_origin", "raw_ticker"]
        ].itertuples(index=False):
            ticker = row.ticker
            candidate = row.ticker_candidate
            origin = row.ticker_origin
            raw_ticker = (
                row.raw_ticker.strip().upper()
                if isinstance(row.raw_ticker, str) and row.raw_ticker.strip()
                else None
            )
            if origin not in allowed_origins:
                raise ValueError(f"unknown ticker_origin: {origin}")
            if origin == "official":
                if (
                    not is_valid(ticker)
                    or not is_null(candidate)
                    or raw_ticker != ticker
                ):
                    raise ValueError(
                        "official ticker origin has inconsistent raw values"
                    )
                continue
            if origin == "asset_description":
                if (
                    not is_valid(ticker)
                    or ticker in reserved
                    or not is_null(candidate)
                    or raw_ticker not in {None, "--"}
                ):
                    raise ValueError(
                        "asset_description ticker origin has inconsistent raw values"
                    )
                continue
            if origin == "unverified":
                if (
                    not is_null(ticker)
                    or not is_valid(candidate)
                    or candidate in reserved
                    or raw_ticker not in {None, "--"}
                ):
                    raise ValueError(
                        "unverified ticker origin has inconsistent raw values"
                    )
                continue
            if origin in {"non_equity", "missing"}:
                if (
                    not is_null(ticker)
                    or not is_null(candidate)
                    or raw_ticker not in {None, "--"}
                ):
                    raise ValueError(
                        f"{origin} ticker origin has inconsistent raw values"
                    )
                continue

            if not is_null(ticker):
                raise ValueError("invalid ticker origin must not set canonical ticker")
            if (
                not is_null(candidate)
                and is_valid(candidate)
                and candidate not in reserved
            ):
                raise ValueError("invalid ticker origin has a valid ticker candidate")
            if is_null(candidate):
                if (
                    raw_ticker is None
                    or raw_ticker == "--"
                    or (is_valid(raw_ticker) and raw_ticker not in reserved)
                ):
                    raise ValueError(
                        "invalid ticker origin requires a rejected raw ticker"
                    )
            elif raw_ticker not in {None, "--"}:
                raise ValueError("invalid inferred candidate contradicts raw_ticker")

    # -- lifecycle ------------------------------------------------------------

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.conn.close()
        finally:
            self._closed = True
            if self._owner is not None:
                self._owner.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def open_database(data_dir: str | Path, read_only: bool) -> Database:
    return Database(Path(data_dir) / "congress.duckdb", read_only=read_only)
