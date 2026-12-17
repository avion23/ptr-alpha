from __future__ import annotations

import json
import logging
import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import uuid4

import duckdb
import pandas as pd

from analyzer.exceptions import AnalysisError
from analyzer.persistence.canonical_view import create_canonical_view, terminal_run_exists
from analyzer.persistence.metadata_repository import MetadataRepository
from analyzer.persistence.ownership import (
    database_owner,
    publication_pointer,
    resolve_read_path,
)
from analyzer.persistence.parse_run_repository import (
    ParseRunRepository,
    ParseSource,
    shadow_unmigrated_parse_runs,
)
from analyzer.persistence.price_repository import PriceRepository
from analyzer.persistence.schema import init_schema
from analyzer.persistence.source_refresh_validation import validate_source_refresh_transactions
from analyzer.persistence.source_report_repository import SourceReportRepository
from analyzer.persistence.ticker_overlay_repository import TickerOverlayRepository
from analyzer.persistence.transaction_repository import (
    TransactionRepository,
)
from analyzer.persistence.work_repository import WorkRepository

from analyzer.row_history import archive_rows


logger = logging.getLogger(__name__)

@dataclass(frozen=True, slots=True)
class TransactionReplacementCounts:
    by_doc_source: dict[str, dict[str, int]]
    by_doc_total: dict[str, int]
    total_current_rows: int | None
    total_raw_rows: int | None


def _normalize_utc_naive(value: datetime | date | str | None) -> datetime | None:
    """Normalize a timestamp-like value to a naive UTC datetime."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    elif isinstance(value, str):
        value = pd.Timestamp(value).to_pydatetime()
    elif isinstance(value, date) and not isinstance(value, datetime):
        return datetime(value.year, value.month, value.day)
    if value.tzinfo is not None:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


class DatabaseError(AnalysisError):
    pass


class Database:
    def __init__(
        self,
        db_path: str | Path,
        read_only: bool = False,
        *,
        wait_seconds: float = 30.0,
    ):
        self.db_path = Path(db_path)
        self._read_only = read_only
        self._owner = None
        self._closed = False
        self._canonical_as_of: date | None = None
        try:
            if read_only:
                read_path = resolve_read_path(db_path)
                self.conn = duckdb.connect(str(read_path), read_only=True)
            else:
                self._owner = database_owner(
                    db_path, "Database", wait_seconds=wait_seconds
                )
                self._owner.__enter__()
                if str(db_path) != ":memory:":
                    self.db_path = self.db_path.expanduser().resolve()
                self.conn = duckdb.connect(str(self.db_path))
            self._bind_repositories()
            if read_only:
                shadow_unmigrated_parse_runs(self.conn)
                create_canonical_view(self.conn, temporary=True)
            else:
                self._ticker_overlay.init_schema()
                init_schema(self.conn)
                create_canonical_view(self.conn, temporary=False)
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
            # Persist the snapshot and its directory before announcing either.
            for parent in (directory, directory.parent):
                descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        finally:
            temporary.unlink(missing_ok=True)
            try:
                self.conn = duckdb.connect(str(self.db_path))
                # Preserve repository references held by the owner/coordinator.
                for repository in (self._transactions, self._prices, self._metadata,
                                   self._parse_runs, self._source_reports,
                                   self._ticker_overlay, self._work):
                    repository.conn = self.conn
                if self._canonical_as_of is not None:
                    create_canonical_view(self.conn, self._canonical_as_of, temporary=True)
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
            descriptor = os.open(pointer.parent, os.O_RDONLY | os.O_DIRECTORY)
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

    def apply_ticker_fills(self, manifest: str | Path, as_of: date) -> dict[str, int]:
        """Apply a source-identity-bound ticker manifest under writer ownership.

        Manifest rows are matched against the canonical rows of ``as_of``.
        Overlay knowledge begins at batch application time. Historical ``canonical_as_of`` views never
        backdate a later resolution.
        """
        if self._read_only or self._closed:
            raise DatabaseError("Ticker fills require an open writer database")
        with self.canonical_as_of(as_of):
            return self._ticker_overlay.apply_ticker_fills(manifest)

    @contextmanager
    def canonical_as_of(self, as_of: date):
        """Select rowsets promoted AND accepted by the end of this day.

        Connection-local, nestable, and restored even on failure. Do not share
        this connection between concurrent historical analyses. Past cutoffs
        use the current row-selection policy; after a policy change, their
        recomputation is counterfactual, not a rewritten historical receipt.
        """
        if as_of is None:
            raise TypeError("canonical_as_of requires a date; the unscoped view is the default")
        previous = self._canonical_as_of
        cutoff = pd.Timestamp(as_of).date()
        create_canonical_view(self.conn, cutoff, temporary=True)
        self._canonical_as_of = cutoff
        try:
            yield
        finally:
            create_canonical_view(self.conn, previous, temporary=True)
            self._canonical_as_of = previous

    # -- delegating facade methods (backward compatibility) --------------------

    def upsert_metadata(self, df: pd.DataFrame) -> None:
        self.metadata.upsert(df)

    def get_metadata(self, archive_year: int) -> pd.DataFrame:
        return self.metadata.get_by_archive(archive_year)

    def metadata_exists(self, archive_year: int) -> bool:
        return self.metadata.exists(archive_year)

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

    def get_house_first_seen_utc(self, doc_ids: list[str]) -> dict[str, datetime]:
        """Return earliest observed naive UTC timestamp per House doc_id."""
        unique_ids = list(
            dict.fromkeys(str(doc_id) for doc_id in doc_ids if doc_id is not None)
        )
        if not unique_ids:
            return {}
        result: dict[str, datetime] = {}
        rows = self.conn.execute(
            """
            SELECT doc_id, MIN(acquired_at)
            FROM house_pdf_artifacts
            WHERE doc_id IN (SELECT UNNEST(?))
              AND acquired_at IS NOT NULL
            GROUP BY doc_id
            """,
            [unique_ids],
        ).fetchall()
        for doc_id, acquired_at in rows:
            normalized = _normalize_utc_naive(acquired_at)
            if normalized is not None:
                result[str(doc_id)] = normalized

        missing_ids = [doc_id for doc_id in unique_ids if doc_id not in result]
        if missing_ids:
            meta_rows = self.conn.execute(
                """
                SELECT doc_id, MIN(fetched_at)
                FROM house_generation_metadata
                WHERE doc_id IN (SELECT UNNEST(?))
                  AND fetched_at IS NOT NULL
                GROUP BY doc_id
                """,
                [missing_ids],
            ).fetchall()
            for doc_id, fetched_at in meta_rows:
                normalized = _normalize_utc_naive(fetched_at)
                if normalized is not None:
                    result[str(doc_id)] = normalized
        return result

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
                OR NOT {terminal_run_exists("a")}
              )
            ORDER BY m.doc_id
            """,
            [archive_year, generation_id],
        ).fetchall()
        return [str(row[0]) for row in rows]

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
            archive_rows(self.conn, "house_archive_generations",
                         "archive_year = ? AND generation_id = ?", [archive_year, generation_id])
            self.conn.execute(
                """
                UPDATE house_archive_generations SET parse_status = 'complete',
                    completed_at = COALESCE(completed_at, ?)
                WHERE archive_year = ? AND generation_id = ?
                """,
                [datetime.now(timezone.utc), archive_year, generation_id],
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
            deleted_ids = [
                row[0]
                for row in self.conn.execute(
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
                    RETURNING id
                    """,
                    [archive_year, generation_id, generation_id],
                ).fetchall()
            ]
            if deleted_ids:
                self.conn.execute(
                    "DELETE FROM ticker_overlay WHERE transaction_id IN (SELECT UNNEST(?))",
                    [deleted_ids],
                )
            if not _in_transaction:
                self.conn.execute("COMMIT")
        except Exception:
            if not _in_transaction:
                self.conn.execute("ROLLBACK")
            raise

    def mark_house_doc_invalid(
        self,
        doc_id: str,
        archive_year: int,
        reason: str,
        generation_id: str | None = None,
        *,
        parser_version: str = "manual-invalid-v1",
        _in_transaction: bool = False,
    ) -> dict[str, int | str]:
        """Canonically mark a permanently source-defective House PTR as invalid.

        Archives and removes any existing transaction rows (and their
        ticker_overlay entries) bound to ``(doc_id, generation_id,
        artifact_sha256)``, records a terminal ``pdf_parse_runs`` row with
        ``status='invalid'`` and ``error_message=reason``, and supersedes any
        pending/review extraction work items for this binding.
        """
        if self._read_only or self._closed:
            raise DatabaseError("Invalidation requires an open writer database")
        doc_id = str(doc_id).strip()
        if not doc_id:
            raise ValueError("Invalidation requires a non-empty doc_id")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Invalidation requires a non-empty reason")
        reason = reason.strip()

        if generation_id is None:
            generation_id = self.get_latest_house_generation(archive_year)
            if generation_id is None:
                raise ValueError(
                    f"No house archive generation found for archive_year={archive_year}"
                )

        if not _in_transaction:
            self.conn.execute("BEGIN TRANSACTION")
        try:
            artifact_row = self.conn.execute(
                """
                SELECT artifact_sha256
                FROM house_pdf_artifacts
                WHERE archive_year = ? AND doc_id = ? AND generation_id = ?
                """,
                [archive_year, doc_id, generation_id],
            ).fetchone()
            if artifact_row is None or not artifact_row[0]:
                raise ValueError(
                    f"House artifact missing for archive_year={archive_year} "
                    f"generation_id={generation_id} doc_id={doc_id}"
                )
            artifact_sha256 = str(artifact_row[0])

            self.conn.execute(
                """
                INSERT INTO transaction_versions
                SELECT *, CURRENT_TIMESTAMP FROM transactions
                WHERE doc_id = ?
                  AND ingestion_generation = ?
                  AND artifact_sha256 IS NOT DISTINCT FROM ?
                """,
                [doc_id, generation_id, artifact_sha256],
            )
            deleted_ids = [
                row[0]
                for row in self.conn.execute(
                    """
                    DELETE FROM transactions
                    WHERE doc_id = ?
                      AND ingestion_generation = ?
                      AND artifact_sha256 IS NOT DISTINCT FROM ?
                    RETURNING id
                    """,
                    [doc_id, generation_id, artifact_sha256],
                ).fetchall()
            ]
            if deleted_ids:
                self.conn.execute(
                    "DELETE FROM ticker_overlay WHERE transaction_id IN (SELECT UNNEST(?))",
                    [deleted_ids],
                )

            self.conn.execute(
                """
                INSERT INTO parse_run_versions
                SELECT *, CURRENT_TIMESTAMP FROM pdf_parse_runs
                WHERE doc_id = ?
                  AND ingestion_generation IS NOT DISTINCT FROM ?
                  AND artifact_sha256 IS NOT DISTINCT FROM ?
                  AND source IS DISTINCT FROM ?
                """,
                [doc_id, generation_id, artifact_sha256, str(ParseSource.HOUSE_PDF)],
            )
            self.conn.execute(
                """
                DELETE FROM pdf_parse_runs
                WHERE doc_id = ?
                  AND ingestion_generation IS NOT DISTINCT FROM ?
                  AND artifact_sha256 IS NOT DISTINCT FROM ?
                  AND source IS DISTINCT FROM ?
                """,
                [doc_id, generation_id, artifact_sha256, str(ParseSource.HOUSE_PDF)],
            )
            self.parse_runs.upsert(
                doc_id=doc_id,
                year=archive_year,
                parser_version=parser_version,
                status="invalid",
                engines_attempted="manual-invalid",
                raw_row_count=0,
                transaction_count=0,
                error_message=reason,
                artifact_sha256=artifact_sha256,
                ingestion_generation=generation_id,
                _in_transaction=True,
            )
            superseded = self.work.supersede_pending_for_doc(
                doc_id=doc_id,
                archive_year=archive_year,
                generation_id=generation_id,
                artifact_sha256=artifact_sha256,
                detail=f"invalid_source_document: {reason}",
            )
            if not _in_transaction:
                self.conn.execute("COMMIT")
        except Exception:
            if not _in_transaction:
                self.conn.execute("ROLLBACK")
            raise
        return {
            "doc_id": doc_id,
            "archive_year": archive_year,
            "generation_id": generation_id,
            "archived_transactions": len(deleted_ids),
            "superseded_work_items": superseded,
        }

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
            existing_acquired_at: dict[str, datetime] = {}
            if artifacts:
                artifact_doc_ids = list(
                    dict.fromkeys(str(artifact["doc_id"]) for artifact in artifacts)
                )
                rows = self.conn.execute(
                    """
                    SELECT doc_id, MIN(acquired_at)
                    FROM house_pdf_artifacts
                    WHERE doc_id IN (SELECT UNNEST(?))
                      AND acquired_at IS NOT NULL
                    GROUP BY doc_id
                    """,
                    [artifact_doc_ids],
                ).fetchall()
                existing_acquired_at = {
                    str(doc_id): normalized
                    for doc_id, acquired_at in rows
                    if (normalized := _normalize_utc_naive(acquired_at)) is not None
                }
            now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
            for artifact in artifacts:
                doc_id = str(artifact["doc_id"])
                acquired_at = (
                    existing_acquired_at.get(doc_id)
                    or _normalize_utc_naive(artifact.get("acquired_at"))
                    or now_utc
                )
                self.conn.execute(
                    """
                    INSERT INTO house_pdf_artifacts (
                        archive_year, doc_id, generation_id, artifact_sha256,
                        http_status, etag, last_modified, content_length, acquired_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        acquired_at,
                    ],
                )
            self._carry_forward_house_rowsets(archive_year, generation_id)
            self.conn.execute("COMMIT")
        except Exception:
            self.conn.execute("ROLLBACK")
            raise
        return removed_counts

    def _carry_forward_house_rowsets(self, archive_year: int, generation_id: str) -> None:
        """Bind unchanged filings' canonical rowsets to the new generation.

        Promotion must not change which rows are canonical for a filing whose
        artifact bytes and metadata did not change. The source is chosen per
        filing: the latest earlier generation in which the same artifact is
        accepted (``terminal_run_exists``), which is the generation the
        canonical view serves the filing from. A generation's ``parse_status``
        plays no part, so rows read under a generation that never completed
        are carried too. A ``success`` run is copied only together with its
        rows, from the same generation, and a carried row keeps its resolver
        ticker fill. Runs without rows (``no_txs``, ``invalid``,
        ``zero_rows``) come from their latest earlier generation; failed
        attempts are not carried: an ``error`` run records an attempt in the
        generation where it happened. The caller owns the transaction.
        """
        earlier = """
            FROM house_pdf_artifacts new_artifact
            JOIN house_generation_metadata new_metadata
              ON new_metadata.archive_year = new_artifact.archive_year
             AND new_metadata.generation_id = new_artifact.generation_id
             AND new_metadata.doc_id = new_artifact.doc_id
            JOIN house_pdf_artifacts old_artifact
              ON old_artifact.archive_year = new_artifact.archive_year
             AND old_artifact.doc_id = new_artifact.doc_id
             AND old_artifact.generation_id <> new_artifact.generation_id
             AND old_artifact.artifact_sha256 = new_artifact.artifact_sha256
            JOIN house_archive_generations old_generation
              ON old_generation.archive_year = old_artifact.archive_year
             AND old_generation.generation_id = old_artifact.generation_id
            JOIN house_generation_metadata old_metadata
              ON old_metadata.archive_year = old_artifact.archive_year
             AND old_metadata.generation_id = old_artifact.generation_id
             AND old_metadata.doc_id = old_artifact.doc_id
             AND old_metadata.first_name IS NOT DISTINCT FROM new_metadata.first_name
             AND old_metadata.last_name IS NOT DISTINCT FROM new_metadata.last_name
             AND old_metadata.filing_date IS NOT DISTINCT FROM new_metadata.filing_date
             AND old_metadata.filing_type IS NOT DISTINCT FROM new_metadata.filing_type
        """
        valid_carry_dates = """
            (transaction_date IS NULL OR transaction_date >= DATE '2010-01-01')
            AND (transaction_date IS NULL OR disclosure_date IS NULL OR transaction_date <= disclosure_date)
            AND (
                notification_date IS NULL
                OR (
                    notification_date <= DATE '2030-01-01'
                    AND (transaction_date IS NULL OR notification_date >= transaction_date)
                    AND (disclosure_date IS NULL OR notification_date <= disclosure_date)
                )
            )
        """
        scope = "new_artifact.archive_year = ? AND new_artifact.generation_id = ?"
        latest = "old_generation.promoted_at DESC, old_generation.generation_id DESC"
        self.conn.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE carried_house_rowsets AS
            SELECT accepted.doc_id, accepted.artifact_sha256, held.source,
                   accepted.source_generation, held.has_valid, held.invalid_date_count
            FROM (
                SELECT new_artifact.doc_id, new_artifact.artifact_sha256,
                       old_artifact.generation_id AS source_generation
                {earlier}
                WHERE {scope}
                  AND {terminal_run_exists("old_artifact")}
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY new_artifact.doc_id ORDER BY {latest}
                ) = 1
            ) accepted
            JOIN (
                SELECT doc_id, ingestion_generation, source,
                       BOOL_OR({valid_carry_dates}) AS has_valid,
                       COUNT(*) FILTER (WHERE NOT ({valid_carry_dates})) AS invalid_date_count
                FROM transactions
                WHERE source IN ('house_pdf', 'gemini_ocr')
                GROUP BY doc_id, ingestion_generation, source
            ) held
              ON held.doc_id = accepted.doc_id
             AND held.ingestion_generation = accepted.source_generation
            """,  # nosec B608
            [archive_year, generation_id],
        )
        excluded_broken = self.conn.execute(
            """
            SELECT doc_id, invalid_date_count
            FROM carried_house_rowsets
            WHERE invalid_date_count > 0
            ORDER BY doc_id
            """
        ).fetchall()
        if excluded_broken:
            logger.warning(
                "Excluding %d legacy house row(s) with impossible dates from carry-forward into generation %s: %s",
                sum(int(count) for _, count in excluded_broken),
                generation_id,
                ", ".join(f"{doc_id}({count})" for doc_id, count in excluded_broken[:10]),
            )
        # Rebind unchanged filings' rows in-place to the new generation rather
        # than copying them, so repeated promotions do not duplicate every
        # transaction and ticker_overlay row of the year. Original row ids,
        # created_at timestamps, and overlay applied_at timestamps stay intact.
        self.conn.execute(
            f"""
            UPDATE transactions AS t
            SET ingestion_generation = ?,
                artifact_sha256 = carried.artifact_sha256
            FROM carried_house_rowsets carried
            WHERE carried.has_valid
              AND carried.doc_id = t.doc_id
              AND carried.source = t.source
              AND carried.source_generation = t.ingestion_generation
              AND ({valid_carry_dates})
            """,  # nosec B608
            [generation_id],
        )
        self.conn.execute(
            """
            UPDATE ticker_overlay AS fill
            SET ingestion_generation = ?,
                artifact_sha256 = carried.artifact_sha256
            FROM transactions t
            JOIN carried_house_rowsets carried
              ON carried.doc_id = t.doc_id
             AND carried.source = t.source
             AND carried.artifact_sha256 = t.artifact_sha256
            WHERE carried.has_valid
              AND fill.transaction_id = t.id
              AND t.ingestion_generation = ?
              AND fill.ingestion_generation IS NOT DISTINCT FROM carried.source_generation
            """,
            [generation_id, generation_id],
        )
        # Prune any pre-existing duplicate carried-forward rows for the same
        # unchanged artifact in older generations of this archive year.
        self.conn.execute(
            """
            DELETE FROM ticker_overlay AS fill
            USING carried_house_rowsets carried
            WHERE carried.has_valid
              AND fill.doc_id = carried.doc_id
              AND fill.source = carried.source
              AND fill.artifact_sha256 = carried.artifact_sha256
              AND fill.ingestion_generation IS DISTINCT FROM ?
              AND fill.ingestion_generation IN (
                  SELECT generation_id FROM house_archive_generations
                  WHERE archive_year = ?
              )
            """,
            [generation_id, archive_year],
        )
        self.conn.execute(
            f"""
            DELETE FROM transactions AS t
            USING carried_house_rowsets carried
            WHERE carried.has_valid
              AND t.doc_id = carried.doc_id
              AND t.source = carried.source
              AND t.artifact_sha256 = carried.artifact_sha256
              AND t.ingestion_generation IS DISTINCT FROM ?
              AND ({valid_carry_dates})
              AND t.ingestion_generation IN (
                  SELECT generation_id FROM house_archive_generations
                  WHERE archive_year = ?
              )
            """,  # nosec B608
            [generation_id, archive_year],
        )
        run_columns = """
            INSERT INTO pdf_parse_runs (
                doc_id, year, parser_version, status, engines_attempted,
                raw_row_count, transaction_count, error_message,
                artifact_sha256, ingestion_generation, source
            )
        """
        self.conn.execute(
            f"""
            {run_columns}
            SELECT p.doc_id, p.year, p.parser_version, p.status,
                   p.engines_attempted, p.raw_row_count,
                   (SELECT COUNT(*) FROM transactions t
                    WHERE t.doc_id = p.doc_id AND t.source = p.source
                      AND t.ingestion_generation = ?),
                   p.error_message, p.artifact_sha256, ?, p.source
            FROM pdf_parse_runs p
            JOIN carried_house_rowsets carried
              ON carried.doc_id = p.doc_id
             AND carried.source = p.source
             AND carried.source_generation = p.ingestion_generation
             AND carried.artifact_sha256 = p.artifact_sha256
            WHERE carried.has_valid
              AND p.status = 'success'
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY p.doc_id, p.source
                ORDER BY p.parsed_at DESC NULLS LAST, p.rowid DESC
            ) = 1
            """,  # nosec B608
            [generation_id, generation_id],
        )
        self.conn.execute(
            f"""
            {run_columns}
            SELECT doc_id, year, parser_version, status, engines_attempted,
                   raw_row_count, transaction_count, error_message,
                   artifact_sha256, ?, source
            FROM (
                SELECT p.*
                {earlier}
                JOIN pdf_parse_runs p
                  ON p.doc_id = old_artifact.doc_id
                 AND p.ingestion_generation = old_artifact.generation_id
                 AND p.artifact_sha256 = old_artifact.artifact_sha256
                WHERE {scope}
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY p.doc_id, p.parser_version
                    ORDER BY {latest}, p.parsed_at DESC
                ) = 1
            )
            WHERE status IN ('no_txs', 'invalid', 'zero_rows')
            """,  # nosec B608
            [generation_id, archive_year, generation_id],
        )
        self.conn.execute("DROP TABLE carried_house_rowsets")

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
                deleted_ids = [
                    row[0]
                    for row in self.conn.execute(
                        f"DELETE FROM transactions WHERE {predicate} RETURNING id",
                        params,
                    ).fetchall()
                ]
                if deleted_ids:
                    self.conn.execute(
                        "DELETE FROM ticker_overlay WHERE transaction_id IN (SELECT UNNEST(?))",
                        [deleted_ids],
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

    def get_transactions_for_doc(self, doc_id: str) -> pd.DataFrame:
        return self.transactions.get_for_doc(doc_id)

    def count_transactions_for_docs(self, doc_ids: list[str]) -> dict[str, int]:
        return self.transactions.count_for_docs(doc_ids)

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
        validate_source_refresh_transactions(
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


def open_database(
    data_dir: str | Path, read_only: bool, *, wait_seconds: float = 30.0
) -> Database:
    return Database(
        Path(data_dir) / "congress.duckdb",
        read_only=read_only,
        wait_seconds=wait_seconds,
    )
