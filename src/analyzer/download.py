"""House disclosure download and PDF parse driver."""

import asyncio
import hashlib
import logging
import os
import re
import shutil
import signal
import subprocess  # nosec B404
import threading
import uuid
import zipfile
from dataclasses import dataclass
from datetime import UTC, date, datetime
from io import BytesIO
from pathlib import Path

import aiohttp
import pandas as pd
import requests
import requests_cache

from analyzer.member_names import canonical_member_key, chamber_scoped_member_key
from analyzer.persistence.database import Database
from analyzer.persistence.price_repository import NYSE_HOLIDAYS
from analyzer.exceptions import DataSourceError, ParsingError
from analyzer.settings import Settings
from analyzer.models import DownloadResult, DownloadStatus, FilingType
from analyzer.parsing import (
    consolidate_transactions,
    normalize_house_metadata,
)
from analyzer.parsing.cascade import (
    ParseBudgetExceeded,
    ParserCascadeError,
    is_valid_pdf,
    parse_pdf_worker,
)

logger = logging.getLogger(__name__)
PARSE_VERSION = "v7-deterministic-row-context"


def _row_findings(df: pd.DataFrame) -> tuple[pd.Series, dict[str, set[str]]]:
    """Per row: which consolidated rows break chronology or identity, and why.

    Admission is per row: a row with a finding is left out, its siblings are
    kept. Returns (mask of rows to leave out, findings by document). A batch
    missing a required column has no usable row: the mask covers all of it and
    the document key ``<batch>`` carries the reason.
    """
    if df.empty:
        return pd.Series(False, index=df.index), {}
    required = {"doc_id", "transaction_date", "disclosure_date", "source_row_id"}
    missing = required - set(df.columns)
    if missing:
        return pd.Series(True, index=df.index), {"<batch>": {f"missing columns: {sorted(missing)}"}}

    bad = pd.Series(False, index=df.index)
    findings: dict[str, set[str]] = {}

    def add(mask: pd.Series, reason: str) -> None:
        nonlocal bad
        bad = bad | mask
        for doc_id in df.loc[mask, "doc_id"].astype(str).unique():
            findings.setdefault(doc_id, set()).add(reason)

    tx_date = pd.to_datetime(df["transaction_date"], errors="coerce")
    disclosure = pd.to_datetime(df["disclosure_date"], errors="coerce")
    add(tx_date.isna() | disclosure.isna(), "missing chronology date")
    add(tx_date.notna() & (tx_date < pd.Timestamp(date(2010, 1, 1))), "transaction date before 2010")
    add(tx_date.notna() & disclosure.notna() & (tx_date > disclosure), "transaction after disclosure")
    if "notification_date" in df.columns:
        notification = pd.to_datetime(df["notification_date"], errors="coerce")
        add(df["notification_date"].notna() & notification.isna(),
            "invalid notification date")
        add(notification.notna() & (notification > pd.Timestamp(date(2030, 1, 1))),
            "notification date after 2030")
        add(notification.notna() & tx_date.notna() & (notification < tx_date),
            "notification before transaction")
        add(notification.notna() & disclosure.notna() & (notification > disclosure),
            "notification after disclosure")
    source_row = df["source_row_id"]
    add(
        source_row.isna() | source_row.map(lambda value: not str(value).strip() if pd.notna(value) else True),
        "missing source_row_id",
    )
    return bad, findings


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
        return value.astimezone(UTC).replace(tzinfo=None)
    return value


def _extract_cover_page_name(pdf_path: Path) -> str | None:
    """Best-effort extraction of the cover-page ``Name:`` field from a PTR PDF."""
    if not pdf_path.is_file() or not is_valid_pdf(pdf_path):
        return None
    text = ""
    try:
        completed = subprocess.run(  # nosec B603, B607
            ["pdftotext", "-f", "1", "-l", "1", "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout:
            text = completed.stdout
    except (OSError, subprocess.SubprocessError):
        text = ""
    if not text:
        try:
            import pdfplumber

            with pdfplumber.open(pdf_path) as pdf:
                if pdf.pages:
                    text = pdf.pages[0].extract_text(layout=True) or ""
        except Exception:  # noqa: BLE001 -- cover cross-check is non-blocking
            return None
    for line in text.splitlines():
        match = re.match(r"^\s*Name\s*:\s*(.+?)\s*$", line, re.IGNORECASE)
        if match:
            name = re.split(
                r"\s{2,}(?:Status|State/District|Filing\s+ID)\s*:",
                match.group(1),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()
            if name:
                return name
    return None


def _warn_cover_name_disagreements(pdf_paths: list[Path], member_lookup: dict) -> None:
    """Emit a non-blocking warning when cover-page Name disagrees with metadata."""
    try:
        from analyzer.ocr.common import member_reading_disagrees
    except ImportError:
        return
    for pdf_path in pdf_paths:
        doc_id = pdf_path.stem
        info = member_lookup.get(doc_id)
        if not info:
            continue
        expected_member = f"{info.get('First', '')} {info.get('Last', '')}".strip()
        if not expected_member:
            continue
        cover_name = _extract_cover_page_name(pdf_path)
        if cover_name and member_reading_disagrees(cover_name, expected_member):
            logger.warning(
                "House PTR %s cover-page Name %r disagrees with metadata member %r (non-blocking)",
                doc_id,
                cover_name,
                expected_member,
            )


def prepare_house_parse_batch(
    pdf_transactions: dict[Path, list[dict]],
    member_lookup: dict,
    ingestion_generation: str,
    artifact_hashes: dict[str, str | None],
    first_seen_by_doc: dict[str, datetime] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Prepare each document's admitted rows and its immutable source bindings.

    Returns (admitted rows, findings by document). A row with a finding
    (chronology, identity, a row consolidation discarded) is left out and does
    not block its siblings; ``findings`` lists every reason found, also for
    documents that keep rows. A document with no admitted row stays unresolved.
    """
    _warn_cover_name_disagreements(list(pdf_transactions), member_lookup)
    findings: dict[str, set[str]] = {}
    readable: dict[Path, list[dict]] = {}
    for path, rows in pdf_transactions.items():
        # Consolidation coerces an unreadable notification date to a missing
        # one; the row is left out here, before the evidence is lost.
        keep = [
            row for row in rows
            if row.get("notification_date") is None
            or not pd.isna(pd.to_datetime(row["notification_date"], errors="coerce"))
        ]
        if len(keep) < len(rows):
            findings.setdefault(path.stem, set()).add("invalid notification date")
        readable[path] = keep
    df = consolidate_transactions(readable, member_lookup)
    bad, found = _row_findings(df)
    for doc_id, reasons in found.items():
        findings.setdefault(doc_id, set()).update(reasons)
    batch_failure = findings.pop("<batch>", None)
    if batch_failure:
        findings = {path.stem: set(batch_failure) for path in pdf_transactions}
    counts = df["doc_id"].astype(str).value_counts().to_dict() if not df.empty else {}
    df = df.loc[~bad].copy()
    for path, rows in readable.items():
        if counts.get(path.stem, 0) < len(rows):
            findings.setdefault(path.stem, set()).add("rows lost during consolidation")
    if not df.empty:
        df["chamber"] = "house"
        df["member_key"] = df["member"].map(
            lambda value: canonical_member_key(str(value))
            if pd.notna(value) and str(value).strip()
            else None
        )
        df["chamber_member_key"] = df["member"].map(
            lambda value: chamber_scoped_member_key(str(value), "house")
            if pd.notna(value) and str(value).strip()
            else None
        )
        tx_dates = pd.to_datetime(df["transaction_date"], errors="coerce").dropna()
        if not tx_dates.empty:
            normalized_dates = tx_dates.dt.normalize()
            holidays = NYSE_HOLIDAYS.holidays(
                start=normalized_dates.min(),
                end=normalized_dates.max(),
            )
            non_session = (normalized_dates.dt.dayofweek >= 5) | normalized_dates.isin(holidays)
            if non_session.any():
                non_session_docs = sorted(
                    df.loc[normalized_dates.index[non_session], "doc_id"].astype(str).unique()
                )
                logger.warning(
                    "House parse batch has %d row(s) with weekend or NYSE-holiday transaction_date (non-blocking): %s",
                    int(non_session.sum()),
                    ", ".join(non_session_docs[:10]),
                )
        df["ingestion_generation"] = ingestion_generation
        df["source_record_id"] = df["doc_id"].astype(str)
        df["official_filing_date"] = df["disclosure_date"]
        df["artifact_sha256"] = df["doc_id"].astype(str).map(artifact_hashes)
        if first_seen_by_doc is not None:
            normalized_first_seen = {
                str(doc_id): _normalize_utc_naive(ts)
                for doc_id, ts in first_seen_by_doc.items()
            }
            seen = [
                normalized_first_seen.get(doc_id)
                for doc_id in df["doc_id"].astype(str)
            ]
            df["available_date"] = [
                ts.date() if ts is not None else None for ts in seen
            ]
            df["acceptance_datetime"] = seen
        else:
            df["available_date"] = None
            df["acceptance_datetime"] = None
        if "asset_description" in df.columns:
            df["raw_asset_description"] = df["asset_description"]
    return df, {doc_id: sorted(reasons) for doc_id, reasons in findings.items()}


@dataclass(frozen=True, slots=True)
class HouseFetchSummary:
    archive_year: int
    metadata_count: int
    ptr_count: int
    valid_pdf_count: int
    downloaded_count: int
    skipped_count: int
    orphan_pdf_count: int
    removed_doc_count: int = 0
    quarantined_pdf_count: int = 0
    generation_id: str | None = None
    generation_status: str = "incomplete"


@dataclass(frozen=True, slots=True)
class HousePdfAcquisition:
    doc_id: str
    status: DownloadStatus
    status_code: int = 0
    error_message: str = ""
    artifact_sha256: str | None = None
    etag: str | None = None
    last_modified: str | None = None
    content_length: int | None = None
    acquired_at_utc: datetime | None = None


# ── HouseTransactionSource: House disclosure download + parse driver ──


class HouseTransactionSource:
    def __init__(
        self, settings: Settings, read_only: bool = False, db: Database | None = None
    ):
        self.settings = settings
        self.data_dir = Path(settings.data.data_dir)
        self.metadata_url_template = settings.sources.house_metadata_url
        self.pdf_url_template = settings.sources.house_pdf_url
        self.parallel_workers = settings.data.get_workers()
        self.session = requests_cache.CachedSession(
            cache_name=str(self.data_dir / "http_cache"),
            backend="sqlite",
            expire_after=3600,
        )
        self._owns_db = db is None
        self.db = (
            db
            if db is not None
            else Database(self.data_dir / "congress.duckdb", read_only=read_only)
        )

    def close(self) -> None:
        self.session.close()
        if self._owns_db:
            self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def fetch_metadata(self, archive_year: int, refresh: bool = False) -> pd.DataFrame:
        if not refresh and self.db.metadata_exists(archive_year):
            logger.info("Loading cached metadata for archive %d", archive_year)
            return self.db.get_metadata(archive_year)

        metadata_url = self.metadata_url_template.format(year=archive_year)
        try:
            return self._download_and_upsert_metadata(
                archive_year,
                metadata_url,
                replace=refresh,
                bypass_cache=refresh,
            )
        except requests.RequestException as e:
            raise DataSourceError(
                f"Failed to fetch metadata archive {archive_year}: {e}"
            ) from e
        except (DataSourceError, ParsingError):
            raise
        except Exception as e:
            raise DataSourceError(
                f"Failed to fetch metadata archive {archive_year}: {e}"
            ) from e

    def _acquire_metadata_archive(
        self,
        archive_year: int,
        *,
        bypass_cache: bool,
    ) -> tuple[pd.DataFrame, dict]:
        metadata_url = self.metadata_url_template.format(year=archive_year)
        logger.info(
            "Downloading metadata archive %d from House disclosures", archive_year
        )
        if bypass_cache:
            with self.session.cache_disabled():
                response = self.session.get(metadata_url, timeout=30)
        else:
            response = self.session.get(metadata_url, timeout=30)
        if response.status_code != 200:
            raise DataSourceError(
                f"Failed to fetch metadata archive {archive_year}, "
                f"status: {response.status_code}"
            )

        content = read_first_text_from_zip(response.content, archive_year)
        df = normalize_house_metadata(content)
        if "FilingType" not in df.columns:
            raise ParsingError("Missing required metadata column: FilingType")
        df["fetched_at"] = datetime.now(UTC).replace(tzinfo=None)
        df["archive_year"] = archive_year
        df = df.rename(
            columns={
                "DocID": "doc_id",
                "First": "first_name",
                "Last": "last_name",
                "FilingDate": "filing_date",
                "FilingType": "filing_type",
            }
        )
        headers = getattr(response, "headers", {})
        provenance = {
            "metadata_sha256": hashlib.sha256(response.content).hexdigest(),
            "metadata_http_status": response.status_code,
            "metadata_etag": headers.get("ETag"),
            "metadata_last_modified": headers.get("Last-Modified"),
        }
        return df, provenance

    def _download_and_upsert_metadata(
        self,
        archive_year: int,
        metadata_url: str,
        *,
        replace: bool = False,
        bypass_cache: bool = False,
    ) -> pd.DataFrame:
        del metadata_url  # URL is derived from authoritative archive settings.
        df, _ = self._acquire_metadata_archive(
            archive_year, bypass_cache=bypass_cache
        )
        if replace:
            self.db.replace_metadata(archive_year, df)
        else:
            self.db.upsert_metadata(df)
        logger.info(
            "Cached metadata archive %d: %d records", archive_year, len(df)
        )
        return self.db.get_metadata(archive_year)

    async def _download_pdf_async(self, session, doc_id, pdf_path, url):
        existing_sha = validated_pdf_sha256(pdf_path)
        if existing_sha:
            return HousePdfAcquisition(
                doc_id=str(doc_id),
                status=DownloadStatus.SKIPPED,
                artifact_sha256=existing_sha,
                content_length=pdf_path.stat().st_size,
            )

        tmp_path = pdf_path.with_suffix(".pdf.tmp")
        try:
            async with session.get(
                url, timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                if response.status != 200:
                    return HousePdfAcquisition(
                        doc_id=str(doc_id),
                        status=DownloadStatus.FAILED,
                        status_code=response.status,
                        error_message=f"HTTP {response.status}",
                    )
                content = await response.read()
                if not _valid_pdf_bytes(content):
                    return HousePdfAcquisition(
                        doc_id=str(doc_id),
                        status=DownloadStatus.FAILED,
                        status_code=response.status,
                        error_message="invalid or truncated PDF artifact",
                    )
                with open(tmp_path, "wb") as artifact:
                    artifact.write(content)
                os.replace(tmp_path, pdf_path)
                return HousePdfAcquisition(
                    doc_id=str(doc_id),
                    status=DownloadStatus.SUCCESS,
                    status_code=response.status,
                    artifact_sha256=hashlib.sha256(content).hexdigest(),
                    etag=response.headers.get("ETag"),
                    last_modified=response.headers.get("Last-Modified"),
                    content_length=len(content),
                    acquired_at_utc=datetime.now(UTC).replace(tzinfo=None),
                )
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as exc:
            return HousePdfAcquisition(
                doc_id=str(doc_id),
                status=DownloadStatus.ERROR,
                error_message=str(exc),
            )
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Unable to remove temporary PDF %s", tmp_path)

    def _archive_unchanged(
        self,
        archive_year: int,
        metadata_df: pd.DataFrame,
        doc_ids: list[str],
        orphan_ids: list[str],
        expected_hashes: dict[str, str],
        stage_pdf_dir: Path,
    ) -> bool:
        """True when nothing about the archive changed since last promote.

        Re-promoting an identical archive rewrites every metadata row for no
        reason; on multi-year refresh runs that churn trips a DuckDB index
        maintenance failure. Skip the promote when the authoritative doc set
        matches the stored PTR scope, all semantic metadata is unchanged, no
        PDFs were orphaned, and every staged PDF is byte-identical to the
        recorded canonical artifact. Compares semantic rows rather than the
        upstream metadata SHA: the Clerk re-serves byte-different metadata for
        semantically identical archives.
        """
        if orphan_ids:
            return False
        try:
            stored = self.db.get_metadata(archive_year)
            incoming_ptrs = metadata_df.loc[
                metadata_df["filing_type"] == FilingType.PTR.value
            ]
            stored_ptrs = stored.loc[stored["FilingType"] == FilingType.PTR.value]
            if (
                incoming_ptrs["doc_id"].astype(str).duplicated().any()
                or stored_ptrs["DocID"].astype(str).duplicated().any()
            ):
                return False
            if set(incoming_ptrs["doc_id"].astype(str)) != set(doc_ids):
                return False
            if set(stored_ptrs["DocID"].astype(str)) != set(doc_ids):
                return False

            def semantic_rows(frame, columns):
                rows = {}
                for row in frame[columns].itertuples(index=False, name=None):
                    doc_id, first_name, last_name, filing_date, filing_type = row

                    def value(item):
                        if pd.isna(item) or (
                            isinstance(item, str) and not item.strip()
                        ):
                            return None
                        return str(item)

                    rows[str(doc_id)] = (
                        value(first_name),
                        value(last_name),
                        None
                        if pd.isna(filing_date)
                        else pd.Timestamp(filing_date).date(),
                        value(filing_type),
                    )
                return rows

            incoming = semantic_rows(
                metadata_df,
                ["doc_id", "first_name", "last_name", "filing_date", "filing_type"],
            )
            previous = semantic_rows(
                stored,
                ["DocID", "First", "Last", "FilingDate", "FilingType"],
            )
            if incoming != previous:
                return False

            for doc_id in doc_ids:
                recorded = expected_hashes.get(doc_id)
                if not recorded:
                    return False
                staged = stage_pdf_dir / f"{doc_id}.pdf"
                canonical = self.data_dir / str(archive_year) / "pdfs" / f"{doc_id}.pdf"
                if (
                    validated_pdf_sha256(staged) != recorded
                    or validated_pdf_sha256(canonical) != recorded
                ):
                    return False
            return True
        except Exception:  # noqa: BLE001 -- uncertainty must promote, not skip
            return False

    async def _fetch_and_cache_pdfs_async(
        self,
        archive_year: int,
        *,
        refresh_metadata: bool | None = None,
    ) -> HouseFetchSummary:
        if refresh_metadata is None:
            refresh_metadata = archive_year == date.today().year
        authoritative = refresh_metadata or not self.db.metadata_exists(archive_year)
        if authoritative:
            metadata_df, metadata_provenance = self._acquire_metadata_archive(
                archive_year, bypass_cache=True
            )
        else:
            metadata = self.db.get_metadata(archive_year)
            metadata_df = metadata.rename(
                columns={
                    "DocID": "doc_id",
                    "First": "first_name",
                    "Last": "last_name",
                    "FilingDate": "filing_date",
                    "FilingType": "filing_type",
                    "ArchiveYear": "archive_year",
                }
            )
            metadata_df["fetched_at"] = datetime.now(UTC).replace(tzinfo=None)
            serialized = metadata_df.sort_values("doc_id").to_csv(index=False).encode()
            metadata_provenance = {
                "metadata_sha256": hashlib.sha256(serialized).hexdigest(),
                "metadata_http_status": None,
                "metadata_etag": None,
                "metadata_last_modified": None,
            }

        ptrs = metadata_df[metadata_df["filing_type"] == FilingType.PTR.value]
        doc_ids = ptrs["doc_id"].astype(str).tolist()
        official_doc_ids = set(doc_ids)
        generation_id = (
            datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
            + "-"
            + uuid.uuid4().hex[:12]
        )
        archive_dir = self.data_dir / str(archive_year)
        canonical_pdf_dir = archive_dir / "pdfs"
        stage_root = (
            self.data_dir
            / ".staging"
            / "house"
            / str(archive_year)
            / generation_id
        )
        stage_pdf_dir = stage_root / "pdfs"
        stage_pdf_dir.mkdir(parents=True, exist_ok=False)
        expected_hashes = self.db.get_house_artifact_hashes(archive_year)

        logger.info(
            "Staging %d PTR filings for archive %d (authoritative=%s)",
            len(doc_ids),
            archive_year,
            authoritative,
        )
        results: list[HousePdfAcquisition] = []
        downloads: list[tuple[str, Path, str]] = []
        for doc_id in doc_ids:
            staged_path = stage_pdf_dir / f"{doc_id}.pdf"
            canonical_path = canonical_pdf_dir / f"{doc_id}.pdf"
            canonical_sha = validated_pdf_sha256(canonical_path)
            if (
                not authoritative
                and canonical_sha
                and expected_hashes.get(doc_id) == canonical_sha
            ):
                shutil.copy2(canonical_path, staged_path)
                results.append(
                    HousePdfAcquisition(
                        doc_id=doc_id,
                        status=DownloadStatus.SKIPPED,
                        artifact_sha256=canonical_sha,
                        content_length=staged_path.stat().st_size,
                    )
                )
                continue
            downloads.append(
                (
                    doc_id,
                    staged_path,
                    self.pdf_url_template.format(
                        year=archive_year, doc_id=doc_id
                    ),
                )
            )

        try:
            connector = aiohttp.TCPConnector(limit=10)
            async with aiohttp.ClientSession(connector=connector) as session:
                async with asyncio.TaskGroup() as task_group:
                    tasks = [
                        task_group.create_task(
                            self._download_pdf_async(session, doc_id, path, url)
                        )
                        for doc_id, path, url in downloads
                    ]
                results.extend(task.result() for task in tasks)

            result_by_id = {result.doc_id: result for result in results}
            missing_doc_ids = sorted(
                doc_id
                for doc_id in doc_ids
                if not validated_pdf_sha256(
                    stage_pdf_dir / f"{doc_id}.pdf"
                )
            )
            if missing_doc_ids:
                details = []
                for doc_id in missing_doc_ids:
                    failure = result_by_id.get(doc_id)
                    reason = (
                        failure.error_message
                        if failure and failure.error_message
                        else "missing staged artifact"
                    )
                    details.append(f"{doc_id} ({reason})")
                raise DataSourceError(
                    f"Incomplete House archive {archive_year}: "
                    f"{len(doc_ids) - len(missing_doc_ids)}/{len(doc_ids)} "
                    f"valid PTR PDFs; missing {len(missing_doc_ids)}: "
                    + ", ".join(details)
                )

            old_pdf_ids = (
                {path.stem for path in canonical_pdf_dir.glob("*.pdf")}
                if canonical_pdf_dir.exists()
                else set()
            )
            orphan_ids = sorted(old_pdf_ids - official_doc_ids)
            if self._archive_unchanged(
                archive_year,
                metadata_df,
                doc_ids,
                orphan_ids,
                expected_hashes,
                stage_pdf_dir,
            ):
                logger.info(
                    "House archive %d unchanged "
                    "(metadata=%d PTR=%d); skipping promote",
                    archive_year,
                    len(metadata_df),
                    len(doc_ids),
                )
                shutil.rmtree(stage_root, ignore_errors=True)
                return HouseFetchSummary(
                    archive_year=archive_year,
                    metadata_count=len(metadata_df),
                    ptr_count=len(doc_ids),
                    valid_pdf_count=len(doc_ids),
                    downloaded_count=sum(
                        result.status == DownloadStatus.SUCCESS
                        for result in results
                    ),
                    skipped_count=sum(
                        result.status == DownloadStatus.SKIPPED
                        for result in results
                    ),
                    orphan_pdf_count=0,
                    generation_id=None,
                    generation_status="unchanged",
                )
            backup_pdf_dir = stage_root / "previous-pdfs"
            quarantine_dir = archive_dir / "quarantine" / generation_id
            moved_orphans: list[tuple[Path, Path]] = []
            old_generation_moved = False
            new_generation_promoted = False
            try:
                archive_dir.mkdir(parents=True, exist_ok=True)
                if canonical_pdf_dir.exists():
                    os.replace(canonical_pdf_dir, backup_pdf_dir)
                    old_generation_moved = True
                os.replace(stage_pdf_dir, canonical_pdf_dir)
                new_generation_promoted = True
                quarantine_dir.mkdir(parents=True, exist_ok=False)
                quarantined_artifacts = []
                for doc_id in orphan_ids:
                    old_path = backup_pdf_dir / f"{doc_id}.pdf"
                    quarantine_path = quarantine_dir / old_path.name
                    if old_path.exists():
                        os.replace(old_path, quarantine_path)
                        moved_orphans.append((quarantine_path, old_path))
                    quarantined_artifacts.append(
                        {
                            "doc_id": doc_id,
                            "artifact_sha256": (
                                _sha256_file(quarantine_path)
                                if quarantine_path.exists()
                                else None
                            ),
                            "quarantine_path": str(quarantine_path),
                        }
                    )
                artifacts = []
                for doc_id in doc_ids:
                    result = result_by_id[doc_id]
                    canonical_path = canonical_pdf_dir / f"{doc_id}.pdf"
                    artifacts.append(
                        {
                            "doc_id": doc_id,
                            "artifact_sha256": validated_pdf_sha256(
                                canonical_path
                            ),
                            "http_status": getattr(result, "status_code", None) or None,
                            "etag": getattr(result, "etag", None),
                            "last_modified": getattr(result, "last_modified", None),
                            "content_length": canonical_path.stat().st_size,
                            "acquired_at": getattr(result, "acquired_at_utc", None),
                        }
                    )
                removed_counts = self.db.promote_house_archive(
                    archive_year=archive_year,
                    metadata_df=metadata_df,
                    generation_id=generation_id,
                    artifacts=artifacts,
                    quarantined_artifacts=quarantined_artifacts,
                    **metadata_provenance,
                )
            except Exception:
                for quarantine_path, old_path in reversed(moved_orphans):
                    if quarantine_path.exists():
                        os.replace(quarantine_path, old_path)
                if new_generation_promoted and canonical_pdf_dir.exists():
                    os.replace(canonical_pdf_dir, stage_pdf_dir)
                if old_generation_moved and backup_pdf_dir.exists():
                    os.replace(backup_pdf_dir, canonical_pdf_dir)
                shutil.rmtree(quarantine_dir, ignore_errors=True)
                raise

            shutil.rmtree(backup_pdf_dir, ignore_errors=True)
            shutil.rmtree(stage_root, ignore_errors=True)
        except Exception:
            shutil.rmtree(stage_root, ignore_errors=True)
            raise

        self._log_download_summary(results)
        summary = HouseFetchSummary(
            archive_year=archive_year,
            metadata_count=len(metadata_df),
            ptr_count=len(doc_ids),
            valid_pdf_count=len(doc_ids),
            downloaded_count=sum(
                result.status == DownloadStatus.SUCCESS for result in results
            ),
            skipped_count=sum(
                result.status == DownloadStatus.SKIPPED for result in results
            ),
            orphan_pdf_count=len(orphan_ids),
            removed_doc_count=len(removed_counts),
            quarantined_pdf_count=len(moved_orphans),
            generation_id=generation_id,
            generation_status="incomplete",
        )
        logger.info(
            "House archive %d promoted: metadata=%d PTR=%d valid=%d "
            "downloaded=%d skipped=%d removed=%d quarantined=%d",
            summary.archive_year,
            summary.metadata_count,
            summary.ptr_count,
            summary.valid_pdf_count,
            summary.downloaded_count,
            summary.skipped_count,
            summary.removed_doc_count,
            summary.quarantined_pdf_count,
        )
        return summary

    def _log_download_summary(self, results: list[DownloadResult]) -> None:
        downloaded = sum(1 for r in results if r.status == DownloadStatus.SUCCESS)
        skipped = sum(1 for r in results if r.status == DownloadStatus.SKIPPED)
        failed = sum(
            1
            for r in results
            if r.status in (DownloadStatus.FAILED, DownloadStatus.ERROR)
        )
        logger.info(
            f"PDF download complete: {downloaded} downloaded, {skipped} skipped, {failed} failed"
        )

    def fetch_and_cache_pdfs(
        self,
        archive_year: int,
        *,
        refresh_metadata: bool | None = None,
    ) -> HouseFetchSummary:
        return asyncio.run(
            self._fetch_and_cache_pdfs_async(
                archive_year,
                refresh_metadata=refresh_metadata,
            )
        )

    def parse_cached_pdfs(self, year: int, *, force: bool = False) -> None:
        """Local-only route into the shared durable owner, never a second pool."""
        from analyzer.ocr.coordinator import run_pipeline

        run_pipeline(self.data_dir, [year], local_workers=self.parallel_workers,
                     refresh_recipe=force, database=self.db)

    def _save_parse_results(
        self,
        year: int,
        results: list,
        member_lookup: dict,
        ingestion_generation: str,
        *,
        recipe: str = PARSE_VERSION,
        receipt: dict | None = None,
    ) -> None:
        pdf_transactions: dict = {}
        parse_attempts: list[tuple[str, list[str]]] = []
        raw_transaction_counts: dict[str, int] = {}
        for pdf_path, transactions, engines_attempted in results:
            doc_id = pdf_path.stem
            pdf_transactions[pdf_path] = transactions
            raw_transaction_counts[doc_id] = len(transactions)
            parse_attempts.append((doc_id, engines_attempted))

        artifact_hashes = {
            path.stem: validated_pdf_sha256(path) for path in pdf_transactions
        }
        first_seen_by_doc = self.db.get_house_first_seen_utc(list(artifact_hashes))
        fallback_now = datetime.now(UTC).replace(tzinfo=None)
        for doc_id in artifact_hashes:
            if first_seen_by_doc.get(doc_id) is None:
                first_seen_by_doc[doc_id] = fallback_now
        df, findings = prepare_house_parse_batch(
            pdf_transactions,
            member_lookup,
            ingestion_generation,
            artifact_hashes,
            first_seen_by_doc=first_seen_by_doc,
        )
        transaction_counts = (
            df["doc_id"].astype(str).value_counts().to_dict() if not df.empty else {}
        )
        # Findings leave their rows out; only a document left with no row is invalid.
        invalid_docs = {
            doc_id: reasons for doc_id, reasons in findings.items()
            if not transaction_counts.get(doc_id, 0)
        }
        parse_runs = [
            dict(
                doc_id=doc_id,
                year=year,
                parser_version=recipe,
                status=(
                    "error"
                    if doc_id in invalid_docs
                    else "success"
                    if transaction_counts.get(doc_id, 0)
                    else "zero_rows"
                ),
                engines_attempted=",".join(engines_attempted),
                raw_row_count=raw_transaction_counts.get(doc_id, 0),
                # Database.replace_transactions_for_docs overwrites this with
                # the actual persisted count inside the replacement transaction.
                transaction_count=0,
                error_message=(
                    "; ".join(invalid_docs[doc_id]) if doc_id in invalid_docs else None
                ),
                artifact_sha256=artifact_hashes.get(doc_id),
                ingestion_generation=ingestion_generation,
            )
            for doc_id, engines_attempted in parse_attempts
        ]

        zero_row_doc_ids = [
            doc_id
            for doc_id, _ in parse_attempts
            if transaction_counts.get(doc_id, 0) == 0
        ]
        stale_docs = self.db.count_transactions_for_docs(zero_row_doc_ids)
        if stale_docs:
            doc_ids = list(stale_docs)[:10]
            logger.warning(
                "%d docs parsed to zero rows but retain %d existing DB rows (stale?): %s",
                len(stale_docs),
                sum(stale_docs.values()),
                ", ".join(doc_ids),
            )

        if not df.empty:
            df = preserve_existing_fields(df, self.db)

        if receipt is not None:
            import inspect
            import json

            normalization_code = "\n".join(inspect.getsource(fn) for fn in (
                prepare_house_parse_batch, _row_findings,
                consolidate_transactions, preserve_existing_fields,
            ))
            # The immutable bundle keeps raw rows. The atomic receipt records
            # the actual consolidation projection and its separate recipe.
            receipt = dict(receipt, detail=json.dumps({
                "normalization_recipe": "house-local-consolidation-v1:" + hashlib.sha256(normalization_code.encode()).hexdigest(),
                "raw_row_counts": raw_transaction_counts,
                "normalized_rows": json.loads(df.to_json(orient="records", date_format="iso")),
                "findings": findings,
            }, sort_keys=True))

        attempted_doc_ids = [doc_id for doc_id, _ in parse_attempts]
        persisted = self.db.replace_transactions_for_docs(
            df,
            source="house_pdf",
            attempted_doc_ids=attempted_doc_ids,
            ingestion_generation=ingestion_generation,
            replacement_doc_ids=(
                df["doc_id"].astype(str).unique().tolist()
                if not df.empty
                else []
            ),
            parse_runs=parse_runs,
            receipt=(dict(receipt, state="needs_review")
                     if receipt is not None and invalid_docs else receipt),
            include_global_counts=receipt is None,
        )
        logger.info(
            "Persisted %d transactions across %d parsed PDFs "
            "(%d zero-row results; canonical=%s raw=%s database rows)",
            sum(persisted.by_doc_total.values()),
            len(parse_attempts),
            len(zero_row_doc_ids),
            persisted.total_current_rows,
            persisted.total_raw_rows,
        )
        logger.debug("Persisted rows by doc/source: %s", persisted.by_doc_source)


# ── Helpers ──


PARSE_FAILURE_PREFIX = "__parse_failed__:"
_PARSE_DOC_BUDGET_SECONDS = 300


class ParseFailureDetail(str):
    """A failure sentinel that carries its caught exception type in memory."""

    __slots__ = ("origin",)

    def __new__(cls, detail: str, origin: str | None):
        entry = super().__new__(cls, detail)
        entry.origin = origin
        return entry


def parse_failure_origin(engines_attempted: list[str]) -> str | None:
    """Return the cause type carried by the first tolerant-worker sentinel."""
    for engine in engines_attempted:
        if isinstance(engine, ParseFailureDetail):
            return engine.origin
    return None


def _skip_stems_from_env(raw: str | None) -> frozenset[str]:
    """Parse a comma-separated PTR_SKIP_DOCS value into doc-id stems."""
    return frozenset(
        stem.strip() for stem in (raw or "").split(",") if stem.strip()
    )


def tolerant_parse_pdf_worker(
    pdf_path: Path,
    parse_worker=None,
    *,
    budget_seconds: float | None = None,
):
    """Run the accepted cascade; convert per-PDF failures into sentinel results
    so one bad document cannot discard the whole year's batch.

    The cascade itself appends transient ``error:<engine>`` entries inside
    successful results, so whole-doc failures must use a dedicated prefix that
    never collides with those.

    In the process MAIN thread (where pool workers land under spawn), the
    cascade call is additionally bounded by a SIGALRM wall-clock budget so a
    wedged engine cannot stall one document forever. Where SIGALRM is
    unavailable (non-main thread, platforms without setitimer) the parse runs
    unguarded.
    """
    if pdf_path.stem in _skip_stems_from_env(os.environ.get("PTR_SKIP_DOCS")):
        return pdf_path, [], [f"{PARSE_FAILURE_PREFIX}skipped via PTR_SKIP_DOCS"]

    worker = parse_pdf_worker if parse_worker is None else parse_worker
    if budget_seconds is None:
        budget_seconds = _PARSE_DOC_BUDGET_SECONDS
    use_watchdog = (
        threading.current_thread() is threading.main_thread()
        and hasattr(signal, "setitimer")
    )
    prior_handler = None
    try:
        if use_watchdog:
            prior_handler = signal.getsignal(signal.SIGALRM)

            def _raise_budget_exceeded(_signum, _frame):
                raise ParseBudgetExceeded(f"parse budget {budget_seconds}s exceeded")

            signal.signal(signal.SIGALRM, _raise_budget_exceeded)
            signal.setitimer(signal.ITIMER_REAL, budget_seconds)
        try:
            return worker(pdf_path)
        except ParseBudgetExceeded:
            detail = f"parse budget {budget_seconds}s exceeded"
            return pdf_path, [], [
                ParseFailureDetail(
                    f"{PARSE_FAILURE_PREFIX}{detail}", "ParseBudgetExceeded"
                )
            ]
        except ParserCascadeError as exc:
            return pdf_path, [], [
                ParseFailureDetail(
                    f"{PARSE_FAILURE_PREFIX}{exc}", type(exc).__name__
                )
            ]
        except Exception as exc:  # noqa: BLE001 -- per-PDF quarantine boundary
            return pdf_path, [], [
                ParseFailureDetail(
                    f"{PARSE_FAILURE_PREFIX}{type(exc).__name__}:{exc}",
                    type(exc).__name__,
                )
            ]
    finally:
        if use_watchdog:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(
                signal.SIGALRM,
                prior_handler if prior_handler is not None else signal.SIG_DFL,
            )


def engine_error_detail(engines_attempted: list[str]) -> str | None:
    """Return the quarantine detail when a tolerant worker reported failure."""
    for engine in engines_attempted:
        if engine.startswith(PARSE_FAILURE_PREFIX):
            return engine[len(PARSE_FAILURE_PREFIX) :]
    return None


def _valid_pdf_bytes(content: bytes) -> bool:
    return content.startswith(b"%PDF-") and b"%%EOF" in content[-2048:]


def validated_pdf_sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        content = path.read_bytes()
    except OSError:
        return None
    if not _valid_pdf_bytes(content):
        return None
    return hashlib.sha256(content).hexdigest()


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as artifact:
        return hashlib.file_digest(artifact, "sha256").hexdigest()


def _is_blank(value) -> bool:
    """True when a field carries no usable value (None / NaN / empty string)."""
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _identity_key(member, transaction_date, transaction_type):
    """Normalize the identity tuple so NaN/None match each other on lookup.

    Date-like values (``datetime.date``, ``datetime.datetime``,
    ``pandas.Timestamp``) are coerced to a plain ``date`` so the key built from a
    freshly consolidated ``df`` matches one built from DB rows — DuckDB returns
    DATE columns as ``pd.Timestamp``, while parsed rows use ``datetime.date``.
    """

    def _norm(v):
        if v is None:
            return None
        if isinstance(v, float) and pd.isna(v):
            return None
        if isinstance(v, str) and v.strip() == "":
            return None
        if not isinstance(v, str) and hasattr(v, "date"):
            try:
                return v.date()
            except Exception:
                return v
        return v

    return (_norm(member), _norm(transaction_date), _norm(transaction_type))


def preserve_existing_fields(df: pd.DataFrame, db) -> pd.DataFrame:
    """Carry forward previously-resolved fields so re-parsing MERGEs, not clobbers.

    Re-parsing deletes and re-inserts a document's transactions. If the fresh
    parse yields a null/empty ``ticker`` (or ``amount_raw``) for a transaction
    that a previous parse had correctly resolved, the good data would be
    overwritten with NULL. This merges the previously-resolved values back into
    ``df``, matched per document by source row, asset, owner, and transaction
    identity. Missing source-row identity cannot authorize carry-forward.

    Behaviour:
    * new ticker null/empty/blank     -> keep existing ticker if present
    * new ticker present and valid    -> keep new (never downgrade)
    * new amount_raw null/empty       -> keep existing amount_raw if present
    * multiple existing rows for identity -> value carried only when all
      existing rows for that identity agree on a single non-blank value;
      disagreement (or no non-blank value) leaves the field blank (safe, never
      guess)
    * doc has no existing rows         -> no-op
    """
    if df.empty:
        return df
    df = df.copy()

    for doc_id in df["doc_id"].unique():
        existing = db.get_transactions_for_doc(doc_id)
        if existing is None or existing.empty:
            continue

        lookup: dict[tuple, dict] = {}
        for _, er in existing.iterrows():
            if _is_blank(er.get("source_row_id")):
                continue
            key = _identity_key(
                er.get("member"), er.get("transaction_date"), er.get("transaction_type")
            ) + tuple(
                None if _is_blank(er.get(c)) else er.get(c)
                for c in ("source_row_id", "asset_description", "owner_code")
            )
            slot = lookup.setdefault(key, {"tickers": set(), "amounts": set()})
            if not _is_blank(er.get("ticker")):
                slot["tickers"].add(er["ticker"])
            if not _is_blank(er.get("amount_raw")):
                slot["amounts"].add(er["amount_raw"])

        for idx in df.index[df["doc_id"] == doc_id]:
            row = df.loc[idx]
            if _is_blank(row.get("source_row_id")):
                continue
            key = _identity_key(
                df.at[idx, "member"],
                df.at[idx, "transaction_date"],
                df.at[idx, "transaction_type"],
            ) + tuple(
                None if _is_blank(row.get(c)) else row.get(c)
                for c in ("source_row_id", "asset_description", "owner_code")
            )
            slot = lookup.get(key)
            if slot is None:
                continue
            if _is_blank(df.at[idx, "ticker"]) and len(slot["tickers"]) == 1:
                df.at[idx, "ticker"] = next(iter(slot["tickers"]))
            if _is_blank(df.at[idx, "amount_raw"]) and len(slot["amounts"]) == 1:
                df.at[idx, "amount_raw"] = next(iter(slot["amounts"]))

    return df


def read_first_text_from_zip(zip_bytes: bytes, year: int) -> str:
    """Open the metadata ZIP and return its unambiguous metadata text member."""
    with zipfile.ZipFile(BytesIO(zip_bytes)) as z:
        text_files = [
            f
            for f in z.namelist()
            if f.lower().endswith(".txt") and not f.endswith("/")
        ]
        if not text_files:
            raise ParsingError(f"No text files found in metadata ZIP for {year}")
        decoded: dict[str, str] = {}
        for name in text_files:
            with z.open(name) as f:
                raw = f.read()
            try:
                decoded[name] = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                # Historical names can contain Windows-1252 punctuation. This
                # fallback preserves every byte instead of silently dropping it.
                logger.warning("Metadata text file %s is Windows-1252, not UTF-8", name)
                decoded[name] = raw.decode("cp1252")

        required = {"DocID", "First", "Last", "FilingDate"}
        candidates = []
        for name, content in decoded.items():
            lines = content.splitlines()
            if not lines:
                continue
            header = {c.strip().lstrip("\ufeff") for c in lines[0].split("\t")}
            if required.issubset(header):
                candidates.append(name)
        if not candidates:
            raise ParsingError(f"No House metadata table found in ZIP for {year}")
        preferred = [name for name in candidates if str(year) in Path(name).stem]
        if len(preferred) == 1:
            return decoded[preferred[0]]
        if len(candidates) != 1:
            raise ParsingError(
                f"Ambiguous metadata ZIP for {year}: {', '.join(candidates[:10])}"
            )
        return decoded[candidates[0]]


def filter_existing_pdfs(
    ptrs: pd.DataFrame, pdf_dir: Path
) -> tuple[list[Path], pd.DataFrame]:
    """Return (existing PDF paths, the subset of `ptrs` whose PDFs are on disk)."""
    doc_ids = ptrs["DocID"].values
    all_pdf_paths = [pdf_dir / f"{doc_id}.pdf" for doc_id in doc_ids]
    exists_mask = [is_valid_pdf(p) for p in all_pdf_paths]
    pdf_paths = [p for p, e in zip(all_pdf_paths, exists_mask) if e]
    existing_docs = ptrs[exists_mask]
    return pdf_paths, existing_docs


def build_member_lookup(existing_docs: pd.DataFrame) -> dict:
    """Map doc_id -> {First, Last, FilingDate} for downstream transaction join."""
    identity_columns = ["DocID", "First", "Last", "FilingDate"]
    distinct = existing_docs[identity_columns].drop_duplicates()
    duplicate_ids = (
        distinct.loc[distinct["DocID"].astype(str).duplicated(keep=False), "DocID"]
        .astype(str)
        .unique()
    )
    if len(duplicate_ids):
        raise ParsingError(
            "Duplicate metadata DocID(s) would make member attribution ambiguous: "
            + ", ".join(duplicate_ids[:10])
        )
    existing_docs = distinct.drop_duplicates(subset=["DocID"])
    return dict(
        zip(
            existing_docs["DocID"].values,
            [
                {"First": f, "Last": last, "FilingDate": d}
                for f, last, d in zip(
                    existing_docs["First"].values,
                    existing_docs["Last"].values,
                    existing_docs["FilingDate"].values,
                )
            ],
        )
    )
