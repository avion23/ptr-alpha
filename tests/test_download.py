import hashlib
import os
import signal
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import UTC, date, datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from analyzer.persistence.database import Database
from analyzer.download import HouseTransactionSource, PARSE_VERSION
from analyzer.exceptions import DataSourceError
from analyzer.models import DownloadResult, DownloadStatus
from analyzer.settings import Settings

pytestmark = pytest.mark.slow


def _source(tmp_path, *, db_name="test.duckdb"):
    settings = Settings()
    settings.data.data_dir = str(tmp_path)
    db = Database(tmp_path / db_name)
    return HouseTransactionSource(settings, db=db), db


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    import socket

    def refused(*args, **kwargs):
        raise AssertionError("House download tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", refused)
    monkeypatch.setattr(socket, "create_connection", refused)


def _pipeline_source(tmp_path, monkeypatch, docs, *, year=2021, filing_date="2022-01-04"):
    from analyzer.ocr import common, coordinator

    source, db = _source(tmp_path, db_name="congress.duckdb")
    source.parallel_workers = 2
    db.conn.execute("INSERT INTO house_archive_generations (archive_year, generation_id, metadata_count, ptr_count) VALUES (?, 'captured-g1', ?, ?)", [year, len(docs), len(docs)])
    for doc in docs:
        pdf = tmp_path / str(year) / "pdfs" / f"{doc}.pdf"
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(b"%PDF-" + doc.encode() + b"\n%%EOF")
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        db.conn.execute("INSERT INTO metadata (doc_id, archive_year, first_name, last_name, filing_date, filing_type) VALUES (?, ?, 'First', 'Last', ?, 'P')", [doc, year, filing_date])
        db.conn.execute("INSERT INTO house_generation_metadata (archive_year, generation_id, doc_id, first_name, last_name, filing_date, filing_type) VALUES (?, 'captured-g1', ?, 'First', 'Last', ?, 'P')", [year, doc, filing_date])
        db.conn.execute("INSERT INTO house_pdf_artifacts (archive_year, generation_id, doc_id, artifact_sha256) VALUES (?, 'captured-g1', ?, ?)", [year, doc, digest])
    monkeypatch.setattr(common, "pdf_page_count", lambda _: 1)
    monkeypatch.setattr(coordinator, "ProcessPoolExecutor", lambda slots, **kwargs: ThreadPoolExecutor(slots))
    return source, db


def _local_transaction(**overrides):
    return {"ticker": "AAPL", "transaction_type": "Purchase", "transaction_date": "2021-01-02",
            "notification_date": "2021-01-03", "owner_code": "JT", "amount_raw": "$1,001 - $15,000",
            "amount_midpoint": 8000.5, "instrument_type": "stock", "asset_description": "Original stock [ST]",
            "source_row_id": "r1", **overrides}


def _failed_local_read(tmp_path, monkeypatch, error, stdout):
    from .conftest import make_text_pdf
    from analyzer.ocr import workers
    from analyzer.ocr.contracts import ExtractionLane, WorkEnvelope, task_key
    from analyzer.parsing import cascade

    pdf_path = make_text_pdf(tmp_path / "artifact" / "20000001.pdf", ["source"])
    artifact_sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    recipe = workers.extraction_recipe(ExtractionLane.LOCAL)
    work = WorkEnvelope(
        task_id=task_key("20000001", 2021, "g", artifact_sha256, recipe, ExtractionLane.LOCAL),
        attempt_id=str(uuid.uuid4()),
        doc_id="20000001",
        archive_year=2021,
        generation_id="g",
        artifact_sha256=artifact_sha256,
        artifact_path=str(pdf_path),
        member="First Last",
        filing_date="2022-01-04",
        page_count=1,
        extraction_recipe=recipe,
        lane=ExtractionLane.LOCAL,
    )

    def fail_parse(_path):
        raise error

    monkeypatch.setattr(cascade, "parse_pdf_worker", fail_parse)
    run = workers.subprocess.run

    def text_source(command, *args, **kwargs):
        if command[0] == "pdftotext":
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        return run(command, *args, **kwargs)

    monkeypatch.setattr(workers.subprocess, "run", text_source)
    result_path = workers.extract_document(work, str(tmp_path / "pipeline"))
    return workers.load_result(result_path)


def _pipeline_doc(path):
    return path.read_bytes().splitlines()[0].decode().removeprefix("%PDF-")


def _pipeline_backend(monkeypatch, backend):
    from analyzer.ocr import workers
    from analyzer.parsing import cascade

    run = workers.subprocess.run

    def text_source(command, *args, **kwargs):
        if command[0] == "pdftotext":
            return SimpleNamespace(returncode=0, stdout=Path(command[-2]).read_text(), stderr="")
        return run(command, *args, **kwargs)

    monkeypatch.setattr(cascade, "parse_pdf_worker", backend)
    monkeypatch.setattr(workers.subprocess, "run", text_source)


def _metadata(*doc_ids):
    return pd.DataFrame(
        {
            "DocID": list(doc_ids),
            "ArchiveYear": [2021] * len(doc_ids),
            "First": ["First"] * len(doc_ids),
            "Last": ["Last"] * len(doc_ids),
            "FilingDate": pd.to_datetime(["2022-01-04"] * len(doc_ids)),
            "FilingType": ["P"] * len(doc_ids),
        }
    )


def _acquired(*doc_ids: str):
    metadata = _metadata(*doc_ids).rename(
        columns={
            "DocID": "doc_id",
            "First": "first_name",
            "Last": "last_name",
            "FilingDate": "filing_date",
            "FilingType": "filing_type",
        }
    )
    metadata["archive_year"] = 2021
    metadata["fetched_at"] = datetime.now()
    return metadata, {
        "metadata_sha256": "metadata-sha",
        "metadata_http_status": 200,
        "metadata_etag": None,
        "metadata_last_modified": None,
    }


def test_cross_year_ptr_uses_archive_year_for_url_and_file_path(tmp_path):
    source, db = _source(tmp_path)
    source._acquire_metadata_archive = MagicMock(return_value=_acquired("8218519"))
    captured = {}

    async def download(_session, doc_id, pdf_path, url):
        captured.update(doc_id=doc_id, pdf_path=pdf_path, url=url)
        pdf_path.write_bytes(b"%PDF-test\n%%EOF")
        return DownloadResult(doc_id=doc_id, status=DownloadStatus.SUCCESS)

    source._download_pdf_async = download
    try:
        summary = source.fetch_and_cache_pdfs(2021, refresh_metadata=False)
    finally:
        source.close()
        db.close()

    assert captured["doc_id"] == "8218519"
    assert captured["pdf_path"].name == "8218519.pdf"
    assert ".staging/house/2021" in str(captured["pdf_path"])
    assert (tmp_path / "2021" / "pdfs" / "8218519.pdf").exists()
    assert captured["url"].endswith("/ptr-pdfs/2021/8218519.pdf")
    assert summary.ptr_count == summary.valid_pdf_count == 1


def test_incomplete_pdf_batch_reports_every_missing_doc_id(tmp_path):
    source, db = _source(tmp_path)
    source._acquire_metadata_archive = MagicMock(
        return_value=_acquired("present", "missing-a", "missing-b")
    )

    async def download(_session, doc_id, pdf_path, _url):
        if doc_id == "present":
            pdf_path.write_bytes(b"%PDF-test\n%%EOF")
            return DownloadResult(doc_id=doc_id, status=DownloadStatus.SUCCESS)
        return DownloadResult(
            doc_id=doc_id,
            status=DownloadStatus.FAILED,
            status_code=503,
            error_message="HTTP 503",
        )

    source._download_pdf_async = download
    try:
        with pytest.raises(DataSourceError) as exc_info:
            source.fetch_and_cache_pdfs(2021, refresh_metadata=False)
    finally:
        source.close()
        db.close()

    message = str(exc_info.value)
    assert "1/3 valid PTR PDFs" in message
    assert "missing 2: missing-a (HTTP 503), missing-b (HTTP 503)" in message


def test_current_archive_fetch_forces_fresh_metadata(tmp_path):
    source, db = _source(tmp_path)
    source._acquire_metadata_archive = MagicMock(return_value=_acquired())
    current_year = date.today().year

    try:
        source.fetch_and_cache_pdfs(current_year)
    finally:
        source.close()
        db.close()

    source._acquire_metadata_archive.assert_called_once_with(
        current_year, bypass_cache=True
    )


def test_identical_ptr_refresh_skips_promote_but_metadata_correction_promotes(
    tmp_path,
):
    source, db = _source(tmp_path)
    provenance = {
        "metadata_sha256": "metadata-sha",
        "metadata_http_status": 200,
        "metadata_etag": None,
        "metadata_last_modified": None,
    }

    def archive(first_name, fetched_at):
        metadata, _ = _acquired("ptr")
        non_ptr = metadata.iloc[[0]].copy()
        non_ptr["doc_id"] = "non-ptr"
        non_ptr["filing_type"] = "F"
        metadata = pd.concat([metadata, non_ptr], ignore_index=True)
        metadata.loc[metadata["doc_id"] == "ptr", "first_name"] = first_name
        metadata["fetched_at"] = pd.Timestamp(fetched_at)
        return metadata, provenance

    source._acquire_metadata_archive = MagicMock(
        side_effect=[
            archive("First", "2021-01-01"),
            archive("First", "2022-01-01"),
            archive("Corrected", "2023-01-01"),
        ]
    )
    pdf_bytes = b"%PDF-identical\n%%EOF"

    async def download(_session, doc_id, pdf_path, _url):
        pdf_path.write_bytes(pdf_bytes)
        return DownloadResult(doc_id=doc_id, status=DownloadStatus.SUCCESS)

    source._download_pdf_async = download
    promote = MagicMock(wraps=db.promote_house_archive)
    db.promote_house_archive = promote
    try:
        first = source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        unchanged = source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        corrected = source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        stored = db.get_metadata(2021)
    finally:
        source.close()
        db.close()

    assert first.generation_status == "incomplete"
    assert unchanged.generation_status == "unchanged"
    assert corrected.generation_status == "incomplete"
    assert promote.call_count == 2
    assert stored.loc[stored["DocID"] == "ptr", "First"].item() == "Corrected"


@pytest.mark.parametrize("canonical_state", ["missing", "corrupt"])
def test_identical_staged_pdf_repairs_invalid_canonical_before_skip(
    tmp_path, canonical_state
):
    source, db = _source(tmp_path)
    source._acquire_metadata_archive = MagicMock(return_value=_acquired("ptr"))
    pdf_bytes = b"%PDF-valid-replacement\n%%EOF"

    async def download(_session, doc_id, pdf_path, _url):
        pdf_path.write_bytes(pdf_bytes)
        return DownloadResult(doc_id=doc_id, status=DownloadStatus.SUCCESS)

    source._download_pdf_async = download
    canonical = tmp_path / "2021" / "pdfs" / "ptr.pdf"
    try:
        source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        if canonical_state == "missing":
            canonical.unlink()
        else:
            canonical.write_bytes(b"%PDF-corrupt")

        summary = source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        assert summary.generation_status != "unchanged"
        assert canonical.read_bytes() == pdf_bytes
    finally:
        source.close()
        db.close()

def test_non_ptr_metadata_correction_is_not_skipped_as_unchanged(tmp_path):
    source, db = _source(tmp_path)
    original, provenance = _acquired("ptr", "annual")
    original.loc[original["doc_id"] == "annual", "filing_type"] = "A"
    corrected = original.copy()
    corrected.loc[corrected["doc_id"] == "annual", "first_name"] = "Corrected"
    source._acquire_metadata_archive = MagicMock(
        side_effect=[(original, provenance), (corrected, provenance)]
    )

    async def download(_session, doc_id, pdf_path, _url):
        assert doc_id == "ptr"
        pdf_path.write_bytes(b"%PDF-identical\n%%EOF")
        return DownloadResult(doc_id=doc_id, status=DownloadStatus.SUCCESS)

    source._download_pdf_async = download
    try:
        source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        summary = source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        assert summary.generation_status == "incomplete"
        assert db.get_metadata(2021).set_index("DocID").loc["annual", "First"] == "Corrected"
    finally:
        source.close()
        db.close()


@pytest.mark.parametrize(
    ("notification", "finding"),
    [
        ("2021-01-01", "notification before transaction"),
        ("2021-01-05", "notification after disclosure"),
        ("not-a-date", "invalid notification date"),
    ],
)
def test_house_batch_rejects_impossible_notification(notification, finding):
    from analyzer.download import prepare_house_parse_batch

    path = Path("filing.pdf")
    frame, findings = prepare_house_parse_batch(
        {path: [_local_transaction(notification_date=notification)]},
        {"filing": {"First": "First", "Last": "Last", "FilingDate": "2021-01-04"}},
        "generation", {"filing": "a" * 64},
    )
    assert frame.empty
    assert finding in findings["filing"]



def test_forced_metadata_refresh_bypasses_http_cache_and_persists_archive(tmp_path):
    source, db = _source(tmp_path)
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "2021FD.txt",
            "First\tLast\tFilingDate\tFilingType\tDocID\n"
            "Michael T.\tMcCaul\t01/04/2022\tP\t8218519\n",
        )
    source.session.cache_disabled = MagicMock(return_value=nullcontext())
    source.session.get = MagicMock(
        return_value=SimpleNamespace(status_code=200, content=buffer.getvalue())
    )

    try:
        metadata = source.fetch_metadata(2021, refresh=True)
    finally:
        source.close()
        db.close()

    source.session.cache_disabled.assert_called_once_with()
    assert metadata[["DocID", "ArchiveYear"]].to_dict("records") == [
        {"DocID": "8218519", "ArchiveYear": 2021}
    ]



def test_parse_persistence_records_house_provenance_and_artifact_hash(tmp_path):
    source, db = _source(tmp_path)
    pdf_path = tmp_path / "2021" / "pdfs" / "doc.pdf"
    pdf_path.parent.mkdir(parents=True)
    pdf_bytes = b"%PDF-test-artifact\n%%EOF"
    pdf_path.write_bytes(pdf_bytes)
    result = (
        pdf_path,
        [
            {
                "transaction_date": date(2021, 1, 2),
                "ticker": "AAPL",
                "transaction_type": "Purchase",
                "owner_code": "SP",
                "amount_raw": "$1,001 - $15,000",
                "amount_midpoint": 8000.5,
                "instrument_type": "stock",
                "strike_price": None,
                "expiry_date": None,
                "asset_description": "Apple Inc.",
                "source_row_id": "pdfplumber:r1",
            }
        ],
        ["pdfplumber", "won:pdfplumber"],
    )
    member_lookup = {
        "doc": {
            "First": "Jane",
            "Last": "Doe",
            "FilingDate": pd.Timestamp("2021-01-03"),
        }
    }

    try:
        source._save_parse_results(
            2021, [result], member_lookup, "legacy-untracked-2021"
        )
        stored = db.get_transactions_for_doc("doc").iloc[0]
        parse_run = db.conn.execute(
            """
            SELECT parser_version, status, raw_row_count, transaction_count
            FROM pdf_parse_runs WHERE doc_id = 'doc'
            """
        ).fetchone()
    finally:
        source.close()
        db.close()

    assert stored["chamber"] == "house"
    assert stored["source_record_id"] == "doc"
    assert stored["ingestion_generation"] == "legacy-untracked-2021"
    assert stored["official_filing_date"].date() == date(2021, 1, 3)
    assert stored["artifact_sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
    assert parse_run == ("v7-deterministic-row-context", "success", 1, 1)



def test_zero_output_parse_preserves_stale_house_and_ocr_rows(tmp_path):
    source, db = _source(tmp_path)
    pdf_path = tmp_path / "2021" / "pdfs" / "zero.pdf"
    pdf_path.parent.mkdir(parents=True)
    pdf_path.write_bytes(b"%PDF-zero\n%%EOF")
    base = {
        "doc_id": "zero",
        "member": "Jane Doe",
        "transaction_date": date(2021, 1, 2),
        "disclosure_date": date(2021, 1, 3),
        "transaction_type": "Purchase",
    }
    db.upsert_transactions(
        pd.DataFrame([{**base, "ticker": "AAPL"}]),
        source="gemini_ocr",
    )
    db.upsert_transactions(
        pd.DataFrame([{**base, "ticker": "MSFT"}]),
        source="house_pdf",
    )
    member_lookup = {
        "zero": {
            "First": "Jane",
            "Last": "Doe",
            "FilingDate": pd.Timestamp("2021-01-03"),
        }
    }

    try:
        source._save_parse_results(
            2021,
            [(pdf_path, [], ["pdfplumber", "pdftotext"])],
            member_lookup,
            "legacy-untracked-2021",
        )
        rows = db.conn.execute(
            """
            SELECT ticker, source FROM transactions
            WHERE doc_id = 'zero' ORDER BY ticker
            """
        ).fetchall()
        parse_run = db.conn.execute(
            """
            SELECT status, raw_row_count, transaction_count
            FROM pdf_parse_runs
            WHERE doc_id = 'zero' AND parser_version = 'v7-deterministic-row-context'
            """
        ).fetchone()
    finally:
        source.close()
        db.close()

    assert rows == [("AAPL", "gemini_ocr"), ("MSFT", "house_pdf")]
    assert parse_run == ("zero_rows", 0, 0)



def test_staged_failure_leaves_prior_generation_untouched(tmp_path):
    source, db = _source(tmp_path)
    old_metadata, _ = _acquired("old")
    db.replace_metadata(2021, old_metadata)
    canonical = tmp_path / "2021" / "pdfs" / "old.pdf"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(b"%PDF-old\n%%EOF")
    source._acquire_metadata_archive = MagicMock(
        return_value=_acquired("new-a", "new-b")
    )

    async def download(_session, doc_id, pdf_path, _url):
        if doc_id == "new-a":
            pdf_path.write_bytes(b"%PDF-new\n%%EOF")
            return DownloadResult(doc_id=doc_id, status=DownloadStatus.SUCCESS)
        return DownloadResult(
            doc_id=doc_id,
            status=DownloadStatus.FAILED,
            error_message="HTTP 503",
        )

    source._download_pdf_async = download
    try:
        with pytest.raises(DataSourceError):
            source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        assert db.get_metadata(2021)["DocID"].tolist() == ["old"]
        assert canonical.read_bytes() == b"%PDF-old\n%%EOF"
        assert not (tmp_path / "2021" / "pdfs" / "new-a.pdf").exists()
    finally:
        source.close()
        db.close()


def test_removed_house_rows_remain_until_new_generation_activates(tmp_path):
    source, db = _source(tmp_path)
    old_metadata, _ = _acquired("removed")
    db.replace_metadata(2021, old_metadata)
    old_pdf = tmp_path / "2021" / "pdfs" / "removed.pdf"
    old_pdf.parent.mkdir(parents=True)
    old_pdf.write_bytes(b"%PDF-removed\n%%EOF")
    db.upsert_transactions(
        pd.DataFrame(
            [{
                "doc_id": "removed",
                "member": "Jane Doe",
                "ticker": "AAPL",
                "transaction_date": date(2021, 1, 2),
                "disclosure_date": date(2021, 1, 3),
                "transaction_type": "Purchase",
            }]
        ),
        source="house_pdf",
    )
    source._acquire_metadata_archive = MagicMock(return_value=_acquired("current"))

    async def download(_session, doc_id, pdf_path, _url):
        pdf_path.write_bytes(b"%PDF-current\n%%EOF")
        return DownloadResult(doc_id=doc_id, status=DownloadStatus.SUCCESS)

    source._download_pdf_async = download
    try:
        summary = source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        audit = db.conn.execute(
            """
            SELECT reason, removed_house_rows, quarantine_path
            FROM house_archive_quarantine WHERE doc_id = 'removed'
            """
        ).fetchone()
        transaction_audit = db.conn.execute(
            """
            SELECT transaction_json FROM house_transaction_quarantine
            WHERE doc_id = 'removed'
            """
        ).fetchone()[0]
        assert db.count_transactions_for_docs(["removed"]) == {"removed": 1}
        assert '"ticker":"AAPL"' in transaction_audit
        current_sha = db.get_house_artifact_hashes(2021)["current"]
        db.upsert_parse_run(
            doc_id="current",
            year=2021,
            parser_version="verified",
            status="no_txs",
            engines_attempted="verified",
            raw_row_count=0,
            transaction_count=0,
            artifact_sha256=current_sha,
            ingestion_generation=db.get_latest_house_generation(2021),
        )
        db.mark_house_generation_parse_complete(
            2021, db.get_latest_house_generation(2021)
        )
        assert db.count_transactions_for_docs(["removed"]) == {}
        assert not old_pdf.exists()
        assert Path(audit[2]).read_bytes() == b"%PDF-removed\n%%EOF"
    finally:
        source.close()
        db.close()

    assert summary.removed_doc_count == 1
    assert summary.quarantined_pdf_count == 1
    assert audit[:2] == ("removed_from_authoritative_archive", 1)



def test_second_directory_rename_failure_restores_prior_canonical(tmp_path, monkeypatch):
    source, db = _source(tmp_path)
    old_metadata, _ = _acquired("old")
    db.replace_metadata(2021, old_metadata)
    old_pdf = tmp_path / "2021" / "pdfs" / "old.pdf"
    old_pdf.parent.mkdir(parents=True)
    old_pdf.write_bytes(b"%PDF-old\n%%EOF")
    source._acquire_metadata_archive = MagicMock(return_value=_acquired("new"))

    async def download(_session, doc_id, pdf_path, _url):
        pdf_path.write_bytes(b"%PDF-new\n%%EOF")
        return DownloadResult(doc_id=doc_id, status=DownloadStatus.SUCCESS)

    source._download_pdf_async = download
    real_replace = os.replace
    directory_renames = 0

    def fail_second_directory_rename(src, dst):
        nonlocal directory_renames
        if Path(src).is_dir():
            directory_renames += 1
            if directory_renames == 2:
                raise OSError("injected promotion rename failure")
        return real_replace(src, dst)

    monkeypatch.setattr("analyzer.download.os.replace", fail_second_directory_rename)
    try:
        with pytest.raises(OSError, match="injected promotion rename failure"):
            source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        assert old_pdf.read_bytes() == b"%PDF-old\n%%EOF"
        assert db.get_metadata(2021)["DocID"].tolist() == ["old"]
    finally:
        source.close()
        db.close()



def test_parse_cached_pdfs_binds_save_to_captured_generation(tmp_path, monkeypatch):
    from analyzer.ocr import workers

    source, db = _pipeline_source(tmp_path, monkeypatch, ["bound"])
    captured = []
    claim = db.work.claim

    def advance_generation(task_id, **kwargs):
        work = claim(task_id, **kwargs)
        captured.append(work.generation_id)
        if work.generation_id == "captured-g1":
            db.conn.execute("INSERT INTO house_archive_generations (archive_year, generation_id, metadata_count, ptr_count, promoted_at) VALUES (2021, 'replacement-g2', 1, 1, '2099-01-01')")
            db.conn.execute("INSERT INTO house_generation_metadata SELECT archive_year, 'replacement-g2', doc_id, first_name, last_name, filing_date, filing_type, fetched_at FROM house_generation_metadata WHERE generation_id='captured-g1'")
            db.conn.execute("INSERT INTO house_pdf_artifacts (archive_year, generation_id, doc_id, artifact_sha256) SELECT archive_year, 'replacement-g2', doc_id, artifact_sha256 FROM house_pdf_artifacts WHERE generation_id='captured-g1'")
        return work

    monkeypatch.setattr(db.work, "claim", advance_generation)
    _pipeline_backend(monkeypatch, lambda path: (path, [_local_transaction()], ["pdftotext"]))
    try:
        source.parse_cached_pdfs(2021, force=True)
        assert captured == ["captured-g1"]
        assert db.conn.execute("SELECT COUNT(*) FROM transactions").fetchone() == (0,)
        assert db.work.status()["by_state"] == {"blocked": 1}
        source.parse_cached_pdfs(2021)
        assert captured == ["captured-g1", "replacement-g2"]
        assert db.conn.execute("SELECT ingestion_generation FROM transactions").fetchall() == [("replacement-g2",)]
        bundles = [workers.load_result(path) for path in (tmp_path / "pipeline" / "results").glob("*.json")]
        assert {bundle.work.generation_id for bundle in bundles} == {"captured-g1", "replacement-g2"}
    finally:
        source.close()
        db.close()


@pytest.mark.parametrize("opt_in,force", [
    (None, False),
    ("2026", False),
    ("2025", False),
    ("2026", True),
    ("invalid", True),
])
def test_pipeline_cache_follows_bound_readiness_not_retired_legacy_environment(
    tmp_path, monkeypatch, opt_in, force
):
    from analyzer.download import validated_pdf_sha256
    from analyzer.ocr.workers import extraction_recipe
    from analyzer.ocr.contracts import ExtractionLane
    from analyzer.parsing.metadata import consolidate_transactions

    monkeypatch.delenv("PTR_REUSE_LEGACY_V5_CACHE_YEAR", raising=False)
    if opt_in is not None:
        monkeypatch.setenv("PTR_REUSE_LEGACY_V5_CACHE_YEAR", opt_in)
    docs = ("legacy", "current", "fresh", "changed", "oldgen", "failed")
    source, db = _pipeline_source(tmp_path, monkeypatch, docs, year=2026, filing_date="2026-10-20")
    generation = "captured-g1"
    pdf_dir = tmp_path / "2026" / "pdfs"
    transaction = dict(
        ticker="AAPL", transaction_type="Purchase", transaction_date="09/29/2026",
        owner_code="JT", amount_raw="$1,001 - $15,000", amount_midpoint=8000.5,
        asset_description="Original stock [ST]", instrument_type="stock", source_row_id="r1",
    )
    parsed = []

    def worker(path):
        parsed.append(_pipeline_doc(path))
        return path, [{**transaction, "notification_date": "09/30/2026"}], ["pdfplumber"]

    _pipeline_backend(monkeypatch, worker)
    lookup = {doc: dict(First="First", Last="Last", FilingDate="2026-10-20") for doc in docs}
    try:
        # Seed genuine legacy versions and values, never label old results as v6.
        for doc in ("legacy", "current", "changed", "oldgen", "failed"):
            artifact = validated_pdf_sha256(pdf_dir / f"{doc}.pdf")
            if doc == "changed":
                artifact = "f" * 64
            bound_generation = "old-generation" if doc == "oldgen" else generation
            frame = consolidate_transactions({Path(f"{doc}.pdf"): [transaction]}, lookup)
            frame["chamber"] = "house"
            frame["official_filing_date"] = pd.Timestamp("2026-10-20")
            frame["source_record_id"] = doc
            frame["ingestion_generation"] = bound_generation
            frame["artifact_sha256"] = artifact
            db.upsert_transactions(frame, source="house_pdf")
            db.upsert_parse_run(
                doc_id=doc, year=2026,
                parser_version=PARSE_VERSION if doc == "current" else "v5-deterministic",
                status="error" if doc == "failed" else "success", engines_attempted="pdfplumber",
                raw_row_count=1, transaction_count=1,
                artifact_sha256=artifact, ingestion_generation=bound_generation,
            )
        before_rows = db.conn.execute("SELECT * FROM transactions WHERE doc_id = 'legacy'").fetchall()
        before_runs = db.conn.execute("SELECT * FROM pdf_parse_runs WHERE doc_id = 'legacy'").fetchall()
        assert set(db.get_unresolved_house_doc_ids(2026, generation)) == {"fresh", "changed", "oldgen", "failed"}
        source.parse_cached_pdfs(2026, force=force)
        expected = set(docs) if force else set(docs) - {"legacy", "current"}
        assert set(parsed) == expected
        assert db.conn.execute("SELECT COUNT(*) FROM extraction_attempts").fetchone() == (len(expected),)
        if not force:
            assert db.conn.execute("SELECT * FROM transactions WHERE doc_id = 'legacy'").fetchall() == before_rows
            assert db.conn.execute("SELECT * FROM pdf_parse_runs WHERE doc_id = 'legacy'").fetchall() == before_runs
        recipe = extraction_recipe(ExtractionLane.LOCAL)
        for doc in expected:
            assert db.conn.execute(
                "SELECT status FROM pdf_parse_runs WHERE doc_id = ? AND parser_version = ?",
                [doc, recipe],
            ).fetchall() == [("success",)]
            stored = db.get_transactions_for_doc(doc)
            assert stored["notification_date"].eq(pd.Timestamp("2026-09-30")).any()
        source.parse_cached_pdfs(2026)
        assert len(parsed) == len(expected)  # Receipts and canonical binding prevent another parse.
    finally:
        source.close()
        db.close()


@pytest.mark.parametrize("value", ["", "1", "true", "2026,2025", "0000"])
def test_retired_legacy_environment_cannot_change_the_coordinator_contract(monkeypatch, tmp_path, value):
    from analyzer.ocr import coordinator

    monkeypatch.setenv("PTR_REUSE_LEGACY_V5_CACHE_YEAR", value)
    source = SimpleNamespace(db=MagicMock(), data_dir=tmp_path, parallel_workers=2)
    run = MagicMock(return_value={"unresolved": 0})
    monkeypatch.setattr(coordinator, "run_pipeline", run)
    HouseTransactionSource.parse_cached_pdfs(source, 2026)
    run.assert_called_once_with(tmp_path, [2026], local_workers=2, refresh_recipe=False, database=source.db)


def test_parse_cached_pdfs_persists_large_year_in_resumable_batches(
    tmp_path, monkeypatch
):
    stems = [f"doc{i:02d}" for i in range(17)]
    source, db = _pipeline_source(tmp_path, monkeypatch, stems)
    commits = MagicMock(wraps=db.replace_transactions_for_docs)
    monkeypatch.setattr(db, "replace_transactions_for_docs", commits)
    parsed = []

    def backend(path):
        parsed.append(_pipeline_doc(path))
        return path, [_local_transaction()], ["pdftotext"]

    _pipeline_backend(monkeypatch, backend)
    try:
        source.parse_cached_pdfs(2021, force=True)
        assert sorted(parsed) == stems
        assert commits.call_count == len(stems)
        for call in commits.call_args_list:
            assert len(call.args[0]) == 1
            assert len(call.kwargs["attempted_doc_ids"]) == 1
            assert db.work.is_finished(call.kwargs["receipt"])
        assert db.work.status()["by_state"] == {"accepted": 17}
        assert db.conn.execute("SELECT COUNT(*) FROM transactions").fetchone() == (17,)
        source.parse_cached_pdfs(2021)
        assert len(parsed) == 17
        assert db.conn.execute("SELECT COUNT(*) FROM extraction_attempts").fetchone() == (17,)
    finally:
        source.close()
        db.close()


def test_parse_cached_pdfs_isolates_per_pdf_cascade_failures(
    tmp_path, monkeypatch
):
    from analyzer.ocr import workers
    from analyzer.parsing.cascade import ParserCascadeError

    source, db = _pipeline_source(tmp_path, monkeypatch, ["goodone", "badone"])
    parsed = []

    def fake_worker(path):
        parsed.append(_pipeline_doc(path))
        if _pipeline_doc(path) == "badone":
            raise ParserCascadeError(f"{path}: unresolved parser completeness: boom")
        return path, [_local_transaction()], ["pdfplumber", "won:pdfplumber"]

    _pipeline_backend(monkeypatch, fake_worker)
    try:
        source.parse_cached_pdfs(2021, force=True)
        assert sorted(parsed) == ["badone", "goodone"]
        assert db.conn.execute("SELECT doc_id FROM canonical_transactions").fetchall() == [("goodone",)]
        assert db.work.status()["by_state"] == {"accepted": 1, "needs_review": 1}
        bundles = {bundle.work.doc_id: bundle for bundle in (
            workers.load_result(path) for path in (tmp_path / "pipeline" / "results").glob("*.json"))}
        assert bundles["badone"].evidence["failure_kind"] == "parse_error"
        assert "unresolved parser completeness: boom" in bundles["badone"].evidence["failure"]["message"]
        assert bundles["badone"].evidence["text_source"]["stdout"] == "%PDF-badone\n%%EOF"
        source.parse_cached_pdfs(2021)
        assert len(parsed) == 2
    finally:
        source.close()
        db.close()


def test_failed_reparse_preserves_terminal_run_rows(
    tmp_path, monkeypatch
):
    from analyzer.ocr import workers
    from analyzer.parsing.cascade import ParserCascadeError

    source, db = _pipeline_source(tmp_path, monkeypatch, ["stable"], filing_date="2021-01-03")
    generation = "captured-g1"
    pdf_path = tmp_path / "2021" / "pdfs" / "stable.pdf"
    artifact_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    db.conn.execute("UPDATE house_archive_generations SET parse_status='complete'")
    db.upsert_transactions(
        pd.DataFrame(
            [{
                "doc_id": "stable",
                "member": "First Last",
                "ticker": "AAPL",
                "transaction_date": date(2021, 1, 2),
                "disclosure_date": date(2021, 1, 3),
                "official_filing_date": date(2021, 1, 3),
                "transaction_type": "Purchase",
                "chamber": "house",
                "source_record_id": "stable",
                "source_row_id": "stable:r1",
                "ingestion_generation": generation,
                "artifact_sha256": artifact_sha,
            }]
        ),
        source="house_pdf",
    )
    db.upsert_parse_run(
        doc_id="stable",
        year=2021,
        parser_version=PARSE_VERSION,
        status="success",
        engines_attempted="pdfplumber",
        raw_row_count=1,
        transaction_count=1,
        artifact_sha256=artifact_sha,
        ingestion_generation=generation,
    )
    db.conn.execute(
        """
        INSERT INTO source_reports (
            ingestion_generation, source, chamber, source_record_id,
            report_path, member, official_filing_date, outcome,
            artifact_sha256, landing_sha256, error_message,
            raw_row_count, accepted_row_count, rejected_row_count
        ) VALUES (?, 'house_pdf', 'house', 'stable', '2021/pdfs/stable.pdf',
                  'First Last', '2021-01-03', 'parsed', ?, ?, NULL, 1, 1, 0)
        """,
        [generation, artifact_sha, artifact_sha],
    )

    def failed_worker(path):
        raise ParserCascadeError(f"{path}: unresolved parser completeness: boom")

    _pipeline_backend(monkeypatch, failed_worker)
    before_rows = db.conn.execute("SELECT * FROM transactions").fetchall()
    before_versions = db.conn.execute("SELECT * FROM transaction_versions").fetchall()
    try:
        source.parse_cached_pdfs(2021, force=True)
        assert db.work.status()["by_state"] == {"needs_review": 1}
        assert db.conn.execute("SELECT * FROM transactions").fetchall() == before_rows
        assert db.conn.execute("SELECT * FROM transaction_versions").fetchall() == before_versions
        bundle = workers.load_result(next((tmp_path / "pipeline" / "results").glob("*.json")))
        assert "boom" in bundle.evidence["failure"]["message"]
        runs = db.conn.execute(
            """
            SELECT status, transaction_count
            FROM pdf_parse_runs
            WHERE doc_id = 'stable'
              AND parser_version = 'v7-deterministic-row-context'
              AND artifact_sha256 = ?
              AND ingestion_generation = ?
            """,
            [artifact_sha, generation],
        ).fetchall()
        rows = db.conn.execute(
            """
            SELECT ticker, ingestion_generation, artifact_sha256
            FROM canonical_transactions
            WHERE doc_id = 'stable'
            """
        ).fetchall()
        unresolved = db.get_unresolved_house_doc_ids(2021, generation)
    finally:
        source.close()
        db.close()

    assert runs == [("success", 1)]
    assert rows == [("AAPL", generation, artifact_sha)]
    assert unresolved == []


def test_engine_error_detail_only_flags_dedicated_sentinel():
    from analyzer.download import engine_error_detail

    transient = ["pdfplumber", "error:lattice", "won:pdftotext"]
    assert engine_error_detail(transient) is None
    sentinel = ["__parse_failed__:ParserCascadeError:boom"]
    assert engine_error_detail(sentinel) == "ParserCascadeError:boom"


def test_parse_cached_pdfs_saves_docs_with_transient_engine_errors(
    tmp_path, monkeypatch
):
    from analyzer.ocr import workers

    source, db = _pipeline_source(tmp_path, monkeypatch, ["mixedone"])

    def fake_worker(path):
        return path, [_local_transaction()], ["lattice", "error:lattice", "won:pdftotext"]

    _pipeline_backend(monkeypatch, fake_worker)
    try:
        source.parse_cached_pdfs(2021, force=True)
        assert db.work.status()["by_state"] == {"accepted": 1}
        assert db.conn.execute("SELECT doc_id FROM canonical_transactions").fetchall() == [("mixedone",)]
        bundle = workers.load_result(next((tmp_path / "pipeline" / "results").glob("*.json")))
        assert bundle.outcome == "candidate"
        assert bundle.evidence["engines"] == ["lattice", "error:lattice", "won:pdftotext"]
        assert "failure" not in bundle.evidence
    finally:
        source.close()
        db.close()


def test_local_notification_before_transaction_is_reviewable_without_guessing_or_redispatch(tmp_path, monkeypatch):
    from analyzer.ocr import coordinator, workers

    source, db = _pipeline_source(tmp_path, monkeypatch, ["badnf"], filing_date="2021-01-03")
    pdf = tmp_path / "2021" / "pdfs" / "badnf.pdf"
    raw_source = "%PDF-badnf\nTX: 01/02/2021\nNF: 01/01/2021\n%%EOF"
    pdf.write_text(raw_source)
    db.conn.execute("UPDATE house_pdf_artifacts SET artifact_sha256=? WHERE doc_id='badnf'", [hashlib.sha256(pdf.read_bytes()).hexdigest()])
    row = _local_transaction(notification_date="2021-01-01", raw_cells={"TX": "01/02/2021", "NF": "01/01/2021"})
    calls = []

    def backend(path):
        calls.append(_pipeline_doc(path))
        return path, [row], ["pdftotext"]

    _pipeline_backend(monkeypatch, backend)
    try:
        source.parse_cached_pdfs(2021, force=True)
        bundle = workers.load_result(next((tmp_path / "pipeline" / "results").glob("*.json")))
        assert bundle.raw_response == raw_source
        assert bundle.rows == [row]
        assert bundle.rows[0]["raw_cells"]["NF"] == "01/01/2021"
        assert db.work.status()["by_state"] == {"needs_review": 1}
        assert db.get_unresolved_house_doc_ids(2021, "captured-g1") == ["badnf"]
        assert db.conn.execute("SELECT COUNT(*) FROM transactions").fetchone() == (0,)
        assert db.conn.execute("SELECT COUNT(*) FROM transaction_versions").fetchone() == (0,)
        status = coordinator.pipeline_status(tmp_path, database=db)
        assert status["documents"]["by_state"] == {"needs_review": 1}
        source.parse_cached_pdfs(2021)
        assert calls == ["badnf"]
        assert db.conn.execute("SELECT COUNT(*) FROM extraction_attempts").fetchone() == (1,)
        assert db.conn.execute("SELECT state, finished_at IS NOT NULL FROM extraction_results").fetchall() == [("needs_review", True)]
    finally:
        source.close()
        db.close()


def test_historical_unresolved_acceptance_gets_separate_idempotent_review_receipt(tmp_path, monkeypatch):
    from uuid import uuid4
    from analyzer.ocr import coordinator, workers
    from analyzer.ocr.contracts import ExtractionLane, ExtractionOutcome, ResultBundle, WorkEnvelope, task_key
    from analyzer.parsing.metadata import consolidate_transactions

    source, db = _pipeline_source(tmp_path, monkeypatch, ["historical"], filing_date="2021-01-03")
    pdf = tmp_path / "2021" / "pdfs" / "historical.pdf"
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    recipe = workers.extraction_recipe(ExtractionLane.LOCAL)
    row = _local_transaction(raw_cells={"NF": "01/03/2021"})
    frame = consolidate_transactions({pdf: [row]}, {"historical": {"First": "First", "Last": "Last", "FilingDate": "2021-01-03"}})
    frame["chamber"] = "house"
    frame["official_filing_date"] = pd.Timestamp("2021-01-03")
    frame["source_record_id"] = "historical"
    frame["ingestion_generation"] = "captured-g1"
    # A historical acceptance bound to different bytes cannot resolve the
    # official artifact. Notification correction is not a binding mismatch.
    frame["artifact_sha256"] = "0" * 64
    db.upsert_transactions(frame, source="house_pdf")
    db.upsert_parse_run(doc_id="historical", year=2021, parser_version=recipe,
                        engines_attempted="pdftotext", status="success", raw_row_count=1,
                        transaction_count=1, artifact_sha256=digest, ingestion_generation="captured-g1")
    work = WorkEnvelope(task_key("historical", 2021, "captured-g1", digest, recipe, ExtractionLane.LOCAL),
                        str(uuid4()), "historical", 2021, "captured-g1", digest, str(pdf),
                        "First Last", "2021-01-03", 1, recipe, ExtractionLane.LOCAL)
    db.work.register(work)
    claimed = db.work.claim(work.task_id)
    bundle = ResultBundle(claimed, ExtractionOutcome.CANDIDATE, [row], pdf.read_text(),
                          evidence={"artifact_verified": True, "page_count": 1,
                                    "page_outcomes": [{"page_number": 1, "outcome": "unknown"}]})
    original_path = Path(workers._publish(bundle, str(tmp_path / "pipeline")))
    receipt = dict(task_id=claimed.task_id, attempt_id=claimed.attempt_id,
                   result_id=db.work.register_result(bundle, str(original_path)))
    db.work.finish(receipt, "accepted")  # Reproduce an accepted-but-unresolved binding.
    original_bytes = original_path.read_bytes()
    original_verdict = db.conn.execute("SELECT state, finished_at FROM extraction_results WHERE result_id=?", [receipt["result_id"]]).fetchone()
    raw_rows = db.conn.execute("SELECT * FROM transactions").fetchall()

    def forbidden(*args, **kwargs):
        raise AssertionError("reviewing historical admission must not redispatch extraction")

    monkeypatch.setattr(workers, "extract_document", forbidden)
    try:
        for _ in range(2):
            summary = coordinator.run_pipeline(tmp_path, [2021], database=db)
            assert summary["completed_attempts"] == 0
            assert summary["unresolved"] == 1
            assert summary["documents"]["by_state"] == {"needs_review": 1}
            assert db.work.status()["by_state"] == {"needs_review": 1}
            assert original_path.read_bytes() == original_bytes
            assert db.conn.execute("SELECT state, finished_at FROM extraction_results WHERE result_id=?", [receipt["result_id"]]).fetchone() == original_verdict
            assert db.conn.execute("SELECT * FROM transactions").fetchall() == raw_rows
        assert db.conn.execute("SELECT state FROM extraction_results ORDER BY state").fetchall() == [("accepted",), ("needs_review",)]
        assert db.conn.execute("SELECT COUNT(*) FROM extraction_attempts").fetchone() == (1,)
        review_paths = list((tmp_path / "pipeline" / "admission-reviews" / "results").glob("*.json"))
        assert len(review_paths) == 1
        review = workers.load_result(review_paths[0])
        assert review.work == claimed
        assert review.outcome == ExtractionOutcome.NEEDS_REVIEW
        assert review.rows == [row]
        assert db.get_transactions_for_doc("historical").empty
    finally:
        source.close()
        db.close()



def test_parse_budget_exceeded_is_runtime_error():
    from analyzer.download import ParseBudgetExceeded

    assert issubclass(ParseBudgetExceeded, RuntimeError)


def test_skip_stems_from_env_parses_comma_separated_values():
    from analyzer.download import _skip_stems_from_env

    assert _skip_stems_from_env("20004297, 20012345,,  20099888 ") == frozenset(
        {"20004297", "20012345", "20099888"}
    )
    assert _skip_stems_from_env(None) == frozenset()
    assert _skip_stems_from_env("") == frozenset()


def test_tolerant_parse_watchdog_budget_fires_and_restores_state(
    tmp_path, monkeypatch
):
    import time as time_module

    from analyzer import download as download_module

    pdf_path = tmp_path / "slow.pdf"
    pdf_path.write_bytes(b"%PDF-slow\n%%EOF")
    prior_handler = signal.getsignal(signal.SIGALRM)
    monkeypatch.setattr(download_module, "_PARSE_DOC_BUDGET_SECONDS", 0.05)

    def slow_worker(_path):
        time_module.sleep(0.5)
        return _path, [], ["pdfplumber"]

    monkeypatch.setattr(download_module, "parse_pdf_worker", slow_worker)

    start = time_module.monotonic()
    result = download_module.tolerant_parse_pdf_worker(pdf_path)
    elapsed = time_module.monotonic() - start

    out_path, transactions, engines = result
    assert out_path == pdf_path
    assert transactions == []
    assert engines == [
        f"__parse_failed__:parse budget "
        f"{download_module._PARSE_DOC_BUDGET_SECONDS}s exceeded"
    ]
    assert elapsed < 0.4, f"watchdog did not interrupt the slow worker ({elapsed}s)"
    assert signal.getsignal(signal.SIGALRM) is prior_handler
    assert signal.setitimer(signal.ITIMER_REAL, 0) == (0.0, 0.0)


def test_tolerant_worker_keeps_backend_timeout_as_parse_failure(tmp_path, monkeypatch):
    from analyzer import download as download_module
    from analyzer.parsing import cascade as parser_cascade

    pdf_path = tmp_path / "backend-timeout.pdf"
    pdf_path.write_bytes(b"%PDF-backend-timeout\n%%EOF")

    def raise_timeout(_path):
        raise parser_cascade.ParseBudgetExceeded("backend timeout")

    monkeypatch.setattr(
        parser_cascade, "extract_tables_with_pdfplumber", raise_timeout
    )

    out_path, transactions, engines = download_module.tolerant_parse_pdf_worker(
        pdf_path
    )

    assert out_path == pdf_path
    assert transactions == []
    assert engines == [
        f"__parse_failed__:parse budget "
        f"{download_module._PARSE_DOC_BUDGET_SECONDS}s exceeded"
    ]


def test_tolerant_parse_watchdog_absent_outside_main_thread(tmp_path, monkeypatch):
    import threading
    import time as time_module

    from analyzer import download as download_module

    pdf_path = tmp_path / "threaded.pdf"
    pdf_path.write_bytes(b"%PDF-threaded\n%%EOF")
    monkeypatch.setattr(download_module, "_PARSE_DOC_BUDGET_SECONDS", 0.01)
    outcome = {}

    def slow_worker(path):
        time_module.sleep(0.1)
        return path, [], ["pdfplumber", "won:pdfplumber"]

    monkeypatch.setattr(download_module, "parse_pdf_worker", slow_worker)

    def run():
        outcome["result"] = download_module.tolerant_parse_pdf_worker(pdf_path)
        outcome["handler"] = signal.getsignal(signal.SIGALRM)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()

    out_path, transactions, engines = outcome["result"]
    assert out_path == pdf_path
    assert transactions == []
    assert engines == ["pdfplumber", "won:pdfplumber"]
    assert outcome["handler"] == signal.SIG_DFL


def test_tolerant_parse_skips_docs_via_ptr_skip_docs(tmp_path, monkeypatch):
    from analyzer import download as download_module

    skipped_path = tmp_path / "20004297.pdf"
    normal_path = tmp_path / "20011111.pdf"
    monkeypatch.setenv("PTR_SKIP_DOCS", "20004297")

    def explode_if_called(_path):
        raise AssertionError("parse_pdf_worker must not run for skipped docs")

    monkeypatch.setattr(download_module, "parse_pdf_worker", explode_if_called)

    out_path, transactions, engines = download_module.tolerant_parse_pdf_worker(
        skipped_path
    )
    assert out_path == skipped_path
    assert transactions == []
    assert engines == ["__parse_failed__:skipped via PTR_SKIP_DOCS"]

    monkeypatch.setattr(
        download_module,
        "parse_pdf_worker",
        lambda path: (path, [], ["won:pdfplumber"]),
    )
    out_path, transactions, engines = download_module.tolerant_parse_pdf_worker(
        normal_path
    )
    assert engines == ["won:pdfplumber"]


@pytest.mark.parametrize("failure", ["budget", "cascade", "generic"])
def test_local_failure_evidence_keeps_origin_and_json_native_engines(
    tmp_path, monkeypatch, failure
):
    from analyzer.parsing.cascade import ParseBudgetExceeded, ParserCascadeError

    error = {
        "budget": ParseBudgetExceeded("budget exceeded"),
        "cascade": ParserCascadeError("parser cascade failed"),
        "generic": ValueError("unexpected parser failure"),
    }[failure]
    result = _failed_local_read(tmp_path, monkeypatch, error, "text layer\n")

    assert result.evidence["failure"]["type"] == type(error).__name__
    assert result.evidence["engines"]
    assert all(type(engine) is str for engine in result.evidence["engines"])
    assert result.raw_response == "text layer\n"


@pytest.mark.parametrize(
    ("stdout", "expected"),
    [("text layer\n", "text layer\n"), ("\f \n\t", None)],
)
def test_failed_local_read_uses_only_nonblank_text_layer(
    tmp_path, monkeypatch, stdout, expected
):
    from analyzer.parsing.cascade import ParserCascadeError

    result = _failed_local_read(
        tmp_path, monkeypatch, ParserCascadeError("parser cascade failed"), stdout
    )

    assert result.raw_response == expected


def test_named_refresh_requeues_needs_review_work_in_every_lane(tmp_path, monkeypatch):
    """A named --refresh-recipe run requeues a needs_review work in every
    configured lane, not only lanes[0].

    register() is ON CONFLICT DO NOTHING, so a needs_review API-lane work under
    the current recipe can never be revived by escalation from a local failure
    alone; without the all-lane requeue the named re-read silently never
    dispatches a paid read.
    """
    from analyzer.ocr import coordinator, workers
    from analyzer.ocr.contracts import (
        ExtractionLane,
        ExtractionOutcome,
        ResultBundle,
        WorkEnvelope,
        task_key,
    )
    from analyzer.ocr.workers import extraction_recipe

    source, db = _pipeline_source(tmp_path, monkeypatch, ["doc"])
    row = db.conn.execute(
        "SELECT artifact_sha256 FROM house_pdf_artifacts WHERE doc_id='doc'"
    ).fetchone()
    artifact_sha256 = row[0]

    def poison(lane: ExtractionLane) -> None:
        recipe = extraction_recipe(lane)
        work = WorkEnvelope(
            task_id=task_key("doc", 2021, "captured-g1", artifact_sha256, recipe, lane),
            attempt_id=str(uuid.uuid4()),
            doc_id="doc",
            archive_year=2021,
            generation_id="captured-g1",
            artifact_sha256=artifact_sha256,
            artifact_path=str(tmp_path / "2021" / "pdfs" / "doc.pdf"),
            member="First Last",
            filing_date="2022-01-04",
            page_count=1,
            extraction_recipe=recipe,
            lane=lane,
        )
        db.work.register(work)
        db.conn.execute(
            "UPDATE extraction_work SET status='needs_review', detail='stale replay' "
            "WHERE task_id=?",
            [work.task_id],
        )

    for lane in (ExtractionLane.LOCAL, ExtractionLane.GLM):
        poison(lane)

    dispatched: list[ExtractionLane] = []

    def worker(work, spool):
        dispatched.append(work.lane)
        rows = (
            [] if work.lane is ExtractionLane.LOCAL else [_local_transaction()]
        )
        if work.lane is ExtractionLane.LOCAL:
            rows = [_local_transaction(transaction_date="not-a-date")]
        return workers._publish(
            ResultBundle(
                work,
                ExtractionOutcome.CANDIDATE,
                rows,
                evidence={"artifact_verified": True, "engines": ["stub"]},
            ),
            spool,
        )

    monkeypatch.setattr(workers, "extract_document", worker)
    try:
        coordinator.run_pipeline(
            tmp_path,
            [2021],
            database=db,
            local_workers=1,
            glm_workers=1,
            refresh_recipe=True,
            extract_doc_ids=["doc"],
        )
        assert ExtractionLane.GLM in dispatched, (
            "named refresh did not dispatch the needs_review glm work"
        )
        assert ExtractionLane.LOCAL in dispatched
    finally:
        source.close()
        db.close()


def test_named_refresh_requeues_blocked_recipe_refusal(tmp_path, monkeypatch):
    """A blocked task whose detail is the exact 'extraction recipe changed'
    refusal is the one blocked state a later read may reconsider (_admit):
    the work was bound under a recipe the code no longer runs, so the named
    --refresh-recipe run must requeue it under the current recipe. Without
    this gate, editing extraction code while a run is in flight binds work
    under a recipe that can never be re-read.
    """
    from analyzer.ocr import coordinator, workers
    from analyzer.ocr.contracts import (
        ExtractionLane,
        ExtractionOutcome,
        ResultBundle,
        WorkEnvelope,
        task_key,
    )
    from analyzer.ocr.workers import extraction_recipe

    source, db = _pipeline_source(tmp_path, monkeypatch, ["doc"])
    row = db.conn.execute(
        "SELECT artifact_sha256 FROM house_pdf_artifacts WHERE doc_id='doc'"
    ).fetchone()
    artifact_sha256 = row[0]

    def poison(lane: ExtractionLane) -> None:
        recipe = extraction_recipe(lane)
        work = WorkEnvelope(
            task_id=task_key("doc", 2021, "captured-g1", artifact_sha256, recipe, lane),
            attempt_id=str(uuid.uuid4()),
            doc_id="doc",
            archive_year=2021,
            generation_id="captured-g1",
            artifact_sha256=artifact_sha256,
            artifact_path=str(tmp_path / "2021" / "pdfs" / "doc.pdf"),
            member="First Last",
            filing_date="2022-01-04",
            page_count=1,
            extraction_recipe=recipe,
            lane=lane,
        )
        db.work.register(work)
        db.conn.execute(
            "UPDATE extraction_work SET status='blocked', "
            "detail='extraction recipe changed' WHERE task_id=?",
            [work.task_id],
        )

    for lane in (ExtractionLane.LOCAL, ExtractionLane.GLM):
        poison(lane)

    dispatched: list[ExtractionLane] = []

    def worker(work, spool):
        dispatched.append(work.lane)
        rows = [_local_transaction()] if work.lane is ExtractionLane.GLM else []
        return workers._publish(
            ResultBundle(
                work,
                ExtractionOutcome.CANDIDATE,
                rows,
                evidence={"artifact_verified": True, "engines": ["stub"]},
            ),
            spool,
        )

    monkeypatch.setattr(workers, "extract_document", worker)
    try:
        coordinator.run_pipeline(
            tmp_path,
            [2021],
            database=db,
            local_workers=1,
            glm_workers=1,
            refresh_recipe=True,
            extract_doc_ids=["doc"],
        )
        assert ExtractionLane.GLM in dispatched, (
            "named refresh did not requeue the blocked recipe refusal"
        )
        assert ExtractionLane.LOCAL in dispatched
    finally:
        source.close()
        db.close()


def test_named_refresh_does_not_requeue_generic_blocked(tmp_path, monkeypatch):
    """A generic blocked detail (wrong artifact, missing proof) is permanent:
    the named refresh must not requeue it. Wrong-document stays final; only
    the explicit recipe refusal (a binding the code no longer runs) is
    reconsiderable, mirroring the _admit reconsideration contract."""
    from analyzer.ocr import coordinator, workers
    from analyzer.ocr.contracts import (
        ExtractionLane,
        ExtractionOutcome,
        ResultBundle,
        WorkEnvelope,
        task_key,
    )
    from analyzer.ocr.workers import extraction_recipe

    source, db = _pipeline_source(tmp_path, monkeypatch, ["doc"])
    row = db.conn.execute(
        "SELECT artifact_sha256 FROM house_pdf_artifacts WHERE doc_id='doc'"
    ).fetchone()
    artifact_sha256 = row[0]

    def poison(lane: ExtractionLane) -> None:
        recipe = extraction_recipe(lane)
        work = WorkEnvelope(
            task_id=task_key("doc", 2021, "captured-g1", artifact_sha256, recipe, lane),
            attempt_id=str(uuid.uuid4()),
            doc_id="doc",
            archive_year=2021,
            generation_id="captured-g1",
            artifact_sha256=artifact_sha256,
            artifact_path=str(tmp_path / "2021" / "pdfs" / "doc.pdf"),
            member="First Last",
            filing_date="2022-01-04",
            page_count=1,
            extraction_recipe=recipe,
            lane=lane,
        )
        db.work.register(work)
        db.conn.execute(
            "UPDATE extraction_work SET status='blocked', "
            "detail='bound artifact SHA-256 mismatch' WHERE task_id=?",
            [work.task_id],
        )

    for lane in (ExtractionLane.LOCAL, ExtractionLane.GLM):
        poison(lane)

    dispatched: list[ExtractionLane] = []

    def worker(work, spool):
        dispatched.append(work.lane)
        rows = [_local_transaction()] if work.lane is ExtractionLane.GLM else []
        return workers._publish(
            ResultBundle(
                work,
                ExtractionOutcome.CANDIDATE,
                rows,
                evidence={"artifact_verified": True, "engines": ["stub"]},
            ),
            spool,
        )

    monkeypatch.setattr(workers, "extract_document", worker)
    try:
        coordinator.run_pipeline(
            tmp_path,
            [2021],
            database=db,
            local_workers=1,
            glm_workers=1,
            refresh_recipe=True,
            extract_doc_ids=["doc"],
        )
        assert dispatched == [], (
            "named refresh requeued a generic blocked task; wrong-document must stay permanent"
        )
    finally:
        source.close()
        db.close()


def test_house_batch_keeps_siblings_of_a_row_with_a_finding():
    from analyzer.download import prepare_house_parse_batch

    path = Path("filing.pdf")
    rows = [
        _local_transaction(notification_date="2021-01-05"),  # notification after disclosure
        _local_transaction(notification_date="2021-01-04", source_row_id="pdftotext:l2"),
    ]
    frame, findings = prepare_house_parse_batch(
        {path: rows},
        {"filing": {"First": "First", "Last": "Last", "FilingDate": "2021-01-04"}},
        "generation", {"filing": "a" * 64},
    )
    assert len(frame) == 1
    assert "notification after disclosure" in findings["filing"]


def test_newly_acquired_house_pdf_populates_available_date_and_acceptance_datetime(tmp_path):
    import asyncio
    from analyzer.download import HousePdfAcquisition, prepare_house_parse_batch

    source, db = _source(tmp_path)
    acquired_ts = datetime(2026, 3, 25, 22, 45, 10)

    class FakeResponse:
        status = 200
        headers = {"ETag": '"v1"', "Last-Modified": "Wed, 25 Mar 2026 22:45:10 GMT"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def read(self):
            return b"%PDF-downloaded\n%%EOF"

    class FakeSession:
        def get(self, _url, **_kwargs):
            return FakeResponse()

    direct_pdf = tmp_path / "direct.pdf"
    before_utc = datetime.now(UTC).replace(tzinfo=None)
    direct = asyncio.run(
        source._download_pdf_async(FakeSession(), "direct", direct_pdf, "https://example.invalid/direct.pdf")
    )
    after_utc = datetime.now(UTC).replace(tzinfo=None)
    assert direct.status == DownloadStatus.SUCCESS
    assert direct.acquired_at_utc is not None
    assert direct.acquired_at_utc.tzinfo is None
    assert before_utc <= direct.acquired_at_utc <= after_utc

    metadata, _ = _acquired("ptr")
    metadata["filing_date"] = pd.Timestamp("2021-01-04")
    source._acquire_metadata_archive = MagicMock(
        return_value=(
            metadata,
            {
                "metadata_sha256": "meta-sha",
                "metadata_http_status": 200,
                "metadata_etag": None,
                "metadata_last_modified": None,
            },
        )
    )

    async def download(_session, doc_id, pdf_path, _url):
        content = b"%PDF-ptr\n%%EOF"
        pdf_path.write_bytes(content)
        return HousePdfAcquisition(
            doc_id=doc_id,
            status=DownloadStatus.SUCCESS,
            status_code=200,
            artifact_sha256=hashlib.sha256(content).hexdigest(),
            content_length=len(content),
            acquired_at_utc=acquired_ts,
        )

    source._download_pdf_async = download
    try:
        summary = source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        assert db.get_house_first_seen_utc(["ptr"]) == {"ptr": acquired_ts}
        source._save_parse_results(
            2021,
            [(tmp_path / "2021" / "pdfs" / "ptr.pdf", [_local_transaction()], ["pdfplumber"])],
            {"ptr": {"First": "First", "Last": "Last", "FilingDate": "2021-01-04"}},
            summary.generation_id,
        )
        stored = db.get_transactions_for_doc("ptr").iloc[0]
        assert stored["available_date"].date() == date(2026, 3, 25)
        assert stored["acceptance_datetime"].to_pydatetime() == acquired_ts

        no_ts_df, _ = prepare_house_parse_batch(
            {Path("ptr.pdf"): [_local_transaction()]},
            {"ptr": {"First": "First", "Last": "Last", "FilingDate": "2021-01-04"}},
            "gen-none",
            {"ptr": "a" * 64},
        )
        assert pd.isna(no_ts_df.iloc[0]["available_date"])
        assert pd.isna(no_ts_df.iloc[0]["acceptance_datetime"])

        tz_df, _ = prepare_house_parse_batch(
            {Path("ptr.pdf"): [_local_transaction()]},
            {"ptr": {"First": "First", "Last": "Last", "FilingDate": "2021-01-04"}},
            "gen-tz",
            {"ptr": "a" * 64},
            first_seen_by_doc={"ptr": datetime.fromisoformat("2026-03-25T22:45:10-05:00")},
        )
        assert tz_df.iloc[0]["available_date"] == date(2026, 3, 26)
        assert tz_df.iloc[0]["acceptance_datetime"].to_pydatetime() == datetime(2026, 3, 26, 3, 45, 10)
    finally:
        source.close()
        db.close()


def test_repromoting_house_archive_preserves_earliest_first_seen_utc(tmp_path):
    from analyzer.download import HousePdfAcquisition

    source, db = _source(tmp_path)
    first_seen = datetime(2024, 2, 1, 9, 15, 0)
    later_seen = datetime(2026, 5, 10, 14, 0, 0)
    pdf_bytes = b"%PDF-repromote\n%%EOF"
    sha = hashlib.sha256(pdf_bytes).hexdigest()

    meta1, provenance = _acquired("ptr")
    meta1["filing_date"] = pd.Timestamp("2021-01-04")
    meta2 = meta1.copy()
    meta2["first_name"] = "Updated"
    meta2["fetched_at"] = later_seen
    source._acquire_metadata_archive = MagicMock(
        side_effect=[(meta1, provenance), (meta2, provenance)]
    )
    acquisitions = iter([first_seen, later_seen])

    async def download(_session, doc_id, pdf_path, _url):
        pdf_path.write_bytes(pdf_bytes)
        return HousePdfAcquisition(
            doc_id=doc_id,
            status=DownloadStatus.SUCCESS,
            status_code=200,
            artifact_sha256=sha,
            content_length=len(pdf_bytes),
            acquired_at_utc=next(acquisitions),
        )

    source._download_pdf_async = download
    try:
        assert db.get_house_first_seen_utc([]) == {}
        g1 = source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        g2 = source.fetch_and_cache_pdfs(2021, refresh_metadata=True)
        assert db.get_house_first_seen_utc(["ptr"]) == {"ptr": first_seen}
        artifact_times = db.conn.execute(
            "SELECT generation_id, acquired_at FROM house_pdf_artifacts WHERE doc_id = 'ptr' ORDER BY generation_id"
        ).fetchall()
        assert dict(artifact_times) == {
            g1.generation_id: first_seen,
            g2.generation_id: first_seen,
        }

        source._save_parse_results(
            2021,
            [(tmp_path / "2021" / "pdfs" / "ptr.pdf", [_local_transaction()], ["pdfplumber"])],
            {"ptr": {"First": "Updated", "Last": "Last", "FilingDate": "2021-01-04"}},
            g2.generation_id,
        )
        stored = db.get_transactions_for_doc("ptr").iloc[0]
        assert stored["available_date"].date() == date(2024, 2, 1)
        assert stored["acceptance_datetime"].to_pydatetime() == first_seen

        # Fallback to house_generation_metadata.fetched_at when artifact has no acquired_at.
        meta_only_ts = datetime(2023, 7, 4, 12, 0, 0)
        db.conn.execute(
            "INSERT INTO house_generation_metadata (archive_year, generation_id, doc_id, filing_type, fetched_at) "
            "VALUES (2021, 'g-meta', 'meta-only', 'P', ?)",
            [meta_only_ts],
        )
        db.conn.execute(
            "INSERT INTO house_pdf_artifacts (archive_year, generation_id, doc_id, artifact_sha256, acquired_at) "
            "VALUES (2021, 'g-meta', 'meta-only', 'sha-meta', NULL)"
        )
        assert db.get_house_first_seen_utc(["meta-only", "absent"]) == {"meta-only": meta_only_ts}
    finally:
        source.close()
        db.close()


def test_acceptance_datetime_violations_scopes_late_check_to_form4_and_normalizes_tz(tmp_path):
    from analyzer.persistence.transaction_repository import acceptance_datetime_violations

    frame = pd.DataFrame([
        {
            "doc_id": "house-post-filing",
            "source": "house_pdf",
            "transaction_date": date(2021, 1, 2),
            "disclosure_date": date(2021, 1, 4),
            "acceptance_datetime": "2026-06-15T18:30:00+00:00",
        },
        {
            "doc_id": "house-too-early",
            "source": "house_pdf",
            "transaction_date": date(2021, 1, 2),
            "disclosure_date": date(2021, 1, 4),
            "acceptance_datetime": "2020-12-31T23:00:00Z",
        },
        {
            "doc_id": "form4-too-late",
            "source": "form4",
            "transaction_date": date(2021, 1, 2),
            "disclosure_date": date(2021, 1, 4),
            "acceptance_datetime": "2021-01-06T00:00:00-05:00",
        },
        {
            "doc_id": "form4-valid",
            "source": "form4",
            "transaction_date": date(2021, 1, 2),
            "disclosure_date": date(2021, 1, 4),
            "acceptance_datetime": "2021-01-04T23:00:00Z",
        },
    ])
    violations = acceptance_datetime_violations(frame)
    assert violations.tolist() == [False, True, True, False]

    db = Database(tmp_path / "upsert.duckdb")
    try:
        inserted = db.upsert_transactions(
            pd.DataFrame([{
                "doc_id": "missing-acc",
                "member": "Jane Doe",
                "ticker": "AAPL",
                "transaction_date": date(2021, 1, 2),
                "disclosure_date": date(2021, 1, 4),
                "transaction_type": "Purchase",
            }]),
            source="house_pdf",
        )
        assert inserted == 1
        assert db.conn.execute(
            "SELECT acceptance_datetime FROM transactions WHERE doc_id = 'missing-acc'"
        ).fetchone() == (None,)
    finally:
        db.close()
