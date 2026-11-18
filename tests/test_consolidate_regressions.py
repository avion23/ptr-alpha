from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

import pandas as pd
import pytest

from analyzer.download import PARSE_VERSION, validated_pdf_sha256
from analyzer.parsing.metadata import consolidate_transactions
from .test_download import _source


def _tx(day="2021-01-02", row="r1"):
    return dict(transaction_date=day, source_row_id=row, ticker="AAPL",
                transaction_type="Purchase", asset_description="Apple")


LOOKUP = {"doc": dict(First="Jane", Last="Doe", FilingDate="2021-01-03")}


def test_notification_survives_consolidation_and_normalization_without_fallback():
    from analyzer.persistence.transaction_repository import normalize_frame
    transactions = [_tx(row="r1"), _tx(row="r2")]
    transactions[0]["notification_date"] = "01/02/2021"
    transactions[0]["asset_description"] = "Private LLC [OL] Description: convertible SAFE"
    transactions[0]["instrument_type"] = "private"
    result = normalize_frame(
        consolidate_transactions({Path("doc.pdf"): transactions}, LOOKUP),
        deduplicate=False,
    )
    assert len(result) == 2
    assert result.iloc[0]["notification_date"] == pd.Timestamp("2021-01-02")
    assert pd.isna(result.iloc[1]["notification_date"])
    assert result.iloc[0]["instrument_type"] == "private"
    assert result.iloc[0]["asset_description"] == transactions[0]["asset_description"]


@pytest.mark.parametrize("partial", [True, False])
def test_dropped_rows_leave_out_only_themselves(tmp_path, partial):
    source, db = _source(tmp_path)
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-test\n%%EOF")
    old = consolidate_transactions({path: [_tx()]}, LOOKUP)
    old["ticker"] = "MSFT"
    db.upsert_transactions(old, source="house_pdf")
    rows = ([_tx()] if partial else []) + [_tx("invalid", "r2")]
    try:
        source._save_parse_results(2021, [(path, rows, ["pdfplumber"])], LOOKUP, "legacy-untracked-2021")
        run = db.conn.execute("SELECT status, raw_row_count FROM pdf_parse_runs WHERE doc_id='doc'").fetchone()
        if partial:
            # Admission is per row: the row with an invalid date is left out, its sibling is kept.
            assert run == ("success", len(rows))
            assert db.conn.execute(
                "SELECT COUNT(*) FROM transactions WHERE doc_id='doc' AND ingestion_generation='legacy-untracked-2021'"
                " AND source='house_pdf'"
            ).fetchone()[0] == 1
        else:
            assert run == ("error", len(rows))
            assert db.get_transactions_for_doc("doc")["ticker"].tolist() == ["MSFT"]
        artifact_hash = validated_pdf_sha256(path)
        assert artifact_hash is not None
        assert partial or not db.parse_runs.get_cached_doc_ids(
            year=2021, parser_version=PARSE_VERSION,
            artifact_hashes={"doc": artifact_hash},
            ingestion_generation="legacy-untracked-2021",
        )
    finally:
        source.close()
        db.close()


@pytest.mark.parametrize("dates", [("01/02/2021", "2021-01-02"), ("2021-01-02", "01/02/2021")])
def test_mixed_dates_survive(dates):
    lookup = {str(i): dict(First="Jane", Last="Doe", FilingDate=day) for i, day in enumerate(dates)}
    result = consolidate_transactions({Path(f"{i}.pdf"): [_tx(day)] for i, day in enumerate(dates)}, lookup)
    assert len(result) == 2
    assert result.transaction_date.eq(pd.Timestamp("2021-01-02")).all()
    assert result.disclosure_date.eq(pd.Timestamp("2021-01-02")).all()


@pytest.mark.parametrize("interrupted", [False, True])
def test_batch_publishes_once_on_success_and_preserves_rows_on_failure(tmp_path, monkeypatch, interrupted):
    from analyzer.ocr import common, coordinator, workers
    from analyzer.ocr.contracts import ExtractionOutcome, ResultBundle

    source, db = _source(tmp_path)
    source.parallel_workers = 2
    pdf_dir = tmp_path / "2021" / "pdfs"
    pdf_dir.mkdir(parents=True)
    for doc in ("slow", "fast"):
        (pdf_dir / f"{doc}.pdf").write_bytes(b"%PDF-test\n%%EOF")
    db.conn.execute("INSERT INTO house_archive_generations (archive_year, generation_id, metadata_count, ptr_count) VALUES (2021, 'g', 2, 2)")
    for doc in ("slow", "fast"):
        digest = validated_pdf_sha256(pdf_dir / f"{doc}.pdf")
        db.conn.execute("INSERT INTO house_generation_metadata (archive_year, generation_id, doc_id, first_name, last_name, filing_date, filing_type) VALUES (2021, 'g', ?, 'Jane', 'Doe', '2021-01-03', 'P')", [doc])
        db.conn.execute("INSERT INTO house_pdf_artifacts (archive_year, generation_id, doc_id, artifact_sha256) VALUES (2021, 'g', ?, ?)", [doc, digest])
    monkeypatch.setattr(common, "pdf_page_count", lambda _: 1)
    monkeypatch.setattr(coordinator, "ProcessPoolExecutor", lambda slots, **kwargs: ThreadPoolExecutor(slots))
    admitted = threading.Event()
    ingest = coordinator._ingest_registered
    publications = []
    publish = db.publish_snapshot

    def ingested(database, result, *args, **kwargs):
        state = ingest(database, result, *args, **kwargs)
        if result.work.doc_id == "fast":
            admitted.set()
        return state

    def published():
        state = publish()
        publications.append(state)
        return state

    monkeypatch.setattr(coordinator, "_ingest_registered", ingested)
    monkeypatch.setattr(db, "publish_snapshot", published)

    def worker(work, spool):
        if work.doc_id == "slow":
            assert admitted.wait(10), "fast rowset was not admitted while another worker stalled"
            assert not publications, "batch published before its last worker finished"
            if interrupted:
                raise RuntimeError("interrupted batch")
        return workers._publish(ResultBundle(work, ExtractionOutcome.CANDIDATE, [_tx()],
            evidence={"artifact_verified": True, "engines": ["pdftotext"]}), spool)

    monkeypatch.setattr(workers, "extract_document", worker)
    try:
        if interrupted:
            with pytest.raises(RuntimeError, match="interrupted batch"):
                coordinator.run_pipeline(tmp_path, [2021], database=db, local_workers=2)
        else:
            coordinator.run_pipeline(tmp_path, [2021], database=db, local_workers=2)
        assert len(publications) == (0 if interrupted else 1)
        assert len(db.get_transactions_for_doc("fast")) == 1
        assert db.conn.execute("SELECT status FROM pdf_parse_runs WHERE doc_id='fast'").fetchone() == ("success",)
        assert db.work.status()["by_state"] == ({"accepted": 1, "running": 1} if interrupted else {"accepted": 2})
    finally:
        source.close()
        db.close()
