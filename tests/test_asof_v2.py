import ast
import importlib.util
from pathlib import Path
import subprocess
from types import SimpleNamespace
from datetime import date

import pandas as pd
import pytest

from analyzer import freshness
from analyzer.persistence import database
from analyzer.persistence.database import Database

pytestmark = pytest.mark.slow


def seed(db, *, doc="delayed", promoted="2026-08-01", accepted="2026-10-01",
         created="2026-08-02", disclosure="2026-08-03", ticker="JPM"):
    year = int(disclosure[:4])
    db.conn.execute("INSERT INTO house_archive_generations "
                    "(archive_year, generation_id, promoted_at) VALUES (?, ?, ?)",
                    [year, doc, promoted])
    db.conn.execute("INSERT INTO house_generation_metadata "
                    "(archive_year, generation_id, doc_id, filing_type) VALUES (?, ?, ?, 'P')",
                    [year, doc, doc])
    db.conn.execute("INSERT INTO house_pdf_artifacts "
                    "(archive_year, generation_id, doc_id, artifact_sha256) VALUES (?, ?, ?, 'sha')",
                    [year, doc, doc])
    row = dict(doc_id=doc, member="Jane Doe", ticker=ticker,
               transaction_date=disclosure, disclosure_date=disclosure,
               transaction_type="Purchase", chamber="house", source_record_id=doc,
               source_row_id="row1", official_filing_date=disclosure,
               ingestion_generation=doc, artifact_sha256="sha")
    db.upsert_transactions(pd.DataFrame([row]), source="house_pdf")
    db.conn.execute("UPDATE transactions SET created_at = ? WHERE doc_id = ?", [created, doc])
    db.parse_runs.upsert(doc_id=doc, year=year, parser_version="pdftotext", status="success",
                         engines_attempted="pdftotext", raw_row_count=1, transaction_count=1,
                         artifact_sha256="sha", ingestion_generation=doc)
    db.conn.execute("UPDATE pdf_parse_runs SET parsed_at = ?, rowset_created_at = NULL WHERE doc_id = ?", [accepted, doc])
    return row


@pytest.mark.parametrize("read_only", [False, True])
def test_delayed_parse_and_completion_fallback(tmp_path, read_only):
    path = tmp_path / "db.duckdb"
    db = Database(path)
    seed(db)
    db.close()
    db = Database(path, read_only=read_only)
    try:
        # Production metadata, incomplete promoted archive, immutable row and terminal run.
        assert len(db.get_transactions(2026)) == 1
        with db.canonical_as_of(date(2026, 9, 21)):
            assert db.get_transactions(2026).empty
            assert db.count_transactions_for_docs(["delayed"]) == {}
            assert db.conn.execute("SELECT COUNT(DISTINCT doc_id) FROM canonical_transactions").fetchone()[0] == 0
        with db.canonical_as_of(date(2026, 10, 1)):
            assert len(db.get_transactions(2026)) == 1
    finally:
        db.close()
    if read_only:
        return
    db = Database(path)
    try:
        db.conn.execute("DELETE FROM pdf_parse_runs")
        db.conn.execute("UPDATE house_archive_generations SET parse_status='complete', completed_at='2026-10-02'")
        with db.canonical_as_of(date(2026, 10, 1)):
            assert db.get_transactions(2026).empty
        with db.canonical_as_of(date(2026, 10, 2)):
            assert db.get_transactions(2026).empty  # completion is not source acceptance
        db.conn.execute("UPDATE house_archive_generations SET completed_at=NULL")
        with db.canonical_as_of(date(2026, 10, 3)):
            assert db.get_transactions(2026).empty  # no invented completion date
    finally:
        db.close()


def test_null_promotion_is_unknown_not_always_available(tmp_path):
    db = Database(tmp_path / "db.duckdb")
    try:
        seed(db, promoted=None)
        assert len(db.get_transactions(2026)) == 1  # unchanged live policy
        with db.canonical_as_of(date(2026, 10, 15)):
            assert db.get_transactions(2026).empty
    finally:
        db.close()


def test_replacement_preserves_accepted_rowset_and_terminal_history(tmp_path):
    db = Database(tmp_path / "db.duckdb")
    try:
        row = seed(db, accepted="2026-08-04")
        row["ticker"] = "MSFT"
        db.replace_transactions_for_docs(
            pd.DataFrame([row]), source="house_pdf", attempted_doc_ids=["delayed"],
            replacement_doc_ids=["delayed"], ingestion_generation="delayed",
            parse_runs=[dict(doc_id="delayed", year=2026, parser_version="pdftotext",
                             status="success", engines_attempted="pdftotext", raw_row_count=1,
                             transaction_count=1, artifact_sha256="sha", ingestion_generation="delayed")],
        )
        assert db.get_transactions(2026).ticker.tolist() == ["MSFT"]
        with db.canonical_as_of(date(2026, 9, 21)):
            assert db.get_transactions(2026).ticker.tolist() == ["JPM"]
        assert db.conn.execute("SELECT COUNT(*) FROM parse_run_versions").fetchone()[0] == 1
        assert db.conn.execute("SELECT COUNT(*) FROM transaction_versions").fetchone()[0] == 1
    finally:
        db.close()


def test_same_count_old_run_cannot_accept_new_rows(tmp_path):
    db = Database(tmp_path / "db.duckdb")
    try:
        seed(db, accepted="2026-08-04", created="2026-10-01")
        with db.canonical_as_of(date(2026, 10, 2)):
            assert db.get_transactions(2026).empty
    finally:
        db.close()


def test_one_parser_cannot_accept_another_parsers_delayed_rowset(tmp_path):
    db = Database(tmp_path / "db.duckdb")
    try:
        row = seed(db, accepted="2026-08-04")
        row.update(ticker="MSFT", source_row_id="ocr-row")
        db.upsert_transactions(pd.DataFrame([row]), source="gemini_ocr")
        db.conn.execute("UPDATE transactions SET created_at='2026-08-02' WHERE source='gemini_ocr'")
        db.parse_runs.upsert(doc_id="delayed", year=2026, parser_version="gemini-v1", status="success",
                             engines_attempted="gemini/v1", raw_row_count=1, transaction_count=1,
                             artifact_sha256="sha", ingestion_generation="delayed")
        db.conn.execute("UPDATE pdf_parse_runs SET parsed_at='2026-10-01' WHERE parser_version='gemini-v1'")
        with db.canonical_as_of(date(2026, 9, 21)):
            assert db.get_transactions(2026).ticker.tolist() == ["JPM"]
        with db.canonical_as_of(date(2026, 10, 1)):
            frame = db.get_transactions(2026)
            assert frame.ticker.tolist() == ["MSFT"]
            assert frame.source.tolist() == ["gemini_ocr"]
    finally:
        db.close()


def test_live_bytes_equal_independent_main_implementation(tmp_path):
    db = Database(tmp_path / "db.duckdb")
    try:
        seed(db)
        seed(db, doc="unknown", promoted=None, ticker="MSFT")
        actual = db.conn.execute("SELECT * FROM canonical_transactions ORDER BY id").fetchdf().to_csv(index=False).encode()
        # Compile the ORIGINAL main implementation, not a second call to patched SQL.
        source_ref = "main:src/analyzer/persistence/database.py"
        try:
            source = subprocess.check_output(["git", "show", source_ref], text=True)
        except subprocess.CalledProcessError:
            # Before this package move, the independent main implementation
            # lived at the analyzer root.
            source = subprocess.check_output(
                ["git", "show", "main:src/analyzer/database.py"], text=True
            )
        tree = ast.parse(source)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Database")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_init_canonical_transactions_view")
        constant = next((n for n in tree.body if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "_HOUSE_PARSE_SOURCE" for t in n.targets)), None)
        if constant is None:
            # Main may own the same fragment in its leaf after extraction.
            # Read that revision too, never substitute the working-tree value.
            fragments = subprocess.check_output(
                ["git", "show", "main:src/analyzer/sql_fragments.py"], text=True
            )
            constant = next(n for n in ast.parse(fragments).body if isinstance(n, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == "HOUSE_PARSE_SOURCE" for t in n.targets))
            constant.targets = [ast.Name(id="_HOUSE_PARSE_SOURCE", ctx=ast.Store())]
        namespace = vars(database).copy()
        exec(compile(ast.fix_missing_locations(ast.Module(body=[constant, method], type_ignores=[])), "main-oracle", "exec"), namespace)
        namespace[method.name](db)
        expected = db.conn.execute("SELECT * FROM canonical_transactions ORDER BY id").fetchdf().to_csv(index=False).encode()
        assert actual == expected
    finally:
        db.close()


def test_freshness_metrics_read_historical_rows_at_cutoff(tmp_path):
    db = Database(tmp_path / "db.duckdb")
    seed(db)
    cutoff = date(2026, 9, 21)
    try:
        result = freshness.source_freshness_metrics(SimpleNamespace(db=db), cutoff)
        assert result.recent_disclosures.sum() == 0
        assert result.latest_disclosure_date.isna().all()
        assert len(db.get_transactions(2026)) == 1
    finally:
        db.close()


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("ocr_status", ["error", "success"])
def test_completion_cannot_accept_failed_ocr_source(tmp_path, ocr_status):
    db = Database(tmp_path / "db.duckdb")
    try:
        row = seed(db, accepted="2026-08-04")
        row.update(ticker="MSFT", source_row_id="ocr-row")
        db.upsert_transactions(pd.DataFrame([row]), source="gemini_ocr")
        db.conn.execute("UPDATE transactions SET created_at='2026-08-02' WHERE source='gemini_ocr'")
        if ocr_status == "success":
            # A successful run with invalid rows is not acceptable either.
            db.conn.execute("UPDATE transactions SET official_filing_date=NULL WHERE source='gemini_ocr'")
        db.parse_runs.upsert(doc_id="delayed", year=2026, parser_version="gemini-v1", status=ocr_status,
                             engines_attempted="gemini/v1", raw_row_count=1, transaction_count=1,
                             artifact_sha256="sha", ingestion_generation="delayed")
        db.conn.execute("UPDATE pdf_parse_runs SET parsed_at='2026-08-04'")
        db.conn.execute("UPDATE house_archive_generations SET ptr_count=1")
        with db.canonical_as_of(date(2026, 9, 21)):
            assert db.get_transactions(2026).ticker.tolist() == ["JPM"]
        db.mark_house_generation_parse_complete(2026, "delayed")
        # Reproduce a completion recorded before T, not merely today's stamp.
        db.conn.execute("UPDATE house_archive_generations SET completed_at='2026-08-05'")
        with db.canonical_as_of(date(2026, 9, 21)):
            assert db.get_transactions(2026).ticker.tolist() == ["JPM"]
    finally:
        db.close()


def test_real_ticker_backfill_preserves_pre_correction_value(tmp_path, monkeypatch):
    from analyzer import asset_ticker_map

    # Exercise the real resolver and historical repair, not a host SEC cache.
    monkeypatch.setattr(
        asset_ticker_map, "_sec_company_name_index",
        lambda: {"MICROSOFT": frozenset({"MSFT"})},
    )
    path = tmp_path / "db.duckdb"
    db = Database(path)
    seed(db, accepted="2026-08-04", ticker=None)
    db.conn.execute("UPDATE transactions SET asset_description='Microsoft Corporation'")
    db.close()
    assert load_script("backfill_tickers").backfill_tickers(path, apply=True) == (1, 0)
    db = Database(path)
    try:
        assert db.get_transactions(2026).ticker.tolist() == ["MSFT"]
        assert db.conn.execute("SELECT COUNT(*) FROM transaction_versions").fetchone()[0] == 1
        with db.canonical_as_of(date.today()):
            assert db.get_transactions(2026).ticker.tolist() == ["MSFT"]
        with db.canonical_as_of(date(2026, 9, 21)):
            rows = db.get_transactions(2026)
            assert len(rows) == 1 and rows.ticker.isna().all()
    finally:
        db.close()

