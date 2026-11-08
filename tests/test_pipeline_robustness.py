import subprocess
import sys
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
from typer.testing import CliRunner

from analyzer.cli import app
from analyzer.persistence.database import Database
from analyzer.download import HouseFetchSummary, HouseTransactionSource
from analyzer.exceptions import DataSourceError
from analyzer.member_ranking.buyer_scoring import get_consensus_candidate_tickers
from analyzer.settings import Settings


def test_refresh_summary_is_scoped_to_requested_year(tmp_path):
    db = Database(tmp_path / "multi-year.duckdb")
    db.upsert_transactions(
        pd.DataFrame(
            [
                {
                    "doc_id": "2024-valid",
                    "member": "A",
                    "ticker": "AAA",
                    "transaction_date": "2024-12-30",
                    "disclosure_date": "2024-12-31",
                    "transaction_type": "Purchase",
                },
                {
                    "doc_id": "2024-invalid",
                    "member": "B",
                    "ticker": "BBB",
                    "transaction_date": "2025-01-02",
                    "disclosure_date": "2024-12-29",
                    "transaction_type": "Sale",
                },
                {
                    "doc_id": "2025-valid",
                    "member": "C",
                    "ticker": "CCC",
                    "transaction_date": "2025-12-30",
                    "disclosure_date": "2025-12-31",
                    "transaction_type": "Purchase",
                },
            ]
        ),
        source="house_pdf",
    )
    db.conn.execute(
        """
        INSERT INTO house_archive_generations (
            archive_year, generation_id, metadata_sha256,
            metadata_count, ptr_count, parse_status
        ) VALUES (2024, 'test-2024', 'sha', 0, 0, 'incomplete')
        """
    )
    ctx = MagicMock()
    ctx.transaction_source.db = db
    ctx.transaction_source.fetch_and_cache_pdfs.return_value = HouseFetchSummary(
        archive_year=2024,
        metadata_count=10,
        ptr_count=3,
        valid_pdf_count=3,
        downloaded_count=0,
        skipped_count=3,
        orphan_pdf_count=0,
    )

    try:
        with (
            patch("analyzer.cli.get_context", return_value=ctx),
            patch(
                "analyzer.ocr.coordinator.run_pipeline",
                return_value={"unresolved": 0, "missing_years": []},
            ),
        ):
            result = CliRunner().invoke(
                app, ["refresh", "--year", "2024"]
            )
    finally:
        db.close()

    assert result.exit_code == 0, result.output
    assert "Latest transaction date: 2024-12-30" in result.output
    assert "Latest disclosure date: 2024-12-31" in result.output
    assert "Excluded from analyses: 1 transaction(s)" in result.output
    assert "2025-12-30" not in result.output
    assert "2025-12-31" not in result.output


def _consensus_test_trades() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "member": ["Alice", "Bob", "Carol", "Future Bob"],
            "ticker": ["AAPL", "AAPL", "AAPL", "AAPL"],
            "transaction_date": pd.to_datetime(
                ["2025-05-19", "2025-05-21", "2025-05-24", "2025-06-04"]
            ),
            "disclosure_date": pd.to_datetime(
                ["2025-05-20", "2025-05-22", "2025-05-25", "2025-06-05"]
            ),
            "transaction_type": ["Purchase", "Purchase", "Purchase", "Purchase"],
            "instrument_type": ["stock", "stock", "stock", "stock"],
            "raw_asset_class": ["ST", "ST", "ST", "ST"],
            "ticker_origin": ["official", "official", "official", "official"],
        }
    )


def test_single_officer_purchase_reaches_scoring_candidate():
    # Consensus stays congressional-only: a lone officer purchase must NOT
    # become a candidate.
    as_of = date(2025, 6, 1)
    purchase = pd.DataFrame(
        {
            "member": ["Jane Doe"],
            "ticker": ["AAPL"],
            "transaction_date": pd.to_datetime(["2025-05-29"]),
            "disclosure_date": pd.to_datetime(["2025-05-30"]),
            "transaction_type": ["Purchase"],
            "instrument_type": ["Common Stock"],
            "source": ["form4"],
        }
    )
    assert (
        get_consensus_candidate_tickers(
            purchase, min_buyers=1, as_of_date=pd.Timestamp(as_of)
        )
        == []
    )

    congressional = purchase.copy()
    congressional["source"] = "house_pdf"
    assert get_consensus_candidate_tickers(
        congressional, min_buyers=1, as_of_date=pd.Timestamp(as_of)
    ) == ["AAPL"]



def test_refresh_stops_before_parse_and_backup_when_house_fetch_is_incomplete(
    tmp_path,
):
    db = Database(tmp_path / "incomplete.duckdb")
    ctx = MagicMock()
    ctx.transaction_source.db = db
    ctx.transaction_source.fetch_and_cache_pdfs.side_effect = DataSourceError(
        "Incomplete House archive 2026: 1/2 valid PTR PDFs; missing 1: 2002 (HTTP 503)"
    )

    try:
        with (
            patch("analyzer.cli.get_context", return_value=ctx),
            patch("analyzer.ocr.coordinator.run_pipeline") as parse_pipeline,
        ):
            result = CliRunner().invoke(app, ["refresh", "--year", "2026"])
    finally:
        db.close()

    assert result.exit_code == 1, result.output
    assert "missing 1: 2002 (HTTP 503)" in result.output
    parse_pipeline.assert_not_called()


def test_refresh_fails_closed_for_unresolved_house_ptr(tmp_path):
    class FakeDatabase:
        def __init__(self):
            self.conn = self
            self.mark_house_generation_parse_complete = MagicMock()

        def execute(self, *_args):
            return self

        def fetchone(self):
            return (0, 0, 0)

        def get_latest_house_generation(self, _year):
            return "generation-2024"

        def get_unresolved_house_doc_ids(self, _year, _generation):
            return ["P-123"]

    ctx = MagicMock()
    ctx.transaction_source.db = FakeDatabase()
    ctx.settings.data.data_dir = str(tmp_path)
    ctx.transaction_source.fetch_and_cache_pdfs.return_value = HouseFetchSummary(
        archive_year=2024,
        metadata_count=1,
        ptr_count=1,
        valid_pdf_count=1,
        downloaded_count=1,
        skipped_count=0,
        orphan_pdf_count=0,
    )

    with (
        patch("analyzer.cli.get_context", return_value=ctx),
        patch(
            "analyzer.ocr.coordinator.run_pipeline",
            return_value={"unresolved": 1, "missing_years": []},
        ),
    ):
        result = CliRunner().invoke(app, ["refresh", "--year", "2024"])

    assert result.exit_code == 1, result.output
    assert "1 unresolved PDFs (P-123)" in result.output
    assert "FAILED steps: parse:2024, unresolved_house:2024" in result.output
    ctx.transaction_source.db.mark_house_generation_parse_complete.assert_not_called()


def test_multi_year_refresh_retains_owner_after_fetch_failure_and_exits_incomplete(
    tmp_path,
):
    class FakeDatabase:
        def __init__(self):
            self.conn = self
            self.close = MagicMock()
            self.mark_house_generation_parse_complete = MagicMock()

        def execute(self, *_args):
            return self

        def fetchone(self):
            return (0, 0, 0)

        def get_latest_house_generation(self, _year):
            return "existing-generation"

        def get_unresolved_house_doc_ids(self, _year, _generation):
            return []

    first_year = date.today().year - 1
    years = [first_year, first_year + 1]
    ctx = MagicMock()
    databases = [FakeDatabase(), FakeDatabase(), FakeDatabase()]
    ctx.transaction_source.db = databases[0]
    ctx.price_source.db = databases[0]
    ctx.settings.data.data_dir = str(tmp_path)
    attempts = []

    def fetch(archive_year, **_kwargs):
        attempts.append((archive_year, ctx.transaction_source.db))
        if (
            archive_year == first_year
            and sum(year == first_year for year, _db in attempts) <= 2
        ):
            raise DataSourceError("injected fetch failure")
        return HouseFetchSummary(
            archive_year=archive_year,
            metadata_count=1,
            ptr_count=1,
            valid_pdf_count=1,
            downloaded_count=0,
            skipped_count=1,
            orphan_pdf_count=0,
        )

    ctx.transaction_source.fetch_and_cache_pdfs.side_effect = fetch
    with (
        patch("analyzer.cli.get_context", return_value=ctx),
        patch("analyzer.cli._HOUSE_PTR_FIRST_ARCHIVE_YEAR", first_year),
        patch(
            "analyzer.ocr.coordinator.run_pipeline",
            return_value={"unresolved": 0, "missing_years": []},
        ) as parse_pipeline,
    ):
        result = CliRunner().invoke(app, ["refresh", "--all-years"])

    assert result.exit_code == 1, result.output
    assert (
        "fetch failed years (kept previous generations): [" + str(first_year)
        in result.output
    )
    assert f"FAILED steps: fetch:{first_year}" in result.output
    assert [db for _year, db in attempts] == [databases[0]] * 3
    databases[0].close.assert_not_called()
    assert ctx.transaction_source.db is ctx.price_source.db is databases[0]
    parse_pipeline.assert_called_once()
    assert parse_pipeline.call_args.args[1] == years
    assert parse_pipeline.call_args.kwargs["database"] is databases[0]


def test_full_history_refresh_fetches_every_archive_before_parse(tmp_path):
    db = Database(tmp_path / "full-history.duckdb")
    ctx = MagicMock()
    ctx.transaction_source.db = db

    def summary(archive_year, **_kwargs):
        db.conn.execute(
            """
            INSERT INTO house_archive_generations (
                archive_year, generation_id, metadata_sha256,
                metadata_count, ptr_count, parse_status
            ) VALUES (?, ?, 'sha', 0, 0, 'incomplete')
            """,
            [archive_year, f"test-{archive_year}"],
        )
        return HouseFetchSummary(
            archive_year=archive_year,
            metadata_count=1,
            ptr_count=1,
            valid_pdf_count=1,
            downloaded_count=0,
            skipped_count=1,
            orphan_pdf_count=0,
        )

    ctx.transaction_source.fetch_and_cache_pdfs.side_effect = summary
    try:
        with (
            patch("analyzer.cli.get_context", return_value=ctx),
            patch(
                "analyzer.ocr.coordinator.run_pipeline",
                return_value={"unresolved": 0, "missing_years": []},
            ) as parse_pipeline,
        ):
            result = CliRunner().invoke(
                app, ["refresh", "--all-years"]
            )
    finally:
        db.close()

    assert result.exit_code == 0, result.output
    fetched_years = [
        call.args[0]
        for call in ctx.transaction_source.fetch_and_cache_pdfs.call_args_list
    ]
    parse_pipeline.assert_called_once()
    parsed_years = parse_pipeline.call_args.args[1]
    assert fetched_years == list(range(2015, date.today().year + 1))
    assert parsed_years == fetched_years
    assert all(
        call.kwargs["refresh_metadata"]
        for call in ctx.transaction_source.fetch_and_cache_pdfs.call_args_list
    )


def test_refresh_keeps_single_writer_during_acquisition_and_parse(tmp_path):
    db_path = tmp_path / "congress.duckdb"
    db = Database(db_path)
    db.conn.execute("CREATE TABLE writer_probe (value INTEGER)")
    db.conn.execute(
        """
        INSERT INTO house_archive_generations (
            archive_year, generation_id, metadata_sha256,
            metadata_count, ptr_count, parse_status
        ) VALUES (2025, 'probe-generation', 'sha', 0, 0, 'incomplete')
        """
    )
    settings = Settings(data={"data_dir": str(tmp_path), "parallel_workers": 1})
    source = HouseTransactionSource(settings, db=db)
    app_ctx = SimpleNamespace(
        settings=settings,
        transaction_source=source,
        price_source=SimpleNamespace(db=db),
    )
    summary = HouseFetchSummary(
        archive_year=2025,
        metadata_count=0,
        ptr_count=0,
        valid_pdf_count=0,
        downloaded_count=0,
        skipped_count=0,
        orphan_pdf_count=0,
        generation_id="probe-generation",
    )

    probe_code = (
        "import duckdb, sys; c=duckdb.connect(sys.argv[1]); "
        "c.execute('BEGIN TRANSACTION'); "
        "c.execute('INSERT INTO writer_probe VALUES (1)'); c.close()"
    )

    def writer_probe():
        return subprocess.run(
            [sys.executable, "-c", probe_code, str(db_path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

    acquisition_probe = []

    def fake_fetch(archive_year, **_kwargs):
        assert source.db.get_latest_house_generation(archive_year)
        acquisition_probe.append(writer_probe())
        return summary

    source.fetch_and_cache_pdfs = fake_fetch

    before = writer_probe()
    assert before.returncode != 0
    try:
        with (
            patch("analyzer.cli.get_context", return_value=app_ctx),
            patch(
                "analyzer.ocr.coordinator.run_pipeline",
                return_value={"unresolved": 0, "missing_years": []},
            ),
        ):
            result = CliRunner().invoke(
                app, ["refresh", "--year", "2025"]
            )
    finally:
        source.close()

    assert result.exit_code == 0, result.output
    assert acquisition_probe[0].returncode != 0
    assert source.db is db  # No owner replacement between acquisition and parsing.


