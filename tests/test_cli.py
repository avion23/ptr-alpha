"""Smoke tests for analyzer.cli module."""

import unittest
import os
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
from typer.testing import CliRunner

from analyzer.cli import app


class TestHouseRefreshOwnership(unittest.TestCase):
    def test_acquisition_retains_borrowed_owner_on_success_and_failure(self):
        from analyzer.persistence.database import Database
        from analyzer.persistence.ownership import OwnershipError
        from analyzer.house_refresh import acquire_house_archives

        with TemporaryDirectory() as directory:
            path = Path(directory) / "congress.duckdb"
            with Database(path) as owner:
                for fails in (False, True):
                    with self.subTest(fails=fails):
                        summary = SimpleNamespace(archive_year=2026)

                        def fetch(year, _fails=fails, _summary=summary, **kwargs):
                            self.assertEqual(year, 2026)
                            self.assertEqual(owner.conn.execute("SELECT 1").fetchone(), (1,))
                            with self.assertRaises(OwnershipError):
                                Database(path)
                            if _fails:
                                raise ValueError("acquisition failed")
                            return _summary

                        source = SimpleNamespace(db=owner, fetch_and_cache_pdfs=fetch)
                        result = acquire_house_archives(source, [2026], all_years=False, refresh_metadata=False, current_year=2026)
                        self.assertEqual(result.success, not fails)
                        self.assertIs(source.db, owner)
                        self.assertEqual(owner.conn.execute("SELECT 1").fetchone(), (1,))
                        if fails:
                            self.assertIsInstance(result.error, ValueError)
                        else:
                            self.assertEqual(result.data, [summary])


class TestCliApp(unittest.TestCase):
    def test_pipeline_defaults_disable_billable_lanes_and_status_starts_no_workers(self):
        import json

        summary = {"unresolved": 0, "missing_years": [], "completed_attempts": 7}
        with patch("analyzer.ocr.coordinator.run_pipeline", return_value=summary) as run:
            result = self.runner.invoke(app, ["pipeline", "--data-dir", "fixture-data", "--year", "2024"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.output), summary)
        run.assert_called_once_with("fixture-data", [2024], local_workers=3,
                                    gemini_workers=0, glm_workers=0,
                                    refresh_recipe=False)
        with (
            patch("analyzer.ocr.coordinator.run_pipeline") as run,
            patch("analyzer.ocr.coordinator.pipeline_status", return_value=summary) as status,
        ):
            result = self.runner.invoke(app, ["pipeline", "--status", "--data-dir", "fixture-data"])
        self.assertEqual(result.exit_code, 0, result.output)
        status.assert_called_once_with("fixture-data", years=None)
        run.assert_not_called()

    def setUp(self):
        self.runner = CliRunner()

    def test_parser_policy_is_owned_and_restored_by_invocation(self):
        for previous in (None, "0", "1"):
            with self.subTest(previous=previous), patch.dict(os.environ):
                os.environ.pop("PTR_SKIP_DOCLING", None)
                if previous is not None:
                    os.environ["PTR_SKIP_DOCLING"] = previous
                observed = []
                with patch("analyzer.cli.setup_logging", side_effect=lambda _: observed.append(os.environ.get("PTR_SKIP_DOCLING"))):
                    result = self.runner.invoke(app, ["health", "--window-days", "0"])
                self.assertNotEqual(result.exit_code, 0)
                self.assertEqual(observed, [previous if previous is not None else "1"])
                self.assertEqual(os.environ.get("PTR_SKIP_DOCLING"), previous)


    def test_health_reports_metrics_and_succeeds_when_both_chambers_are_in_window(self):
        metrics = pd.DataFrame(
            [
                {
                    "chamber": "House",
                    "latest_disclosure_date": date(2026, 9, 10),
                    "latest_disclosure_age_days": 1,
                    "candidate_window_days": 28,
                    "recent_disclosures": 4,
                    "coverage_state": "in_window",
                },
                {
                    "chamber": "Senate",
                    "latest_disclosure_date": date(2026, 9, 9),
                    "latest_disclosure_age_days": 2,
                    "candidate_window_days": 28,
                    "recent_disclosures": 3,
                    "coverage_state": "in_window",
                },
            ]
        )
        with (
            patch("analyzer.cli.get_context", return_value=MagicMock()),
            patch("analyzer.cli.source_freshness_metrics", return_value=metrics),
        ):
            result = self.runner.invoke(
                app, ["health", "--as-of", "2026-09-11", "--window-days", "28"]
            )

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("House", result.output)
        self.assertIn("Senate", result.output)
        self.assertIn("in_window", result.output)

    def test_health_fails_monitoring_when_a_chamber_is_outside_window(self):
        metrics = pd.DataFrame(
            [
                {
                    "chamber": "House",
                    "latest_disclosure_date": date(2026, 8, 3),
                    "latest_disclosure_age_days": 39,
                    "candidate_window_days": 28,
                    "recent_disclosures": 0,
                    "coverage_state": "outside_window",
                },
                {
                    "chamber": "Senate",
                    "latest_disclosure_date": date(2026, 9, 9),
                    "latest_disclosure_age_days": 2,
                    "candidate_window_days": 28,
                    "recent_disclosures": 3,
                    "coverage_state": "in_window",
                },
            ]
        )
        with (
            patch("analyzer.cli.get_context", return_value=MagicMock()),
            patch("analyzer.cli.source_freshness_metrics", return_value=metrics),
        ):
            result = self.runner.invoke(app, ["health", "--as-of", "2026-09-11"])

        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("outside_window", result.output)


    def test_official_refresh_succeeds_when_no_documents_remain(self):
        mock_ctx = MagicMock()
        fetchone = mock_ctx.transaction_source.db.conn.execute.return_value.fetchone
        fetchone.side_effect = [
            (10,),
            (10,),
            (10,),
            (10,),
            (date(2026, 8, 1), date(2026, 8, 2), 0),
        ]
        mock_ctx.transaction_source.fetch_and_cache_pdfs.return_value = MagicMock(
            archive_year=2026,
            metadata_count=10,
            ptr_count=10,
            valid_pdf_count=10,
            downloaded_count=0,
            skipped_count=10,
            orphan_pdf_count=0,
            removed_doc_count=0,
            quarantined_pdf_count=0,
            generation_id="generation-2026",
            generation_status="acquired",
        )
        mock_ctx.transaction_source.db.get_unresolved_house_doc_ids.return_value = []
        mock_ctx.transaction_source.db.get_latest_house_generation.return_value = (
            "generation-2026"
        )
        with (
            patch("analyzer.cli.get_context", return_value=mock_ctx),
            patch(
                "analyzer.ocr.coordinator.run_pipeline",
                return_value={"unresolved": 0, "missing_years": []},
            ),
        ):
            result = self.runner.invoke(app, ["refresh", "--year", "2026"])

        self.assertEqual(result.exit_code, 0, result.output)


    def test_parse_fails_when_documents_remain_even_if_other_results_committed(self):
        mock_ctx = MagicMock()
        mock_ctx.settings.data.data_dir = "data"

        with (
            patch("analyzer.cli.get_context", return_value=mock_ctx),
            patch(
                "analyzer.ocr.coordinator.run_pipeline",
                return_value={"unresolved": 1, "missing_years": [], "completed_attempts": 3},
            ) as run,
        ):
            result = self.runner.invoke(app, ["parse", "--gemini-ocr"])

        self.assertEqual(result.exit_code, 1, result.output)
        self.assertEqual(run.call_args.kwargs["gemini_workers"], 1)
        self.assertIs(run.call_args.kwargs["database"], mock_ctx.transaction_source.db)


if __name__ == "__main__":
    unittest.main()


class TestHealthEndToEndFreshness(unittest.TestCase):
    """health must surface the canonical end-product surface (prices,
    dividends, house ingestion, ocr staging) — the surface the 2026-10-18 incident showed
    was measured nowhere. Coverage stays the default exit-code driver;
    --strict-freshness folds end-product failures into the exit code."""

    def setUp(self):
        self.runner = CliRunner()
        self.metrics = pd.DataFrame(
            [
                {
                    "chamber": "House",
                    "latest_disclosure_date": date(2026, 9, 10),
                    "latest_disclosure_age_days": 1,
                    "candidate_window_days": 28,
                    "recent_disclosures": 4,
                    "coverage_state": "in_window",
                },
                {
                    "chamber": "Senate",
                    "latest_disclosure_date": date(2026, 9, 9),
                    "latest_disclosure_age_days": 2,
                    "candidate_window_days": 28,
                    "recent_disclosures": 3,
                    "coverage_state": "in_window",
                },
            ]
        )

    def _invoke(self, *extra, freshness):
        with (
            patch("analyzer.cli.get_context", return_value=MagicMock()),
            patch("analyzer.cli.source_freshness_metrics", return_value=self.metrics),
            patch("analyzer.cli.end_to_end_freshness", return_value=freshness),
        ):
            return self.runner.invoke(
                app, ["health", "--as-of", "2026-09-11", *extra]
            )

    def test_freshness_table_printed_by_default_without_gating_exit(self):
        from analyzer.freshness import FreshnessCheck

        failing = [
            FreshnessCheck("dividends.populated", "dividends rows: 0", False),
            FreshnessCheck("prices.freshness", "1 sessions back", True),
        ]
        result = self._invoke(freshness=failing)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("end-to-end freshness", result.output)
        self.assertIn("[FAIL] dividends.populated", result.output)

    def test_strict_freshness_fails_the_command(self):
        from analyzer.freshness import FreshnessCheck

        failing = [FreshnessCheck("dividends.populated", "dividends rows: 0", False)]
        result = self._invoke("--strict-freshness", freshness=failing)
        self.assertEqual(result.exit_code, 1, result.output)

    def test_strict_freshness_fails_unknown_dividend_coverage(self):
        from analyzer.freshness import FreshnessCheck

        unknown = [
            FreshnessCheck.unknown(
                "dividends.freshness", "no completeness evidence"
            )
        ]
        result = self._invoke("--strict-freshness", freshness=unknown)
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("[UNKNOWN] dividends.freshness", result.output)

    def test_unavailable_monitor_context_is_unknown(self):
        from analyzer.cli import end_to_end_freshness

        checks = end_to_end_freshness(
            SimpleNamespace(transaction_source=None), date(2026, 11, 9)
        )
        self.assertEqual("UNKNOWN", checks[0].mark)
        self.assertFalse(checks[0].ok)

    def test_strict_freshness_passes_when_all_checks_ok(self):
        from analyzer.freshness import FreshnessCheck

        passing = [FreshnessCheck("prices.freshness", "0 sessions back", True)]
        result = self._invoke("--strict-freshness", freshness=passing)
        self.assertEqual(result.exit_code, 0, result.output)

    def test_freshness_breakage_surfaces_as_data_not_crash(self):
        from analyzer.freshness import FreshnessCheck

        broken = [FreshnessCheck("end_to_end", "unavailable: BoomError: x", False)]
        result = self._invoke(freshness=broken)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("unavailable", result.output)
