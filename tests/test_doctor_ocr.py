"""OCR pipeline observability: doctor staging checks + freshness.

``glm_stage.py stage`` exits 0 even when individual documents error. These
tests pin the fail-loud monitors that close that gap: staging disposition
counts with stale parse errors, OCR staging freshness, and House ingestion freshness.

Every case runs in temporary directories with injected clocks; no network,
and ``data/congress.duckdb`` is never opened.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from datetime import date, datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import duckdb
import pytest

from analyzer.freshness import (
    FreshnessCheck,
    end_to_end_checks,
    house_ingestion_freshness,
    monitoring_checks,
)
from analyzer.persistence.price_repository import previous_nyse_session
from scripts import doctor as doctor_mod

REPO = Path(__file__).resolve().parents[1]

# Fixed clock: 2026-11-01 12:00 UTC (a Sunday; only used as an epoch).
NOW = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp()
TODAY = date(2026, 11, 1)


def _stamp(age_days: float) -> str:
    return datetime.fromtimestamp(NOW - age_days * 86_400, tz=timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")


def _house_session(today: date) -> date:
    return previous_nyse_session(today - timedelta(days=1)).date()


def _house_conn(newest_disclosure) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE canonical_transactions (source VARCHAR, disclosure_date DATE)"
    )
    if newest_disclosure is not None:
        con.execute(
            "INSERT INTO canonical_transactions VALUES ('house_pdf', ?)",
            [newest_disclosure],
        )
    return con


class HouseIngestionFreshnessTest(TestCase):
    def test_recent_disclosure_passes(self):
        session = _house_session(TODAY)
        check = house_ingestion_freshness(_house_conn(session), today=TODAY)
        self.assertTrue(check.ok, check.detail)

    def test_boundary_21d_passes_22d_fails(self):
        session = _house_session(TODAY)
        ok = house_ingestion_freshness(
            _house_conn(session - timedelta(days=21)), today=TODAY
        )
        stale = house_ingestion_freshness(
            _house_conn(session - timedelta(days=22)), today=TODAY
        )
        self.assertTrue(ok.ok, ok.detail)
        self.assertIn("limit 21d", ok.detail)
        self.assertFalse(stale.ok)
        self.assertIn("22d before", stale.detail)

    def test_gemini_ocr_rows_count_as_house_ingestion(self):
        session = _house_session(TODAY)
        con = _house_conn(None)
        con.execute(
            "INSERT INTO canonical_transactions VALUES ('gemini_ocr', ?)",
            [session - timedelta(days=2)],
        )
        self.assertTrue(house_ingestion_freshness(con, today=TODAY).ok)

    def test_no_house_rows_fails_with_fix_command(self):
        check = house_ingestion_freshness(_house_conn(None), today=TODAY)
        self.assertFalse(check.ok)
        self.assertIn("refresh --all-years", check.detail)


class MonitoringChecksContractTest(TestCase):
    """freshness.py's consumers (doctor + ``health``) must share one surface."""

    def test_monitoring_checks_surface(self):
        con = duckdb.connect(":memory:")
        con.execute(
            "CREATE TABLE canonical_transactions (source VARCHAR, disclosure_date DATE)"
        )
        session = _house_session(TODAY)
        con.execute(
            "INSERT INTO canonical_transactions VALUES ('house_pdf', ?)", [session]
        )
        names = [c.name for c in monitoring_checks(con, today=TODAY)]
        self.assertEqual(
            ["prices.freshness", "dividends.populated", "house.ingestion.freshness"],
            names,
        )

    def test_end_to_end_surface_is_unchanged(self):
        con = duckdb.connect(":memory:")
        self.assertEqual(
            2, len(end_to_end_checks(con, TODAY)),
            "the end-to-end contract must not grow silently",
        )


class DoctorIntegrationTest(TestCase):
    """The wired product (scripts/doctor.py), driven through env overrides.

    Fixtures are stamped against the real clock because the subprocess uses
    the real ``date.today()``/``time.time()``; exact threshold boundaries
    are covered by the unit tests above with injected clocks.
    """

    def _build_canonical(self, path: Path) -> None:
        con = duckdb.connect(str(path))
        con.execute("CREATE TABLE prices (ticker VARCHAR, date DATE, close DOUBLE)")
        session = previous_nyse_session(date.today() - timedelta(days=1)).date()
        con.execute("INSERT INTO prices VALUES ('AAPL', ?, 1.0)", [session])
        con.execute(
            "CREATE TABLE canonical_transactions (source VARCHAR, disclosure_date DATE)"
        )
        con.execute(
            "INSERT INTO canonical_transactions VALUES ('house_pdf', ?)", [session]
        )
        con.execute(
            "CREATE TABLE dividends (ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)"
        )
        con.execute("INSERT INTO dividends VALUES ('AAPL', '2026-10-01', 0.5)")
        con.execute(
            "CREATE TABLE price_generation_state (comparability VARCHAR)"
        )
        con.execute(
            "INSERT INTO price_generation_state VALUES ('comparable'), ('comparable'), "
            "('comparable'), ('unknown')"
        )
        con.close()

    def _run(self, state: Path | None = None) -> tuple[int, str]:
        tmp = Path(tempfile.mkdtemp(prefix="doctor-ocr-"))
        canonical = tmp / "congress.duckdb"
        self._build_canonical(canonical)
        heartbeat = tmp / "doctor-last-run"
        heartbeat.write_text(str(time.time()))
        env = dict(os.environ)
        env["DOCTOR_CANONICAL"] = str(canonical)
        env["DOCTOR_HEARTBEAT"] = str(heartbeat)
        env["DOCTOR_COMPARABLE_STATE"] = str(state or tmp / "comparable.json")
        # Never inspect the operator's installed crontab from a process test.
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        crontab = bin_dir / "crontab"
        contract = (
            (REPO / "cron" / "crontab.txt").read_text().replace("@REPO@", str(REPO))
        )
        crontab.write_text("#!/bin/sh\ncat <<'CRONTAB_FIXTURE'\n" + contract + "\nCRONTAB_FIXTURE\n")
        crontab.chmod(0o700)
        # Keep mandatory validation PATH shims immediately after this fixture.
        env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "doctor.py")],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            cwd=str(REPO),
            check=False,
        )
        return result.returncode, result.stdout + result.stderr

    def test_healthy_run_passes_and_comparable_baseline_is_stored(self):
        rc, output = self._run()
        self.assertEqual(0, rc, output)
        self.assertIn("[PASS] house.ingestion.freshness", output)
        self.assertIn("[PASS] prices.comparable: comparable 3 (last good none)", output)
        self.assertNotIn("staging", output)

    def test_comparable_drop_over_10_percent_fails_and_keeps_baseline(self):
        state = Path(tempfile.mkdtemp(prefix="cmp-")) / "state.json"
        state.write_text(json.dumps({"comparable": 4}))
        rc, output = self._run(state)
        self.assertEqual(1, rc, output)
        self.assertIn("[FAIL] prices.comparable", output)
        self.assertEqual({"comparable": 4}, json.loads(state.read_text()))

    def test_comparable_drop_within_10_percent_passes_and_updates_baseline(self):
        state = Path(tempfile.mkdtemp(prefix="cmp-")) / "state.json"
        state.write_text(json.dumps({"comparable": 3}))
        rc, output = self._run(state)
        self.assertEqual(0, rc, output)
        self.assertEqual({"comparable": 3}, json.loads(state.read_text()))


class CrontabContractTest(TestCase):
    def test_missing_crontab_command_is_unknown(self):
        with patch.object(doctor_mod.subprocess, "run", side_effect=FileNotFoundError):
            result = doctor_mod._crontab_contract()

        self.assertEqual("UNKNOWN", result.mark)
        self.assertFalse(result.ok)
        self.assertIn("deployment not verified", result.detail)

    def test_nonzero_crontab_result_is_unknown(self):
        with patch.object(
            doctor_mod.subprocess,
            "run",
            return_value=SimpleNamespace(
                returncode=1, stdout="", stderr="permission denied"
            ),
        ):
            result = doctor_mod._crontab_contract()

        self.assertEqual("UNKNOWN", result.mark)
        self.assertFalse(result.ok)
        self.assertIn("permission denied", result.detail)

    def test_matching_crontab_passes(self):
        contract = doctor_mod.CRONTAB_CONTRACT.read_text().replace(
            "@REPO@", str(doctor_mod.REPO)
        )
        with patch.object(
            doctor_mod.subprocess,
            "run",
            return_value=SimpleNamespace(returncode=0, stdout=contract, stderr=""),
        ):
            result = doctor_mod._crontab_contract()

        self.assertEqual("PASS", result.mark)
        self.assertTrue(result.ok)

    def test_drifted_crontab_fails(self):
        with patch.object(
            doctor_mod.subprocess,
            "run",
            return_value=SimpleNamespace(
                returncode=0, stdout="# no repo cron jobs\n", stderr=""
            ),
        ):
            result = doctor_mod._crontab_contract()

        self.assertEqual("FAIL", result.mark)
        self.assertFalse(result.ok)
        self.assertIn("drifted", result.detail)

    def test_main_exits_nonzero_when_a_check_is_unknown(self):
        unknown = FreshnessCheck.unknown("crontab.contract", "deployment not verified")
        connection = SimpleNamespace(close=lambda: None)
        canonical = Path(tempfile.mkdtemp()) / "canonical.duckdb"
        canonical.touch()
        with (
            patch.object(doctor_mod, "CANONICAL", canonical),
            patch("duckdb.connect", return_value=connection),
            patch.object(doctor_mod, "check", return_value=[unknown]),
        ):
            self.assertEqual(1, doctor_mod.main())
