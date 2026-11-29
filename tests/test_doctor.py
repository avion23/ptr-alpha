"""Integration: scripts/doctor.py end to end against a synthetic canonical.

The 2026-10-18 fix shipped doctor.py with no tests and its merge sibling
crashed on first real use (ATTACH parameter binding). This runs the actual
script in a subprocess so the wired product, not a reimplementation, is what
is verified."""

import os
from pathlib import Path
import subprocess
import sys
from datetime import date, timedelta
import tempfile
from unittest import TestCase

import duckdb

from .conftest import seed_price

REPO = Path(__file__).resolve().parents[1]


def _build_canonical(path: Path, *, freeze_tickers: bool = False) -> None:
    con = duckdb.connect(str(path))
    from analyzer.persistence.price_repository import PRICE_BASIS, previous_nyse_session

    fresh = previous_nyse_session(date.today() - timedelta(days=1)).date()
    seed_price(con, "AAPL", fresh)
    if freeze_tickers:
        stale = fresh - timedelta(days=45)
        for ticker in ("OTIS", "LLY"):
            seed_price(con, ticker, stale)
            con.execute(
                "INSERT INTO price_generations(ticker, generation, basis, value_hash) "
                "VALUES (?, 'alt', ?, 'h')",
                [ticker, PRICE_BASIS],
            )
            con.execute(
                "INSERT INTO price_generation_values "
                "(ticker, generation, date, close, adjustment_factor, basis) "
                "VALUES (?, 'alt', ?, 2.0, 1.0, ?)",
                [ticker, fresh, PRICE_BASIS],
            )
            con.execute(
                "UPDATE price_generation_state SET alternate_generation = 'alt' WHERE ticker = ?",
                [ticker],
            )
    con.execute(
        "CREATE TABLE canonical_transactions (source VARCHAR, disclosure_date DATE)"
    )
    con.execute(
        "INSERT INTO canonical_transactions VALUES ('house_pdf', ?)",
        [fresh],
    )
    con.close()


class DoctorIntegrationTest(TestCase):
    def _run(
        self,
        canonical: Path,
        *,
        extra_args: list[str] | None = None,
    ) -> tuple[int, str]:
        env = dict(os.environ)
        env["DOCTOR_CANONICAL"] = str(canonical)
        env["DOCTOR_COMPARABLE_STATE"] = str(canonical.parent / "comparable.json")
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "doctor.py"), *(extra_args or [])],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            cwd=str(REPO),
            check=False,
        )
        return result.returncode, result.stdout + result.stderr

    def test_healthy_canonical_passes_checks(self):
        tmp = Path(tempfile.mkdtemp(prefix="doctor-canon-"))
        canonical = tmp / "congress.duckdb"
        _build_canonical(canonical)
        rc, output = self._run(canonical)
        self.assertEqual(0, rc, output)
        self.assertIn("[PASS] prices.freshness", output)
        self.assertIn("[PASS] house.ingestion.freshness", output)
        self.assertIn("[PASS] prices.comparable", output)
        self.assertNotIn("dividends.populated", output)
        self.assertNotIn("doctor.alive", output)
        self.assertNotIn("crontab.contract", output)
        self.assertNotIn("unavailable", output)  # synthetic schema is sufficient

    def test_frozen_prices_fail(self):
        tmp = Path(tempfile.mkdtemp(prefix="doctor-canon-"))
        canonical = tmp / "congress.duckdb"
        _build_canonical(canonical, freeze_tickers=True)
        rc, output = self._run(canonical)
        self.assertEqual(1, rc, output)
        self.assertIn("[FAIL] prices.freshness", output)
        self.assertIn("active frozen behind alternate", output)

    def test_missing_canonical_fails(self):
        tmp = Path(tempfile.mkdtemp(prefix="doctor-canon-"))
        rc, output = self._run(tmp / "missing.duckdb")
        self.assertEqual(1, rc, output)
        self.assertIn("canonical database missing", output)
