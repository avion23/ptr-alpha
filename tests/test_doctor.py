"""Integration: scripts/doctor.py end to end against a synthetic canonical.

The 2026-10-18 fix shipped doctor.py with no tests and its merge sibling
crashed on first real use (ATTACH parameter binding). This runs the actual
script in a subprocess so the wired product, not a reimplementation, is what
is verified."""

import os
from pathlib import Path
import subprocess
import sys
from datetime import date, datetime, timedelta, timezone
import tempfile
from unittest import TestCase

import duckdb

from .conftest import seed_price

REPO = Path(__file__).resolve().parents[1]


def _install_crontab_fixture(root: Path, env: dict[str, str]) -> None:
    bin_dir = root / "bin"
    bin_dir.mkdir()
    crontab = bin_dir / "crontab"
    # The jobs are installed for the main checkout, also when the tests run in a worktree.
    sys.path.insert(0, str(REPO))
    from scripts.doctor import installed_checkout

    contract = (REPO / "cron" / "crontab.txt").read_text().replace(
        "@REPO@", str(installed_checkout(REPO))
    )
    crontab.write_text(
        "#!/bin/sh\ncat <<'CRONTAB_FIXTURE'\n" + contract + "\nCRONTAB_FIXTURE\n"
    )
    crontab.chmod(0o700)
    # Keep caller-provided guard shims after this fixture.
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]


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
                "INSERT INTO price_generation_values VALUES (?, 'alt', ?, 2.0, 1.0, ?)",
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
        heartbeat_age_s: int | None,
        *,
        extra_args: list[str] | None = None,
        heartbeat_path: Path | None = None,
    ) -> tuple[int, str, Path]:
        env = dict(os.environ)
        env["DOCTOR_CANONICAL"] = str(canonical)
        env["DOCTOR_COMPARABLE_STATE"] = str(canonical.parent / "comparable.json")
        alerts = Path(tempfile.mkdtemp(prefix="doctor-alerts-"))
        heartbeat = heartbeat_path or (alerts / "doctor-last-run")
        if heartbeat_age_s is not None:
            heartbeat.write_text(str(datetime.now(timezone.utc).timestamp()))
            stamp = datetime.now(timezone.utc).timestamp() - heartbeat_age_s
            os.utime(heartbeat, (stamp, stamp))
        env["DOCTOR_HEARTBEAT"] = str(heartbeat)
        staging_root = alerts / "glm-backlog"
        staging_root.mkdir()
        env["DOCTOR_STAGING_ROOT"] = str(staging_root)
        _install_crontab_fixture(alerts, env)
        result = subprocess.run(
            [sys.executable, str(REPO / "scripts" / "doctor.py"), *(extra_args or [])],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            cwd=str(REPO),
            check=False,
        )
        return result.returncode, result.stdout + result.stderr, heartbeat

    def test_fed_pipeline_and_fresh_heartbeat_pass_contract_checks(self):
        tmp = Path(tempfile.mkdtemp(prefix="doctor-canon-"))
        canonical = tmp / "congress.duckdb"
        _build_canonical(canonical)
        rc, output, _ = self._run(canonical, heartbeat_age_s=0)
        self.assertEqual(0, rc, output)
        self.assertIn("[PASS] prices.freshness", output)
        self.assertNotIn("dividends.populated", output)
        self.assertIn("[PASS] doctor.alive", output)
        self.assertIn("[PASS] crontab.contract", output)
        self.assertIn("match cron/crontab.txt", output)
        self.assertNotIn("unavailable", output)  # synthetic schema is sufficient

    def test_frozen_prices_and_dead_heartbeat_fail(self):
        tmp = Path(tempfile.mkdtemp(prefix="doctor-canon-"))
        canonical = tmp / "congress.duckdb"
        _build_canonical(canonical, freeze_tickers=True)
        rc, output, _ = self._run(canonical, heartbeat_age_s=48 * 3600)
        self.assertEqual(1, rc, output)
        self.assertIn("[FAIL] prices.freshness", output)
        self.assertIn("active frozen behind alternate", output)
        self.assertIn("[FAIL] doctor.alive", output)
        self.assertIn("48.0h old", output)

    def test_never_fired_heartbeat_fails_closed(self):
        tmp = Path(tempfile.mkdtemp(prefix="doctor-canon-"))
        canonical = tmp / "congress.duckdb"
        _build_canonical(canonical)
        heartbeat = tmp / "absent-heartbeat"
        rc, output, _ = self._run(canonical, heartbeat_age_s=None, heartbeat_path=heartbeat)
        self.assertEqual(1, rc)
        self.assertIn("has never fired", output)
        self.assertFalse(heartbeat.exists())

    def test_write_heartbeat_checks_before_writing_then_updates_after_checks(self):
        tmp = Path(tempfile.mkdtemp(prefix="doctor-canon-"))
        canonical = tmp / "congress.duckdb"
        _build_canonical(canonical)
        heartbeat = tmp / "doctor-last-run"

        # First run: heartbeat absent -> fails doctor.alive, then writes heartbeat after checks.
        rc1, out1, _ = self._run(
            canonical,
            heartbeat_age_s=None,
            extra_args=["--write-heartbeat"],
            heartbeat_path=heartbeat,
        )
        self.assertEqual(1, rc1, out1)
        self.assertIn("[FAIL] doctor.alive", out1)
        self.assertTrue(heartbeat.exists())

        # Second run: existing heartbeat is now fresh -> passes!
        rc2, out2, _ = self._run(
            canonical,
            heartbeat_age_s=None,
            extra_args=["--write-heartbeat"],
            heartbeat_path=heartbeat,
        )
        self.assertEqual(0, rc2, out2)
        self.assertIn("[PASS] doctor.alive", out2)


class InstalledCheckoutTest(TestCase):
    def test_a_linked_worktree_is_checked_against_the_main_checkout(self):
        sys.path.insert(0, str(REPO))
        from scripts.doctor import installed_checkout

        with tempfile.TemporaryDirectory() as root:
            main = Path(root) / "main"
            worktree = Path(root) / "elsewhere" / "wt"
            (main / ".git" / "worktrees" / "wt").mkdir(parents=True)
            worktree.mkdir(parents=True)
            (worktree / ".git").write_text(f"gitdir: {main}/.git/worktrees/wt\n")
            self.assertEqual(installed_checkout(worktree), main)
            self.assertEqual(installed_checkout(main), main)
