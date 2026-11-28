"""Cron contract tripwire (2026-10-18 incident).

The incident's cron wrappers lived under gitignored data/: untracked,
unreviewed, untestable, invisible to repo-level audits. This test fails the
suite unless every repo cron job is tracked under cron/, referenced by the
tracked crontab source of truth, portable, executable, and ends in a
canonical consumption/verification step."""

import os
import shutil
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]
CRON_DIR = ROOT / "cron"
CRONTAB_SOURCE = CRON_DIR / "crontab.txt"
CONSUMPTION_MARKERS = ("--merge-into", "scripts/doctor.py")


def _active_shell_lines(text: str) -> list[str]:
    return [
        line for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _has_consumption_or_verification_step(text: str) -> bool:
    active = "\n".join(_active_shell_lines(text))
    return any(marker in active for marker in CONSUMPTION_MARKERS)


def _job_lines() -> list[tuple[str, str]]:
    jobs = []
    for raw in CRONTAB_SOURCE.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 6 or "@REPO@/cron/" not in fields[5]:
            continue  # env lines like CRON_TZ=UTC
        jobs.append((" ".join(fields[:5]), fields[5]))
    return jobs


class CrontabSourceOfTruthTest(TestCase):
    def test_source_of_truth_exists_with_managed_block(self):
        text = CRONTAB_SOURCE.read_text()
        lines = [line for line in text.splitlines() if line.strip()]
        self.assertTrue(
            lines[0].startswith("# BEGIN insider-trading"),
            "header comments and CRON_TZ must live inside the managed block",
        )
        self.assertEqual("# END insider-trading", lines[-1])
        self.assertIn("CRON_TZ=UTC", text)

    def test_at_least_the_two_known_jobs_are_declared(self):
        jobs = _job_lines()
        self.assertGreaterEqual(len(jobs), 2)
        targets = {path.rsplit("/", 1)[-1] for _, path in jobs}
        self.assertIn("weekly_prices.sh", targets)
        self.assertIn("daily_doctor.sh", targets)

    def test_price_refresh_schedule_and_quote_age_budget(self):
        schedule = next(
            schedule
            for schedule, target in _job_lines()
            if target.endswith("/weekly_prices.sh")
        )
        self.assertEqual("17 0 * * 2,4,6", schedule)

        # Cron weekday numbers are Sunday=0; datetime uses Monday=0.
        cron_days = {int(day) for day in schedule.split()[4].split(",")}
        refresh_days = {(day + 6) % 7 for day in cron_days}

        def last_weekday_before(day: date) -> date:
            quote = day - timedelta(days=1)
            while quote.weekday() >= 5:
                quote -= timedelta(days=1)
            return quote

        # Start Monday with Friday's close from the preceding run. Measure
        # both just before and just after each scheduled refresh for a full
        # weekly cycle; this is pure date arithmetic, no market/API calls.
        monday = date(2026, 10, 19)
        quote_date = monday - timedelta(days=3)
        ages = []
        for offset in range(7):
            day = monday + timedelta(days=offset)
            ages.append((day - quote_date).days)
            if day.weekday() in refresh_days:
                quote_date = last_weekday_before(day)
            ages.append((day - quote_date).days)

        self.assertEqual(4, max(ages))
        self.assertLess(max(ages), 5)


class WrapperContractTest(TestCase):
    def test_price_retries_get_unique_refresh_and_snapshot_paths(self):
        text = (CRON_DIR / "weekly_prices.sh").read_text()
        self.assertIn('mktemp -d "$log_root/$(date -u +%Y%m%dT%H%M%S)-XXXXXX"', text)
        self.assertIn('--db "$temp_db"', text)
        self.assertIn('--generation "prices-cron-$run_id"', text)
        self.assertIn('--out "$snapshot_dir"', text)

    def test_price_attempts_survive_faults_and_concurrent_retries(self):
        # Execute only a copy under a temporary repo; fake git/date/python3
        # ensure no live refresh, database, cron, or network access occurs.
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            wrapper = repo / "cron" / "weekly_prices.sh"
            wrapper.parent.mkdir()
            shutil.copy2(CRON_DIR / "weekly_prices.sh", wrapper)
            bin_dir = repo / "fake-bin"
            bin_dir.mkdir()
            fake_python = bin_dir / "python3"
            fake_python.write_text(
                f"#!{sys.executable}\n"
                "import os, sys, time\n"
                "from pathlib import Path\n"
                "script = Path(sys.argv[1]).name\n"
                "if script == 'refresh_prices.py' and os.getenv('BARRIER_DIR'):\n"
                "    db = Path(sys.argv[sys.argv.index('--db') + 1])\n"
                "    barrier = Path(os.environ['BARRIER_DIR'])\n"
                "    (barrier / (db.parent.name + '.ready')).touch()\n"
                "    deadline = time.monotonic() + 10\n"
                "    while len(list(barrier.glob('*.ready'))) < 2:\n"
                "        if time.monotonic() > deadline: sys.exit(98)\n"
                "        time.sleep(0.01)\n"
                "rc = os.getenv('REFRESH_RC' if script == 'refresh_prices.py' "
                "else 'SNAPSHOT_RC', '0')\n"
                "sys.exit(int(rc))\n"
            )
            fake_python.chmod(0o755)
            (bin_dir / "git").write_text("#!/bin/sh\nprintf 'testsha\\n'\n")
            (bin_dir / "date").write_text(
                "#!/bin/sh\n"
                'case "$*" in\n'
                "  *+%Y%m%dT%H%M%S*) printf '20261024T120000\\n' ;;\n"
                "  *--iso-8601=seconds*) printf '2026-10-24T12:00:00+00:00\\n' ;;\n"
                "  *) exit 2 ;;\n"
                "esac\n"
            )
            (bin_dir / "git").chmod(0o755)
            (bin_dir / "date").chmod(0o755)
            env = {
                key: value
                for key, value in os.environ.items()
                if "proxy" not in key.lower()
            }
            env["PATH"] = f"{bin_dir}:/usr/bin:/bin"
            log_root = repo / "data" / "logs" / "prices-cron"
            old_names = [
                f"20261024T120000-{suffix}"
                for suffix in ("aaaaaa", "bbbbbb", "cccccc", "dddddd", "eeeeee")
            ]
            for index, name in enumerate(old_names):
                attempt = log_root / name
                (attempt / "snapshot").mkdir(parents=True)
                (attempt / "report.json").write_text(f"report-{index}")
                (attempt / "snapshot" / "manifest.json").write_text(f"bundle-{index}")
                (attempt / "run.log").write_text(f"evidence-{index}")
                # Backdate old dirs so newest-3 pruning keeps the fresh runs.
                old_mtime = 1_700_000_000 + index * 60
                os.utime(attempt, (old_mtime, old_mtime))

            fault = subprocess.run(
                ["bash", str(wrapper)],
                cwd=repo,
                env={**env, "REFRESH_RC": "17"},
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(17, fault.returncode, fault.stderr)
            snapshot_fault = subprocess.run(
                ["bash", str(wrapper)],
                cwd=repo,
                env={**env, "SNAPSHOT_RC": "19"},
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(19, snapshot_fault.returncode, snapshot_fault.stderr)
            # Failed runs must exit before pruning so evidence is preserved.
            self.assertEqual(7, len([p for p in log_root.iterdir() if p.is_dir()]))

            barrier = repo / "barrier"
            barrier.mkdir()
            concurrent_env = {**env, "BARRIER_DIR": str(barrier)}
            runs = [
                subprocess.Popen(
                    ["bash", str(wrapper)],
                    cwd=repo,
                    env=concurrent_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for _ in range(2)
            ]
            for run in runs:
                stdout, stderr = run.communicate(timeout=20)
                self.assertEqual(0, run.returncode, f"{stdout}\n{stderr}")

            self.assertEqual(2, len(list(barrier.glob("*.ready"))))
            # Successful runs prune old temp dirs, retaining only the newest 3.
            remaining_dirs = [p for p in log_root.iterdir() if p.is_dir()]
            self.assertEqual(3, len(remaining_dirs))

    def test_every_declared_job_is_a_tracked_executable_wrapper(self):
        for schedule, target in _job_lines():
            with self.subTest(target=target):
                self.assertTrue(
                    target.startswith("@REPO@/cron/"),
                    f"cron jobs must live in cron/: {target}",
                )
                wrapper = ROOT / target.replace("@REPO@", str(ROOT))
                self.assertTrue(wrapper.exists(), target)
                self.assertTrue(
                    os.access(wrapper, os.X_OK), f"not executable: {target}"
                )

    def test_wrappers_are_portable_not_machine_hardcoded(self):
        for _, target in _job_lines():
            wrapper = ROOT / target.replace("@REPO@", str(ROOT))
            text = wrapper.read_text()
            with self.subTest(target=target):
                self.assertNotIn(
                    "/home/ubuntu",
                    text,
                    "wrappers must derive the repo root, not hardcode a machine",
                )
                self.assertIn("BASH_SOURCE", text)

    def test_wrappers_end_in_a_consumption_or_verification_step(self):
        for _, target in _job_lines():
            wrapper = ROOT / target.replace("@REPO@", str(ROOT))
            text = wrapper.read_text()
            with self.subTest(target=target):
                self.assertTrue(
                    _has_consumption_or_verification_step(text),
                    f"{target} writes without a canonical consumption/"
                    "verification step; wire --merge-into or doctor",
                )

    def test_consumption_markers_must_be_executed_commands(self):
        cases = [
            ("python3 scripts/refresh_prices.py --db temp.duckdb", False),
            ("python3 scripts/refresh_prices.py --merge-into canonical.duckdb", True),
            ("python3 scripts/doctor.py", True),
            ("# python3 scripts/doctor.py", False),
            ("  # --merge-into canonical.duckdb", False),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(expected, _has_consumption_or_verification_step(text))

    def test_wrappers_forbid_pgrep_and_vision_ocr(self):
        forbidden = ("pgrep", "glm", "vision", "ocr", "reread", "pipeline")
        for script in sorted(CRON_DIR.glob("*.sh")):
            active = "\n".join(_active_shell_lines(script.read_text())).lower()
            for token in forbidden:
                with self.subTest(script=script.name, token=token):
                    self.assertNotIn(
                        token,
                        active,
                        f"{script.name} must not invoke {token!r}",
                    )

    def test_wrappers_stamp_the_checked_out_git_sha(self):
        for _, target in _job_lines():
            wrapper = ROOT / target.replace("@REPO@", str(ROOT))
            with self.subTest(target=target):
                self.assertIn("rev-parse", wrapper.read_text())


class EscalationWiringTest(TestCase):
    """A doctor failure must surface as a nonzero cron exit and a heartbeat."""

    def test_doctor_wrapper_writes_heartbeat_and_exits_with_doctor_status(self):
        text = (CRON_DIR / "daily_doctor.sh").read_text()
        self.assertIn("doctor-last-run", text)  # dead-man heartbeat
        self.assertIn('exit "$rc"', text)
        active = _active_shell_lines(text)
        doctor_idx = next(i for i, line in enumerate(active) if "scripts/doctor.py" in line)
        heartbeat_idx = next(i for i, line in enumerate(active) if '> "$heartbeat"' in line)
        self.assertLess(
            doctor_idx,
            heartbeat_idx,
            "daily_doctor.sh must run doctor.py before updating the heartbeat",
        )

    def test_doctor_checks_heartbeat_and_crontab_drift(self):
        text = (ROOT / "scripts" / "doctor.py").read_text()
        self.assertIn("doctor.alive", text)
        self.assertIn("crontab.contract", text)
        self.assertIn("analyzer.freshness", text)

    def test_install_dry_run_changes_nothing(self):
        if shutil.which("crontab"):
            result = subprocess.run(
                ["bash", str(CRON_DIR / "install.sh")],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(0, result.returncode, result.stderr)
            self.assertIn("dry run", result.stdout)

        # Verify idempotency and legacy header cleanup against an isolated fake crontab.
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp)
            cron_copy = repo / "cron"
            cron_copy.mkdir()
            shutil.copy2(CRON_DIR / "install.sh", cron_copy / "install.sh")
            shutil.copy2(CRON_DIR / "crontab.txt", cron_copy / "crontab.txt")
            fake_crontab_file = repo / "fake-crontab.txt"
            fake_crontab_file.write_text(
                "*/5 * * * * /usr/local/bin/unrelated.sh\n\n"
                "# Source of truth for this repo's cron jobs (insider-trading).\n"
                "# Install / update with: bash cron/install.sh\n"
                "CRON_TZ=UTC\n\n"
                "# DISABLED 2026-10-18: staging Gemini cron\n"
                "## 0 4 * * * /old/repo/data/logs/gemini-cron/daily.sh\n"
                "# Source of truth for this repo's cron jobs (insider-trading).\n"
                "# duplicate legacy header\n"
                "CRON_TZ=UTC\n"
                "# BEGIN insider-trading (managed block; rewritten by cron/install.sh)\n"
                "0 5 * * * /old/repo/cron/daily_doctor.sh\n"
                "# END insider-trading\n\n"
                "# DISABLED 2026-10-18: trailing disabled block\n"
                "## 0 4 * * * /old/repo/data/logs/gemini-cron/daily.sh\n"
            )
            bin_dir = repo / "fake-bin"
            bin_dir.mkdir()
            fake_crontab = bin_dir / "crontab"
            fake_crontab.write_text(
                "#!/bin/sh\n"
                'if [ "$1" = "-l" ]; then\n'
                '  cat "$FAKE_CRONTAB_FILE"\n'
                'elif [ "$1" = "-" ]; then\n'
                '  cat > "$FAKE_CRONTAB_FILE"\n'
                "else\n"
                "  exit 2\n"
                "fi\n"
            )
            fake_crontab.chmod(0o755)
            env = {
                **os.environ,
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "FAKE_CRONTAB_FILE": str(fake_crontab_file),
            }
            first = subprocess.run(
                ["bash", str(cron_copy / "install.sh"), "-y"],
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(0, first.returncode, first.stderr)
            after_first = fake_crontab_file.read_text()
            self.assertIn("*/5 * * * * /usr/local/bin/unrelated.sh", after_first)
            self.assertNotIn("DISABLED 2026-10-18", after_first)
            self.assertEqual(1, after_first.count("# BEGIN insider-trading"))
            self.assertEqual(1, after_first.count("# END insider-trading"))
            self.assertEqual(1, after_first.count("CRON_TZ=UTC"))
            self.assertEqual(
                1,
                after_first.count("# Source of truth for this repo's cron jobs (insider-trading)."),
            )

            second = subprocess.run(
                ["bash", str(cron_copy / "install.sh"), "-y"],
                cwd=repo,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(0, second.returncode, second.stderr)
            after_second = fake_crontab_file.read_text()
            self.assertEqual(after_first, after_second)


