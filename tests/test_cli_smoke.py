import unittest

from typer.testing import CliRunner

from analyzer.cli import app

runner = CliRunner()

COMMANDS = (
    "health",
    "fetch",
    "parse",
    "pipeline",
    "fill-tickers",
    "refresh",
    "fetch-senate-efd",
    "member-score",
    "recommend",
    "member-score-eval",
)


class TestCliSmoke(unittest.TestCase):
    def test_help_lists_commands(self):
        result = runner.invoke(app, ["--help"])
        self.assertEqual(result.exit_code, 0)
        for command in COMMANDS:
            self.assertIn(command, result.output)

    def test_each_command_help(self):
        for command in COMMANDS:
            result = runner.invoke(app, [command, "--help"])
            self.assertEqual(result.exit_code, 0, command)
            self.assertIn("Usage", result.output)


if __name__ == "__main__":
    unittest.main()


class FetchSenateBlockedTests(unittest.TestCase):
    def test_blocked_efd_is_a_reported_source_error_not_a_traceback(self):
        import subprocess, sys, tempfile, textwrap

        script = textwrap.dedent(
            """
            import sys
            from analyzer import cli
            from analyzer.senate_efd import SenateEFDBlockedError, SenateEFDSource

            def blocked(self, start, end):
                raise SenateEFDBlockedError("eFD search page returned HTTP 403")

            SenateEFDSource.fetch_and_save_all = blocked
            sys.argv = ["ptr", "fetch-senate-efd", "--data-dir", sys.argv[1], "--start", "2026-10-01", "--end", "2026-10-02"]
            cli.main()
            """
        )
        with tempfile.TemporaryDirectory() as data_dir:
            run = subprocess.run(
                [sys.executable, "-c", script, data_dir],
                capture_output=True, text=True, timeout=120,
            )
        self.assertEqual(run.returncode, 1, run.stderr)
        self.assertIn("HTTP 403", run.stderr + run.stdout)
        self.assertNotIn("Traceback", run.stderr)
