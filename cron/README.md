# Cron contract (tracked operational infra)

The 2026-10-18 incident: two cron wrappers living under gitignored `data/`
produced artifacts no process ever consumed, for weeks, with exit code 0.

## The contract

> Every automated writer's output is consumed by canonical within its
> cadence, and any break is loud within one day.

Made checkable by four mechanisms, none of which rely on vigilance:

1. **Wrappers are tracked here.** Every repo cron job lives in `cron/`,
   derives its repo root from `${BASH_SOURCE[0]}` (no machine-specific
   paths inside the wrapper), stamps the checked-out git sha into its
   run log, and writes outputs under gitignored `data/`.
   `tests/test_cron_contract.py` enforces this locally via `pytest`.
2. **Writers verify consumption before exiting 0.** The weekly wrapper
   passes `--merge-into` and `refresh_prices` re-reads canonical after the
   merge and exits nonzero if any refreshed key is still missing.
   `scripts/doctor.py` re-checks the end products daily from the outside
   (`prices.freshness` including per-ticker served freshness,
   `house.ingestion.freshness`, `prices.comparable`, `doctor.alive`, and
   `crontab.contract`).
3. **One deployment source of truth.** `cron/crontab.txt` is the only
   sanctioned crontab content for this repo (header comments and
   `CRON_TZ=UTC` live inside the `# BEGIN insider-trading` ...
   `# END insider-trading` block); `cron/install.sh` applies it
   idempotently (leaving everything outside the managed block untouched),
   and the doctor's `crontab.contract` check fails within a day if the
   live crontab drifts from the file.
4. **Failures are loud.** `cron/daily_doctor.sh` logs to
   `data/logs/doctor-cron/<date>/run.log`, runs `scripts/doctor.py` before
   writing the heartbeat file (`data/alerts/doctor-last-run`), and exits
   nonzero on any failing check. If the doctor cron stops firing,
   `doctor.alive` fails once the heartbeat ages past 36 hours.

## Files

### Ownership and publication

Scheduling offsets are not a concurrency guarantee. Every writable `Database`
uses the same exclusive owner lease (`database_owner`) with a bounded wait,
never `pgrep`, `fuser`, or lock-file removal. Concurrent writers serialize cleanly
on the lock and wait or fail loudly if the wait expires.

Readers, including `scripts/doctor.py`, resolve and pin the published snapshot
(`data/congress.duckdb.published.json`). They never fall back to the active
working file when publication is missing while an owner is active.
The price merge publishes its committed output before its consumption check.
Other raw maintenance changes require a subsequent owner publication before
published readers can observe them; a successful repair is not proof that the
served version changed. OCR parallel work belongs to explicit coordinator or
reread runs, not an independently scheduled writer loop.

Row admission does not depend on a sampler, document verdict, paired readers,
or promotion approval. Do not add publication holds or scheduled transcription
jobs. Model names and valid JSON alone are not source-fidelity evidence.

There is no scheduled transcription: no installed job calls a vision or OCR
lane. Scanned filings are read only by explicit runs.

- `cron/crontab.txt` — source of truth (`@REPO@` placeholder, managed BEGIN/END block with `CRON_TZ=UTC`).
- `cron/install.sh` — dry-run diff by default / `-y` idempotent apply with timestamped backup under `data/logs/`.
- `cron/weekly_prices.sh` — Tue/Thu/Sat 00:17 UTC: refreshes prices into a per-run temp DB, merges into canonical (`--merge-into`, publishing one snapshot and pruning unserved generations), snapshots the temp DB, and prunes `data/logs/prices-cron` to the newest 3 run dirs (failing runs exit before pruning so evidence is preserved). With the latest completed weekday close one day old at refresh, the worst pre-refresh age is four calendar days; `tests/test_cron_contract.py` checks the schedule arithmetic.
- `cron/acquire_house.sh` — Tue/Sat 04:30 UTC: runs `timeout 10000 python3 -m analyzer.cli refresh --year <current year>` (relying on the canonical DB owner lock to serialize concurrent writers; House Clerk fetch + deterministic parse, no vision/OCR call), then runs `scripts/doctor.py`. Logs under `data/logs/acquire-house-cron/<date>/`, last 7 run dirs kept; exits with the refresh status, else the doctor's.
- `cron/daily_doctor.sh` — daily 05:00 UTC: runs `scripts/doctor.py`, writes `data/alerts/doctor-last-run`, keeps the last 7 run dirs under `data/logs/doctor-cron/`, and exits with `doctor.py`'s status.

Historical wrappers remain under `data/logs/*` (gitignored, retired).

## Residual limits

- If the doctor cron itself is removed/broken *and* the heartbeat check
  cannot run (doctor gone), nothing in-repo detects it. An external
  uptime pinger on `data/alerts/doctor-last-run` freshness would close
  that last gap and is deliberately out of scope here.
