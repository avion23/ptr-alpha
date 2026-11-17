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
   `tests/test_cron_contract.py` enforces all of it at PR time.
2. **Writers verify consumption before exiting 0.** The weekly wrapper
   passes `--merge-into` and `refresh_prices` re-reads canonical after the
   merge and exits nonzero if any refreshed key is still missing.
   `scripts/doctor.py` re-checks the end products daily from the outside.
3. **One deployment source of truth.** `cron/crontab.txt` is the only
   sanctioned crontab content for this repo; `cron/install.sh` applies it
   idempotently (managed BEGIN/END block, rest of the crontab untouched),
   and the doctor's `crontab.contract` check fails within a day if the
   live crontab drifts from the file.
4. **Failures are loud.** The doctor wrapper logs to
   `data/logs/doctor-cron/<date>/run.log` and exits nonzero on any failing
   check. A heartbeat file (`data/alerts/doctor-last-run`, written before each
   run) makes a dead doctor cron fail the `doctor.alive` check.

## Files

### Ownership and publication

Scheduling offsets are not a concurrency guarantee. Every writable `Database`
uses the same exclusive owner lease as raw maintenance tools. A scheduled
repair or price merge must refuse when the coordinator owns canonical; an
operator waits until the lock is released and retries. Never bypass it; do not
use `fuser`, process-name scans, or removal of the lock file to claim ownership.
This change does not install cron entries or stop an existing process.

Readers, including `scripts/doctor.py`, resolve and pin the published snapshot.
They never fall back to the active working file when publication is missing.
The price merge publishes its committed output before its consumption check.
Other raw maintenance changes require a subsequent owner publication before
published readers can observe them; a successful repair is not proof that the
served version changed. OCR parallel work belongs to the unified coordinator,
not an independently scheduled writer loop.

Row admission does not depend on a sampler, document verdict, paired readers,
or promotion approval. Do not add publication holds or scheduled transcription
jobs. Model names and valid JSON alone are not source-fidelity evidence.

There is no scheduled transcription: no installed job calls a vision or OCR
lane. Scanned filings are read only by explicit runs.

- `cron/crontab.txt` — source of truth (`@REPO@` placeholder).
- `cron/install.sh` — dry-run diff / `-y` apply with timestamped backup.
- `cron/weekly_prices.sh` — Tue/Thu/Sat 00:17 UTC: refresh prices, merge into
  canonical (`--merge-into`), publish a price snapshot. The 17-minute offset
  keeps starts away from the 04:30 UTC Tue/Sat acquisition. With the latest
  completed weekday close one day old at refresh, the worst pre-refresh age is
  four calendar days; `tests/test_cron_contract.py` checks the schedule
  arithmetic.
- `cron/acquire_house.sh` — Tue/Sat 04:30 UTC: skips (exit 0) if another
  canonical writer is running; otherwise `analyzer.cli refresh --year <current
  year>` (House Clerk fetch + deterministic parse; no vision/OCR call), then
  `scripts/doctor.py`. Logs under `data/logs/acquire-house-cron/<date>/`, last
  7 run dirs kept; exits with the refresh status, else the doctor's.
- Price attempts are never automatically pruned. Failed retries, same-day
  attempts, reports, logs, and snapshot generations remain under
  `data/logs/prices-cron`; storage therefore grows until an operator resolves
  the ambiguous historical retention policy. No automatic or repository
  cleanup command is provided. Any future GC requires explicit operator
  authorization and must preserve original attempt/evidence and avoid active
  attempts or artifact-bound generations.
- `cron/daily_doctor.sh` — daily 05:00 UTC: runs `scripts/doctor.py`, logs, writes the heartbeat.

Historical wrappers remain under `data/logs/*` (gitignored, retired).

## Residual limits

- If the doctor cron itself is removed/broken *and* the heartbeat check
  cannot run (doctor gone), nothing in-repo detects it. An external
  uptime pinger on `data/alerts/doctor-last-run` freshness would close
  that last gap and is deliberately out of scope here.
