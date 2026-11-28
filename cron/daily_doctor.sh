#!/usr/bin/env bash
# Daily freshness doctor (see scripts/doctor.py). The live crontab must match
# cron/crontab.txt. Output goes to data/logs/doctor-cron/<date>/run.log; a
# failing check makes this wrapper exit nonzero. The heartbeat
# (data/alerts/doctor-last-run) lets doctor itself fail when this cron stops.
set -u

readonly repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly log_root="$repo/data/logs/doctor-cron"
readonly heartbeat="$repo/data/alerts/doctor-last-run"
readonly git_sha="$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo unknown)"
run_date="$(date -u +%Y%m%d)"
readonly run_date
readonly run_dir="$log_root/$run_date"

mkdir -p "$run_dir" "$(dirname "$heartbeat")"
exec >>"$run_dir/run.log" 2>&1
printf 'doctor cron start: %s UTC (repo %s @ %s)\n' \
    "$(date -u --iso-8601=seconds)" "$repo" "$git_sha"
cd "$repo"

python3 scripts/doctor.py
rc=$?
date -u +%s > "$heartbeat"
printf 'doctor cron done: exit=%d\n' "$rc"

# Prune to the last 7 run dirs.
find "$log_root" -mindepth 1 -maxdepth 1 -type d -name '????????' |
    sort -r | tail -n +8 | xargs -r rm -rf --
exit "$rc"
