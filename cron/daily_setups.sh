#!/usr/bin/env bash
# Daily fresh recommendations: rank cross-source setups as of today and
# append the decision receipt (the product output). Runs after the nightly
# Gemini window (06:45-10:00) so the freshest canonical state is included.
set -Eeuo pipefail

readonly repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly log_root="$repo/data/logs/setups-cron"
readonly git_sha="$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo unknown)"
run_date="$(date -u +%Y%m%d)"
readonly run_date
readonly run_dir="$log_root/$run_date"

mkdir -p "$run_dir"
exec >>"$run_dir/run.log" 2>&1
printf 'daily setups start: %s UTC (repo %s @ %s)\n' \
    "$(date -u --iso-8601=seconds)" "$repo" "$git_sha"
cd "$repo"

.venv/bin/python -m analyzer.cli setups --as-of "$(date -u +%F)" >> "$run_dir/setups.log" 2>&1
rc=$?
printf 'daily setups exit %s\n' "$rc"
exit "$rc"
