#!/usr/bin/env bash
# Install the repo's managed cron block (cron/crontab.txt) into the live
# crontab. Idempotent: the previous managed block (between BEGIN/END
# markers) is replaced, everything outside it is preserved byte-for-byte.
# Without -y this is a dry run: it prints the diff and changes nothing.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
apply=0
[[ "${1:-}" == "-y" ]] && apply=1

block="$(sed "s|@REPO@|$repo|g" "$here/crontab.txt")"
current="$(crontab -l 2>/dev/null || true)"
stripped="$(printf '%s\n' "$current" | awk '
    $0 == "# BEGIN insider-trading (managed block; rewritten by cron/install.sh)" {
        skip_managed = 1; skip_header = 0; skip_disabled = 0; next
    }
    $0 == "# END insider-trading" {skip_managed = 0; next}
    skip_managed {next}

    $0 == "# Source of truth for this repo\x27s cron jobs (insider-trading)." {
        skip_header = 1; skip_disabled = 0; next
    }
    skip_header {
        if ($0 == "CRON_TZ=UTC") {skip_header = 0; next}
        if ($0 ~ /^#/) {next}
        skip_header = 0
    }

    $0 ~ /^# DISABLED 2026-10-18/ {
        skip_disabled = 1; skip_header = 0; next
    }
    skip_disabled {
        if ($0 ~ /^## /) {skip_disabled = 0; next}
        if ($0 ~ /^#/) {next}
        skip_disabled = 0
    }

    /^[[:space:]]*$/ {blanks = blanks $0 "\n"; next}
    {
        if (printed) {printf "%s", blanks}
        blanks = ""
        print
        printed = 1
    }
')"
if [[ -n "$stripped" ]]; then
    candidate="$(printf '%s\n\n%s\n' "$stripped" "$block")"
else
    candidate="$block"
fi

printf '%s\n' '--- live crontab' "$current" '--- candidate crontab' "$candidate" |
    sed -n '1,200p'
if (( ! apply )); then
    printf 'dry run: no changes made (use -y to apply)\n'
    exit 0
fi

backup="$repo/data/logs/crontab.backup-$(date -u +%Y%m%dT%H%M%S)"
mkdir -p "$(dirname "$backup")"
printf '%s\n' "$current" >"$backup"
printf '%s\n' "$candidate" | crontab -
printf 'installed. previous crontab saved to %s\n' "$backup"
