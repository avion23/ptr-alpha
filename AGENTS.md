# insider-trading (PTR Alpha): agent guide

Project rules. Global guidelines apply; where they conflict, this file wins.

Product command: `PYTHONPATH=$PWD/src python3 -m analyzer.cli recommend --as-of <today>`.
Every piece of work serves the chain: `filings -> rows -> ticker, member, price -> member score -> stock signal -> recommendation`.

## Purpose

Find Congress members whose disclosed trades predict excess returns, and combine their scores into a ranked stock list:

1. **Member score** (`src/analyzer/member_score.py`): two-level normal empirical-Bayes posterior over a member's own Q1 purchase outcomes (180-day excess return over sector ETF or SPY, walk-forward).
2. **Stock signal**: additive combination of active buyers', put buyers', and above-average sellers' posterior deltas (`disclosure_date <= as_of <= disclosure_date + 90d`).
3. **Output**: ranked stocks with `edge`, `expected_excess` (`mu + edge`), and `entry_ref` vs `current` price (`below_entry`).

## Data flow

- **Electronic House** (`doc_id` `20*`): deterministic text-layer parser (`src/analyzer/parsing/`), no model call.
- **Scanned House** (`doc_id` `8*`/`9*`): Z.AI vision lane (`glm` in code, `src/analyzer/ocr/`). Never scheduled; run explicitly via `pipeline --glm-workers N` or `scripts/reread_run.py`. Admission is per row via deterministic validators; empty reads resolve only when no stored read reported rows; normal pipeline runs never overwrite already-canonical rows.
- **Senate eFD**: official ingestion via `fetch-senate-efd`.
- **Canonical DB**: `data/congress.duckdb` with single-writer owner lock (bounded wait) and published immutable snapshots (`data/congress.duckdb.published.json`). Publish one snapshot per batch. Snapshot retention: keep the pinned published snapshot, newest 10, and daily snapshots from the last 7 days (`cron/weekly_prices.sh` keeps the newest 3 attempt dirs).
- **Price store**: generation-backed adjusted closes (`price_source.py`, `price_repository.py`). Cross-fetch path tolerance is `2e-2` (extending `served_generation` cleanly across minor dividend re-rounding); `UNKNOWN` promotes on a valid fetch; unserved generations are pruned automatically on fetch/merge.
- **Eligibility**: a trade is usable when it has a person ID, resolved ticker, and price series (`trade_eligibility.py`). Default `--sources electronic` excludes scanned House rows due to measured transcription error rates.
- `src/` never imports from `scripts/`.

## Scoring contract & safety rules

- `docs/core-algorithm.md` specifies the model and must match the code. Walk-forward only.
- Single implementation each: `excess_return.py` (Q1/Q2 returns), `member_score.py` (score & signal), `trade_eligibility.py` (eligibility & exclusion reasons).
- Validity measurements inform the ranking and never suppress `recommend`; add no threshold, gate, or publication freeze that withholds output.
- No clipping, winsorising, or special case in scoring without a measured reason documented in `docs/core-algorithm.md`.
- Never log, echo, or commit API keys (`~/.config/ptr-backlog/env`).
- Never schedule vision/OCR transcription jobs without explicit owner instruction.
- Back up `data/congress.duckdb` before destructive migrations; do not silently wipe valid rows, though row counts may drop when fixing duplicates or OCR hallucinations.

## How to work

- Use subagents for independent work in git worktrees; one owner per file; merge and clean up worktrees/branches when done.
- Verify with system `python3`:
  - `PYTHONPATH=$PWD/src python3 -m pytest -q` (add `-m slow` for slow suites covering touched files)
  - `PYTHONPATH=$PWD/src python3 -m analyzer.cli recommend --as-of <today>`
