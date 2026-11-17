# insider-trading (PTR Alpha): agent guide

Project rules. Global agent guidelines still apply; where they conflict, this file wins here.

Start with `worklog.csv`, then `docs/core-algorithm.md`. The product is `python -m analyzer.cli recommend --as-of <today>`; look at its output.

## Purpose

Find Congress members who are good traders, judged by their own disclosed trades, and turn that into stock recommendations.

1. Each member gets a posterior score from the track record of their own trades: a prior across members, shrunk by how much history the member has.
2. A stock's signal combines the scores of the members who traded it. Several good members buying the same stock add up.
3. Output: a ranked list of stocks, each with its current price next to the price members paid. Owner's entry rule: buy while the current price is at or below what members paid. A trade is active from its disclosure date for 90 days.

Owner's hypothesis: a member who trades on information does so continuously, so their score carries forward to later trades. If the data does not show that, the data is wrong, the code is wrong, or the hypothesis is wrong. Work aims to tell these apart.

Every piece of work serves the chain filings -> rows -> ticker, member, price -> member score -> stock signal -> recommendation. Before starting, say which link it improves.

## Data flow

- Sources: House PTR PDFs under `data/<year>/pdfs/` and Senate eFD reports.
- Electronic House filings (doc id starts `20`) have a text layer. The deterministic parser in `src/analyzer/parsing/` reads them with no model call.
- Scanned House filings (doc id starts `8` or `9`) are images, often handwritten. OCR engines cannot read them. The Z.AI vision lane reads them (`python -m analyzer.cli pipeline`; code in `src/analyzer/ocr/`; named `glm` in code and the database).
- Failed reads carry a `FailureKind` (`ocr/contracts.py`). Rate-limit and network errors are retried up to three times per filing per run; three consecutive failures stop the lane for the run. Only a wrong document is permanent.
- A read reporting no transactions resolves a filing as empty only when no stored read of that filing reported rows.
- Admission is per row. A row with no finding from the deterministic validators is admitted. A row with a finding is left out and does not block its siblings. A filing with no admitted row stays `needs_review` with its reason.
- `refresh` and the cron jobs fetch and parse electronic filings only. They never call a vision model.
- Canonical data lives in `data/congress.duckdb`, with one writer at a time (owner lock). Readers use the snapshot named in `data/congress.duckdb.published.json`.
- A trade is usable for scoring only when it has a person id, a resolved ticker and a price series. The share of purchases with all three is the main data-quality number; `member-score` prints it.
- Scoring reads a source set (`--sources electronic|scanned|all`). The default is `electronic` (electronic House plus Senate), because a hand audit found many errors in scanned transcriptions. `docs/core-algorithm.md` records the measurement.
- A price generation is comparable when its returns agree at 1e-3. One valid fetch certifies it, and the weekly price merge does not demote it.
- `src/` never imports from `scripts/`.

## How to work

- Subagents: keep many running (owner instruction: Luna is free; hitting its rate limit is intended). Use them for implementation in separate worktrees, independent review, measurement and transcription. Evaluate every result yourself.
- One owner per file. Work in a git worktree on a branch. `worklog.csv` names the owner of each open piece of work: one row per piece, detail under 300 characters, evidence as a path or commit.
- Prove a data change on a reflink copy of the database before touching the live file. No canonical row may be lost or changed except those the change sets out to fix (list them), and no filing's row count may drop.
- Answer status questions with database counts plus the query that produced them: total, resolved and unresolved, split into electronic, scanned and Senate. Worker counts are not progress.
- Tests may be deleted and rewritten freely. Write them from the contract, not the implementation.

## Rules that exist because they were broken

- Validity measurements inform the ranking; they never suppress it. `recommend` always prints a ranked list, with weak or negative measurements printed next to it. Add no threshold (t-statistic, power target, minimum buyer count, holdout date, promotion rule) that decides whether output may be shown.
- Create no review gates, holds, freezes, witness protocols, publication pauses or approval steps. If you think one is needed, state the measured failure it prevents and ask. Build it only after the owner types the instruction.
- A scanned filing is read once by one reader and goes through row-level admission. No second witness, blind pairing or document-level verdict. Measuring accuracy on a sample is allowed; it is not a gate.
- No clipping, winsorising, filtering or special case in the scoring path without a measured reason documented in `docs/core-algorithm.md`.
- Never type, echo or log an API key. Provider settings are read from `~/.config/ptr-backlog/env`.
- No scheduled transcription job. Transcription and replay runs are started explicitly. Add no scheduled job without the owner's typed instruction.
- Publish one snapshot per batch, never one per document. Nothing prunes `data/congress.duckdb.snapshots/`.
- A normal pipeline run must never change the rows of an already-canonical filing by re-ingesting a stored result.

## Scoring contract

`docs/core-algorithm.md` specifies the model and must match the code.

- The member score measures the member's own trading skill from the transaction date. Returns after public disclosure are not its yardstick (owner decision), though they may be reported.
- Walk-forward only. A score used at time t uses only trades disclosed before t whose outcome is observable before t.
- There is one implementation each of the return calculation (`excess_return.py`), the member score and the stock signal (`member_score.py`). `trade_eligibility.py` decides which rows count and names the reason for each exclusion. `recommend` has one rule.
- Validity is measured, not assumed. Every evaluation run reports whether a member's score predicts that member's later trades. Report every variant tried, with uncertainty over months or members, not rows.

## Verify

- Tests: `PYTHONPATH=$PWD/src /home/ubuntu/insider-trading/.venv/bin/python -m pytest -q` from the checkout or worktree. The default selection excludes `slow`; run `-m slow` for the files you touch.
- Worklog helper: `python3 data/reviews/claude-audit-20261106/wl.py worklog.csv ID STATUS "detail" [evidence] [title] [area] [priority] [depends_on]`.
