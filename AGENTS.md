# insider-trading (PTR Alpha): agent guide

Project rules. The global agent guidelines still apply; where they conflict, this file wins for this repository.

Start here: `worklog.csv`, then `docs/core-algorithm.md` (the scoring model). `recommend --as-of <today>` is the product; look at its output.

## Purpose

The owner wants to find Congress members whose disclosed trades look informed and turn that into stock recommendations.

1. Every member gets a score from the track record of their own trades. More lucrative past trades mean a higher posterior that the member trades on information (Bayes: prior over members, likelihood from realised excess returns, posterior per member).
2. A stock's signal is the sum of the scores of the members who bought it. Several good members buying the same stock add up.
3. The output is a ranked list of stocks with each one's current price next to the price the members paid. The owner's entry rule: buy while the current price is at or below what the members paid. The disclosure delay is acceptable; a purchase counts as active from its disclosure date for 90 days.

The owner's hypothesis is that a member who trades on inside information does so continuously. If the data does not show a member's score carrying forward to that member's later trades, either the data or code has a mistake, or the hypothesis is wrong. Work is aimed at telling those apart.

Validity measurements inform the ranking. They never suppress it. `recommend` always prints a ranked list; a weak or negative measurement is printed next to the list, never used to withhold it. Do not add thresholds (minimum t-statistics, MDE or power targets, minimum buyer counts, sealed holdout dates, promotion rules) that decide whether output may be shown.

Everything else serves the chain: filings -> rows -> ticker, member, price -> member score -> stock signal -> recommendation. Before starting work, say which link it improves.

## Data flow

- Sources: House PTR PDFs under `data/<year>/pdfs/` (7,721 filings, 2015-2026) and Senate eFD reports.
- Electronic House filings (doc id starts `20`, 5,692 filings) have a text layer. The deterministic parser reads them. No model call is needed.
- Scanned House filings (doc id starts `8` or `9`, 2,029 filings) are images, often handwritten. Tesseract and Docling do not read them (measured 2026-11-06: 9 accepted of 4,176 attempts). They need a vision model.
- The pipeline's vision lane calls Z.AI `glm-5.3-flash` over the Z.AI API (`python -m analyzer.cli pipeline`). In code and the database the lane is named `glm`; in prose say "the Z.AI vision lane".
- The lane's code is `src/analyzer/ocr/`: `glm.py` (Z.AI client), `workers.py`, `coordinator.py` (queue and run loop), `normalization.py` and `ingestion.py` (row validation and admission). Nothing in `src/` imports from `scripts/`.
- A failed read has a kind (`FailureKind` in `ocr/contracts.py`). Rate limits and network errors are retried, at most three times per filing per run; three failures in a row stop the lane for that run, and the run exits and publishes. Only a wrong document is permanent.
- A read that reports no transactions resolves the filing as empty only when no stored read of that filing reported rows.
- Admission is per row. A transcribed row with no finding from the deterministic validators is admitted; a row with a finding is left out and does not block its siblings. A filing with no admitted row stays `needs_review` with the specific reason.
- `refresh` and the cron jobs fetch and parse electronic filings only; they never call a vision model.
- Canonical data lives in `data/congress.duckdb`. One writer at a time (owner lock). Readers use the snapshot named in `data/congress.duckdb.published.json`.
- A trade is usable for scoring only with a person id, a resolved ticker and a price series. The share of purchases that have all three is the main data-quality number (`member-score` prints it). A price generation is comparable when its returns agree at 1e-3 tolerance; one valid fetch certifies, and the weekly price merge does not demote.

## How to work

- Subagents: run ten Luna xhigh subagents and keep them busy (owner instruction 2026-11-06: Luna is free, and running into its rate limit is the intended state). Use them for implementation in separate worktrees, independent review, measurement, and single-read transcription of scanned filings. Evaluate every result yourself before using it.
- One owner per file. Work in a git worktree on a branch. The owner of each open piece of work is in `worklog.csv`.
- Prove a data change on a reflink copy of the database before touching the live file: no existing canonical row lost or changed, no filing's row count lower.
- Answer status questions with counts from the database and the query that produced them: total, resolved and unresolved, split into electronic and scanned. Worker counts are not progress.
- `worklog.csv`: one row per piece of work, detail under 300 characters, evidence a path or commit.
- Tests may be deleted and rewritten freely (owner instruction 2026-11-06). Write them from the contract, not from the implementation.

## Rules that exist because they were broken

- Do not create review gates, holds, freezes, witness protocols, publication pauses or approval steps. If you think one is needed, state the measured failure it prevents and ask; build it only after the owner types the instruction.
- A scanned filing is read once by one reader. Its rows go through row-level admission like any other transcription. No second witness, no blind pairing, no document-level verdicts.
- Never type, echo or log an API key. Provider settings are read from `~/.config/ptr-backlog/env`.
- There is no scheduled transcription job; the owner removed it on 2026-11-06. Transcription and replay runs are started explicitly. Do not add scheduled jobs without the owner's typed instruction.
- Publish one snapshot per batch, never one per document; nothing prunes `data/congress.duckdb.snapshots/`.
- A normal pipeline run must never change the rows of a filing that is already canonical by re-ingesting a stored result.

## Scoring contract

The model is specified in `docs/core-algorithm.md`. In short:

- The member score estimates the excess return of the member's own purchases measured from the transaction date. It is a posterior: a prior across members, shrunk by how much history each member has.
- The stock signal is `A (m - mu)`: the purchase matrix times the members' posterior edge over the average member.
- Returns after public disclosure are not the yardstick for the member score (owner decision 2026-11-06).
- Walk-forward only. A score used at time t may use only trades disclosed before t whose outcome window closed before t.
- One implementation of the return calculation, one of the member score, one of the stock signal. They are `excess_return.py` and `member_score.py`; `trade_eligibility.py` decides which rows count and names the reason for each exclusion. `recommend` has one rule.
- Validity is measured, not assumed: every evaluation run reports whether a member's score predicts that member's own later purchases. Report every variant tried, with uncertainty over months or members, not rows.

## Verify

- Tests: `PYTHONPATH=$PWD/src /home/ubuntu/insider-trading/.venv/bin/python -m pytest -q` from the checkout or worktree. The default selection excludes the `slow` marker; run `-m slow` for the files you touch.
- Worklog helper: `python3 data/reviews/claude-audit-20261106/wl.py worklog.csv ID STATUS "detail" [evidence] [title] [area] [priority] [depends_on]`.
