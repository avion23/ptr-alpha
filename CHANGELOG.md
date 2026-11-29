# Changelog

## 2026-11-29

### Time semantics, OHLCV storage & hot-path speedups

- Added first-seen UTC time semantics for `house_pdf` (`available_date`, `acceptance_datetime`), preserving earliest `acquired_at` across re-ingestions with a timezone-normalized `form4`-scoped clock invariant.
- Added non-breaking OHLCV (`open`, `high`, `low`, `volume`) columns to `price_generation_values` along with fast `PriceRepository` read helpers (`served_ohlcv`, `served_closes_for_pairs`, `served_last_dates`, `session_bounds`).
- Shipped bit-exact CS/data-oriented hot-path speedups across scoring, eligibility, and walk-forward evaluation (`recommend` `75s -> ~21s`, `member-score-eval` `133s -> ~31s`, `walk_forward` `56s -> 5.3s`, and analytical gradient `jac=True` in `L-BFGS-B`).

### Research & verification

- Recorded the 2026-11-29 first-principles falsification suite on snapshot `04477649` in `docs/core-algorithm.md` (all four pre-registered families—discretionary trade-level model, publication-day OHLCV/ADDV pop & Kyle's $\lambda$, calendar-time portfolio profit audit, and SEC Form 4 opportunistic insiders—ended in **KILL**).

## 2026-11-28

### Price store & database bloat fixes

- Widened cross-fetch adjusted return-path tolerance in `price_source.py` to `2e-2` so routine Yahoo dividend re-rounding extends `served_generation` cleanly instead of freezing tickers behind `alternate_generation`.
- Promoted `UNKNOWN` served generations on any valid adjusted fetch and pruned unserved generations automatically on fetch and merge (`prune_unserved_price_generations`, using bulk table rebuild for large prunes).
- Rebound unchanged House filings' `transactions` and `ticker_overlay` rows in-place during archive generation promotion (`_carry_forward_house_rowsets`) instead of duplicating raw rows across generations.
- Added bounded wait (`wait_seconds`, default 30s on `Database`, 60s on `merge_price_database`) to the exclusive `flock` owner lock (`database_owner`).

### Scoring, eligibility, ticker resolution & CLI fixes

- Switched CLI default `--sources` to `all` (keeping `--benchmark sector`); `--sources electronic` remains available to exclude scanned House filings.
- Deleted write-only `decision_receipts.py` and its tests; `recommend` is now strictly read-only and prints `expected_excess` (`mu + edge`) alongside `edge`.
- Unified `member_score_eval.walk_forward` with `recommend`: passes active sales into `stock_signal`, clips underlying excess before averaging, and deduplicates buyer outcomes per `(person_id, ticker)`.
- Fixed `classify_option` so bare `[OP]`/`option` rows without explicit call/put direction return `OptionClass.UNCLASSIFIABLE` (`option_unclassifiable`) instead of defaulting to `CALL`.
- Admitted authoritative `[ST]` publicly listed MLPs (`limited partnership`) while keeping untagged private limited partnerships excluded.
- Split `TickerResolver.AMBIGUOUS_PARSER_TOKENS` (13 pure noise tokens) from `CONTEXTUAL_PARSER_TOKENS` (8 real listed tickers quarantined only on parser artifacts like `(DEL)` or `OWNER: SP`), and unified all 9 symbol renames into `TickerResolver.RENAME_MAP`.
- Aligned `load_priced_episodes` default benchmark to `Benchmark.SECTOR`; removed dead `AnalysisSettings` and `DataSettings.cache_enabled`; made `settings.py` CWD-safe with `extra="ignore"` on nested settings.

### Operations, doctor, OCR & Senate fixes

- Removed scheduled cron infrastructure (`cron/`, `tests/test_cron_contract.py`, and live crontab entries) per owner decision; runs are manual/on-demand.
- Simplified `scripts/doctor.py` to 3 on-demand database checks (`prices.freshness` with per-ticker active staleness, `house.ingestion.freshness`, `prices.comparable`).
- Fixed `ocr/reread.py` failure streak reset and `retry_wait` retention, `ocr/workers.py` recipe-change `blocked` detail propagation, and multi-attempt 401/403 CSRF session refreshes + partial-refresh persistence in `senate_efd.py`.

### Cleanup & environment

- Removed `.venv`, `data/recommendations/`, stale worktrees/branches, `.codex/hooks.json`, `.staging/`, `docs/hunt/`, and 14 retired/one-off scripts (`scripts/hunt*.py`, `scripts/audit_delta.py`, `scripts/drop_legacy_prices.py`, `scripts/reread_*`, and applied Nov 17/18 repair scripts).
- Overhauled `AGENTS.md` (with on-demand quickstart), `README.md`, `docs/*.md`, `worklog.csv`, and `CHANGELOG.md` to match the current codebase.

## Unreleased

### Removed (2026-11-17)

- `parsing/docling_parser.py` and the Tesseract/pdf2image backend in
  `parsing/ocr_parser.py` (9 of 4,176 scans read; no production caller);
  `pytesseract` and `pdf2image` dependencies. `ocr_parser.py` keeps only the
  text-line parser the cascade uses.
- `scripts/ocr_parallel.py` (wrapper over `pipeline --gemini-workers`).
- The commented-out DISABLED Gemini cron line in `cron/crontab.txt`.

### Removed (2026-11-08, owner decision: keep only the core chain)

- CLI commands `analyze`, `backtest`, `portfolio`, `fetch-form4`, `follow-member`,
  `setups`, `fetch-13f`, `fetch-capitol`, and the `refresh --skip-capitol` option;
  `cron/daily_setups.sh`.
- Modules `setups`, `actors`, `positions`, `decision_snapshot`, `replay`, `analysis`,
  `pipeline`, `capitol_trades`, `form4`, `form13f`, `sec`, `manager_watchlist`,
  `options`, `sector_data`, and packages `signals`, `backtest`, `portfolio`,
  `member_ranking.bayes`/`ranking`, `ocr.runner`/`year_cli`.
  `source_freshness_metrics` moved to `freshness`.
- Doctor/`health` checks `form4.freshness` and `receipts.freshness`.

### Breaking changes

- `score_ticker_by_buyers` now defaults to consensus scoring, requires an explicit
  `as_of_date` in that mode, and no longer accepts the unused member-skill,
  uncertainty-penalty, or solo-buyer posterior-gate parameters.
- Removed `_lookup_buyer_posterior_lift` from the member-ranking package API.
- `MemberSkillPosterior` now exposes only estimable member effects and effective
  information. `score_members_for_ticker` was replaced by
  `score_member_posteriors`, which accepts unique member identities only.
- `bayesian_quality` scoring was removed. Unknown scoring modes now fail instead
  of silently falling back to another score.
- Production consensus scoring is now the distinct recent-buyer count; the hidden
  exponential recency coefficient and backtest-only crash/lag multipliers were removed.
- Live ticker analysis no longer requires historical price/outcome construction. Single-
  ticker and multi-ticker analysis use the same disclosure window and buyer threshold.
- Senate eFD refreshes now use the same canonical DuckDB as House data; source/chamber
  identity provides the separation instead of a second database.
- CLI backtests now evaluate the declared fixed horizon; adaptive OU holding periods are
  no longer injected into production replay. Portfolio simulation no longer exposes
  unused horizon/training/threshold knobs.
- `backtest_recommendations` no longer accepts an unused price frame.

### Fixed

- Aggregate all pdftotext and Docling tables instead of returning after the first
  non-empty table; parser debug logs now include bounded per-engine timing/quality.
- Use canonical official-source provenance for ordinary ticker eligibility instead of
  requiring sparsely populated `ticker_origin` metadata; date-gate known reused symbols
  so pre-listing disclosures cannot borrow another security's historical price series.
- Preserve real buyers when rows are only flagged as economic duplicate candidates;
  exact same-day signal display duplicates are collapsed separately.
- Avoid import-time database discovery in `scripts/reconcile_blotter.py`.
- Price acquisition skips quarantined parser tokens and summarizes ticker resolution;
  CLI logging suppresses per-symbol yfinance error spam in favor of project-level counts.
- Signal calendar construction now precomputes NYSE sessions per batch, eliminating the
  medium-size performance regression.
- Removed exact-machine runtime fingerprinting as a final-evaluation correctness gate.
- Read-oriented commands no longer write implicit price snapshots; `snapshot` remains the
  explicit persistence command.

### Documentation

- Reconciled README, prediction architecture, House parser flow, ingestion risk catalog,
  and historical audit/ADR labeling with the current implementation.
- Marked `docs/reviews/` as archived review evidence rather than current product guidance.
