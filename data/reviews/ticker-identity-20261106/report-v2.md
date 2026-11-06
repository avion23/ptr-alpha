# Ticker issuer experiment v2
Passed on the price-evidenced reference cohort: 3,051/3,051 resolved holdout rows have the correct issuer (100% ≥99.5%); the lower two-sided 95% Wilson bound is 99.8743% ≥99%.
Recall is 70.5923% (3,051/4,322); exact class/symbol precision is 99.8033%, informational only. No holdout retuning or second evaluation occurred.
Seed `ticker-issuer-v2|20261106|`: 6,960 training and 1,741 holdout distinct descriptions; all 2,469 spent v1 descriptions (6,223 rows) were excluded entirely, without reopening their holdout file.
Before the new split, 2,881/25,089 references across 716 symbols were excluded: 2,821 lack dated quotes, 2 lack issuer-specific legacy history, 21 fall outside supported symbol windows, and 37 are ambiguous parser labels. The full list and row counts are in `artifacts-v2/removed-reference-labels.csv`; individual rows are in `artifacts-v2/removed-reference-rows.csv`.
Missing price evidence does not prove a symbol was unlisted. Precision and recall are conditional on the retained 22,208 price-evidenced references, not a complete historical listing census.
| Filing kind | Purchase rows | Person + ticker + price before | After |
|---|---:|---:|---:|
| Electronic | 27,550 | 17,830 | 18,055 |
| Scanned | 13,503 | 2,330 | 5,230 |
| Senate | 7,699 | 4,543 | 4,551 |
| Total | 48,752 | 24,703 (50.67%) | 27,836 (57.10%) |
The complete trade-year × filing-kind before/after table is `artifacts-v2/purchase-coverage-by-year-kind.csv`; the same accepted person IDs are used on both sides.
The reflink copy `/tmp/opencode/ticker-issuer-v2-proof/congress.duckdb` contains 6,678 derived fills in `enriched_congress_transactions`; canonical and enriched row counts are both 99,038. The manifest is `artifacts-v2/fills.csv`.
Bidirectional raw/canonical row differences, changed existing tickers, added/removed enriched IDs, changed filing counts, and corporate actors assigned congressional IDs are all zero; see `artifacts-v2/copy-result.json` and `artifacts-v2/independent-copy-checks.json`.
Named classes stay exact; unnamed classes use the longest positive-finite-close history in the fixed snapshot, with lexical ties. Positive ordinary-share type evidence is required; an unclassified sibling that could outrank the choice forces abstention.
Issuer equivalence uses cached SEC CIKs and explicit dated mappings. The observed COR reuse is separated: CoreSite cannot borrow Cencora’s backfilled prices; ABC/COR maps to Cencora from its supported dates. A complete historical security/issuer master remains unverified.
Price coverage requires positive finite security/SPY closes at both transaction/disclosure next-session entries and 90-day exits. It does not certify price-generation comparability, continuous histories, returns, or production scoring eligibility. Wilson is the prescribed row-level interval, not cluster-robust evidence for repeated descriptions.
All 17 assessments from ten requested Luna xhigh reviewers were evaluated; accepted defects were corrected before evaluation, and rejected recommendations are explained in `artifacts-v2/review-evaluations.json`. Pre-review inputs were preserved unconsumed in `artifacts-v2-pre-review/`.
Verification: 69 focused tests passed; full suite 1,830 passed, 23 pre-existing audit-fixture failures, 13 skipped and 419 deselected (`/tmp/opencode/ticker-issuer-v2-final-pytest.log`). The same 23 failures were reproduced on the unchanged baseline; selected implementation-file Ruff checks pass.
Commands ran from `/home/ubuntu/worktrees/insider-ticker-identity`, with `P=/home/ubuntu/insider-trading/.venv/bin/python`, `S=/home/ubuntu/insider-trading/data/congress.duckdb.snapshots/dd4201cc0f98487d9ce6a352bd549df0.duckdb`, `B=data/reviews/ticker-identity-20261106`, `O=$B/artifacts-v2`:
`PYTHONPATH=$PWD/src $P scripts/evaluate_ticker_issuer.py prepare --snapshot "$S" --sec "$B/artifacts-v2-pre-review/sec-company-tickers.json" --previous "$B/artifacts" --output "$O"`
`PYTHONPATH=$PWD/src $P scripts/evaluate_ticker_issuer.py measure --snapshot "$S" --output "$O" --scratch /tmp/opencode/ticker-issuer-v2-proof --roster "$B/artifacts/roster.json"`
`PYTHONPATH=$PWD/src $P -m pytest -q tests/test_issuer_resolution.py tests/test_ticker_identity.py tests/test_asset_ticker_map.py tests/test_asof_consumer_inventory.py`; full suite: `PYTHONPATH=$PWD/src $P -m pytest -q`.
To enable canonical fills, the other owner must add a source-identity-checked, time-versioned fill overlay in `Database._init_canonical_transactions_view` and one transactional batch CLI command under existing ownership, publishing once. Preserve existing tickers and raw provenance, expose derived resolution provenance, and retain `canonical_as_of` timing semantics. No OCR or source-lane SQL changes are needed.
The accepted `member_names.py` API and all reserved files are unchanged. No live database writes, owner lock, publication, transcription/per-row model calls, push, rebase or reset occurred. Code commits are `0b530aa1` and frozen model `8ab89a5e`; local generated evidence remains untracked under `artifacts-v2/`.
