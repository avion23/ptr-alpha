# Ticker resolution and member identity — partial delivery
FACT: Branch `ticker-identity`, worktree `/home/ubuntu/worktrees/insider-ticker-identity`; snapshot `dd4201cc0f98487d9ce6a352bd549df0`; **ticker precision requirement failed**.
EMPIRICAL RESULT: All before/after numbers below are from this snapshot and its scratch reflink, not the live database.
| Measure | Before | After (identity only) |
|---|---:|---:|
| Canonical rows, all sources | 99,038 | 99,038 |
| House/Senate rows | 93,585 | 93,585 |
| Name-based identity groups / matched Bioguide persons | 438 | 427 + 3 unmatched names |
| Rows with legacy member_key / matched Bioguide ID | 14,904 | 93,566 |
| House/Senate rows with ticker | 63,593 | 63,593 |
| Purchase rows with ticker | 31,847 / 48,752 | 31,847 / 48,752 |
| Purchase rows with identity, ticker and price endpoints | 4,544 (9.32%) | **24,694 (50.65%)** |
DERIVATION: Before identity is the existing nonblank `member_key` proxy, not an authoritative person ID; the comparison measures coverage, not validated scoring eligibility.
FACT: Price coverage requires positive finite security/SPY closes at first sessions after transaction/disclosure and both 90-calendar-day exits; generation comparability is NOT certified here. No returns or scoring weights changed.
EMPIRICAL RESULT: Fixed SHA256(`ticker-identity-v1|description`) split, ticker tokens masked: 9,873 train / 2,469 holdout distinct descriptions; 25,089 / 6,223 rows. Only train pairs fit the resolver.
EMPIRICAL RESULT: The sole holdout evaluation resolved 4,305 rows, 4,204 correctly: **precision 97.6539%, recall 67.5558%**, below 99%. No holdout-driven retuning or second evaluation occurred.
DERIVATION: Errors include missing share classes (Berkshire 30), obsolete Comcast symbols (17), and suspect reference labels THE/NEW (47). Ground truth is not uniformly reliable; that does not waive the failed criterion.
EMPIRICAL RESULT: Unaccepted proposals: 7,416 ticker fills; 5,821 have price endpoints. By source (fills/priced): gemini_ocr 7,230/5,721; house_pdf 97/79; senate_efd 89/21. **Applied ticker fills: zero.**
EMPIRICAL RESULT: By filing kind (fills/priced): scanned 6,804/5,360; electronic 523/440; Senate 89/21. Complete year × source × filing-kind counts: `artifacts/coverage-by-year-source.csv`.
EMPIRICAL RESULT: Proposal totals by year (fills/priced): 2012–13 0/0; 2014 17/12; 2015 919/444; 2016 119/83; 2017 91/70; 2018 313/211; 2019 349/314; 2020 1,663/1,522; 2021 71/65; 2022 43/37; 2023 524/442; 2024 14/12; 2025 58/52; 2026 3,235/2,557.
FACT: Candidate-only audit lists: `artifacts/newly-resolved-random-30.csv` (seed 20261106), `artifacts/newly-resolved-lowest-30.csv` (lowest official-pair support, then row ID). Support is evidence count, NOT calibrated confidence.
FACT: Identity audit lists: `artifacts/merges-random-20.csv`, all 40 beyond nickname/middle-initial differences in `artifacts/merges-nontrivial.csv`, and all 109 pairs in `artifacts/all-merges.csv`.
EMPIRICAL RESULT: Unmatched names, all gemini_ocr: Ada Norah Henriquez 4 rows; Ashley Hinson Arenholz 14; John Thomas Graves 1. See `artifacts/unmatched-names.csv`; no guessed IDs assigned.
FACT: Roster crosswalk revision `577ca04282d14688cb14f6559eb27b52bdc50dfc`; current House IDs corroborated against Clerk MemberData XML; roster-linked Wikidata aliases supply legal-name variants. Inputs/URLs are in `artifacts/roster*.json` and `artifacts/wikidata-aliases.json`.
DERIVATION: Unique roster-name matches outside service dates retain the same person ID with an explicit reason (85 rows); dates disambiguate competing people, never merge them. Form 4/13F actors receive no congressional ID.
UNKNOWN: Exhaustive independent proof that no different people were merged is unavailable; inspected random/nontrivial pairs showed no conflicting people. Historical Bioguide pages returned HTTP 403; secondary aliases are not official-name verification. Nineteen rows remain unresolved.
EMPIRICAL RESULT: Reflink `/tmp/opencode/ticker-identity-proof/congress.duckdb`: zero changed/lost/added source or canonical rows, zero lower filing counts, zero enrichment join expansion, zero corporate person IDs. Enriched-view ticker changes: zero.
FACT: `enriched_congress_transactions` exposes derived person IDs and separate `proposed_ticker`; failed precision prevents coalescing proposals into ticker. Production integration is NOT enabled; another worker's files are unchanged.
FACT: Reproduction commands (run from the worktree; `P=/home/ubuntu/insider-trading/.venv/bin/python`, `S=/home/ubuntu/insider-trading/data/congress.duckdb.snapshots/dd4201cc0f98487d9ce6a352bd549df0.duckdb`, `O=data/reviews/ticker-identity-20261106/artifacts`):
`PYTHONPATH=$PWD/src $P scripts/evaluate_ticker_identity.py prepare --snapshot "$S" --output "$O"` fixes inputs (requires a fresh output directory; downloaded roster provenance is pinned).
`PYTHONPATH=$PWD/src $P scripts/evaluate_ticker_identity.py measure --snapshot "$S" --output "$O" --scratch /tmp/opencode/ticker-identity-proof` produced the one failed holdout result and exited before copying.
`PYTHONPATH=$PWD/src $P scripts/evaluate_ticker_identity.py enrich --snapshot "$S" --output "$O" --scratch /tmp/opencode/ticker-identity-proof` used the saved aggregate result, not holdout labels, to produce metrics/CSVs and the identity-only copy.
`PYTHONPATH=$PWD/src $P -m pytest -q tests/test_ticker_identity.py tests/test_asset_ticker_map.py tests/test_asof_consumer_inventory.py` → 54 passed; selected implementation-file Ruff checks pass.
EMPIRICAL RESULT: Full suite: 1,815 passed, 23 failed, 13 skipped, 419 deselected (`/tmp/opencode/ticker-identity-final-pytest.log`). The unchanged baseline reproduces all 23 audit-report fixture failures (`dpi` argument mismatch; `/tmp/opencode/ticker-identity-baseline-audit-tests.log`). No retired review code was repaired.
FACT: No live writes, owner lock, publication, model/provider calls, push, rebase or reset. Existing data/API contracts were not changed. Generated evidence remains local and untracked under `artifacts/`.
UNKNOWN: The ticker resolver is research only; its failed precision, incomplete historical symbol lifecycle coverage and ambiguous share classes prevent claiming the requested ticker-resolution task complete.
