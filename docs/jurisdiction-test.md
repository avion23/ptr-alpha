# Combined purchase/sale jurisdiction test protocol

**Status:** frozen analysis specification; no feature or loader implementation. This improves the measurement link from member/committee jurisdiction to sector-adjusted trade outcomes. It makes no finding about the informed-trading hypothesis.

## Order and preregistration

Keep the owner's order: finish `recommend_oldtool_rule` first; only then implement `jurisdiction_signal`. Do not run this test during that work. After the row, ticker, and price data repairs, the parent session will run this specification once on a frozen input snapshot.

The 19 specifications recorded in `data/reviews/jurisdiction-20261106/report.md` are exploratory, not a fresh holdout. The post-repair analysis is one preregistered re-estimation, not independent out-of-sample confirmation: its historical dates overlap the earlier analysis. Do not select from or add to the earlier variants.

Before loading the analysis cohort or reading any Q1 outcomes, create the analysis branch from the then-current integration head and record the branch/head, this specification's revision, the frozen input snapshot ID, and source versions. Freeze the cohort, committee-to-SIC crosswalk, and classification inputs first. No rerun after seeing outcomes, horizon or model sweep, alternate committee-date sensitivity, or subgroup analysis.

## One primary contrast

The unit is one member × issuer × transaction date × direction episode. Collapse repeated filings for the same episode to one episode (using the largest reported amount where filings overlap, as in the exploration); do not weight episodes by amount or count filing rows as independent observations. Opposite directions are distinct episodes. Each episode has equal weight.

For each episode, set `J=1` when at least one assigned full committee or subcommittee maps to the issuer's 2-digit SIC sector under the frozen jurisdiction crosswalk; subcommittee membership counts toward its parent committee. Set `J=0` only when both the member's complete assignment and the issuer sector are known and no assigned committee covers it. Ignore chair/ranking status. A missing member assignment, unresolved issuer/SIC, or otherwise indeterminate mapping is **unknown**, not `J=0`.

Use one outcome, `Q1_i`: the existing 90-calendar-day transaction-date return in percentage points, in excess of SPY over the same interval. Define `s_i=+1` for a purchase and `s_i=-1` for a sale. For each 2-digit SIC × transaction-calendar-month cell, first construct `B_gm`, the equal-weight mean of **unsigned purchase-direction Q1** across distinct issuers' eligible member-purchase episodes in that cell. Average repeated purchase episodes within issuer before averaging issuers; exclude the tested issuer from its own benchmark and require at least five other issuers. Do not include sales in this reference pool.

The episode outcome is then:

```text
Y_i = s_i × (Q1_i − B_gm)
```

Build the ordinary, unsigned sector benchmark before applying the trade sign. In particular, do **not** calculate `s_i × Q1_i − B_gm`; that subtracts an unsigned benchmark from an already-negated sale and gives the wrong signed excess return. A missing sector benchmark or fewer than five other issuers makes the episode outcome unknown; do not substitute zero or SPY.

The sole estimand is the equal-weight mean difference:

```text
Δ = mean(Y_i | J=1) − mean(Y_i | J=0)   [percentage points per 90 days]
```

Estimate it as the coefficient on `J` in an intercept-plus-`J` regression with no other covariates. Use two-way cluster-robust uncertainty by member and transaction calendar month, not row-level standard errors. Report the number of episodes in each group and the numbers of distinct members and months represented. Report the estimate, standard error, and two-sided 95% confidence interval.

The prespecified economically meaningful effect is **+1.00 percentage point per 90 days**. Report `MDE = 2.8 × SE` (the approximate minimum detectable effect at 80% power and two-sided 5% size); if MDE exceeds 1.00 pp, state that this design cannot reliably resolve the prespecified magnitude. The MDE for the repaired cohort is unknown until the one run. Do not convert this threshold into an unregistered alternate test or claim a verdict here.

## Frozen cohort, dates, and missingness

Use all eligible House and Senate member episodes with transaction dates **2015-01-01 through 2026-08-08 inclusive**. The end date fixes a 90-calendar-day outcome window mature by the report's 2026-11-06 data date. Use the same existing Q1 return implementation for every episode; do not introduce another horizon or return calculation. Freeze one post-repair canonical snapshot before opening outcomes; later data extensions are outside this cohort.

For committee status, use the latest dated `committee-membership-current.yaml` version at or before the **start of the transaction quarter**. Use this quarter-start assignment for the entire test; do not also run the transaction-date sensitivity. The source report notes that committee versions can lag the opening weeks of a new Congress; retain that as a limitation.

SIC is the issuer's **current** SEC SIC from the 2026-11-06 retrieval, not point-in-time SIC at the transaction date. State this limitation prominently: a current code can misclassify a historical issuer's sector, and the current SEC ticker list omits some renamed or delisted issuers. The test is not a fully point-in-time jurisdiction classification until dated SIC/issuer history exists.

Include only episodes with known member, issuer, committee classification, SIC, mature Q1, and eligible sector benchmark. Exclude missing/ambiguous inputs from the contrast and count them by reason (including committee record, SIC/issuer mapping, Q1 maturity/price history, and benchmark support); do not impute unknowns as zero or as J0. Apply no amount, committee-group, industry, party, or member-frequency filters.

## Source inventory and gaps for later tracked loaders

The source report identifies these inputs and versions:

- Committee history: `unitedstates/congress-legislators`, upstream commit `97261713f5da`; dated `committee-membership-current.yaml` revisions and `committees-current/historical.yaml`. The exploration derived `committee_assignments_by_quarter.csv` for 2015Q1–2026Q4.
- Issuer classification: SEC `company_tickers.json` plus `data.sec.gov/submissions/CIK*.json` (`sic` field), retrieved 2026-11-06. The exploration derived `ticker_sic.csv`; it is current-list/current-SIC data, not historical SIC.
- Review-bundle scripts: `extract_committees.py`, `fetch_sic.py`, `load_episodes.py`, and `jurisdiction.py`; generated files also include `episodes_annotated_purchases.csv`, `results.json`, and `placebo.json`.
- The checkout has `data/ticker_cache/company_tickers.json`; it is also under ignored `data/`. The report-side scripts and derived tables are in the ignored `data/reviews/jurisdiction-20261106/` bundle, not tracked loader/source contracts. Tracked code paths whose names are relevant for later integration include `src/analyzer/sec.py`, `src/analyzer/sector_data.py`, `src/analyzer/ticker_resolver.py`, `src/analyzer/price_source.py`, `src/analyzer/price_snapshot.py`, and `src/analyzer/price_index.py`; inspect/reuse them when implementing, not in this protocol-only phase.

Missing data to resolve or explicitly retain as coverage limits: point-in-time SIC and dated issuer/ticker identity (especially renamed/delisted securities); a tracked, version-pinned committee source and deterministic quarter-assignment loader; and authorized, independently validated delisted-security price/action history. `worklog.csv` records the price-history source as blocked: Yahoo lacks tested target histories including TWTR, ATVI, PXD, and WBA, and no paid source is authorized. Do not silently treat any of these gaps as zero return or out-of-jurisdiction.

No database/outcome query, replay, loader, feature, test, or worklog edit is part of authoring this protocol.
