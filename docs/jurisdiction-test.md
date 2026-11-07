# Combined purchase/sale jurisdiction test protocol

**Status:** The classifier, recommendation flag, read-only episode loader, and fixed-contrast evaluator are implemented and integrated on `main` at `45b7c851`. The single registered analysis completed on evaluation revision `45a5ff2f52d38a8927afec0d9f50e37198449607`. The statistical protocol remains the frozen design at commit `d80c1f4805240b21e2f002be9550ec6688c2e9ec`, SHA-256 `108fcbeca3067c4eb54a4726f62ec953718eb69000eb8a2e6870146effff69b4`. This status note does not amend the design.

> The pre-execution sequencing and source-inventory notes below are retained as written to preserve the frozen record. They describe the plan and implementation gaps at preregistration, not pending instructions. The classifier, loader, and one fixed run are complete; results are appended below.

## Order and preregistration

Keep the owner's order: finish `recommend_oldtool_rule` first; only then implement `jurisdiction_signal`. Do not run this test during that work. After the row, ticker, and price data repairs, the parent session will run this specification once on a frozen input snapshot.

The 19 specifications recorded in `data/reviews/jurisdiction-20261106/report.md` are exploratory, not a fresh holdout. The post-repair analysis is one preregistered re-estimation, not independent out-of-sample confirmation: its historical dates overlap the earlier analysis. Do not select from or add to the earlier variants.

Before loading the analysis cohort or reading any Q1 outcomes, create the analysis branch from the then-current integration head and record the branch/head, this specification's revision, the frozen input snapshot ID, and source versions. Freeze the cohort, dated committee-assignment snapshots, member roster, exhaustive committee-to-SIC crosswalk, and SIC inputs, recording their source versions and content hashes. No rerun after seeing outcomes, horizon or model sweep, alternate committee-date sensitivity, or subgroup analysis.

## One primary contrast

The unit is one member × issuer × transaction date × direction episode. Collapse repeated filings for the same episode to one episode (using the largest reported amount where filings overlap, as in the exploration); do not weight episodes by amount or count filing rows as independent observations. Opposite directions are distinct episodes. Each episode has equal weight.

The frozen crosswalk must enumerate every committee/subcommittee in the dated assignment snapshots against every valid observed **4-digit SIC code** in the frozen issuer classification input, with exactly one status per pair: `covers`, `no_coverage`, or `unresolved`. Preserve the original source's exact SIC ranges in `jurisdiction.py::GROUPS`; do not replace a partial 4-digit range with an entire 2-digit sector or discard a known exact match as unknown. Two-digit SIC is used only for the sector benchmark below. A missing or ambiguous crosswalk entry is `unresolved`, not `no_coverage`. Assignment status is complete only when the dated source snapshot is valid, the member is unambiguously matched to the frozen member roster, and all of that member's assignment entries parse. An empty assignment is known none only when the complete snapshot/source explicitly represents an empty list or guarantees exhaustive assignment coverage; if neither holds, no assignment entries mean **unknown**. A member absent from the roster, an unmatched/ambiguous identity, or an invalid/incomplete snapshot is **unknown**. Set `J=1` if any known assignment covers the issuer's full SIC code. Set `J=0` only when the issuer SIC and complete assignment are known and every assignment has an explicit `no_coverage` mapping for that code (including a complete known-empty assignment). Any otherwise indeterminate classification is **unknown**, not `J=0`. Subcommittee membership counts toward its parent committee according to the frozen parent mapping. Ignore chair/ranking status.

This replaces an unconsumed coarse-SIC classification specification after source inspection, before any new outcome read or empirical test. The sole signed contrast, cohort, sector benchmark, and inference rule are unchanged; this is not an additional tested variant.

Use one outcome, `Q1_i`: the existing 90-calendar-day transaction-date return in percentage points, in excess of SPY over the same interval. Define `s_i=+1` for a purchase and `s_i=-1` for a sale. For each 2-digit SIC × transaction-calendar-month cell, construct `B_gm` from **all mature member-purchase episodes in the fixed House/Senate date universe with known member, issuer identity, SIC, and Q1**, whether or not their committee assignment or `J` is known. Average repeated purchase episodes within issuer first, then equally weight distinct issuers. For each tested episode, exclude all purchase episodes from its issuer and require at least five other issuers, each with at least one such episode. Do not include sales in this reference pool. If support is insufficient, the tested episode's outcome is unknown.

The episode outcome is then:

```text
Y_i = s_i × (Q1_i − B_gm)
```

Build the ordinary, unsigned sector benchmark before applying the trade sign. In particular, do **not** calculate `s_i × Q1_i − B_gm`; that subtracts an unsigned benchmark from an already-negated sale and gives the wrong signed excess return. A missing sector benchmark or fewer than five other issuers makes the episode outcome unknown; do not substitute zero or SPY.

The sole estimand is the equal-weight mean difference:

```text
Δ = mean(Y_i | J=1) − mean(Y_i | J=0)   [percentage points per 90 days]
```

Estimate it as the coefficient on `J` in an intercept-plus-`J` regression with no other covariates. Use two-way cluster-robust uncertainty by member and transaction calendar month, not row-level standard errors. This meets the required member/month uncertainty reporting, but does not cover residual dependence from the same issuer appearing across months or cross-month dependence from overlapping 90-day Q1 windows; report the interval as conditional on the specified clustering, not fully robust. Report the number of episodes in each group, distinct members and months represented, and episode counts for each `J` × direction cell. Purchase/sale mix may differ by `J`; the equal-episode `Δ` is a combined signed-outcome association, not a direction-adjusted or causal effect. Report the estimate, standard error, and two-sided 95% confidence interval.

Before any outcome run, fix the variance convention: Cameron–Gelbach–Miller inclusion–exclusion, member component + month component − member/month intersection component. Apply `G/(G−1) × (N−1)/(N−2)` separately to each component, where `G` is that component's cluster count and `N` the complete contrast's episode count. Use the normal critical value 1.96. Fewer than two clusters in any component, `N≤2`, or a negative variance gives `NOT_ESTIMABLE` uncertainty, not clipped variance or an alternate estimator. The point contrast may still be reported when both groups exist.

The prespecified economically meaningful effect is **+1.00 percentage point per 90 days**. Report `MDE = 2.8 × SE` as a normal-approximation minimum detectable effect at 80% power and two-sided 5% size under the stated uncertainty estimate; if it exceeds 1.00 pp, report that the nominal MDE exceeds the threshold. This approximation does not account for the issuer and overlapping-window dependence listed above and is not a complete power guarantee. The MDE for the repaired cohort is unknown until the one run. Do not convert this threshold into an unregistered alternate test or claim a verdict here.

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

## Stopping decision

After inputs are frozen, run this specification once and report `Δ`, its stated 95% confidence interval, the approximate MDE, cohort/group and `J` × direction counts, and exclusions by reason. Do not tune or rerun after viewing outcomes. Treat the result as a measured association only, not a verdict on the informed-trading hypothesis. Do not add an estimator, bootstrap, or other inference variant unless the parent first revises this specification.

The complete post-repair evaluation batch must also report the four already-fixed core validity diagnostics from `docs/core-algorithm.md` using the identical frozen snapshot: member persistence, member calibration, stock adding-up for all stocks, and stock adding-up for at least two buyers. Run the existing `member-score-eval` path once, without changing its purchase eligibility or unit definition. Count **five post-repair specifications** in the joint report: this one jurisdiction contrast plus those four required diagnostics. The core diagnostics are not jurisdiction subgroups or additional jurisdiction variants; the jurisdiction command's own specification count remains one.

## Observed results (2026-11-07; status only)

The one fixed contrast completed on snapshot `ecd9778f657948919eb5d91e0d5d8317`: Δ = **+0.823471 pp/90 days** (SE 0.639702; 95% CI [-0.430345, +2.077287]); 7,000 episodes (J=1: 2,123; J=0: 4,877), 177 members, 128 months. The nominal MDE is **1.791166 pp**, above the fixed +1.00 pp threshold; the interval includes zero and the threshold. This is a historical association, not a fresh holdout, direction-adjusted or causal effect, follower-profit estimate, or hypothesis verdict. Uncertainty remains conditional on member/month clustering and is not robust to issuer reuse or overlapping windows; current SIC, source-quarter provenance, missing historical/delisted prices, and other limitations above remain unchanged.

All five fixed specifications completed (one jurisdiction contrast plus the four core diagnostics) in six computational starts: two core starts and four jurisdiction starts. The core diagnostics completed on start 2 and were not rerun after the later allocation-only memory fix. Jurisdiction starts 1–3 produced empty results; start 4 exited 0 in 509.499 seconds after the shared close-map memory fix. All attempts remain in the evidence bundle. The execution-only retry amendment is recorded separately in `computational-revision-attempt-4.json`; the original preregistration is retained. The protocol, cohort, estimator, uncertainty convention, threshold, and source requirements were not changed. Frozen design identity: D80 `d80c1f4805240b21e2f002be9550ec6688c2e9ec`, SHA-256 `108fcbeca3067c4eb54a4726f62ec953718eb69000eb8a2e6870146effff69b4`. See the [completed batch report](file:///home/ubuntu/worktrees/insider-postrepair-evaluation/data/reviews/postrepair-evaluation-20261107/report.md), [successful jurisdiction result](file:///home/ubuntu/worktrees/insider-postrepair-evaluation/data/reviews/postrepair-evaluation-20261107/jurisdiction-result-attempt-4.json), [frozen preregistration](file:///home/ubuntu/worktrees/insider-postrepair-evaluation/data/reviews/postrepair-evaluation-20261107/preregistration.json), and [core diagnostic log](file:///home/ubuntu/worktrees/insider-postrepair-evaluation/data/reviews/postrepair-evaluation-20261107/core-validity-attempt-2.log).
