# LEGACY strategy charter: scheduled actor-weighted setups

This is the historical R6 charter for the actor-weighted `setups` command
currently called by `cron/daily_setups.sh`. That cron entry and its code remain
in place pending the owner's decision about the remaining cron jobs. This is a
separate legacy path from the member-score and `recommend` path specified in
[`core-algorithm.md`](core-algorithm.md); it does not change that algorithm.

Written 2026-10-16 from the first-principles review. This is the R6 the
review found missing: the single objective, what is NOT claimed, and the
pre-registered rule for real money. Parameters below are the operating values
for this legacy path, not tuned optima — tuning without an objective was the
trap this charter closes.

This charter covers the actor-weighted `setups` path and its `kind: setups`
receipts. It does not redefine the distinct-buyer consensus rule or validate
`kind: ticker_consensus` decisions. Their scores and evaluation evidence are
separate; the presence of a ranked setup is not a qualifying consensus signal.

## Objective (R6)

Maximize 90-calendar-day SPY-relative forward excess per served decision,
net of spread and fees, at a modeled limit-fill rate for the entry rule.
Unit of account: one served ranked set (per-decision receipt). Secondary:
hit rate (fraction of entries with excess > 0), worst-decision loss.

- Baselines every result must beat: SPY buy-and-hold over the same window
  (by construction, excess is SPY-relative) and the unskilled filter (all
  eligible buys, unranked).
- Non-goals: sizing (flat $3k always), timing within the window, dividends
  capture (avoided, currently operator-enforced — see R9).

## What the legacy weighted-setup score is (and is not)

For ticker T, the score is
`(1.5 if valid 13F corroboration else 1) × Σ(w_a × d_a)` over accepted
initiating actors (see `src/analyzer/setups.py:score`). Each actor contributes
at most once: the scorer chooses that actor's usable evidence with the highest
decay, multiplies by the actor weight, and drops contributions below 0.05
before summing.

The actor weight is the point-in-time Beta-binomial posterior mean
`w_a = (hits_a + 20 × p_s) / (n_matured_a + 20)`
(`src/analyzer/actors.py:compute_weight`). `n_matured` counts matured, priced,
comparable 90-day total-return excess episodes measured from the first NYSE
close after disclosure through the close on or before disclosure + 90 days;
`hits` counts positive episodes. This is the legacy setup skill history, not
the transaction-date Q1 member score. House PTR, House OCR (`gemini_ocr` as
the stored source value), Senate eFD, and Form 4 use the measured common prior
`p_s = 4846/10530 ≈ 0.460209`.
With no matured episodes the weight is that prior; 13F is not an initiating
source and has weight zero. Skill history is point-in-time: disclosures and
outcome windows must be mature before the decision date.

For event evidence, `d_a = 0.5 ** (days_since_disclosure / 90)` by default;
position evidence has `d_a = 1`. The 90-day value is the event half-life, and
evidence older than two calendar months is not usable. The default fair-price
condition is current price at or below `1.05 × entry reference`. Valid 13F
corroboration is opt-in and requires a distinct non-initiating actor on the
curated manager watchlist with a current positive-share position disclosed by
the decision date and no more than 180 days old. It applies one 1.5 multiplier
to the summed score: not `1.5^C`, and not once per corroborator.

The score is a legacy setup rank, not a predicted return or proof of skill.
Accepted actor count is used by the ranking eligibility rule, not as a score
multiplier or vote. Never size by score magnitude.

Tie degeneracy is substantive: a prior output with 77 tickers at score 0.78
is one tied score cluster, not 77 distinguishable ranks. Alphabetical ordering
is a deterministic tie-break only, never evidence of a score difference.

13F corroboration remains disabled by default. The explicit opt-in is
`INSIDER_ENABLE_13F_CORROBORATION=1`. The setups CLI resolves it once and passes
the same Boolean through candidate construction, gating, scoring, and receipt
recording. Scorer-version-3 receipts freeze `enable_13f_corroboration` in their
recipe; verification requires that explicit Boolean and never resolves it
from the current environment. Version-1 and version-2 receipts retain integrity
checks but cannot replay through the corrected version-3 scorer. They are not
rewritten or silently migrated; pre-recipe receipts remain integrity-only.

## Requirements table

| # | Requirement | Check / threshold | Status 2026-10-16 |
|---|-------------|-------------------|-------------------|
| R1 | Served set recorded per decision | receipt verifies `agreement: True` | PASS |
| R2 | Point-in-time (no future data) | as-of scoping + consumer-inventory test | PASS (code; ingestion history begins 2026-06-21 — earlier dates are disclosure-frame only, see Replay frames) |
| R3 | Determinism | `test_decision_determinism` | PASS |
| R4 | Entry ≤ 1.05× insider ref | gate in `score()`, unit-tested | PASS |
| R5 | Quote ≤ 5 calendar days old | stale-quote block, unit-tested | PASS |
| R6 | Objective + promotion rule stated | this charter | PASS (as of here) |
| R7 | Skill predicts forward excess | backtest clustered \|t\|≥2 (8 clusters) | FAIL (t=0.81 / 0.55) |
| R8 | Costs modeled (spread, fees, fill-rate) | harness accounts spread/fees/fills | PARTIAL — fill existence proven (eligible ⟺ day-1 fill, limit arithmetic on closes); spread as sensitivity only (0–50bps moves nothing: eligible −2.56→−3.06pp, tercile contrast unchanged at −0.35pp) |
| R9 | Dividend avoidance | ex-div check in scoring path | PARTIAL — gate live in `score()` (7d ticker block, `ex_dividends` map, missing = unknown/off) with `dividends` table + refresh population; live rows pending provider quota (Yahoo throttled 2026-10-16) |

## Promotion rule (pre-registered)

No position size above flat $3k unless ALL hold on a frozen harness:
1. Among-eligible top-vs-bottom score-tercile forward excess > 0,
   net of spread + fees at modeled fill rate — TESTED 2026-10-16: FAIL
   (top−bot −0.35pp, t=−0.44);
2. clustered (by month) |t| ≥ 2;
3. limit-fill rate for the ≤1.05× rule reported (fills, not assumptions);
4. result replicated on the frozen walk-forward block (below) — ingestion-time frame, defined 2026-10-17, unrun.

Current evidence meets none of 1–4: sizing stays flat, paper is defensible.

## Replay frames (declared 2026-10-17)

Two frames exist. They answer different questions and are never pooled.

- **Disclosure-time frame** (research lane): today's complete database,
  rows filtered by `disclosure_date <= decision date`. Backs every
  historical signal-research panel. Known
  bias: hindsight completeness — it sees filings the live pipeline had
  not yet ingested. This is completeness bias, not price look-ahead:
  all added filings were public at disclosure, and entry/exit prices are
  strictly decision-forward. Effect on the top−bot contrast is
  second-order (both legs share the frame); the level vs SPY is the
  complete-population quantity, not the live quantity.
- **Ingestion-time frame** (validation lane): rows promoted, accepted,
  and created by end of the decision date (`canonical_as_of`), plus the
  per-decision decision receipts, which freeze candidates, weights, and
  quotes outside the database. Backs every product-validation and
  promotion-rule claim. The DB's first ingestion watermark is
  2026-06-21, so no earlier date is replayable in this frame; that
  history is closed, not reconstructed.

Every backtest artifact must record which frame produced it. A pooled
estimate that mixes frames is invalid regardless of its t-statistic.

### Frozen walk-forward block (promotion-rule item 4)

Defined 2026-10-17, before any of its data exist. Block = decision dates
2027-01-15, 2027-07-15, 2028-01-15, 2028-07-15. Frame: ingestion-time
(canonical_as_of), the live frame — the DB will contain those ingestions
naturally. Estimator: unchanged published estimator (per-decision score
terciles via rank(pct=True), bottom ≤ 1/3, top ≥ 2/3; pooled equal-weighted
mean of per-date top−bot diffs; SE = std(ddof=1)/√4; clustered t with
cluster = decision date; bar |t| ≥ 2). Sample-size expectation from the
published panels: ~330–440 eligible rows and ~150–215 ranked rows per date
(~1,400–1,700 eligible, ~600–880 ranked over the block); a date yielding
< 50 eligible events or < 20 candidate tickers is DEGENERATE and the
harness refuses it.

Reporting rule: show row counts beside the independent groups used for
uncertainty (distinct decision-date × member groups, and date clusters when
the estimator clusters by date). If the underlying grouped count is not
available, label it UNKNOWN; episode/row counts are not independent groups.
The member-ranking caller currently supplies member labels but not decision
dates to the posterior estimator; its independent date×member group count is
therefore UNKNOWN until the rank-members reporting path passes those labels.
For this four-date block, the threshold t=2 with df=3 corresponds to a
two-sided p=0.1393, not 95% confidence. The preregistered |t|≥2 bar is a
decision threshold, not a 95%-confidence claim.

Per decision date, the live unscoped rank MUST run with --receipt (the
receipt is the frame anchor and the degeneracy cross-check), and the
harness cohort run (--frame ingestion) MUST be written to
data/backtest_assumptions/walkforward/ at D+1, write-once. No interim
analysis of block cohorts is permitted; the artifacts are sealed.

Unseal: no earlier than 2028-11-01 (last entry 2028-07-15 + 90d
maturity + session adjustment). The operator (single-operator repo; integrity via
the receipts hash chain + git) runs the harness on the block, records in
one gitignored data/backtest_assumptions/walkforward/unseal-<date>.json artifact
(not a committed narrative report): DB sha256, git sha,
verify_decision output (fail-closed) for each block receipt, per-date
cohort counts + guard results, and the full estimator table. At unseal,
promotion-rule items 1–4 are evaluated ON THE BLOCK cohorts. A block FAIL
is final for the tested variant; a block PASS advances the variant to a
full charter re-test. The block may be extended only by a pre-registered
charter amendment committed before the first unsealed date.

## Known non-circular result

### Superseded/corrected interpretation (2026-10-20)

The earlier wording that the eligible/ineligible contrast was a “loss
reduction” or validated a loss-cutting rule is superseded.
`data/backtest_assumptions/summary.csv:5`
reports a difference of means: eligible mean excess = −2.55999pp and
ineligible mean excess = −0.52216pp, so eligible minus ineligible = −2.03783pp
(reported clustered t=−4.65). This is an observed group contrast, not a loss
reduction and not a causal effect. It does not support an alpha or skill claim.
