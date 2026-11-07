# Core algorithm

One scoring path: a member score, and a stock signal built from it. Code: `src/analyzer/excess_return.py`, `src/analyzer/member_score.py`, `src/analyzer/member_score_eval.py`, integrated on `main` at `45b7c851` (originated on branch `member-score`).

## Quantities

Three returns exist. They are never mixed.

| Name | Definition | Use |
|---|---|---|
| Q1, member's own return | Excess return of a purchase over SPY from the first session close on or after the transaction date to the last session close on or before transaction date + 90 calendar days | The member score is estimated from it; validity is measured on it |
| Q2, follower return | Same, starting at the first session close after public disclosure | Informational only. Not the yardstick for the member score (owner decision 2026-11-06) |
| Portfolio return | Return of holdings rebuilt from dollar bands | Not used. 31% of sales have no prior purchase on record and band midpoints are off by up to 87% |

All returns use adjusted closes, with the stock and SPY taken on the same dates.

## Observations

- Congress purchases only (sources `house_pdf`, `gemini_ocr`, `senate_efd`). Sales, options, exchanges, Form 4 and 13F are excluded today. Whether options and sales should count is an open measurement (see the handoff).
- Person: Bioguide id from the roster resolver in `src/analyzer/member_names.py`.
- Episode: (person, resolved ticker, transaction date). Re-filings keep the earliest disclosure date.
- Unit: the mean Q1 of a person's matured episodes within (person, ticker, calendar quarter). Ten buys of one stock in a quarter are one observation.
- Matured at time t: disclosure date < t and Q1 exit date < t.

## Member score (Bayes)

For member i with units y_i1 .. y_in:

- Likelihood: y_ij | theta_i ~ N(theta_i, sigma^2)
- Prior across members: theta_i ~ N(mu, tau^2)
- Posterior: theta_i | y ~ N(m_i, v_i), with
  - precision lambda_i = 1/tau^2 + n_i/sigma^2
  - m_i = (mu/tau^2 + sum_j y_ij / sigma^2) / lambda_i
  - v_i = 1/lambda_i
- Probability the member's edge is positive: Phi(m_i / sqrt(v_i))

In matrix form, with Z the units-by-members indicator matrix: n = Z'1, S = Z'y, lambda = 1/tau^2 + n/sigma^2, m = (mu/tau^2 + S/sigma^2) / lambda.

Hyperparameters come from units matured before t, members with at least two units:

- sigma^2: pooled within-member variance (MSW)
- tau^2 = max(0, (MSB - MSW)/n0), n0 = (N - sum n_i^2 / N)/(k - 1)
- mu: precision-weighted mean of member means

When tau^2 = 0 the data shows no difference between members. The code reports that explicitly and prints no ranking.

Outcome scale: today units are simple excess returns winsorised at the 1st and 99th percentile of matured units. Winsorising caps the large wins the hypothesis treats as evidence; log excess returns without winsorising are the candidate replacement. The choice is open and is decided by the measurement in the handoff, not by preference.

## Stock signal (Bayes, additive)

Stock k has unknown 90-day excess return alpha_k with prior N(a0, s0^2).

- Selection model: member i's propensity to buy k is log-linear in alpha_k, P(i buys k | alpha_k) proportional to exp(beta_i (alpha_k - a0)).
- By Bayes: alpha_k | {i buys} ~ N(a0 + beta_i s0^2, s0^2). By definition theta_i = E[alpha | i buys], so beta_i = (theta_i - a0)/s0^2.
- For buyers B_k who act independently given alpha_k: alpha_k | B_k ~ N(a0 + sum over i in B_k of (theta_i - a0), s0^2).

Choices: a0 = mu (an average member's purchase is an uninformed draw and adds nothing) and s0^2 = sigma^2 (the model implies each member's outcome variance equals the stock prior variance).

With A the stocks-by-members 0/1 matrix of active purchases:

- edge = A (m - mu)
- edge variance from member uncertainty = A v
- expected excess = mu + edge
- P(alpha_k > mu | buyers) = Phi(edge / sqrt(sigma^2 + A v))

A purchase is active at `as_of` while it is disclosed (disclosure date <= as_of) and as_of <= transaction date + 90 days.

Assumptions and where they fail:

- Buyers are independent given the stock. Herding into popular names breaks this and overcounts. With pairwise correlation rho the sum should be divided by 1 + (|B| - 1) rho. No correction is applied; the stock-level check below shows whether one is needed.
- Purchases are rare, so a member not buying carries no evidence.
- The linear tilt holds while |edge| is small against sigma.
- Do not add up the probabilities Phi(m_i/sqrt(v_i)). They measure confidence about the member; a member with a tiny, certain edge would dominate.

Each recommendation also shows the buyers' mean entry close and the current close. The entry-price rule is not decided.

## Validity checks

Reported on every evaluation run. They are measurements, not gates.

1. Member persistence. Each new unit's Q1 regressed on its member's posterior known before the unit's transaction date. Monthly cross-sections, Fama-MacBeth mean slope, Newey-West lag 3. Two forms: per standard deviation of score, and a calibration slope in pp per pp, which is 1 if scores mean what they say.
2. Adding up. Per month and stock: the buyers' mean Q1 regressed on the summed edge, for all stocks and for stocks with at least two buyers. Slope 1 under the model; a slope that falls with buyer count is what herding looks like.

## Evidence so far (snapshot dd4201cc, 2026-11-06)

- Hindsight spread exists: tau = 1.37pp per 90 days across 238 scored members, sigma = 14.8pp.
- Member persistence, old form (scored at disclosure, winsorised): slope -0.128pp per SD, SE 0.198, t -0.64, 127 months, n 11,909. The estimator recovers an injected between-member SD of 2pp with t about 8 on simulated data.
- Follower return, informational: slope -0.267pp per SD, SE 0.192.
- Known defects that could hide persistence: 25% of purchase episodes have no price (acquired and delisted names missing, some large caps excluded as non-comparable); 40% of purchase rows have no usable ticker or member; options and sales are not scored; scanned filings are only partly admitted.
- 22 specifications were run before the member-score module existed; none reached |t| = 2. Count every further variant.

## Post-repair registered results (2026-11-07)

The five fixed specifications registered with the core validity checks and the single jurisdiction contrast completed on snapshot `ecd9778f657948919eb5d91e0d5d8317`. The four core diagnostics completed on computational start 2 and were not rerun after the later allocation-only memory fix; the jurisdiction contrast completed on start 4 after three unsuccessful empty attempts. These remain historical re-estimations, not fresh-holdout confirmation. **Pre-execution implementation clarification (not a design amendment):** frozen revision D80 already required disclosure and the selected Q1 exit to predate the score date; for an evidenced terminal exit, the evidence-available date must predate the score date too. This is implemented in D80 `src/analyzer/member_score.py` (`_q1_outcomes_matured` and `matured_units`), before outcome evaluation; it is not a criterion inferred or changed from these results. The successful composed evaluation revision included the equivalent exact pair-selection shortcut (`a8ee0400`) plus the shared-map allocation fix (`45a5ff2f`, integrated on `main` as `45b7c851`); neither changed the estimator, frozen inputs/cohort, or threshold, and the synthetic before/after output was identical. No criterion, horizon, cohort, or diagnostic was changed and no variant was added.

| Fixed diagnostic | Estimate (SE) | 95% interval | Units |
|---|---:|---|---|
| Member persistence, pp per score SD | -0.190 (0.177) | [-0.537, +0.157] | 13,106 units; 123 months |
| Member calibration, pp per pp | -6.785 (5.959) | [-18.464, +4.894] | 13,106 units; 123 months |
| Stock adding-up, all stocks, pp per pp | -5.738 (4.953) | [-15.446, +3.969] | 14,037 units; 123 months |
| Stock adding-up, at least two buyers, pp per pp | -2.312 (2.423) | [-7.061, +2.436] | 2,567 units; 94 months |

The separate signed jurisdiction contrast was +0.823471 pp/90 days (SE 0.639702; 95% CI [-0.430345, +2.077287]; 7,000 episodes, 177 members, 128 months; MDE 1.791166 pp versus the +1.00 pp threshold). Its uncertainty is conditional on the registered member/month clustering, not issuer- or overlapping-window-robust. All five results are measurements only; there is no hypothesis verdict. The jurisdiction protocol remains the frozen design at `d80c1f4805240b21e2f002be9550ec6688c2e9ec`, SHA-256 `108fcbeca3067c4eb54a4726f62ec953718eb69000eb8a2e6870146effff69b4`; current status is not a design amendment. See the [completed report](file:///home/ubuntu/worktrees/insider-postrepair-evaluation/data/reviews/postrepair-evaluation-20261107/report.md) and [core result log](file:///home/ubuntu/worktrees/insider-postrepair-evaluation/data/reviews/postrepair-evaluation-20261107/core-validity-attempt-2.log).
