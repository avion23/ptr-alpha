# Core algorithm

One scoring path: a member score, and a stock signal built from it. Code: `src/analyzer/excess_return.py` (the return), `src/analyzer/member_score.py` (score and signal), `src/analyzer/member_score_eval.py` (validity), `src/analyzer/member_score_data.py` (loading), `src/analyzer/trade_eligibility.py` (which rows count). Redesigned 2026-11-17; the previous design (90-day outcome, one unit per person, ticker and 90-day block) is in git history before that date and its results are at the end.

## Quantities

| Name | Definition | Use |
|---|---|---|
| Q1, member's own return | Excess return of a purchase over SPY from the first session close on or after the transaction date to the last session close on or before transaction date + 180 calendar days | The member score is estimated from it; validity is measured on it |
| Q2, follower return | Same, starting at the first session close after the disclosure date | Measured in `member-score-eval` (check 2) to show what is capturable after publication. Not the yardstick for the member score (owner decision 2026-11-06) |

All returns use adjusted closes, with the stock and the benchmark taken on the same two sessions. The benchmark is an argument of `excess_return_for_window` (default `SPY`); a sector ETF per ticker can be passed once a point-in-time sector map exists.

## Observations

- Congress purchases (sources `house_pdf`, `gemini_ocr`, `senate_efd`). Call purchases count as purchases of the underlying and put purchases as short bets on it (`side` -1; Q1 is the negative of the underlying's excess return); the entry close is the underlying's. Sold puts, exercises and index options are excluded by name. Exchanges, Form 4 and 13F are excluded. See "Options" below and `docs/option-scoring-spec.md`.
- Sales never enter the member score. They enter only the stock signal.
- Person: Bioguide id from the roster resolver in `src/analyzer/member_names.py`.
- Episode: (person, resolved ticker, transaction date). Re-filings and duplicate rows collapse into one episode, which keeps the earliest disclosure date. Dollar amounts are not used.
- Matured at time t: disclosure date < t, Q1 exit date < t, and Q1 priced.
- Unit: the member-month. A member's matured episodes are winsorised (1st and 99th percentile of the episodes matured at t), buys of one ticker within a calendar month of the transaction date are averaged, and the unit's value x is the mean over the month's k distinct tickers.

Option direction flows `prepare_trades` (`_direction`, `_is_option`) -> `build_episodes` (`side`, `option`; `side` is part of the episode key) -> `add_returns` (`q1 = side x excess return`) -> `stock_signal`.

## Data source

`SourceSet` (`--sources`) selects the filings a run uses: `electronic` (electronic House filings, doc id `20…`, and Senate eFD; the default), `scanned` (scanned House filings, doc id `8…`/`9…`) or `all`. An episode is `scanned` only when every row behind it comes from a scanned filing. The option is printed in every header; `recommend` prints how many active purchases the other sources hold.

Why the default leaves scanned filings out: a hand audit on 2026-11-17 of 29 scanned filings (494 rows) found a wrong field in 51% of rows: transaction date 29%, purchase/sale type 18%, amount 20%. A recommendation built on such a row has an 18% chance of being a sale. Persistence does not separate the sets (180 days: electronic +0.81 pp/SD, SE 0.55; all +0.92, SE 0.47; scanned alone -0.39, SE 0.80 on 15 usable months): the scanned rows neither wash the estimate out nor carry it. The default follows the audit, not the persistence numbers, and costs some precision; including the scanned rows is one flag (`--sources all`, buyers marked `(scan)`). 13,489 of 38,084 purchase episodes are scanned-only.

## Horizon

180 calendar days (`HORIZON_DAYS`), chosen 2026-11-17 over 90:

- The member's own horizon is longer than 90 days. 72% of purchases have a later sale of the same ticker by the same member on record; the median time to that sale is 139 days, and 28% are never sold.
- Measured persistence (below) is null at 30 to 90 days and has its largest t-statistics at 180. At 365 the estimate turns negative against a sector benchmark and a score takes a year to mature.

The difference between horizons is not statistically established (see "Results"). `--horizon` reruns any command at another horizon.

A fixed horizon is used instead of the member's realised round trip (buy to next sale) because the exit date depends on the return: members who sell winners early and keep losers show "persistent" round-trip returns without any information (split-half correlation 0.60 when only sold positions are counted, 0.22 when unsold ones are marked at 365 days).

## Member score (two-level empirical Bayes)

For member i and month m with k_im tickers bought:

- x_im | theta_i ~ N(theta_i, s_u^2 + s_e^2 / k_im)
- theta_i ~ N(mu, tau^2)

s_e^2 is the variance of one purchase around its member-month mean; s_u^2 is the variance of a shock shared by everything the member bought that month. The shared shock is measured: at 90 days the variance of a month's mean is 14.7 pp^2 for months with 100 or more purchases, where independent purchases would give 1.1. Treating rows as independent made a member's weight grow with the number of rows; that is what put members with hundreds of purchases at the top of the list.

Posterior, with w_im = 1 / (s_u^2 + s_e^2 / k_im) and W_i = sum over months of w_im:

- m_i = mu + tau^2 * sum_m w_im (x_im - mu) / (1 + tau^2 W_i)
- v_i = tau^2 / (1 + tau^2 W_i)
- shrink_i = tau^2 W_i / (1 + tau^2 W_i), the share of (ybar_i - mu) the posterior keeps

One month's weight is capped at 1/s_u^2 however many rows it holds, so evidence grows with months traded.

Hyperparameters, from the units matured before t: s_e^2 is the pooled within-member-month variance; mu, tau^2 and s_u^2 maximise the marginal likelihood of the member-month means (theta integrated out; bounded L-BFGS from a fixed start, deterministic). When the maximum is at tau^2 = 0 the data shows no difference between members: every posterior equals mu, every edge is 0, and `recommend` orders stocks by number of buyers and says so. The same happens when nothing can be estimated.

Approximations: member-months of one member whose 180-day windows overlap are treated as independent given theta_i, which overstates tau (the split-half check shows by how much); the winsor limits cap large wins.

## Options

Delta-one: no premium, strike or expiry enters the score (leverage inflated the outcome's standard deviation 5 to 30 times and did not improve persistence; measurements in `docs/option-scoring-spec.md`). Call purchase = long, put purchase = short, sold call = a sale, sold put and exercise = excluded. 2026-11-17, snapshot `71ce7f8a`: 448 option episodes (285 call, 163 put; 72 unpriced) among 38,417; every option row is counted once by class and outcome in the `member-score`/`recommend` header. Check 1 (each member once, pp per SD, electronic / all): stock only +0.66 / +0.73; calls long, puts excluded (previous rule) +0.73 / +0.83; signed delta-one (now) +0.78 / +0.89 (SE 0.54 / 0.45). The estimate rises by 0.1 pp/SD with options, well inside one SE; options are 1.2% of episodes. Option-only persistence cannot be estimated (78 member-months of 14 members, SE 8 pp per pp). Two further admissions the same day: rows with `real estate` in the name and a listed ticker (REITs such as ARE, CLNC, ACRE; 131 rows) and Senate rows whose asset name is only a ticker (136 rows).

## Stock signal (additive)

Stock k has unknown excess return alpha_k with prior N(a0, s0^2); member i's propensity to buy k is log-linear in alpha_k, so alpha_k | {i buys} ~ N(a0 + (theta_i - a0), s0^2), and for buyers who act independently given alpha_k the shifts add. a0 = mu, s0^2 = s_u^2 + s_e^2.

With A_buy, A_put and A_sell the stocks-by-members 0/1 matrices of active long purchases, active put purchases (a member whose net side on the stock is negative) and sales:

- edge = A_buy (m - mu) - A_put (m - mu) - A_sell max(m - mu, 0)
- edge variance = (A_buy + A_put) v + A_sell (v where m > mu)
- P(alpha_k > mu | trades) = Phi(edge / sqrt(s0^2 + edge variance))

A member counts once per stock, however many rows or dates the member filed. Confidence enters through the posterior mean: a member with little history is shrunk toward mu and adds little. A purchase or sale is active while disclosure date <= as_of <= disclosure date + 90 days (`ACTIVE_DAYS`). A sale counts against the stock only when the seller is above average; a member who bought and sold nets to zero. Members without a posterior add 0. `recommend` lists stocks with at least one active buyer, ordered by edge, then by number of buyers.

Each line shows `entry_ref` (mean over distinct buyers of the buyer's mean entry close, the first adjusted close on or after the transaction date), `current` (last adjusted close on or before `as_of`) and `below_entry` (`current <= entry_ref`). The owner buys only while the price is at or below what the members paid; the ranking stays by edge.

Assumptions: buyers are independent given the stock (herding overcounts; check 3 measures it); a member not buying carries no evidence.

## Validity checks

`member-score-eval` prints them for each source set. They are measurements, not gates. Walk-forward by calendar month: the model at each month start uses only episodes disclosed and matured before it.

1. Member persistence. Each member's mean winsorised Q1 over the month's purchases, regressed across members on the z-score of the posterior mean. Fama-MacBeth mean of monthly slopes, Newey-West lag 6 (months of window overlap). Reported with each member counting once per month, and with each member-month weighted by its model precision 1 / (s_u^2 + s_e^2 / k). Months with fewer than 10 members or with tau^2 = 0 are skipped and counted.
2. Follower capture. The same with Q2 and the disclosure month.
3. Calibration and adding-up in pp per pp (1 under the model): pooled regression with month fixed effects, month-clustered standard errors. Calibration uses the member cross-sections; adding-up uses, per month and stock, the buyers' mean Q1 on the summed edge, for all stocks and for stocks with at least two buyers.
4. Split-half. Members with at least 5 traded months in each half: correlation of the mean of the first half of their months with the mean of the rest, next to the model-implied value.

## Results

Snapshot `71ce7f8a`, 2026-11-17, `member-score-eval` (180 days):

| Check | electronic (default) | all | scanned |
|---|---|---|---|
| 1 persistence, each member once, pp per SD | +0.81, SE 0.55, CI [-0.26, +1.88], 110 months | +0.92, SE 0.47, CI [-0.00, +1.84], 115 months | -0.39, SE 0.80, 15 months |
| 1 persistence, precision-weighted | +0.51, SE 0.39, CI [-0.26, +1.28] | +0.50, SE 0.28, CI [-0.06, +1.05] | -0.22, SE 0.42 |
| 2 follower capture, each member once | +0.57, SE 0.40, CI [-0.23, +1.36] | +0.74, SE 0.37, CI [+0.01, +1.47] | -0.63, SE 1.55, 9 months |
| 2 follower capture, precision-weighted | +0.18, SE 0.29 | +0.34, SE 0.23 | -0.01, SE 0.89 |
| 3 calibration (1 under the model) | 0.52, SE 0.24 | 0.81, SE 0.32 | 0.16, SE 1.11 |
| 3 adding-up, all stocks | 0.29, SE 0.18 | 0.30, SE 0.24 | -0.42, SE 0.69 |
| 3 adding-up, at least 2 buyers | 0.17, SE 0.34 | 0.38, SE 0.42 | 2.98, SE 2.01 |
| 4 split-half Pearson (implied) | 0.02, CI [-0.17, +0.21] (0.27), 106 members | 0.04, CI [-0.14, +0.21] (0.26) | -0.18 (0.02), 22 members |

Hyperparameters at 2026-11-17, electronic: mu -0.55 pp, tau 2.68 pp, member-month shock 4.66 pp, single purchase 21.8 pp per 180 days; shrink is at most 0.91 and 0.23 at the median.

Reading, stated plainly: the score measures whether a member's purchases have beaten SPY over 180 days in the past. Whether that is skill or style is not settled. Point estimates are positive (a one-SD better score goes with about +0.8 pp over the next 180 days, +0.6 pp after disclosure), every interval for the default set includes zero, and the precision-weighted form is weaker, so the effect is not carried by the members with the most trades. About half of it disappears against a sector benchmark (below), which is what a persistent sector tilt looks like. The split-half correlation is far below what the fitted tau implies, so the posterior spread is overstated and edges are upper bounds. Nothing here shows trading on inside information.

Horizon variants through the same code, check 1 with each member once (`--horizon`):

| Horizon | electronic | all | months with tau^2 = 0 (electronic) |
|---|---|---|---|
| 30 days | -0.12, SE 0.13 | -0.00, SE 0.09 | 70 of 140 |
| 90 days | +0.12, SE 0.26 (precision-weighted -0.14, SE 0.21) | +0.10, SE 0.24 (-0.17, SE 0.14) | 45 of 136 |
| 180 days | +0.81, SE 0.55 (+0.51, SE 0.39) | +0.92, SE 0.47 (+0.50, SE 0.28) | 21 of 132 |
| 365 days | +1.82, SE 1.21 (+0.89, SE 0.97) | +2.15, SE 1.02 (+1.04, SE 0.85) | 2 of 126 |

At 365 days adding-up is negative for stocks with at least two buyers (-0.45, SE 0.24) and the split-half correlation is 0.11 against an implied 0.43.

Positive control: adding a constant N(0, 1.5 pp) member effect to the real 180-day outcomes (electronic) moves persistence from +0.81 to +1.35 pp/SD (t 3.1; precision-weighted +1.21, t 3.5) and calibration to 0.54 (t 3.5). The evaluation finds an effect of that size when it is there; one much smaller than 1.5 pp per 180 days would not be seen.

### Variants tried (2026-11-17, about 170 persistence regressions)

Research harness on snapshot `9639346a` (scripts and logs in `/home/ubuntu/worktrees/scratch-20261117/scoring/`, `r1.log`, `r2.log`, `r3.log`); slope in pp per SD of score, equal weight per member and month, t in brackets; "member-month" and "episode" are the unit of the score's history. With this many correlated tests about eight |t| > 2 are expected by chance; more were seen and almost all are positive, at 180 days. None reaches the Bonferroni level (|t| > 3.6).

| Variant | member-month unit | episode unit |
|---|---|---|
| 30 days, SPY | +0.10 (1.0) | +0.14 (1.5) |
| 60 days | -0.15 (-0.8) | +0.10 (0.6) |
| 90 days | -0.05 (-0.2) | +0.20 (0.9) |
| 120 days | +0.28 (0.9) | +0.43 (1.5) |
| 180 days | +0.71 (1.5) | +0.97 (2.4) |
| 270 days | +0.81 (1.1) | +1.06 (1.5) |
| 365 days | +1.54 (1.7) | +1.58 (1.7) |
| 90 days, beta-adjusted / no benchmark / best-correlated sector ETF | -0.11 (-0.6) / +0.03 (0.1) / -0.26 (-1.3) | sector -0.04 (-0.2) |
| 180 days, beta / none / sector | +0.49 (1.1) / +0.56 (1.4) / +0.22 (0.7) | +0.68 (1.8) / n.a. / +0.65 (2.1) |
| 365 days, beta / none / sector | +0.88 (1.6) / +1.28 (1.6) / -0.49 (-1.1) | sector -0.18 (-0.4) |
| Dollar-weighted (band midpoint), 90 / 180 / 365 | -0.03 (-0.1) / +0.67 (1.4) / +1.39 (1.5) | |
| 90 days: self-owned only / spouse, joint, child | -0.13 (-0.4) / -1.01 (-2.8) | |
| 90 days: no winsorising / raw member mean as score / at least 10 units / quarter units | -0.57 (-1.3) / +0.08 (0.3) / -0.22 (-0.9) / -0.15 (-0.7) | |
| 90 days: without member-months over 50 buys / without the two largest members | +0.05 (0.2) / -0.07 (-0.3) | |
| Outcome months 2015-2019 / 2020 on, 90 days | | -0.08 (-0.3) / +0.43 (1.5) |
| Outcome months 2015-2019 / 2020 on, 180 days | | +0.04 (0.1) / +1.63 (2.9) |
| Round trip to next sale, cap 365 days: raw / scaled by sqrt(days/90) / sold positions only | +0.64 (1.2) / +0.98 (2.3) | +0.66 (1.3) / +1.15 (2.5) / +2.35 (2.6) |
| Sales as skill (minus the excess after the sale), 90 / 180 | -0.09 (-0.4) / +0.05 (0.1) | -0.23 (-1.0) / -0.32 (-0.9) |
| Buys and sales pooled, 90 / 180; pooled history predicting buys | +0.13 (0.7) / +0.11 (0.6); -0.07 (-0.3) / +0.16 (0.6) | |
| Q1-90 score predicting follower return over 30 / 90 / 180 days | -0.02 (-0.2) / -0.09 (-0.4) / +0.34 (0.9) | |
| Electronic House + Senate, 90 / 180 / 365 | +0.10 (0.4) / +0.59 (1.1) / +1.94 (1.7) | +0.33 (1.4) / +1.00 (2.3) / +1.73 (1.6) |
| Parser-read electronic House + Senate | +0.22 (0.7) / +0.47 (1.1) / +2.17 (2.3) | +0.60 (1.6) / +0.63 (1.2) / +2.13 (2.2) |
| Vision-read electronic House only | +0.13 (0.3) / -0.31 (-0.4) / -0.43 (-0.2) | +0.39 (1.2) / +0.70 (1.2) / -0.99 (-0.8) |
| Scanned House only (11 to 23 months) | -0.83 (-1.0) / -0.18 (-0.2) / -2.35 (-1.3) | -0.24 (-0.4) / -0.64 (-0.7) / -1.63 (-1.2) |

Weighting and benchmark at long horizons (`r4.log`, 78 runs; score = the member's weighted past mean without shrinkage; slope with t, then chronological split-half correlation of member means). An independent clean-room recomputation (`/home/ubuntu/worktrees/scratch-20261117/cleanroom/results.csv`, 768 runs) found the same pattern: null at 90 days, positive amount-weighted estimates at 180 and 365 days.

| 180 days, all sources | vs SPY | beta-adjusted | vs best-correlated sector ETF |
|---|---|---|---|
| Equal weight | +0.86 (2.1), r 0.18 | +0.80 (2.2), r 0.13 | +0.54 (1.6), r 0.09 |
| Amount weight | +1.27 (2.9), r 0.26 | +1.28 (3.1), r 0.22 | +0.60 (1.7), r 0.18 |
| Amount weight without positions of $250k or more (391 episodes, 46% of dollars) | +0.93 (2.3), r 0.30 | +0.95 (2.5), r 0.28 | +0.49 (1.4), r 0.23 |
| Amount weight without positions of $50k or more | +0.82 (2.1), r 0.28 | +0.75 (2.1), r 0.18 | +0.60 (1.7), r 0.20 |
| Amount capped at $50k / log amount | +1.12 (2.5) / +0.90 (2.2) | +1.11 (2.7) / +0.84 (2.3) | +0.58 (1.7) / +0.54 (1.6) |

| Other cells | vs SPY | beta-adjusted | sector ETF |
|---|---|---|---|
| 180 days, electronic + Senate: equal / amount / amount without $250k+ | +0.77 (1.6) / +1.06 (2.1) / +0.73 (1.5) | +0.62 (1.4) / +1.01 (2.0) / +0.69 (1.4) | +0.58 (1.5) / +0.48 (1.1) / +0.43 (1.0) |
| 365 days, all: equal / amount / amount without $250k+ | +0.77 (0.9) / +0.70 (1.0) / +0.51 (0.7) | +0.57 (1.0) / +0.78 (1.4) / +0.46 (0.8) | -0.38 (-0.6) / -0.70 (-1.5) / -0.86 (-1.9) |
| 365 days, electronic + Senate: equal / amount | +1.12 (1.2) / +0.56 (0.8) | +0.98 (1.3) / +0.61 (0.9) | +0.11 (0.2) / -0.62 (-1.1) |
| 90 days, all: equal / amount | -0.01 (-0.0) / +0.17 (0.7) | -0.04 (-0.2) / +0.18 (0.8) | -0.11 (-0.5) / -0.09 (-0.4) |

What the variants say:

- No persistence up to 90 days under any benchmark, weighting, owner split or unit.
- At 180 days the estimate is positive, survives a beta adjustment and the removal of the largest positions (t 2.1 to 2.5 on all sources, 1.0 to 1.5 on the electronic set), and is halved by a sector benchmark (t 1.1 to 1.7). At 365 days it turns negative against a sector benchmark. What persists at long horizons is in good part sector tilt.
- Amount weighting adds about 0.4 pp/SD at 180 days, a third of it from 391 positions. It is not used: band midpoints are coarse, 46% of the dollars sit in 1% of episodes, and the gain is within one standard error.
- Sales and pooled buys and sales add nothing; the clean-room run found the sign reverses at 365 days when sales are added.
- The round-trip numbers reflect the exit rule, not information.
- Data source: scanned-only is noise; electronic + Senate looks like the combined data. Scan errors do not explain the 90-day null.
- In aggregate the purchases do not beat SPY (calendar-month mean excess: 30 days -0.02, 90 days +0.51, 180 days -0.05, 365 days +0.58 pp; none with |t| > 1).

### Audit of the path (2026-11-17)

- Return arithmetic: all 33,940 priced 90-day episodes recomputed independently from the served closes; largest difference 0.0, no entry or exit date differs.
- Positive control through the previous evaluation code: a planted 1.5 pp member effect gave +1.46 pp/SD, t 10.2. The null at 90 days was not produced by the evaluation.
- Rows treated as independent (fixed above; 13-fold overstatement of precision in months with 100 or more purchases).
- Removed: the 10-unit minimum history in the persistence check (a threshold; with it -0.22, without -0.05), the raw-edge fallback ranking and its second edge formula in `recommend`, the per-row calendar loop `score_trades` (130 s per run; the evaluation now takes about 20 s per source set).
- Price loss: 3,517 of 38,084 purchase episodes are in tickers with no price series at all (delisted names such as WBA, UTX, TWTR, AGN, CELG, ATVI; acquisition targets are exactly where information would pay); 87 episodes fail price-generation certification although both closes exist.
- Row loss before scoring: 21,025 of 70,720 purchase rows have no ticker (about 19,000 are named companies in scanned filings); 371 Senate rows carry the ticker in the asset name and are rejected as `rejected_ticker_origin`; 131 purchases are rejected by the `real estate` token although they are listed REITs (ARE, CLNC, ACRE); 138 rows have the parser token `STATUS` as ticker.

## Earlier results (previous design, 90 days, units per person, ticker and 90-day block)

- 2026-11-17, snapshot `9639346a`: persistence -0.025 pp/SD, SE 0.137, CI [-0.29, +0.24], 135 months; adding-up -0.10, CI [-0.75, +0.55]; split-half Pearson 0.07 (implied 0.26).
- 2026-11-08, snapshot `aa9996d8`: persistence -0.137, CI [-0.463, +0.190]; log excess without winsorising -0.114, CI [-0.889, +0.662]; committee-jurisdiction contrast +0.82 pp, CI [-0.43, +2.08]; old tool rule (at least 3 buyers in 28 days) +2.30 pp per 90 days (t 2.11) in the July version, +1.27 (t 0.65) in the August version. Both were removed on 2026-11-09.
