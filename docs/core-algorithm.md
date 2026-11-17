# Core algorithm

One scoring path: a member score, and a stock signal built from it. Code: `src/analyzer/excess_return.py`, `src/analyzer/member_score.py`, `src/analyzer/member_score_eval.py`, `src/analyzer/member_score_data.py` (loading), integrated on `main` at `45b7c851` (originated on branch `member-score`).

## Quantities

Three returns exist. They are never mixed.

| Name | Definition | Use |
|---|---|---|
| Q1, member's own return | Excess return of a purchase over SPY from the first session close on or after the transaction date to the last session close on or before transaction date + 90 calendar days | The member score is estimated from it; validity is measured on it |
| Q2, follower return | Same, starting at the first session close after public disclosure | Informational only. Not the yardstick for the member score (owner decision 2026-11-06) |
| Portfolio return | Return of holdings rebuilt from dollar bands | Not used. 31% of sales have no prior purchase on record and band midpoints are off by up to 87% |

All returns use adjusted closes, with the stock and SPY taken on the same dates.

## Observations

- Congress purchases (sources `house_pdf`, `gemini_ocr`, `senate_efd`). Call-option purchases (instrument type `call` or `option`, or the `[OP]` marker, with a resolved underlying ticker) count as purchases of the underlying and carry `option = True` in the episode; the entry close and Q1 are those of the underlying stock. Puts are excluded (`put_option`; the count is printed). Exchanges, Form 4 and 13F are excluded. An `option` row whose type is not stated is taken as a call unless its description says put.
- Sales (same sources and rules) never enter the member score. They enter only the stock signal, below.
- Person: Bioguide id from the roster resolver in `src/analyzer/member_names.py`.
- Episode: (person, resolved ticker, transaction date). Re-filings keep the earliest disclosure date.
- Unit: (person, ticker, block). A person-ticker's matured episodes are sorted by transaction date; a block starts at the first episode and absorbs every episode less than 90 days after the block start; the next episode starts a new block. The unit's y is the mean Q1 of the block's episodes. Units of one member and stock therefore never share Q1 days (a 90-day window starting exactly 90 days later shares only an endpoint).
- Matured at time t: disclosure date < t and Q1 exit date < t. Blocks are formed from the episodes matured at t only.

## Options admission

An admitted call episode is a purchase of its underlying and reuses the stock episode's yardstick unchanged: the same Q1 from `excess_return.py`, the same entry close, the same 90-day maturity, blocks and walk-forward gates. There is no leverage or premium weighting — units stay unweighted, and strike, contract count, expiry and premium are never parsed in the scoring path. Puts are never scored: a put-classified row is excluded with a named reason (`put_option`, printed) and cannot reach `matured_units` in any `as_of`. The display contract is unchanged: `recommend` keeps edge ranking, the `(call)` markers from the episode flag, `below_entry` measured on the underlying's price, and the put-exclusion printout. The purchase funnel conserves rows: every purchase row lands in exactly one bucket — invalid dates, below PTR floor, one named exclusion reason, no person id, or eligible — the buckets sum to the purchase-row total, and the by-reason counts are printed by `member-score`/`recommend` as today. A row the frame loses without a named cause is reported as `unaccounted`; silent row loss is a defect.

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

When tau^2 = 0 the data shows no difference between members, so every posterior equals mu; `recommend` still ranks stocks using its raw fallback edge and prints a warning. If posterior estimation fails but matured units exist, `member_score.raw_fallback` uses the same winsorised units, fixes tau^2 at 0, and sets mu to their winsorised grand mean; `recommend` prints the estimation failure and ranks the raw edge instead of suppressing the list. In either raw case, purchases contribute `n_units * (ybar - mu)` and sales contribute `-n_units * max(ybar - mu, 0)` under the seller floor. If there are no matured units, there is no raw list to rank.

Outcome scale: today units are simple excess returns winsorised at the 1st and 99th percentile of matured units. Winsorising caps the large wins the hypothesis treats as evidence; log excess returns without winsorising are the candidate replacement. Persistence v2 (2026-11-08) ran the log/no-winsor form; neither form shows persistence (see below).

## Stock signal (Bayes, additive)

Stock k has unknown 90-day excess return alpha_k with prior N(a0, s0^2).

- Selection model: member i's propensity to buy k is log-linear in alpha_k, P(i buys k | alpha_k) proportional to exp(beta_i (alpha_k - a0)).
- By Bayes: alpha_k | {i buys} ~ N(a0 + beta_i s0^2, s0^2). By definition theta_i = E[alpha | i buys], so beta_i = (theta_i - a0)/s0^2.
- For buyers B_k who act independently given alpha_k: alpha_k | B_k ~ N(a0 + sum over i in B_k of (theta_i - a0), s0^2).

Choices: a0 = mu (an average member's purchase is an uninformed draw and adds nothing) and s0^2 = sigma^2 (the model implies each member's outcome variance equals the stock prior variance).

With A_buy and A_sell the stocks-by-members 0/1 matrices of active purchases and active sales (one entry per member and stock):

- edge = A_buy (m - mu) - A_sell max(m - mu, 0): a sale counts against the stock only when the seller is better than average
- edge variance from member uncertainty = A_buy v + A_sell (v where m > mu)
- expected excess = mu + edge
- P(alpha_k > mu | trades) = Phi(edge / sqrt(sigma^2 + edge variance))

A purchase or sale is active at `as_of` while disclosure date <= as_of <= disclosure date + 90 days. The window runs from publication, the earliest the public can act; the member score itself still measures Q1 from the transaction date. A sale by a member who is a good judge (m > mu) counts against the stock; a member who both bought and sold the stock in the window nets to zero in the edge but still adds to the variance. A sale by a member below the average (m < mu) is floored at zero by the formula: it changes no edge term (the code implements exactly this floor), but it still adds to the variance. `stock_signal` returns sale-only stocks too; `recommend` lists only stocks with at least one active buyer and prints how many it left out. Members without a posterior add 0 to the edge and are counted as unscored buyers.

Assumptions and where they fail:

- Buyers are independent given the stock. Herding into popular names breaks this and overcounts. With pairwise correlation rho the sum should be divided by 1 + (|B| - 1) rho. No correction is applied; the stock-level check below shows whether one is needed.
- Purchases are rare, so a member not buying carries no evidence.
- The linear tilt holds while |edge| is small against sigma.
- Do not add up the probabilities Phi(m_i/sqrt(v_i)). They measure confidence about the member; a member with a tiny, certain edge would dominate.

Each recommendation shows `entry_ref`, `current` and `below_entry`. `entry_ref` is the mean over distinct buyers of the buyer's mean Q1 entry close (first adjusted close on or after the transaction date, the price the member paid), over all active purchases; `current` is the last comparable adjusted close on or before `as_of`; `below_entry` is `current <= entry_ref`, or `no_current` / `no_entry` when a price is missing. The owner buys only while the price is at or below what the members paid; the ranking stays by edge. Buyers are listed with `(call)` after the name when all of their active purchases of the stock are call options; sellers are listed next to them.

## Validity checks

Reported on every evaluation run. They are measurements, not gates.

1. Member persistence. Each new unit's Q1 regressed on its member's posterior known before the unit's first transaction date. Monthly cross-sections, Fama-MacBeth mean slope per standard deviation of score, Newey-West lag 3. (A calibration slope in pp per pp was dropped: its standard error, about 6 against a target of 1, cannot test anything.)
2. Adding up. Per month and stock: the buyers' mean Q1 regressed on the summed edge, for all stocks and for stocks with at least two buyers. Slope 1 under the model; a slope that falls with buyer count is what herding looks like.
3. Split-half persistence. For each member with at least 5 units in each half, the member's units (all priced units, winsorised at the limits of all units) are split by time into the first n // 2 and the rest. Reported: n members, the cross-member correlation of the first-half mean with the second-half mean (Pearson and Spearman, 95% interval by Fisher z with SE 1/sqrt(n - 3)), and the value the fitted model implies, the average over those members of tau^2 / sqrt((tau^2 + sigma^2/n1)(tau^2 + sigma^2/n2)). Observed well below implied means the scores do not carry forward as far as the model says.

## Results so far

The runs below used the earlier specification (quarter units, window from transaction date, no options or sales). They are history, not what the code now computes; the current numbers are below.

Current code, `as_of` 2026-11-08, snapshot `aa9996d8` (earlier numbers in brackets):

- Hyperparameters: mu -0.19pp (-0.20), tau 1.44pp (1.40), sigma 14.35pp (14.54); 19,862 units (21,518) from 32,901 episodes (32,771; +130 call-option purchases).
- Member persistence: -0.137pp per score SD, SE 0.167, 95% CI [-0.463, +0.190], 131 months, 12,587 units.
- Stock adding-up, all stocks: -0.34, CI [-1.21, +0.52]; stocks with at least two buyers: +0.19, CI [-0.96, +1.35].
- Split-half persistence: 169 members; Pearson 0.067 [-0.085, 0.215], Spearman 0.084 [-0.068, 0.232]; the fitted model implies 0.274.

Earlier runs (worklog rows `scoring_verdict_powered` and `persistence_v2`, 2026-11-08, snapshot `aa9996d8`):

- Hyperparameters at 2026-11-08: mu -0.20pp, tau 1.40pp, sigma 14.5pp per 90 days. The spread between members is about a tenth of the noise in one unit.
- Member persistence, winsorised form: -0.213pp per score SD, SE 0.177, 95% CI [-0.561, +0.134], 121 months, 12,982 units.
- Persistence v2 (log excess, no winsorising, past-mean skill): -0.114pp per SD, CI [-0.889, +0.662], 138 months; top minus bottom tercile -0.779pp, CI [-2.111, +0.552].
- Committee-jurisdiction contrast: +0.82pp per 90 days, CI [-0.43, +2.08]. The interval includes zero; the code was removed on 2026-11-09.
- Old tool rule (at least 3 buyers in 28 days ranked by buyers' track record), rebuilt point in time 2019-2026: July version +2.30pp per 90 days (t 2.11), August version +1.27pp (t 0.65). The rule was a second member score and stock signal; it was removed on 2026-11-09 and is in git history before `17346105`.

Known defects that can hide a signal: a third of purchase rows have no ticker; many delisted names have no prices. These are measurements; none of them blocks `recommend`.
