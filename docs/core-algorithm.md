# Core algorithm

One scoring path: a member score, and a stock signal built from it. Code: `src/analyzer/excess_return.py` (the return), `src/analyzer/member_score.py` (score and signal), `src/analyzer/member_score_eval.py` (validity), `src/analyzer/member_score_data.py` (loading), `src/analyzer/trade_eligibility.py` (which rows count), `src/analyzer/sectors.py` (sector benchmark). Redesigned 2026-11-17; the previous design (90-day outcome, one unit per person, ticker and 90-day block) is in git history before that date and its results are at the end.

`member-score`, `member-score-eval` and `recommend` take the same three options, printed in every header: `--sources` (which filings), `--benchmark` (what a return is measured against) and `--horizon`.

## Quantities

| Name | Definition | Use |
|---|---|---|
| Q1, member's own return | Excess return of a purchase over its benchmark (see "Benchmark") from the first session close on or after the transaction date to the last session close on or before transaction date + 180 calendar days | The member score is estimated from it; validity is measured on it |
| Q2, follower return | Same, starting at the first session close after the disclosure date | Measured in `member-score-eval` (check 2) to show what is capturable after publication. Not the yardstick for the member score (by design: separates member skill from post-disclosure follower return) |

All returns use adjusted closes, with the stock and the benchmark taken on the same two sessions.

Terminal exit: when a stock's price series has its last close after the entry session and before the scheduled exit (the company was acquired, renamed or failed), the position is closed at that last close and the benchmark is measured over the same two sessions, as if the proceeds were then held in the benchmark. The episode still matures on its scheduled exit date. Before 2026-11-17 these episodes were dropped as unpriced, which removes acquisition targets and failures from every member's record. Snapshot `b411cf63`: 176 episodes have a terminal exit and 159 of them are priced (96 electronic, 63 scanned; 82 tickers, 39 members); their mean Q1 against SPY is -5.9 pp against -0.9 pp for all other priced episodes, so dropping them flattered the record. Persistence does not move (electronic, SPY: +1.07 pp/SD without them, +1.05 with them). Approximations: the last exchange close stands in for the cash received (for a cash acquisition it is within the deal spread; for a bankruptcy such as FRC or SIVB it overstates what holders recovered); a series that merely stopped being fetched is closed at its last close too (PFE, last close 2026-11-06, one episode); a spin-off that the price source did not adjust appears as a loss (DWDP, 5 episodes at about -40 to -50 pp: Dow was spun off 2019-04-02 and the series shows the drop). No acquisition prices are on file, so none are used.

## Observations

- Congress purchases (sources `house_pdf`, `gemini_ocr`, `senate_efd`). Call purchases count as purchases of the underlying and put purchases as short bets on it (`side` -1; Q1 is the negative of the underlying's excess return); the entry close is the underlying's. Sold puts, exercises, index options, and bare `[OP]`/`option` rows without call/put direction (`option_unclassifiable`) are excluded by name. Exchanges, Form 4 and 13F are excluded. Authoritative `[ST]` listed MLPs and contextual listed tickers (`DEL`, `SP`, `EAST`, `AMER`, `LAKE`, `NEW`, `PORT` when not parser artifacts such as `(DEL)` or `OWNER: SP`) are admitted (`FUND` is excluded as non-equity in `trade_eligibility`). See "Options" below and [`docs/option-scoring-spec.md`](option-scoring-spec.md).
- Sales never enter the member score. They enter only the stock signal.
- Person: Bioguide id from the roster resolver in `src/analyzer/member_names.py`.
- Episode: `(person, resolved ticker, transaction date, side)`. Re-filings and duplicate rows collapse into one episode, keeping the earliest disclosure date. Dollar amounts are not used.
- Matured at time t: disclosure date < t, Q1 exit date < t, and Q1 priced.
- Unit: the member-month. A member's matured episodes are winsorised (1st and 99th percentile of the episodes matured at t), buys of one ticker within a calendar month of the transaction date are averaged, and the unit's value x is the mean over the month's k distinct tickers.

Data-quality number (`member-score` and `recommend` header): the share of purchase rows that have a person id (roster resolver), a resolved ticker (`_resolved_symbol` of `prepare_trades`; a row excluded as not an equity or option purchase has none) and a price series (the ticker's served closes span the transaction date). Counted in rows, before episodes are formed, in total and for electronic and scanned filings. Snapshot `b411cf63`: 49,002 of 70,720 (69.3%); electronic House and Senate 26,588 of 35,478 (74.9%); scanned House 22,414 of 35,242 (63.6%). Rows without a person id 3, without a resolved ticker 19,666, without a price series 21,716 (which includes the rows without a ticker).

Option direction flows `prepare_trades` (`_direction`, `_is_option`) -> `build_episodes` (`side`, `option`; `side` is part of the episode key) -> `add_returns` (`q1 = side x excess return`) -> `stock_signal`.

## Data source

`SourceSet` (`--sources`) selects the filings a run uses: `all` (the default as of 2026-11-28: electronic House, scanned House, and Senate eFD), `electronic` (electronic House filings, doc id `20…`, and Senate eFD), or `scanned` (scanned House filings, doc id `8…`/`9…`). An episode is `scanned` only when every row behind it comes from a scanned filing. The option is printed in every header; `recommend` prints how many active purchases the other sources hold.

Background: a 2026-11-17 hand audit of 29 scanned filings (494 rows) prior to the Phase C re-read found a wrong field in 51% of rows (transaction date 29%, purchase/sale type 18%, amount 20%). Phase C subsequently re-read 2,031 scanned filings on 2026-11-18 (`1,912` accepted). Scanned buyers are tagged `(scan)` in `recommend` output, and `--sources electronic` restricts any command to electronic House + Senate only. 24,757 of 49,748 purchase episodes are scanned-only (snapshot `04477649`).

## Benchmark

`Benchmark` (`--benchmark`) chooses what a purchase is measured against:

- `sector` (the default): the Select Sector SPDR ETF (XLB, XLC, XLE, XLF, XLI, XLK, XLP, XLRE, XLU, XLV, XLY) of the stock's SIC industry on the transaction date (`analyzer.sectors.sector_benchmark`), and SPY when the ticker has no SIC code or the code maps to no sector (funds, shells). The header prints how many episodes fall back to SPY. Snapshot `b411cf63`: 3,581 of 44,067 episodes (8.1%); electronic 10.5%, scanned 5.1%; 8.6% and 3.9% of the priced ones.
- `spy`: every purchase against SPY (the only benchmark before 2026-11-17).

Why the default is `sector`: a member who keeps buying one sector has a persistent return against SPY without knowing anything about a company, and anyone can hold that sector through the ETF. Measured on snapshot `b411cf63` (see "Results"): against SPY one standard deviation of score goes with +1.05 pp over the next 180 days (SE 0.56); against the sector ETF with +0.56 (SE 0.40); with member-months weighted by precision +0.83 (SE 0.41) falls to +0.11 (SE 0.26); calibration falls from 0.55 to 0.04 and stock adding-up from +0.40 to -0.25. About half of the equal-weighted persistence and nearly all of the rest is sector exposure. The sector-adjusted score is therefore the measure of whether a member picks stocks well, and it is the default; its own validity numbers are not distinguishable from zero. `--benchmark spy` reproduces the earlier score.

Approximations: the SIC code is the one EDGAR reports for the registrant today, not at the time of the trade (a company that changed industry is measured against its current sector for its whole history); eleven sectors are coarse (a biotech and a health insurer share XLV); XLRE exists from 2015-10-08 and XLC from 2018-06-19, before which real estate maps to XLF and communication to XLK or XLY. A beta-adjusted return (`r - beta x r_SPY`, beta from the 252 sessions before entry) was measured in the research harness and is not a CLI option; it sits between the two (electronic +0.59, SE 0.47).

## Horizon

180 calendar days (`HORIZON_DAYS`), chosen 2026-11-17 over 90:

- The member's own horizon is longer than 90 days. 72% of purchases have a later sale of the same ticker by the same member on record; the median time to that sale is 139 days, and 28% are never sold.
- Measured persistence against SPY (below) is null at 30 to 90 days and has its largest t-statistics at 180. A score at 365 days takes a year to mature.

The difference between horizons is not statistically established (see "Results"). `--horizon` reruns any command at another horizon.

A fixed horizon is used instead of the member's realised round trip (buy to next sale) because the exit date depends on the return: members who sell winners early and keep losers show "persistent" round-trip returns without any information (split-half correlation 0.60 when only sold positions are counted, 0.22 when unsold ones are marked at 365 days).

## Member score (two-level empirical Bayes, Scaled-Bartlett GLS)

For member i with n_i member-months at integer calendar month ordinals m_1 < ... < m_{n_i} and k_{i,a} distinct tickers bought in month m_a:

- x_i | theta_i ~ N(theta_i 1, R_i)
- theta_i ~ N(mu, tau^2)
- sd_{i,a} = sqrt(s_u^2 + s_{e,i}^2 / k_{i,a})
- (R_i)_{ab} = sd_{i,a} sd_{i,b} ((1 - c_1) I_{ab} + c_1 (K_H)_{ab})
- (K_H)_{ab} = max(0, 1 - |m_a - m_b| / H),   H = overlap_lag(horizon_days) = max(1, ceil(horizon_days / 30))

s_{e,i}^2 is the empirical-Bayes posterior expectation of member i's idiosyncratic purchase variance around its member-month mean; s_u^2 is the variance of a shock shared by everything the member bought that month. The shared shock is measured: at 90 days the variance of a month's mean is 14.7 pp^2 for months with 100 or more purchases, where independent purchases would give 1.1. Treating rows as independent made a member's weight grow with the number of rows; that is what put members with hundreds of purchases at the top of the list.

Per-member idiosyncratic variance (`s_{e,i}^2`): pooling `within_ss` across all members lets the top-10 high-churn members supply `59.1%` of total within-month degrees of freedom (`19,633` of `33,248` on snapshot `615b1839`). We place a conjugate Scaled-Inverse-chi^2(`nu_0`, `s_0^2`) prior on `sigma_{e,i}^2` with `nu_0 > 2` (so the prior mean variance `mu_e^2 = nu_0 / (nu_0 - 2) * s_0^2` is finite), maximise the exact Scaled-F marginal log-likelihood of the matured per-member within-month sums of squares (`SS_i`, `df_i`; orthogonal to member-month means by Cochran's theorem), and use the Law-of-Total-Variance posterior expectation `s_{e,i}^2 = ((nu_0 - 2) * mu_e^2 + SS_i) / ((nu_0 - 2) + df_i)`. This caps every member's leverage on the population prior at `nu_0 - 2` df (`~6.9` on `all/sector`), falls back identically to the pooled `s_e^2` when `2 (ell_F - ell_inf) <= 1e-6`, `nu_0 >= 9.9e5`, or fewer than `3` multi-ticker members exist, and lowers Scaled-Bartlett GLS NLL by `-194.15` nats on `all/sector` (`-153.42` `all/spy`, `-195.29` `electronic/sector`, `-7.12` `scanned/sector`) while keeping `tau = 0.000 pp`. Compared against fixed `df = 20` and Smyth (2004) precision-mean plug-in (`s_0^2`), the Law-of-Total-Variance estimator eliminates the plug-in's variance underestimation (`+56.55` vs `+4.87` nats OOS walk-forward log-score on `all/sector`; `+36.72` vs `-2.28` on `all/spy`), avoids degrading `scanned/sector` (`-7.12` vs `+0.48` nats), and lowers skewed-churn synthetic log-variance RMSE from `1.2635` (pooled) and `0.8778` (fixed `df=20`) to `0.2892`.

Overlap adjustment (`c_1` in `[0, 0.999]`): member-months of one member whose `H`-month return windows overlap (`H = 6` at 180 days) are correlated even given `theta_i` (on snapshot `49569500`, residual lag correlations decay linearly to zero at lag 6: `+0.174, +0.148, +0.099, +0.079, +0.046, -0.008`). By Bochner's theorem `K_H` is positive semidefinite for any irregular integer month spacing, and bounding `c_1 <= 0.999` keeps `R_i` strictly positive definite (`lambda_min >= 0.001` on the correlation matrix, including duplicate months). When `H = 1` or `c_1 = 0`, `R_i` reduces identically to `diag(s_u^2 + s_e^2 / k_{i,a})` (the earlier IID model).

Posterior via Sherman-Morrison + Cholesky on the scale-invariant correlation matrix `C_i = (1 - c_1) I + c_1 K_H`, with `z_i = R_i^{-1} 1`, `W_i = 1^T z_i`, `r_i = x_i - mu 1`, `b_i = 1^T R_i^{-1} r_i`:

- log|Sigma_i| = log|R_i| + log(1 + tau^2 W_i)
- r_i^T Sigma_i^{-1} r_i = r_i^T R_i^{-1} r_i - tau^2 b_i^2 / (1 + tau^2 W_i)
- m_i = mu + tau^2 b_i / (1 + tau^2 W_i)
- v_i = tau^2 / (1 + tau^2 W_i)
- shrink_i = tau^2 W_i / (1 + tau^2 W_i), the share of `(ybar_i - mu)` the posterior keeps, with GLS mean `ybar_i = mu + b_i / W_i`

One month's weight is capped at `1 / s_u^2` however many rows it holds, and overlapping months add diminishing independent evidence, so evidence grows with non-overlapping windows traded.

Hyperparameters, from the units matured before t: `mu_e^2` (`episode_var`) and `nu_0` (`episode_var_df`) maximise the conjugate Scaled-F marginal likelihood over matured per-member within-month sums of squares (falling back to pooled `s_e^2` when homogeneous or sparse); `mu`, `tau^2`, `s_u^2`, and `c_1` maximise the Scaled-Bartlett GLS marginal likelihood of the member-month means (theta integrated out; dimensionless rescaling, exact analytical gradients, bounded L-BFGS-B from two deterministic starts `c_1 = 0.0` and `c_1 = 0.3`) with `s_{e,i}^2` held fixed. When the maximum is at `tau^2 = 0` (below `1e-6 * var(x)`) the data shows no difference between members: every posterior equals `mu`, every edge is 0, and `recommend` orders stocks by number of buyers and says so. The same happens when nothing can be estimated.

Approximations: `c_1` assumes a single shared Bartlett correlation parameter across members and ticker counts (cross-member market correlation within the same calendar month is not modelled); the winsor limits cap large wins. `cli.py` passes `horizon_days` explicitly to `score_as_of`, `walk_forward`, and `split_half`.

## Options

Delta-one: no premium, strike or expiry enters the score (leverage inflated the outcome's standard deviation 5 to 30 times and did not improve persistence; measurements in [`docs/option-scoring-spec.md`](option-scoring-spec.md)). Call purchase = long, put purchase = short, sold call = a sale, sold put and exercise = excluded. Snapshot `71ce7f8a` (2026-11-17): `448` option episodes (`285` call, `163` put; `72` unpriced) among `38,417` total episodes (`38,295` prior to final reconciliation). Check 1 (each member once, pp per SD, electronic / all): stock only `+0.66 / +0.73`; calls long, puts excluded `+0.73 / +0.83`; signed delta-one `+0.78 / +0.89` (SE `0.54 / 0.45`). Option-only persistence cannot be estimated (`78` member-months of `14` members, SE `8` pp per pp).

## Stock signal (additive)

Stock k has unknown excess return alpha_k with prior N(a0, s0^2); member i's propensity to buy k is log-linear in alpha_k, so alpha_k | {i buys} ~ N(a0 + (theta_i - a0), s0^2), and for buyers who act independently given alpha_k the shifts add. a0 = mu, s0^2 = s_u^2 + s_e^2.

With A_buy, A_put and A_sell the stocks-by-members 0/1 matrices of active long purchases, active put purchases (a member whose net side on the stock is negative) and sales, and net linear coefficient `c_{ki} = (A_buy)_{ki} - (A_put)_{ki} - (A_sell)_{ki} * I(m_i > mu)`:

- edge = A_buy (m - mu) - A_put (m - mu) - A_sell max(m - mu, 0)
- expected_excess = mu + edge
- edge variance = sum_i c_{ki}^2 v_i
- P(alpha_k > mu | trades) = Phi(edge / sqrt(s0^2 + edge variance))

A member counts once per stock: long/put purchases aggregate via `net_side` (so equal call/stock and put purchases cancel), while active sales (`disclosure date <= as_of <= disclosure date + 90 days`, `ACTIVE_DAYS`) run in a separate loop (`sell_pairs_set`). An above-average seller adds `-(m - mu)` (so if the same above-average member both buys and sells the stock, `c_{ki} = 0`: both `edge` and `edge_var` cancel to `0`, while `n_buyers` stays incremented; if a put buyer also sells, `c_{ki} = -2` and `edge_var` gets `4 v_i`), whereas a below-average seller contributes `0` (so `edge = m - mu < 0` stays negative). Members without a posterior add `0`. `recommend` is strictly read-only, lists stocks with at least one active buyer ordered by edge then by number of buyers, and prints `expected_excess` (`mu + edge`) alongside `edge`.

Each line shows `entry_ref` (mean across active long buyers with `net_side > 0` of their mean positive-side entry close), `current` (last adjusted close on or before `as_of`), and `below_entry` (`current <= entry_ref`). This flags stocks trading at or below members' entry prices; ranking stays ordered by `edge`.

Assumptions: buyers are independent given the stock (herding overcounts; check 3 measures it); a member not buying carries no evidence.

## Validity checks

`member-score-eval` prints them for the chosen `--sources`, `--benchmark` and `--horizon` (the defaults are those of `recommend`, so a plain run measures the score `recommend` uses). They are measurements, not gates. Walk-forward by calendar month: the model at each month start uses only episodes disclosed and matured before it.

1. Member persistence. Each member's mean winsorised Q1 over the month's purchases, regressed across members on the z-score of the posterior mean. Fama-MacBeth mean of monthly slopes, Newey-West lag 6 (months of window overlap). Reported with each member counting once per month, and with each member-month weighted by its model precision 1 / (s_u^2 + s_{e,i}^2 / k) (using the same precision weights for the within-month mean and Bessel-corrected SD when z-scoring). Months with fewer than 10 members or with tau^2 = 0 are skipped and counted.
2. Follower capture. The same with Q2 and the disclosure month.
3. Calibration and adding-up in pp per pp (1 under the model): pooled regression with month fixed effects, month-clustered standard errors. Calibration uses the member cross-sections; adding-up uses, per month and stock, `stock_signal` including sales bucketed by `transaction_date` calendar month (`member_score_eval.walk_forward`), regressed against the mean over distinct buyers of each buyer's mean winsorised underlying excess return, for all stocks and for stocks with at least two buyers.
4. Split-half (purged). For each member with sorted month ordinals `m_0 < ... < m_{n-1}` and `cut = n // 2`, half 1 is `m[:cut]` and half 2 is the months satisfying `m >= m[cut - 1] + G` where `G = purge_gap_months(horizon_days)` (`G = 7` at 180 days, the minimum calendar-month gap guaranteeing zero day-level return-window overlap across the cut even for a last-day buy in `m[cut - 1]` vs a 1st-of-month buy in half 2, always `>= overlap_lag(horizon_days)`), dropping any member with fewer than `5` traded months on either side of the purge gap. Reports cross-member Pearson and Spearman correlations of the two half means next to the exact GLS model-implied correlation `(tau^2 + w_1^T R_i w_2) / sqrt((tau^2 + w_1^T R_i w_1)(tau^2 + w_2^T R_i w_2))` (where `w_1^T R_i w_2 = 0` once purged).

## Current live run (2026-12-25, snapshot `615b1839`, Scaled-Bartlett GLS + Scaled-Inv-chi^2 EB `s_{e,i}^2` + zero-overlap purged split-half)

- **Data quality (purchase rows with person id, resolved ticker, and price series):** `56,423` of `81,283` (`69.4%`); electronic House + Senate `27,818` of `37,360` (`74.5%`), scanned House `28,605` of `43,923` (`65.1%`); rows without: person id `0` (after mapping `"lucy": "lucia"` and `"LUCIA KAY MCBATH" -> M001208` for filing `20035402`), resolved ticker `22,720`, price series `24,860`. Eligible purchases `58,377` -> `50,989` episodes (`26,095` electronic, `24,894` scanned-only). House 2015–2026 pipeline: `7,806/7,806` resolved (`0` unresolved); prices refreshed through `2026-12-24` (`4,493` comparable, `88` unknown, all 12 benchmark ETFs `comparable`, after fixing `factor_scale` extension scaling and backfilled-dividend self-healing in `price_source.py`).
- **SPY fallback (`--benchmark sector`):** `3,200` of `50,989` episodes (`6.3%`). Remaining fallback limits: foreign OTC equities without EDGAR SIC codes, delisted tickers with EDGAR gaps, BDCs/CEFs/funds, ETF options, and non-point-in-time current EDGAR SIC assignments.
- **Default (`--sources all`, `--benchmark sector`, 180d, `--as-of 2026-12-25`):** `mu = -0.626 pp`, `tau = 0.000 pp`, member-month shock `3.054 pp`, single purchase prior mean `20.125 pp` (`pooled 20.378`, `nu_0 = 8.88`, `Delta NLL = -194.15` nats vs pooled), `c_1 = 0.214` (`H = 6`), winsor `[-55.67, 71.66]`, `268` persons / `4,683` member-months, `between_member_variance_detected = False`; `2,434` active purchases (`4` call, `0` put), `2,145` active sales, `777` stocks (`663` listed, `114` seller/put-only hidden, `0/663` positive `expected_excess`). Walk-forward validity: `124` of `133` months collapse to `tau = 0` (`no score spread`, `1` too small); on the `8` residual months persistence is `-2.569 pp/SD` (SE `0.266`, `t -9.65`), precision-weighted `-1.910` (SE `0.450`), follower `-1.823` (SE `0.480`), follower PW `-2.208` (SE `0.504`), calibration `-1.099` (SE `0.049`), stock adding-up `-0.697` (SE `0.055`), `>= 2` buyers `+0.069` (SE `0.065`). Purged split-half (`104` members, `25` dropped, `G = 7`): Pearson `0.123` (`[-0.072, 0.308]`), Spearman `0.057` (`[-0.137, 0.247]`), implied `0.000`.
- **All sources vs SPY (`--sources all`, `--benchmark spy`, 180d, `615b1839`):** `mu = -0.925 pp`, `tau = 0.000 pp`, member-month shock `4.639 pp`, single purchase prior mean `21.066 pp` (`pooled 21.221`, `nu_0 = 9.30`, `Delta NLL = -153.42`), `c_1 = 0.273`, winsor `[-54.51, 76.72]`, `detected = False`. Walk-forward: `123` of `133` months at `tau = 0` (`1` too small); on the `9` residual months persistence `-2.702 pp/SD` (SE `0.397`), PW `-2.122` (SE `0.259`), follower `-1.429` (SE `0.563`), follower PW `-1.302` (SE `0.598`), calibration `-0.705` (SE `0.058`, `10` mo), adding-up `-0.590` (SE `0.082`), `>= 2` buyers `-0.249` (SE `0.059`). Purged split-half (`104` members, `25` dropped, `G = 7`): Pearson `0.153` (`[-0.041, 0.335]`), Spearman `0.120` (`[-0.074, 0.306]`), implied `0.000`.
- **Electronic only (`--sources electronic`, `--benchmark sector`, 180d, `615b1839`):** `mu = -0.668 pp`, `tau = 0.000 pp`, member-month shock `3.530 pp`, single purchase prior mean `20.961 pp` (`pooled 21.374`, `nu_0 = 7.90`, `Delta NLL = -195.29`), `c_1 = 0.203`, winsor `[-56.72, 76.96]`, `227` persons / `3,688` member-months, `detected = False`. Walk-forward: only `6` usable months (checks 1 and 2 not estimable); calibration `+0.473` (SE `1.028`, `6` mo), adding-up `-0.034` (SE `0.605`, `6` mo), `>= 2` buyers `-0.647` (SE `0.885`, `5` mo). Purged split-half (`82` members, `23` dropped, `G = 7`): Pearson `0.095` (`[-0.125, 0.306]`), Spearman `0.071` (`[-0.148, 0.284]`), implied `0.000`.
- **Scanned only (`--sources scanned`, `--benchmark sector`, 180d, `615b1839`):** `mu = -0.473 pp`, `tau = 0.000 pp`, member-month shock `2.546 pp`, single purchase prior mean `18.437 pp` (`pooled 19.247`, `nu_0 = 9.22`, `Delta NLL = -7.12`), `c_1 = 0.290`, winsor `[-54.45, 64.80]`, `61` persons / `999` member-months, `detected = False`. Walk-forward: checks 1–2 not estimable (`0` usable months); calibration `-12.992` (SE `2.847`, `11` mo), adding-up `-9.578` (SE `2.629`, `11` mo), `>= 2` buyers `-2.244` (SE `2.595`, `10` mo). Purged split-half (`22` members, `1` dropped, `G = 7`): Pearson `0.581` (`[0.211, 0.805]`), Spearman `0.063` (`[-0.369, 0.472]`), implied `0.000` (small-sample outlier leverage on Pearson vs null Spearman).

Previous live run (2026-12-18, snapshot `1f0f60c5`, Scaled-Bartlett GLS with pooled `s_e^2` + zero-overlap purged split-half):
- **Default (`all`, `sector`, 180d):** `mu = -0.616 pp`, `tau = 0.000 pp`, member-month shock `3.263 pp`, single purchase `20.235 pp`, `c_1 = 0.257`, `117/132` months at `tau = 0`, purged split-half (`103` members, `G = 7`) Pearson `0.126` (`[-0.069, 0.312]`), Spearman `0.055` (`[-0.141, 0.245]`), implied `0.000`.
- **Earlier non-default cells (snapshot `49569500`, pooled `s_e^2`, `H = 6`):** `all/spy` `mu = -0.813 pp`, `tau = 0.000 pp`, `c_1 = 0.304`, split-half Pearson `0.143`; `electronic/sector` `mu = -0.595 pp`, `tau = 0.000 pp`, `c_1 = 0.251`, split-half Pearson `0.092`.

Baseline comparison on the same snapshot `49569500` (IID, unpurged `split_half`, before Scaled-Bartlett GLS):
- `all`, `sector`: `tau 1.488 pp`, persistence `+0.231` (SE `0.310`, `119` mo), PW `-0.182` (SE `0.202`), follower `+0.016` (SE `0.230`), calibration `-0.396` (SE `0.365`), adding-up `-0.390` (SE `0.191`), `>= 2` `-0.203` (SE `0.329`), split-half `0.201` (`[0.028, 0.362]`, implied `0.154`, `128` members).
- `all`, `spy`: `tau 2.593 pp`, persistence `+0.874` (SE `0.451`, `125` mo), PW `+0.483` (SE `0.353`), follower `+0.658` (SE `0.298`), calibration `+0.446` (SE `0.340`), adding-up `+0.018` (SE `0.153`), `>= 2` `-0.165` (SE `0.237`), split-half `0.264` (`[0.095, 0.419]`, implied `0.294`, `128` members).
- `electronic`, `sector`: `tau 1.523 pp`, persistence `+0.531` (SE `0.361`, `101` mo), PW `+0.060` (SE `0.229`), follower `+0.228` (SE `0.286`), calibration `+0.300` (SE `0.463`), adding-up `-0.177` (SE `0.324`), `>= 2` `+0.561` (SE `0.544`), split-half `0.184` (`[-0.009, 0.363]`, implied `0.136`, `104` members).

Previous live run (2026-11-28, snapshot `04477649`, IID, unpurged `split_half`):
- **Default (`--sources all`, `--benchmark sector`, 180d, `--as-of 2026-11-28`):** `mu = -0.751 pp`, `tau = 1.620 pp`, member-month shock `3.194 pp`, single purchase `20.112 pp`, winsor `[-55.38, 70.67]`; `675` active purchases (`7` call options), `991` active sales, `549` stocks (`341` listed, `208` seller/put-only hidden). Walk-forward validity: persistence `+0.417 pp/SD` (SE `0.317`, `121` months), precision-weighted `-0.054` (SE `0.208`); follower capture `+0.177` (SE `0.254`); calibration `-0.145` (SE `0.340`); stock adding-up `-0.292` (SE `0.177`); split-half `0.057` (`[-0.114, 0.224]`, implied `0.172`).
- **Electronic only (`--sources electronic`, `--benchmark sector`, 180d):** `mu = -0.733 pp`, `tau = 1.675 pp`; persistence `+0.517 pp/SD` (SE `0.367`), precision-weighted `+0.041` (SE `0.245`), calibration `0.050` (SE `0.325`), split-half `0.035` (implied `0.153`). Health (`scripts/doctor.py`): `3/3 PASS` (`1.8%` frozen price series vs `10%` limit; `4,583` comparable).

## Results

Historical baseline: snapshot `b411cf63`, 2026-11-17, 180 days, terminal exits included (run across benchmark and source cells using the same walk-forward functions as `member-score-eval`). Standard errors are over months (checks 1 to 3) or members (check 4).

| Check | electronic, sector | electronic, SPY | all, sector (default) | all, SPY |
|---|---|---|---|---|
| 1 persistence, each member once, pp per SD | +0.56, SE 0.40, 106 months | +1.05, SE 0.56, 108 months | +0.43, SE 0.35, 118 months | +0.93, SE 0.43, 130 months |
| 1 persistence, precision-weighted | +0.11, SE 0.26 | +0.83, SE 0.41 | -0.04, SE 0.21 | +0.57, SE 0.32 |
| 2 follower capture, each member once | +0.28, SE 0.33 | +0.70, SE 0.39 | +0.17, SE 0.29 | +0.66, SE 0.31 |
| 2 follower capture, precision-weighted | -0.07, SE 0.24 | +0.50, SE 0.32 | -0.15, SE 0.20 | +0.38, SE 0.24 |
| 3 calibration (1 under the model) | 0.04, SE 0.36 | 0.55, SE 0.24 | 0.08, SE 0.43 | 0.74, SE 0.26 |
| 3 adding-up, all stocks | -0.25, SE 0.28 | 0.40, SE 0.18 | -0.33, SE 0.28 | 0.43, SE 0.20 |
| 3 adding-up, at least 2 buyers | 0.16, SE 0.49 | 0.22, SE 0.35 | 0.10, SE 0.43 | 0.46, SE 0.36 |
| 4 split-half Pearson (implied) | 0.05, CI [-0.14, +0.24] (0.16), 109 members | 0.07, CI [-0.12, +0.26] (0.29) | 0.05, CI [-0.13, +0.22] (0.17), 131 members | 0.08, CI [-0.09, +0.25] (0.30) |

Scanned filings alone (18 to 27 usable months): persistence +0.77, SE 1.16 (sector) and +0.98, SE 0.78 (SPY); precision-weighted +0.20, SE 1.06 and +0.02, SE 0.82; adding-up for stocks with at least two buyers 3.70, SE 1.14 (sector) and 2.13, SE 1.28 (SPY), one large value among the roughly 150 estimates in this section.

Other benchmark variants at 180 days (check 1 each member once / precision-weighted; calibration; adding-up all stocks):

| Variant | electronic | all |
|---|---|---|
| Sector, the 8% of episodes that fall back to SPY left out | +0.37, SE 0.36 / +0.02, SE 0.28; 0.34, SE 0.37; -0.09, SE 0.29 | +0.33, SE 0.29 / -0.04, SE 0.19; 0.19, SE 0.45; -0.31, SE 0.27 |
| Beta-adjusted against SPY (beta from the 252 sessions before entry) | +0.59, SE 0.47 / +0.51, SE 0.34; 0.45, SE 0.25; 0.26, SE 0.18 | +0.66, SE 0.44 / +0.49, SE 0.30; 0.65, SE 0.30; 0.20, SE 0.20 |
| SPY, terminal exits dropped (behaviour before 2026-11-17) | +1.07, SE 0.57 / +0.84, SE 0.43; 0.57, SE 0.24; 0.39, SE 0.19 | +0.94, SE 0.44 / +0.58, SE 0.33; 0.76, SE 0.26; 0.42, SE 0.20 |
| Sector, terminal exits dropped | +0.58, SE 0.41 / +0.11, SE 0.27; 0.05, SE 0.36; -0.27, SE 0.27 | +0.44, SE 0.36 / -0.02, SE 0.21; 0.09, SE 0.41; -0.34, SE 0.27 |

Hyperparameters at 2026-11-17, electronic, sector benchmark: mu -0.62 pp, tau 1.72 pp, member-month shock 3.60 pp, single purchase 21.1 pp per 180 days; shrink is at most 0.85 and 0.14 at the median; 228 members, 3,699 member-months. Against SPY on the same snapshot: mu -0.83 pp, tau 2.86 pp, member-month shock 5.09 pp. In variance terms (1.72^2 against 2.86^2) almost two thirds of the spread between members that the SPY score shows is sector.

Reading, stated plainly. Is the 180-day score skill, or sector or style exposure? Mostly exposure. Against SPY the score carries forward (+1.05 pp per SD, t 1.9; calibration 0.55, t 2.3; adding-up 0.40, t 2.2, on the electronic set). Measured against the stock's own sector the equal-weighted estimate halves (+0.56, t 1.4) and everything that weights members by how much evidence they have goes to zero: precision-weighted persistence +0.11 (t 0.4), calibration 0.04, adding-up -0.25. Removing market beta alone takes away about 45% (+0.59). What persists is that some members keep buying sectors, and to a lesser extent high-beta stocks, that kept beating SPY; it is not that their stocks beat comparable stocks. The split-half correlation is 0.05 to 0.08 under either benchmark, far below the model-implied 0.16 to 0.30, so the posterior spread is overstated and edges are upper bounds. Nothing here shows trading on inside information, and under the default benchmark no check separates the ranking from an unranked list of what members bought. The SPY ranking does have measured forward validity, as a sector-tilt signal that the sector ETFs deliver without the stock risk.

Change against the previous snapshot (`71ce7f8a`, SPY, electronic: +0.81, SE 0.55; precision-weighted +0.51, SE 0.39): the same check on `b411cf63` gives +1.05, SE 0.56 and +0.83, SE 0.41 after 14,990 ticker fills, 841 delisted price series and signed options. The move is half a standard error.

### Committee test (2026-11-17)

Question: are a member's purchases in industries under the jurisdiction of the member's committees better than the same member's other purchases?

Mapping, from House Rule X and Senate Rule XXV, restricted to committees whose jurisdiction is a whole industry: Financial Services (HSBA) and Banking (SSBK) to XLF and XLRE; Energy and Commerce (HSIF) to XLE, XLU, XLV and XLC; Senate Energy (SSEG) to XLE and XLU; House Natural Resources (HSII) to XLE; Senate HELP (SSHR) to XLV; Senate Commerce (SSCM) to XLC and transport (SIC 4000-4799); Transportation and Infrastructure (HSPW) to transport; Armed Services (HSAS, SSAS) to aerospace and defence (SIC 3720-3729, 3760-3769, 3795, 3812). Appropriations, Ways and Means, Finance, Budget, Judiciary, Science, Agriculture and Oversight are not mapped: they touch every industry or none in particular. Membership is the quarterly public list (`committee_assignments`); an episode with unknown membership or no sector is left out. The mapping is a judgment and coarse; the SIC code is current, not point in time.

| 180 days | inside share | within-member difference, inside minus outside (members with at least 3 months on each side) | pooled, member fixed effects, month-clustered |
|---|---|---|---|
| electronic, sector benchmark | 1,163 of 18,943 (6.1%) | -1.11 pp, SE 1.32, 52 members | -1.37 pp, SE 0.82 |
| all, sector benchmark | 1,354 of 34,558 (3.9%) | -0.71 pp, SE 1.17, 57 members | -1.04 pp, SE 0.71 |
| electronic, SPY | same | -3.45 pp, SE 1.54 | -4.09 pp, SE 1.08 |
| all, SPY | same | -2.99 pp, SE 1.36 | -3.72 pp, SE 0.93 |

Purchases inside a committee's jurisdiction are not better than the member's other purchases; the point estimates are negative. Against SPY they look significantly worse; the gap between the SPY rows and the sector rows (about 2.3 pp) is the return of the mapped sectors themselves, not of the members' choices within them. The interval for the sector-adjusted difference, about -3.7 to +1.5 pp, does not exclude an edge of 1 pp. The 2026-11-08 contrast on the previous design (+0.82 pp, CI [-0.43, +2.08], 90 days, a different crosswalk) is not reproduced.

Horizon and benchmark on snapshot `b411cf63` (check 1 each member once, precision-weighted in brackets):

| Horizon | electronic, sector | electronic, SPY | electronic, beta-adjusted | all, sector | all, SPY |
|---|---|---|---|---|---|
| 90 days | -0.33, SE 0.25 (-0.34, SE 0.17), 62 months | +0.26, SE 0.26 (+0.06, SE 0.20) | +0.13, SE 0.21 (+0.04, SE 0.16) | -0.14, SE 0.19 (-0.12, SE 0.12) | +0.23, SE 0.29 (+0.05, SE 0.19) |
| 180 days | +0.56, SE 0.40 (+0.11, SE 0.26) | +1.05, SE 0.56 (+0.83, SE 0.41) | +0.59, SE 0.47 (+0.51, SE 0.34) | +0.43, SE 0.35 (-0.04, SE 0.21) | +0.93, SE 0.43 (+0.57, SE 0.32) |
| 365 days | +0.56, SE 1.00 (-0.09, SE 0.85) | +1.95, SE 1.18 (+1.27, SE 1.07) | +1.40, SE 0.97 (+0.57, SE 0.86) | +0.21, SE 0.69 (-0.34, SE 0.50) | +1.75, SE 0.86 (+1.20, SE 0.79) |

At 365 days against the sector benchmark, stock adding-up is negative (`-0.72` electronic, `-0.46` all), and no horizon (30–365d across `b411cf63` and `71ce7f8a`) shows sector-adjusted persistence. **Positive control** (`71ce7f8a`, SPY, 180d electronic): injecting a constant `N(0, 1.5 pp)` member effect moves persistence from `+0.81` to `+1.35 pp/SD` (`t = 3.1`; precision-weighted `+1.21, t = 3.5`) and calibration to `0.54`, confirming the evaluation detects effects of that scale.

### Sensitivity sweep (snapshot `9639346a`, ~170 runs + 768-run clean-room check)

None reached Bonferroni significance (`|t| > 3.6`), and the pattern holds across variations:

- No persistence up to 90 days under any benchmark, weighting, owner split, or unit (`SPY 30d +0.10`, `60d -0.15`, `90d -0.05`).
- At 180 days, equal/amount-weighted estimates are positive against `SPY` (`+0.86` / `+1.27`, `t = 2.1` / `2.9`) and beta-adjusted benchmarks (`t = 2.2` / `3.1`), halve against sector (`+0.54` / `+0.60`, `t = 1.6` / `1.7`), and flip negative at 365 days against sector (`-0.38` / `-0.70`) and on scanned-only filings.
- Sales and pooled buys/sales add nothing; in aggregate purchases do not beat `SPY` (30–365d calendar-month mean excess within `[-0.05, +0.58] pp`, all `|t| < 1`). Snapshot `b411cf63` retains `3,367` missing-price episodes and `128` non-comparable episodes at 180d.

## Hunt: per-member search with a frozen confirmation (2026-11-18)

Evaluated across snapshot `e7a1e9db` joined with EDGAR 8-K filings (`2,221` issuers, `270,282` filings); retired search scripts were removed after measurement:

1. **Split & freeze:** Discovery (`disclosure < 2023-01-01`: `29,668` priced trades, `146` members `>= 10` trades) vs untouched Confirmation (`>= 2023-01-01`: `17,001` trades), with frozen parameters (`sha256` `10359a52`, family alpha `0.05`) and 60 date-move / 40 random-stock placebos across up to `41` cells per member (normal-score sector-excess returns over `h ∈ {5, 10, 20, 60}` sessions plus 8-K and market-timing cells).

### Discovery and placebo

| Count | Real data | Date-move placebo, 60 runs | Random-stock placebo, 40 runs |
|---|---|---|---|
| Members flagged at q 0.10 (calibrated) | 0 | 0 in 56 runs, 1 in 3, 2 in 1 | 0 in 37 runs, 1 in 1, 2 in 2 |
| Members with p < 0.05 | 14 (7 without market-timing cells) | mean 7.1, max 13 | mean 7.2, max 13 (no market-timing cells) |
| Members with p < 0.01 | 4 (3) | mean 1.4, max 5 | mean 1.4, max 5 |
| Uncalibrated (BH over 3,700 cells, q 0.10) | 9 | mean 4.7, max 13 | mean 5.8, max 17 |

No member survives placebo calibration at `q = 0.10`. The `14` members below `0.05` collapse to `7` (matching placebo mean `7.2`) once March–April 2020 market timing is removed, and pooled cells show zero significant hits.

### Confirmation (run once, frozen file `10359a52`)

| Test | Result | Decision at the frozen alpha |
|---|---|---|
| 1. Top 10 discovery members (6 with `>= 10` confirmation trades) | `Z +0.39`; `p 0.35` (normal), `0.41` (placebo) | not confirmed (`alpha 0.015`) |
| 2. Continuity across 47 members (20-session Z Spearman) | `+0.011`; `p 0.48` | not confirmed (`alpha 0.015`) |
| 3a. Pooled purchases before 1.01/2.01 8-K | `4.11%` vs `3.56%`, `Z 1.81`; `p 0.035` | not confirmed (`alpha 0.0067`) |
| 3b / 3c. Pooled sales before 8-K / committee jurisdiction | `Z 0.55` (`p 0.29`) / `Z 1.20` (`p 0.115`) | not confirmed |

**Planted-member power (`10` members/run × 6 runs):** detection at `q = 0.10` is `100%` when 40% of trades are informed, `57%` at 20% (`82%` for `151–400` trades, `100%` for `> 400`), and `10%` at 10%. Thus the search detects continuous informed trading (`>= 20%` informed with large records) while finding zero replicable member skill in the real data. Nothing is added to `member_score` or `stock_signal`.

## First-principles falsification suite (2026-11-29, snapshot `04477649`)

Pre-registered falsification tests on snapshot `04477649` to test whether alternative horizons, filtering, publication-day execution, portfolio aggregation, or Form 4 benchmarks produce replicable out-of-sample alpha. All four families resulted in **KILL**; nothing is added to `member_score` or `stock_signal`:

- **Test A (Discretionary trade-level model, `24,833` electronic+Senate longs, beta+sector-residualized, month-clustered SE, 2022+ OOS)**: **KILL**. `75.2%` of rows are managed churn (`trailing_yr >= 50` or `day_tickers >= 5`), but filtering to discretionary + `>= $50k`/`$100k` yields `-4.25%`/`-6.77%` at `+180d` in 2022+ (`-1.04%`/`-3.42%` full). `Fast (lag<=10d) + >=$50k` (`+5.56%` 2022+) had `+0.36% (t=+0.18)` pre-2022 and collapses under LOMO removing Mark Green (`+2.78%, t_net20=+1.04`) and Cleo Fields (`+1.14%, t_net20=+0.23`). Pre-2022 linear composite puts negative weight on `~managed_churn` and collapses under LOMO (`t_net20=+0.96`).
- **Test B (Publication-day tradable OHLCV/ADDV pop & Kyle's $\lambda$, 2021+ Yahoo OHLCV, date-clustered SE, net of 20 bps)**: **KILL**. Large `>= $100k` (`N=296`): `-1.8 bps` `d1O->d1C` (`t=-0.16`). Pelosi (`N=43` admitted / `57` incl. `[OP]`): headline close-to-close pop sits largely in the untradable overnight gap (`d0C->d1O` `+63 bps`); tradable `d1O->d1C` fails `t > 2.0` net of 20 bps (`+0.48` / `+1.40`). Fast+Large (`N=96`): `d1O->d1C` fails net of 20 bps (`t=+1.57` SPY / `+1.19` Sector); ex-Pelosi (`N=83`) is `+13.1 bps` net (`t=+0.57`). Kyle's $\lambda$ ($\hat{\sigma}\sqrt{\text{amt}/\text{ADDV}}$) has `R² < 0.004` with wrong-signed slope.
- **Calendar-time portfolio profit audit (`2015-02`–`2026-06`, 137 months, 20 bps RT / 5 bps ETF / 50 bps/yr borrow, NW lag-3 `t`)**: **KILL** across all three families in 2022+ OOS:
  - Net buyer–seller consensus (`W=30/60/90d`): all L-S lose `-2.7%` to `-14.1%`/yr net; best long cluster (`nB>=3 & nS=0, W=90d`) has `Net SR +0.71` vs SPY `+0.81` (`NWt +0.61`, `3.0` stocks/mo).
  - 11-SPDR sector-ETF rotation: flips negative in 2022+ (`-9.4%` to `-14.3%`/yr, `NWt -2.18` to `-3.37`).
  - Contrarian shorting of large discretionary buys / bottom-quartile performers: loses `-10.5%`/yr Pre-2022; lone positive 2022+ cell collapses to `NWt +0.37` vs Sector removing `TSLA` + `LBRDK`.
- **SEC Form 4 opportunistic corporate insiders (`2016q1`–`2026q1`, 41 SEC DERA bulk quarters, `331,827` events on `2,988` comparable snapshot tickers, monthly rebalance, 20 bps RT)**: **KILL**. In 2022+ OOS, All Opportunistic `>= $50k` returns `-8.35%`/yr vs SPY (`NWt -1.99`); C-suite/Officer `>= $50k` returns `-4.54%` (`NWt -0.77`); best cluster (`C_Cluster3_CorpOpp_NoSell`, `14.1` stocks/mo) returns `+4.97%` ExSPY (`NWt +0.46`) and collapses to `-0.05%` (`NWt 0.00`) removing top 2 stocks (`AMLX`, `MARA`); L-S loses `-1.34%` to `-1.85%`/yr full sample.

## Earlier results (previous design, 90 days, unclustered units)

Snapshots `9639346a` (2026-11-17) and `aa9996d8` (2026-11-08): persistence `-0.025 pp/SD` (SE `0.137`, CI `[-0.29, +0.24]`) and `-0.137` (`[-0.463, +0.190]`); adding-up `-0.10`; split-half `0.07` (implied `0.26`).
