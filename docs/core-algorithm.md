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

- Congress purchases (sources `house_pdf`, `gemini_ocr`, `senate_efd`). Call purchases count as purchases of the underlying and put purchases as short bets on it (`side` -1; Q1 is the negative of the underlying's excess return); the entry close is the underlying's. Sold puts, exercises, index options, and bare `[OP]`/`option` rows without call/put direction (`option_unclassifiable`) are excluded by name. Exchanges, Form 4 and 13F are excluded. Authoritative `[ST]` listed MLPs and contextual listed tickers (`DEL`, `SP`, `EAST`, `FUND`, `AMER`, `LAKE`, `NEW`, `PORT` when not parser artifacts such as `(DEL)` or `OWNER: SP`) are admitted. See "Options" below and `docs/option-scoring-spec.md`.
- Sales never enter the member score. They enter only the stock signal.
- Person: Bioguide id from the roster resolver in `src/analyzer/member_names.py`.
- Episode: (person, resolved ticker, transaction date). Re-filings and duplicate rows collapse into one episode, which keeps the earliest disclosure date. Dollar amounts are not used.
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
- expected_excess = mu + edge
- edge variance = (A_buy + A_put) v + A_sell (v where m > mu)
- P(alpha_k > mu | trades) = Phi(edge / sqrt(s0^2 + edge variance))

A member counts once per stock, however many rows or dates the member filed. Confidence enters through the posterior mean: a member with little history is shrunk toward mu and adds little. A purchase or sale is active while disclosure date <= as_of <= disclosure date + 90 days (`ACTIVE_DAYS`). A sale counts against the stock only when the seller is above average; a member who bought and sold nets to zero. Members without a posterior add 0. `recommend` is strictly read-only, lists stocks with at least one active buyer ordered by edge then by number of buyers, and prints `expected_excess` (`mu + edge`) alongside `edge`.

Each line shows `entry_ref` (mean over distinct buyers of the buyer's mean entry close, the first adjusted close on or after the transaction date), `current` (last adjusted close on or before `as_of`) and `below_entry` (`current <= entry_ref`). This flags stocks trading at or below the members' mean entry price; the ranking stays ordered by edge.

Assumptions: buyers are independent given the stock (herding overcounts; check 3 measures it); a member not buying carries no evidence.

## Validity checks

`member-score-eval` prints them for the chosen `--sources`, `--benchmark` and `--horizon` (the defaults are those of `recommend`, so a plain run measures the score `recommend` uses). They are measurements, not gates. Walk-forward by calendar month: the model at each month start uses only episodes disclosed and matured before it.

1. Member persistence. Each member's mean winsorised Q1 over the month's purchases, regressed across members on the z-score of the posterior mean. Fama-MacBeth mean of monthly slopes, Newey-West lag 6 (months of window overlap). Reported with each member counting once per month, and with each member-month weighted by its model precision 1 / (s_u^2 + s_e^2 / k). Months with fewer than 10 members or with tau^2 = 0 are skipped and counted.
2. Follower capture. The same with Q2 and the disclosure month.
3. Calibration and adding-up in pp per pp (1 under the model): pooled regression with month fixed effects, month-clustered standard errors. Calibration uses the member cross-sections; adding-up uses, per month and stock, `stock_signal` including active sales, regressed against the mean over distinct buyers of each buyer's mean winsorised underlying excess return, for all stocks and for stocks with at least two buyers.
4. Split-half. Members with at least 5 traded months in each half: correlation of the mean of the first half of their months with the mean of the rest, next to the model-implied value.

## Current live run (2026-11-28)

Snapshot `04477649` (after compacting `58.35M` unserved price rows: `price_generation_values` `72.79M -> 11.77M`, `comparable` `4,515 -> 4,583`, `unknown` `69 -> 1`; unfreezing live tickers under the `2e-2` path tolerance so `OTIS`, `LLY`, `XOM`, `CVX`, `BNY` are current through `2026-11-27`; applying `DWDP`/`KAR` spin-off adjustments; normalizing `175` expiry dates to ISO; reparsing all `1,787` vision-only electronic House filings deterministically; running `refresh --year 2026` and filling `265` tickers):

- **Data quality (purchase rows with person id, resolved ticker, and price series)**: `55,185` of `79,138` (`69.7%`); electronic House + Senate `26,744` of `35,449` (`75.4%`), scanned House `28,441` of `43,689` (`65.1%`). Eligible purchases `57,196` -> `49,748` episodes (`24,991` electronic, `24,757` scanned-only).
- **Default (`--sources all`, `--benchmark sector`, 180d, `--as-of 2026-11-28`)**:
  - Hyperparameters: `mu = -0.751 pp`, `tau = 1.620 pp`, member-month shock `3.194 pp`, single purchase `20.112 pp`, winsor `[-55.38, 70.67]`.
  - Active signal: `675` active purchases (`7` call options), `991` active sales, `549` stocks (`208` seller/put-only hidden, `341` listed). Top `below_entry` stocks: `MTZ` (`edge +0.603 pp`, `expected_excess -0.148 pp`), `BHE` (`+0.589`, `-0.163`), `FSLR` (`+0.207`, `-0.544`), `FITB` (`+0.160`, `-0.592`).
  - Walk-forward validity (`member-score-eval`, `all`, `sector`, 180d, sales included in check 3): persistence `+0.417 pp/SD` (SE `0.317`, `t = 1.32`, `121` months), precision-weighted `-0.054` (SE `0.208`); follower capture `+0.177` (SE `0.254`), precision-weighted `-0.014` (SE `0.160`); calibration `-0.145` (SE `0.340`); stock adding-up all `-0.292` (SE `0.177`, `22,849` obs), `>= 2` buyers `-0.238` (SE `0.292`, `4,540` obs); split-half Pearson `0.057` (`[-0.114, 0.224]`, implied `0.172`, `134` members).
- **Electronic only (`--sources electronic`, `--benchmark sector`, 180d)**: `mu = -0.733 pp`, `tau = 1.675 pp`, `309` active purchases, `540` active sales; persistence `+0.517 pp/SD` (SE `0.367`, `t = 1.41`), precision-weighted `+0.041` (SE `0.245`), calibration `0.050` (SE `0.325`), adding-up `>= 2` buyers `+0.334` (SE `0.407`), split-half Pearson `0.035` (implied `0.153`).
- **Health (`scripts/doctor.py`)**: `3/3 PASS` (`prices.freshness`: `66/3,631` active frozen behind alternate = `1.8%` vs `10%` limit; `house.ingestion.freshness`: `2026-11-24`; `prices.comparable`: `4,583`). Senate eFD returned external Akamai `HTTP 403` on this cloud IP (latest Senate disclosure remains `2026-10-01`).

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

Horizon and benchmark on snapshot `b411cf63` (`measure_90.log`, `measure_180.log`, `measure_365.log`; check 1 each member once, precision-weighted in brackets):

| Horizon | electronic, sector | electronic, SPY | electronic, beta-adjusted | all, sector | all, SPY |
|---|---|---|---|---|---|
| 90 days | -0.33, SE 0.25 (-0.34, SE 0.17), 62 months | +0.26, SE 0.26 (+0.06, SE 0.20) | +0.13, SE 0.21 (+0.04, SE 0.16) | -0.14, SE 0.19 (-0.12, SE 0.12) | +0.23, SE 0.29 (+0.05, SE 0.19) |
| 180 days | +0.56, SE 0.40 (+0.11, SE 0.26) | +1.05, SE 0.56 (+0.83, SE 0.41) | +0.59, SE 0.47 (+0.51, SE 0.34) | +0.43, SE 0.35 (-0.04, SE 0.21) | +0.93, SE 0.43 (+0.57, SE 0.32) |
| 365 days | +0.56, SE 1.00 (-0.09, SE 0.85) | +1.95, SE 1.18 (+1.27, SE 1.07) | +1.40, SE 0.97 (+0.57, SE 0.86) | +0.21, SE 0.69 (-0.34, SE 0.50) | +1.75, SE 0.86 (+1.20, SE 0.79) |

At 365 days against the sector benchmark stock adding-up is negative: -0.72, SE 0.13 (electronic) and -0.46, SE 0.14 (all); calibration -0.37, SE 0.22 and -0.20, SE 0.25. Stocks bought by members with a high sector-adjusted score went on to trail their sector. At 90 days the sector-adjusted check has 62 usable months against 110 under SPY; the rest have too few members or no detected spread between members. No horizon shows sector-adjusted persistence.

Horizon variants on the previous snapshot `71ce7f8a`, SPY, check 1 with each member once (`--horizon`):

| Horizon | electronic | all | months with tau^2 = 0 (electronic) |
|---|---|---|---|
| 30 days | -0.12, SE 0.13 | -0.00, SE 0.09 | 70 of 140 |
| 90 days | +0.12, SE 0.26 (precision-weighted -0.14, SE 0.21) | +0.10, SE 0.24 (-0.17, SE 0.14) | 45 of 136 |
| 180 days | +0.81, SE 0.55 (+0.51, SE 0.39) | +0.92, SE 0.47 (+0.50, SE 0.28) | 21 of 132 |
| 365 days | +1.82, SE 1.21 (+0.89, SE 0.97) | +2.15, SE 1.02 (+1.04, SE 0.85) | 2 of 126 |

At 365 days adding-up is negative for stocks with at least two buyers (-0.45, SE 0.24) and the split-half correlation is 0.11 against an implied 0.43.

Positive control (snapshot `71ce7f8a`, SPY; not rerun on `b411cf63`): adding a constant N(0, 1.5 pp) member effect to the real 180-day outcomes (electronic) moves persistence from +0.81 to +1.35 pp/SD (t 3.1; precision-weighted +1.21, t 3.5) and calibration to 0.54 (t 3.5). The evaluation finds an effect of that size when it is there; one much smaller than 1.5 pp per 180 days would not be seen.

### Variants tried (2026-11-17, about 170 persistence regressions)

Empirical sweep on snapshot `9639346a`; slope in pp per SD of score, equal weight per member and month, t in brackets; "member-month" and "episode" are the unit of the score's history. With this many correlated tests about eight |t| > 2 are expected by chance; more were seen and almost all are positive, at 180 days. None reaches the Bonferroni level (|t| > 3.6).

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

Weighting and benchmark at long horizons (78 runs; score = the member's weighted past mean without shrinkage; slope with t, then chronological split-half correlation of member means). An independent clean-room recomputation (768 runs) found the same pattern: null at 90 days, positive amount-weighted estimates at 180 and 365 days.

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
- Price loss: 3,517 of 38,084 purchase episodes are in tickers with no price series at all (delisted names such as WBA, UTX, TWTR, AGN, CELG, ATVI; acquisition targets are exactly where information would pay); 87 episodes fail price-generation certification although both closes exist. Snapshot `b411cf63`, after the delisted series were imported and with terminal exits: 3,367 of 44,067 episodes have a missing price and 128 are non-comparable at 180 days.
- Row loss before scoring: 21,025 of 70,720 purchase rows have no ticker (about 19,000 are named companies in scanned filings); 371 Senate rows carry the ticker in the asset name and are rejected as `rejected_ticker_origin`; 131 purchases are rejected by the `real estate` token although they are listed REITs (ARE, CLNC, ACRE); 138 rows have the parser token `STATUS` as ticker.

## Hunt: per-member search with a frozen confirmation (2026-11-18)

Question: are there individual members whose trades are informed, hidden from the pooled tests above by about 400 uninformed members and by long horizons? And if the search finds some, is that more than the same search finds in noise? This is a measurement. It decides nothing about what `recommend` prints.

Evaluated across snapshot `e7a1e9db` joined with EDGAR 8-K filings (2,221 issuers, 270,282 filings; 76% of electronic trades are in a covered ticker); the retired one-off search scripts were removed after the measurement was recorded.

### Protocol

1. Split by disclosure date. Discovery: disclosed before 2023-01-01 (electronic House and Senate: 29,668 priced trades, 146 members with at least 10). Confirmation: disclosed on or after (17,001 priced trades). Discovery and placebo searches never loaded confirmation trades.
2. Freeze: frozen parameter/target specification (sha256 `10359a52…4f6c`, committed before confirmation was run), holding the statistics, member list with discovery evidence, three tests, and their alphas (family 0.05).
3. Confirmation was run once. Nothing was re-tuned afterwards.
4. Placebo for the search: the whole discovery search, unchanged, on 60 data sets in which every member's trades are moved together by a random 3 to 24 months, and on 40 in which every (member, stock) is replaced by a random stock of the same sector priced on the same dates.
5. Controls: documented cases looked up without tuning, and planted informed members.

### Statistics

- Trade score X, per horizon h = 5, 10, 20, 60 sessions: the stock's return in excess of its sector ETF from the entry close, divided by the stock's trailing 120-session volatility, turned into a normal score among all priced stocks of the same sector on the same session. A random same-sector stock on the same date has X ~ N(0, 1). Signed +1 for a purchase, -1 for a sale or a purchased put. Sales count (as avoidance).
- Member statistic T: weighted mean of signed X (`mean`), or the weighted share of trades in the top 5% (`hit`, for a few large wins among many trades). A member-month with k trades weighs k / (1 + 0.1 (k - 1)).
- Null: all the member's trades moved together by k sessions, h < |k| <= 504 (same stocks, other dates; dependence between the member's trades is kept). Z = (T(0) - max(c0, mean over moves)) / sd over moves, c0 the random-stock centre (0, or 0.05 for `hit`). A member must beat both nulls.
- Cells per member (up to 41): `mean` and `hit` for purchases, sales and both at the four horizons; at 20 sessions the subsets large (at least $50k and above the member's median), first position in the stock, filed later than 45 days, options, spouse or child, committee jurisdiction (mapping of the committee test above), day with at most two tickers; trades followed within 10 sessions by an 8-K with item 1.01/2.01, within 5 by item 2.02 (earnings), within 10 by 7.01/8.01; the share of purchases followed by a 1.01/2.01 8-K; and market timing (`mkt`: the signed normal score of SPY's own return over 20 and 60 sessions, which the sector-adjusted score removes; a sale before a market fall counts here).
- Member p-value, calibrated on the placebo runs because the normal approximation fails in the tail (hit rates on 10 trades): a cell's p is the share of placebo cells of the same statistic and month-count bin with a Z at least as large; a member's p is the share of placebo members with a similar number of cells whose best cell is at least as extreme. Benjamini-Hochberg across the 146 members at q = 0.10.
- The same cells pooled over all members (174 cells, also split into members with 100 or more trades a year, 20 of 146, and the rest).

Not searched: FDA decisions and contract awards as such (no free dated source; they are inside 8-K 7.01/8.01), premiums or strikes of options.

### Discovery and placebo

| Count | Real data | Date-move placebo, 60 runs | Random-stock placebo, 40 runs |
|---|---|---|---|
| Members flagged at q 0.10 (calibrated) | 0 | 0 in 56 runs, 1 in 3, 2 in 1 | 0 in 37 runs, 1 in 1, 2 in 2 |
| Members with p < 0.05 | 14 (7 without market-timing cells) | mean 7.1, 95th percentile 11, max 13 | mean 7.2, max 13 (no market-timing cells) |
| Members with p < 0.01 | 4 (3) | mean 1.4, max 5 | mean 1.4, max 5 |
| Uncalibrated: members with a cell at q 0.10 (normal p, BH over 3,700 cells) | 9 | mean 4.7, max 13 | mean 5.8, max 17 |
| Uncalibrated: largest Z | 5.28 | mean 5.10, max 7.70 | mean 4.74, max 7.81 |
| SD across members of Z, both sides, 20 sessions | 1.10 | mean 0.99, max 1.19 | mean 1.02, max 1.14 |

No member is flagged. The naive version of this search (normal p-values) names 9 members in the real data and 5 to 6 on average, up to 17, in data that cannot hold information: that is the overfitting multiple-testing counterarguments predict, measured. The smallest member p-values: Peter Welch 0.003 (13 trades inside his committees' sectors; he also has the third-smallest p in the scanned set on different rows), Kathy Manning 0.007, Kathy Castor 0.009, Jim Banks 0.010; with 146 members 1.5 values below 0.01 are expected.

One count is above every placebo run: 14 members below 0.05 against at most 13 in 60 runs. All of the excess is in market-timing cells (7 members without them, placebo mean 7.2). Those cells are not independent across members: many members bought in March and April 2020. The pooled market-timing cell, whose null moves all members together, has Z 1.2 (purchases, 20 sessions) to 1.6 (both sides, 60 sessions). It is a common date, not a set of informed members.

Pooled cells: none of 174 below 0.01; 4 below 0.05 (8.7 expected). The smallest: sales and purchases followed within 10 sessions by a 1.01/2.01 8-K (4.6% against 4.0% on moved dates, Z 2.0 each), trades inside committee jurisdiction at 20 sessions (score +0.061, Z 1.85), option sales at 10 sessions. All members pooled, the score is slightly below both nulls at every horizon (Z -1.0 to -2.5): on average the trades are timed a little worse than the same stocks on other dates. Large trades, first positions, late filings, family owners, single-ticker days, high- and low-volume members: nothing (all p > 0.18).

Scanned filings, separately (23,888 discovery trades, 35 members, uncalibrated): 2 members with a cell at q 0.10, largest Z 3.61; placebo runs on the same rows (15 of each kind) average 1.4 to 1.7 members, largest Z 6.5.

### Confirmation (run once, frozen file `10359a52`)

| Test | Result | Decision at the frozen alpha |
|---|---|---|
| 1. The 10 members with the smallest discovery p that have confirmation trades, each in its best cell; Stouffer Z over the 6 with at least 10 trades in the cell | Z +0.39; p 0.35 (normal), 0.41 (400 placebo moves) | not confirmed (alpha 0.015) |
| 2. Continuity: Spearman correlation across 47 members of the discovery and confirmation Z (both sides, 20 sessions) | +0.011; permutation p 0.48 | not confirmed (alpha 0.015) |
| 3a. Pooled: purchases followed within 10 sessions by a 1.01/2.01 8-K | 4.11% against 3.56% on moved dates, Z 1.81; p 0.035 | not confirmed (alpha 0.0067) |
| 3b. Pooled: sales followed by such an 8-K | Z 0.55; p 0.29 | not confirmed |
| 3c. Pooled: committee jurisdiction, 20 sessions | score +0.060, Z 1.20; p 0.115 | not confirmed |

Per member in test 1 (discovery Z, confirmation Z): Manning market timing 3.72, -0.92; Keating hit rate of purchases 4.58, +0.81; Hern large trades 2.85, -1.57; Franklin 3.26, +0.12; Carol Miller sales at 5 sessions 2.71, +1.17; Doggett 2.42, +1.34; Mark Green, Dingell, Lee, Tuberville: fewer than 10 confirmation trades in the cell.

Power: had the six members kept their discovery effect, the expected Stouffer Z was 9.6, and 4.8 at half of it; the test would have passed with probability above 0.99 in both cases. The discovery effects did not carry forward at all, which is what selection from noise looks like. Test 2 has 47 members and detects a rank correlation of about 0.4 with 80% probability; a correlation below that is not excluded. Tests 3a and 3c point the same way in both periods (Z 2.0 then 1.8; 1.85 then 1.2) and fail the frozen alphas; there is no third period to test them on, so they stay hints. A later look at them is a new frozen round with this one counted.

### Controls

Documented cases, discovery set (member p; best cell): Kevin Hern 0.07, Mark Green 0.10, Tommy Tuberville 0.21, David Perdue 0.30, Kelly Loeffler 0.33 (her sales of January and February 2020: market timing at 20 sessions Z 1.2, at 60 sessions -0.2, the rebound is inside the window), Brian Mast 0.33, Josh Gottheimer 0.34, Dan Crenshaw 0.50 (purchases of March 2020: market timing Z 2.0), Pat Fallon 0.68, Tom Malinowski 0.74, Nancy Pelosi 0.76 (options alone Z -0.9), James Inhofe 0.92, Marjorie Taylor Greene 0.96. None is flagged and none is below 0.05: sensitivity 0 of 13. Not testable: Richard Burr and Dianne Feinstein have no rows in the database at all (a capture gap in the Senate data: 61 senators are present); Chris Collins (4 rows) and Tom Price (108 rows) are only in scanned filings, and Innate Immunotherapeutics has no price series; Steve Buyer left Congress in 2011, before the data starts.

Planted members (6 runs per level, 10 members per run in random-stock placebo data; an informed trade is a same-sector stock from the top decile of the next 20 sessions, median +17 pp against its sector):

| Share of the member's trades that are informed | Flagged at q 0.10 | By number of trades: 30-60 / 61-150 / 151-400 / over 400 |
|---|---|---|
| 10% | 10% | 0% / 6% / 11% / 30% |
| 20% | 57% | 7% / 38% / 82% / 100% |
| 40% | 100% | 100% in every group |

### Reading

The search finds no member whose record differs from noise, the best candidates did not repeat after 2022, and across members the timing of trades before 2023 says nothing about the timing after (correlation 0.01). A member who trades on information in two of five trades would have been found every time; one in five, more often than not if the member has over 150 trades. What this cannot exclude: a member with a handful of informed trades inside a small or uninformed record (10% of trades, or 20% of fewer than 60), trades that were never disclosed or are in the 25% of rows without ticker or price, market-wide timing on a single date (Loeffler's kind: one event is one observation), and members missing from the data (Burr, Feinstein). The hypothesis that an informed member trades on information continuously is the version this test has power against, and the data does not show it. Nothing is added to the member score or the stock signal.

## First-principles falsification suite (2026-11-29, snapshot `04477649`)

Pre-registered falsification tests on snapshot `04477649` to test whether alternative horizons, filtering, publication-day execution, portfolio aggregation, or Form 4 benchmarks produce replicable out-of-sample alpha. All four families resulted in **KILL**; nothing is added to `member_score` or `stock_signal`:

- **Test A (Discretionary trade-level model, `24,833` electronic+Senate longs, beta+sector-residualized, month-clustered SE, 2022+ OOS)**: **KILL**. `75.2%` of rows are managed churn (`trailing_yr >= 50` or `day_tickers >= 5`), but filtering to discretionary + `>= $50k`/`$100k` yields `-4.25%`/`-6.77%` at `+180d` in 2022+ (`-1.04%`/`-3.42%` full). `Fast (lag<=10d) + >=$50k` (`+5.56%` 2022+) had `+0.36% (t=+0.18)` pre-2022 and collapses under LOMO removing Mark Green (`+2.78%, t_net20=+1.04`) and Cleo Fields (`+1.14%, t_net20=+0.23`). Pre-2022 linear composite puts negative weight on `~managed_churn` and collapses under LOMO (`t_net20=+0.96`).
- **Test B (Publication-day tradable OHLCV/ADDV pop & Kyle's $\lambda$, 2021+ Yahoo OHLCV, date-clustered SE, net of 20 bps)**: **KILL**. Large `>= $100k` (`N=296`): `-1.8 bps` `d1O->d1C` (`t=-0.16`). Pelosi (`N=43` admitted / `57` incl. `[OP]`): headline close-to-close pop sits largely in the untradable overnight gap (`d0C->d1O` `+63 bps`); tradable `d1O->d1C` fails `t > 2.0` net of 20 bps (`+0.48` / `+1.40`). Fast+Large (`N=96`): `d1O->d1C` fails net of 20 bps (`t=+1.57` SPY / `+1.19` Sector); ex-Pelosi (`N=83`) is `+13.1 bps` net (`t=+0.57`). Kyle's $\lambda$ ($\hat{\sigma}\sqrt{\text{amt}/\text{ADDV}}$) has `R² < 0.004` with wrong-signed slope.
- **Calendar-time portfolio profit audit (`2015-02`–`2026-06`, 137 months, 20 bps RT / 5 bps ETF / 50 bps/yr borrow, NW lag-3 `t`)**: **KILL** across all three families in 2022+ OOS:
  - Net buyer–seller consensus (`W=30/60/90d`): all L-S lose `-2.7%` to `-14.1%`/yr net; best long cluster (`nB>=3 & nS=0, W=90d`) has `Net SR +0.71` vs SPY `+0.81` (`NWt +0.61`, `3.0` stocks/mo).
  - 11-SPDR sector-ETF rotation: flips negative in 2022+ (`-9.4%` to `-14.3%`/yr, `NWt -2.18` to `-3.37`).
  - Contrarian shorting of large discretionary buys / bottom-quartile performers: loses `-10.5%`/yr Pre-2022; lone positive 2022+ cell collapses to `NWt +0.37` vs Sector removing `TSLA` + `LBRDK`.
- **SEC Form 4 opportunistic corporate insiders (`2016q1`–`2026q1`, 41 SEC DERA bulk quarters, `331,827` events on `2,988` comparable snapshot tickers, monthly rebalance, 20 bps RT)**: **KILL**. In 2022+ OOS, All Opportunistic `>= $50k` returns `-8.35%`/yr vs SPY (`NWt -1.99`); C-suite/Officer `>= $50k` returns `-4.54%` (`NWt -0.77`); best cluster (`C_Cluster3_CorpOpp_NoSell`, `14.1` stocks/mo) returns `+4.97%` ExSPY (`NWt +0.46`) and collapses to `-0.05%` (`NWt 0.00`) removing top 2 stocks (`AMLX`, `MARA`); L-S loses `-1.34%` to `-1.85%`/yr full sample.

## Earlier results (previous design, 90 days, units per person, ticker and 90-day block)

- 2026-11-17, snapshot `9639346a`: persistence -0.025 pp/SD, SE 0.137, CI [-0.29, +0.24], 135 months; adding-up -0.10, CI [-0.75, +0.55]; split-half Pearson 0.07 (implied 0.26).
- 2026-11-08, snapshot `aa9996d8`: persistence -0.137, CI [-0.463, +0.190]; log excess without winsorising -0.114, CI [-0.889, +0.662]; committee-jurisdiction contrast +0.82 pp, CI [-0.43, +2.08]; old tool rule (at least 3 buyers in 28 days) +2.30 pp per 90 days (t 2.11) in the July version, +1.27 (t 0.65) in the August version. Both were removed on 2026-11-09.
