> **Historical / superseded handoff.** For current status, see [`worklog.csv`](../worklog.csv). Historical decisions and results below are preserved.

# Member score: handoff

Branch `member-score`, worktree `/home/ubuntu/worktrees/insider-member-score`. Snapshot dd4201cc (read-only).
Run: `cd /home/ubuntu/worktrees/insider-member-score && PYTHONPATH=$PWD/src /home/ubuntu/insider-trading/.venv/bin/python -m analyzer.cli <cmd> --data-dir /home/ubuntu/insider-trading/data`

## Commits (oldest first)
- 05ebda29 extract the single excess-return calculation from `compute_skill_table` (outputs byte-identical on 4 as-of dates)
- 9a7a9526 member score, Fama-MacBeth evaluation, CLI (round 1)
- cad17b92 scoped reads, Q1 persistence free of own known outcome (round 1)
- 82a5fb27 merge of `ticker-identity` (tip 0b530aa1) into `member-score`
- d9d7ae20 stock signal, transaction-date validity checks, pinned roster, review fixes; follower verdict removed
- (this file) docs/handoff-member-score.md

## Files
- `src/analyzer/excess_return.py`: `StartRule` (ON_OR_AFTER = Q1, AFTER = used by actors.py), `return_window`, `comparable_price_rows`, `endpoint_closes`, `excess_return`, `session_close`. The only return calculation.
- `src/analyzer/member_score.py`: pure model. `build_episodes`, `return_keys`, `add_returns` (Q1 only, plus `q1_entry_close`), `matured_units`, `winsor_limits`, `winsorise`, `estimate_hyperparameters`, `member_posteriors`, `month_model`, `score_trades(trades, as_of_dates)` (history = all trades, scores only the rows in `as_of_dates`), `score_as_of`, `episode_counts`, `active_purchases`, `stock_signal`. The module docstring states the stock model.
- `src/analyzer/member_score_eval.py`: `fama_macbeth(sample, x, standardise)`, `persistence_units`, `stock_months`, `newey_west_se`. No verdict.
- `src/analyzer/member_score_data.py`: I/O edge: `load_roster` (packaged, sha256-pinned), `load_priced_episodes` (decorated `canonical_decision("canonical_date")`), `latest_closes`.
- `src/analyzer/resources/bioguide_roster.json` (840 KB) + `.provenance.json` (source revision 577ca042..., roster sha256 9cfa520a..., sources list from roster-provenance.json). `pyproject.toml` package-data entry added.
- `src/analyzer/member_ranking/buyer_scoring.py`: `prepare_consensus_purchases(..., keep_excluded=True)` adds `_exclusion_reason`; `equity_rejection_reason` (new), `_ticker_resolution` (new). Default behaviour and column set are unchanged.
- `src/analyzer/cli.py`: `member-score`, `recommend`, `member-score-eval`. `--roster` is an override only; `--canonical-date` defaults to today at call time.
- `tests/test_member_score.py` (23 tests).

## Model as implemented
- Unit y = mean Q1 of a person's matured episodes in (person, ticker, calendar quarter of transaction). Episode matured at t: disclosure < t and Q1 exit < t.
- Q1 = excess return vs SPY (%), from the first session close on/after the transaction date to the last session close on/before transaction + 90 days. Same-generation comparable adjusted closes, exact sessions.
- y is winsorised at the 1st/99th percentile of units matured before t.
- y_ij ~ N(theta_i, s2), theta_i ~ N(mu, tau2). From persons with >= 2 units: s2 = pooled within variance; MSB = sum n_i (ybar_i - ybar)^2/(k-1); n0 = (N - sum n_i^2/N)/(k-1); tau2 = max(0, (MSB - s2)/n0); mu = precision-weighted mean of person means, w_i = 1/(tau2 + s2/n_i).
- Posterior per person (n_i >= 1): B = tau2/(tau2 + s2/n_i); m = mu + B(ybar - mu); v = 1/(1/tau2 + n_i/s2); p_informed = Phi(m/sqrt(v)). tau2 == 0: `between_member_variance_detected` False, m = mu, sd and p NaN.
- `score_trades`: mu, tau2, s2 and winsor limits re-estimated once per calendar month from units matured before the first day of the decision month; the person's posterior uses units matured before the decision date. Scored output carries `hyper_mu/tau2/sigma2`, `winsor_low/high`.
- Stock signal: alpha_k ~ N(mu, s2) prior; buying propensity log-linear in alpha; theta_i = E[alpha | i buys], so beta_i = (theta_i - a0)/s0^2; conditionally independent buyers give alpha_k | B_k ~ N(a0 + sum (theta_i - a0), s0^2); a0 := mu, s0^2 := sigma^2. With A = stocks x members 0/1: edge = A@(m - mu), edge_var = A@v, expected_excess = mu + edge, p_above_baseline = Phi(edge/sqrt(sigma^2 + edge_var)) (probability alpha_k > mu). Unscored members add 0. tau2 == 0: all edges 0 and `recommend` prints that instead of a ranking. Active purchase: disclosure <= as_of <= transaction + 90 days.
- Entry reference: mean over buyers of the buyer's mean `q1_entry_close`; latest close = last comparable close within 14 days up to as_of. Information only.

## Outputs (snapshot dd4201cc)
`member-score --as-of 2026-11-01` (48 s) header:
- roster revision 577ca04282d1, sha256 9cfa520ace1f (packaged)
- purchase rows 48,752: invalid dates 0, below PTR floor 88, no person id 2 (unmatched_name), eligible 29,288 -> 26,067 episodes
- not a usable equity purchase, by reason (19,374): no_ticker 13,346; unsupported_asset 3,702; rejected_ticker_origin 1,656; ticker_quarantined 327; option 158; malformed_ticker 130; non_equity_instrument 43; crypto_vehicle 9; non_equity_ticker 2; private_asset 1
- mu -0.181, tau 1.369, sigma 14.828 pp; 206 persons with >= 2 units (15,089 units); winsor [-39.61, 53.11]; 238 persons scored, 150 inactive (no purchase disclosed in 24 months)
- price attrition: not matured 146, no Q1 price 6,562 (missing 3,049, non-comparable 3,513), usable 19,359 -> 15,121 units; top-10 members hold 29.9% of units

`recommend --as-of 2026-11-01 --top 25` (52 s): 151 active purchases, 116 stocks. Output in `/tmp/member-score/rec.txt` on the remote (ephemeral). Top rows by edge (pp over mu, edge sd, p_above_mu, scored/unscored buyers, entry ref, current, ratio):
TSM 2.213 / 1.693 / 0.559 / 3/0 / 444.44 / 406.13 / 0.914 (Allen, Cisneros, Fields);
NFLX 1.633 / 1.455 / 0.544 / 2/0 / 77.27 / 62.08 / 0.803;
AMGN, FITB, RPM, AEP, GOOGL, T, IBP 1.480 / 1.083 / 0.540 (David J. Taylor alone);
AAPL 1.430; MSFT 1.339; SNOW 1.307; GOOG 1.260; AVGO 1.245; then single-buyer Cisneros stocks at 1.187. Rerun the command for the full table. Edges are small (p_above_mu 0.53 to 0.56): the evidence for any one stock is weak. MOG.A has no entry price.

`member-score-eval` (188 s). Measurements only, no verdict. Units are scored as of their first transaction date; outcome = winsorised unit Q1:

| check | slope | NW SE | t | months | n | 95% CI | MDE |
|---|---|---|---|---|---|---|---|
| 1(i) unit Q1 on z(posterior mean), pp/SD | -0.193 | 0.190 | -1.02 | 124 | 8,875 | [-0.565, 0.179] | 0.53 |
| 1(ii) unit Q1 on (m - mu), pp/pp | -2.017 | 1.192 | -1.69 | 124 | 8,875 | [-4.353, 0.319] | 3.34 |
| 2 stock Q1 on summed (m - mu), all stocks | -1.847 | 1.322 | -1.40 | 125 | 9,492 | [-4.438, 0.743] | 3.70 |
| 2 same, >= 2 distinct buyers | 0.954 | 2.153 | 0.44 | 72 | 1,455 | [-3.265, 5.173] | 6.03 |

Skipped months: 11 without score spread (tau2 = 0) in 1(i), 1(ii) and 2-all; 7 in 2->=2 buyers, which also drops 55 months with fewer than 10 stocks. The calibration slope 1 is outside the 95% interval for 1(i)/1(ii)/2-all, and nothing in these data is precise enough to confirm or reject slope 1 for the >= 2 buyer case (MDE 6).

## Tests
`pytest -q` (default selection): 1,845 passed, 13 skipped, 23 failed; all 23 failures in tests/test_audit_report.py (the known base failures), none elsewhere. The look-ahead test `test_monthly_model_is_estimated_at_month_start_not_from_the_whole_month` fails when `month_model(trades, month.start_time)` in `score_trades` is changed to `month.end_time` (checked by mutation).
`compute_skill_table` identity: `load_skill_table` at 2019-01-01, 2022-01-01, 2024-06-01, 2026-11-01 compared with `assert_frame_equal(check_exact=True)` before and after the refactor (round 1; the price-query extraction was re-checked the same way). Not re-run after the `buyer_scoring.py` edit of this round, but `tests/test_buyer_scoring.py` and the full selection pass.

## Review fixes status
C1 done (test + mutation check). C2 done (`score_as_of` raises ValueError; CLI prints `Error: cannot score as of ...`, exit 1; `--as-of 2012-01-01` checked and has a test). C3 done (exclusion reasons above). C4 done (attrition, top-10 concentration, `inactive` column). C5 done. C6 done (roster 840 KB, hash verified on load, revision printed; `--roster` override prints a "not pinned" label). C7 done (merge commit 82a5fb27, no rebase). C8 done (`_require_finite` in winsor_limits, estimate_hyperparameters, member_posteriors).
Not deleted: actors.py, setups.py, member_ranking, pipeline.py, backtest and their commands. `actors.py` now calls `excess_return.py`.

## Open issues / unverified
- Row set is today's canonical corpus (replay frame, `--canonical-date`). `canonical_as_of(d)` returns nothing before 2026 for this bulk-loaded corpus. Filings not in the canonical data are invisible.
- 25% of episodes have no Q1 price (3,049 missing, 3,513 non-comparable generation). Whether this attrition correlates with outcome is unmeasured.
- 40% of Congress purchase rows are not usable equity purchases; `no_ticker` (13,346) is the largest cause, and why the ticker is missing was not investigated.
- The stock-signal assumptions (independent buyers, rare purchases, linear tilt) are not tested beyond check 2. Buyers on one stock are often the same few members; herding is possible.
- Outcome definition (winsorised simple excess, 90 d) unchanged by instruction. Winsorising the unit outcomes in the validity checks uses the month's limits; unwinsorised outcomes were not compared.
- Unit scored at its first transaction date uses the unit's full-quarter mean Q1 as outcome; later episodes in the same unit start after that date.
- The entry/current ratio uses the served price generation only; a split or dividend between entry and now is handled by adjusted closes, not independently verified.
- A "member-score" run of the older (round 1) Q2 follower verdict was removed; its last figures (Q2 slope -0.267, SE 0.192, 126 months) are in the round-1 report, not reproducible from the current CLI.
- The roster copy was taken from `/home/ubuntu/worktrees/insider-ticker-identity/data/reviews/ticker-identity-20261106/artifacts/` (read-only copy; its provenance says Wikidata aliases are included).
