# PTR Alpha

PTR Alpha ingests **public congressional financial disclosures**, resolves transactions to members and tickers, joins market prices, and estimates member purchase performance. `recommend` defaults to summing posterior member edges and also exposes two positive-only legacy ranking rules. These are research signals, not claims that any member used inside information or that a recommendation will be profitable.

## What the project is for

At public time `t`, a congressional trade may already be days or weeks old:

```text
private transaction date ---- filing delay ----> public disclosure date t
                                             decision information starts here
```

PTR Alpha asks two separate questions:

1. **Does a member's own past purchase outcome carry forward?** Q1 measures excess return from the transaction date. The member score is a walk-forward posterior over those outcomes.
2. **What might a follower have earned after disclosure?** Q2 starts after the filing becomes public. It is a separate public-time outcome, not the member's informedness score or a verified portfolio profit.

The stock signal combines member scores for purchases active at a public decision date. The system must never backdate information: each score may use only disclosures and outcome windows that had matured before the scored decision time.

## Project parts

| Part | Purpose |
| --- | --- |
| `src/analyzer/download.py` | House metadata/PDF acquisition and parse orchestration |
| `src/analyzer/senate_efd.py` | Official Senate eFD ingestion |
| `src/analyzer/parsing/cascade.py`, `src/analyzer/parsing/` | Deterministic PDF/table/OCR extraction |
| `src/analyzer/persistence/` | DuckDB database facade and repositories for canonical views, generations, provenance, prices, and parse reports |
| `src/analyzer/member_score.py`, `src/analyzer/member_score_eval.py` | Bayesian member posterior, summed stock signal, and walk-forward validity measurements |
| `src/analyzer/member_ranking/buyer_scoring.py` | Public-equity filtering and the retained distinct-buyer analysis path |
| `src/analyzer/setups.py`, `actors.py`, `positions.py` | Separate actor-weighted setup ranking with holdings, event, and price gates |
| `src/analyzer/decision_snapshot.py` | Content-addressed decision receipts and append-only publication ledger |
| `src/analyzer/member_ranking/` | Retained descriptive member rankings and historical diagnostic scorers |
| `src/analyzer/signals/` | Historical forward-return label construction and signal reports |
| `src/analyzer/backtest/` | Point-in-time recommendation replay and fixed-horizon evaluation |
| `src/analyzer/portfolio/` | `equal_slot.py`: integer-share, exact-session CLI evaluation; `simulation.py`: independent fractional weighted-target Kelly research (not deployment policy) |
| `src/analyzer/capitol_trades.py` | Capitol Trades reconciliation input; not an official canonical source |
| `scripts/` | Audits, reparsing, OCR, staging, reconciliation, refresh, and operational tools |
| `tests/` | Unit, integration, parser, database, replay, and CLI checks |
| `docs/` | Architecture, scoring, parsing, and operational documentation |

## Data model

The canonical DuckDB contains several kinds of data:

| Data | Examples |
| --- | --- |
| Filing metadata | document ID, archive year, member name, filing date/type |
| Raw-source identity | chamber, source, source record/row IDs, ingestion generation, artifact SHA-256 |
| Transactions | member, ticker, private transaction date, public disclosure/availability dates, purchase/sale, owner, disclosed amount interval/midpoint, instrument type, option fields, raw asset text |
| House generation state | metadata generations, PDF artifacts, quarantine records, parse completion state |
| Parser telemetry | parser version, attempted engines, raw extracted row count, persisted row count, errors |
| Senate source reports | parsed/paper-only/unavailable/failed reports and row accounting |
| Market data | daily adjusted close by ticker/date |
| Derived research data | forward returns, SPY alpha, member rankings, backtests, portfolio results, validation artifacts |
| OCR cache | optional validated Gemini OCR responses for unresolved House PDFs |

`canonical_transactions` exposes accepted rows from the active House generation plus canonical non-House sources. Normal reads exclude rows whose transaction date is after their disclosure date because those are usually OCR/date-order errors.

Capitol Trades is useful for **reconciliation**, but `fetch-capitol` does not write canonical transactions. Official House and Senate sources remain authoritative and are stored together in the selected canonical DuckDB; `source` and `chamber` keep their refresh boundaries separate. Read-only analysis does not union sibling legacy databases automatically, so an older `data/senate/congress.duckdb` must be refreshed/ingested into the selected `--data-dir` before that selected database can be treated as unified.

## Member score and stock recommendation

`member-score` estimates a member's edge from **Q1**, the excess return of that member's own purchases, measured from the first market-session close on or after the transaction date through the last close on or before transaction date + 90 calendar days. Stock and SPY use the same dates and adjusted closes.

The model partially pools each member's matured Q1 observations under a normal-normal prior. A unit is a member/ticker/calendar-quarter group; its episodes must have been disclosed and their Q1 outcome windows must have closed before the score date. The member's posterior mean is shrunk toward the population mean `mu` according to the amount of history. This is a statistical estimate, not a causal finding that the member trades on inside information.

For `recommend --as-of t --rule summed-edge`, a purchase is active when it was disclosed by `t` and `t` is no later than 90 days after its transaction date. This is the default rule. The stock edge is

```text
edge = A (m - mu)
```

where `A` marks active member-stock purchases and `m` is the member posterior mean. The summed-edge rule ranks by this edge and reports uncertainty plus entry/current price references. The price references are informational; the entry-price rule is undecided. The signal assumes conditionally independent buyers, rare purchases, and a linear propensity model; herding can cause it to overcount.

`recommend` also accepts `--rule oldtool-july` and `--rule oldtool-august`. Each reconstructs its corresponding historical member-track-record ranking with at least three distinct buyers in a 28-day public-disclosure window, positive scores only, and a top-20 cap. The two variants retain their different training windows. The port uses Bioguide identity and current purchase eligibility; its output prints those adaptations and the legacy label convention. The July port applies a positive-only filter even though that filter was absent from its original version.

Legacy ranking labels start at the first close **on or after disclosure**. That is neither Q1 (the member's own purchase, starting on or after transaction date) nor Q2 (a hypothetical follower, starting strictly after disclosure). The legacy buyer-history average is not a summed posterior edge or a profit forecast.

All three recommendation rules display committee jurisdiction for their already-selected buyers. `within` means at least one buyer has a supported match; `outside` requires every buyer to be known outside the frozen crosswalk; otherwise the flag is `unknown`. Repeated purchases do not multiply buyer counts. The flag does not change rankings. Classification uses exact SIC-4 study ranges and transaction-quarter committee assignments; SIC is current, not point-in-time, and missing or ambiguous inputs remain unknown.

### Retained legacy analysis

`analyze --mode ranks` and `analyze --mode tickers` remain available as separate legacy analyses; neither is an alias for `member-score` or `recommend`. The July and August old-list rules are now separately selectable through `recommend --rule`; their historical variants remain distinct.

The 2026-11-06 reconstruction reported positive 90-day SPY-relative point estimates for both old-list variants: **August +1.27 percentage points** and **July +2.30 percentage points**. These historical point estimates do not establish a repeatable edge or verified follower profitability; the reconstruction used a later data vintage, had missing prices, and evaluated multiple specifications. This is not a verdict on the member-informedness hypothesis.

## Return math and first-principles boundary

The model keeps two questions separate:

```text
Q1, member's own purchase:
  entry = first expected NYSE session close on or after transaction date
  exit  = expected NYSE session close on or before transaction date + 90 days

Q2, hypothetical public-time follower outcome:
  entry = first expected NYSE session close after disclosure date
  exit  = expected NYSE session close on or before disclosure date + 90 days

excess return = (stock_exit / stock_entry - 1)
              - (SPY_exit / SPY_entry - 1)  # same endpoints
```

Q1 is used to estimate and test member informedness. Q2 is a separate measure of what a follower might have experienced after public disclosure; it is not used by the current member score or `member-score-eval`, and it is not a complete realized-portfolio return. A price label is complete only when both stock and SPY have the required endpoints. Missing or immature windows stay missing rather than becoming zero or shortened returns.

An explicitly evidenced terminal event may use the security's actual final trading session, with SPY on that same session. Such an outcome is usable only after both its exit and the evidence's public availability date; stale price tails alone are not terminal evidence. This path is programmatic only until a caller supplies that evidence.

The existing `backtest` command is a separate public-time evaluation of the retained consensus recommendation path. It enters on the next NYSE session and evaluates the requested `--horizon`; do not interpret it as a test of the member-score model.

### What is mathematically solid

- Q2 and public-time backtests start no earlier than public disclosure;
- next-session entry avoids same-day hindsight execution for public-time returns;
- stock and SPY use the same executable endpoints;
- incomplete forward windows remain censored/missing;
- member scores use only units disclosed and matured before the scored date;
- the score evaluation measures whether member history predicts later Q1 purchases; it does not produce an automatic hypothesis verdict.

### What remains heuristic research

- the normal-normal member hierarchy, winsorisation, and stock-signal assumptions;
- portfolio rebalance cadence, holding period, maximum position count, and any explicitly declared slippage assumption;
- validation sensitivity results and the legacy July/August rule variants, which use different training windows and legacy disclosure-start labels.

These are modeling assumptions and research choices, not laws of the data-generating process.

## Parsing: cheap vs expensive

### Cheap parsing

Text-layer extraction is relatively cheap and deterministic:

1. pdfplumber
2. Camelot lattice
3. Camelot stream
4. `pdftotext`

All text engines are compared. `pdftotext` and Docling aggregate transactions from **all** returned tables instead of stopping at the first non-empty table. Parser debug logs include per-engine row count, quality, and elapsed time.

When pdfplumber and pdftotext agree by multiset containment, the more complete trusted result can return without OCR.

### Scanned filings

Scanned House filings are images and may require a vision model. Transcription is started explicitly; there is no scheduled transcription job. A remaining scanned filing is read once by one Luna reader, and its rows go through the same row-level validators as other transcriptions.

Local OCR and optional Gemini recovery are available for bounded parsing work. See [`docs/house-data-parsing.md`](docs/house-data-parsing.md) for the current parser flow and [`docs/house-ingestion-error-catalog.md`](docs/house-ingestion-error-catalog.md) for known ingestion limitations.

## CLI

Use a provisioned Python interpreter with this project's dependencies installed.
For this checkout, the verification interpreter is
`/home/ubuntu/insider-trading/.venv/bin/python`; the `ptr-alpha` examples below
assume that environment's command is on `PATH`. A system `python3` may not have
the project dependencies. Set up missing dependencies through the project's
normal environment setup rather than bypassing OS-managed Python protections.

Common commands:

| Command | Purpose |
| --- | --- |
| `ptr-alpha fetch --year 2026` | Acquire/reconcile official House archive PDFs |
| `ptr-alpha parse --year 2026` | Parse cached House PDFs into a generation |
| `ptr-alpha parse --year 2026 --gemini-ocr` | Add optional Gemini recovery for unresolved PDFs |
| `ptr-alpha refresh --year 2026` | Official House fetch + parse refresh |
| `ptr-alpha fill-tickers --model-dir MODEL --reference-snapshot SNAPSHOT --manifest NEW.json --data-dir data` | Apply missing ticker fills from the accepted frozen v2 resolver and publish one snapshot; writes a new source-bound manifest |
| `ptr-alpha fetch-senate-efd ...` | Fetch official Senate eFD records |
| `ptr-alpha fetch-capitol --all --output capitol.json --generation run-id` | Write Capitol Trades reconciliation artifact only |
| `ptr-alpha member-score --as-of 2026-11-01` | Estimate members' Q1 purchase-return posteriors |
| `ptr-alpha recommend --as-of 2026-11-01 --rule summed-edge --top 25` | Default: rank active stocks by summed member posterior edge |
| `ptr-alpha recommend --as-of 2026-11-01 --rule oldtool-july` | Positive-only reconstruction of the July old-tool rule; legacy top 20 cap |
| `ptr-alpha recommend --as-of 2026-11-01 --rule oldtool-august` | Positive-only reconstruction of the August old-tool rule; legacy top 20 cap |
| `ptr-alpha member-score-eval` | Measure member persistence, calibration, and stock adding-up; reports measurements, not a verdict |
| `ptr-alpha jurisdiction-eval --data-dir SNAPSHOT_DATA --output NEW.json` | Run the single fixed signed purchase/sale contrast on frozen inputs and write a new result; read the preregistration first |
| `ptr-alpha follow-member --member "Nancy Pelosi" --as-of 2026-11-01` | Reconstruct open positions and compare cost basis with current prices |
| `ptr-alpha analyze --year 2026 --mode tickers` | Retained distinct-buyer ticker analysis; not the Bayesian `recommend` signal |
| `ptr-alpha setups --as-of 2026-10-23` | Separate weighted setups; records a decision receipt by default |
| `ptr-alpha analyze --year 2026 --ticker SPCX` | Analyze one ticker with the retained analysis path |
| `ptr-alpha analyze --year 2025 --mode ranks` | Retained descriptive member rankings |
| `ptr-alpha analyze --year 2025 --mode signals` | Historical purchase outcomes ranked by endpoint SPY alpha |
| `ptr-alpha backtest --start 2024-01-01 --end 2025-12-31` | Fixed-horizon public-time replay |
| `ptr-alpha portfolio --start 2024-01-01 --end 2025-12-31` | Shared-cash equal-slot portfolio simulation; optional slippage is declared in basis points |
| `ptr-alpha snapshot` | Explicitly write a reproducible price snapshot |

`member-score`, `recommend`, `member-score-eval`, `jurisdiction-eval`, `follow-member`, `analyze`, `backtest`, `portfolio`, and `snapshot` read a pinned published
database version when publication is configured, not the writer's working file.
An active owner without a published snapshot is an error, not permission to
read the working database. Unowned standalone databases without publication
remain readable. Fetch/parse/refresh/fill-tickers are mutating paths; `fill-tickers` applies its new manifest and publishes one snapshot. `jurisdiction-eval` writes its explicitly requested result file, not the database.

The database is single-owner, not a collection of independent writer services.
Writable `Database` instances acquire ownership before connecting. Raw repair
and promotion tools acquire the same maintenance lease, including filesystem
replacement. If an owner is running, request an explicit maintenance handoff:
let that owner finish and release ownership before running the repair, then
resume the coordinator and publish a fresh snapshot. Do not bypass the lease
or infer permission from a process-name scan. Maintenance edits to a working
database do not by themselves replace an already published read version.

Price certification and rebaseline reporting use a pinned published snapshot.
Their `--apply` mode instead acquires the maintenance lease, then computes,
validates, and applies its plan using one working-database connection. A plan
computed from an older published version is never reused for mutation. If
ownership is busy, request a handoff; do not retry against a snapshot as a
write substitute.

`scripts/ocr_parallel.py` delegates to `analyzer.ocr.coordinator.run_pipeline`;
it no longer starts a competing database writer. Its supported arguments are
`--data-dir`, `--years`, and `--workers` (Gemini slots). Unsupported legacy
arguments fail rather than silently broadening work or forcing partial results.

`setups` also reads the canonical database without changing it, but publishes
receipts under `data/recommendations/` unless `--no-receipt` is specified.
Its weighted `score` is not the consensus `signal_score` or a return forecast.
Its `has_fresh_evidence` flag means accepted evidence within **90 calendar
days**, not the consensus window of 28 days; use `min_disclosure_lag_days`
for a different reporting window. These output filters do not recompute the
score using only evidence inside that window.

## Data quality and validation status

Price coverage is partial. The 2026-11-06 price-coverage assessment reported endpoint prices for 22,870 of 26,067 score episodes (**87.74%**) on a database copy; the 90% target was not met, and independent total-return validation remained incomplete. On a separate ticker-fill copy, person ID, resolved ticker, and price were all available for 57.10% of purchase rows. These are scoped measurements, not a claim that every canonical transaction is scoreable.

The committee-jurisdiction study reported an adjusted Q1 difference of +0.54 percentage points (SE 0.45, t=1.20) for authority-related purchases; a raw sales specification was +1.59 points (SE 0.59, t=2.68). It examined 19 specifications, used current issuer SIC rather than SIC at the trade date, and covered about 82% of episodes. These are exploratory estimates, not an established effect or a verdict on the informedness hypothesis. The offline recommendation flag preserves those study ranges, not a complete legal assessment of committee authority. Four ambiguous source quarters and missing assignments/SIC remain unknown.

The combined signed purchase/sale test is fixed in [`docs/jurisdiction-test.md`](docs/jurisdiction-test.md). Its single registered contrast is complete on the frozen post-repair snapshot. The 2026-11-07 report records all five fixed results:

| Fixed result | Estimate (SE) | 95% interval | Units |
| --- | ---: | --- | --- |
| Signed jurisdiction contrast, pp/90 days | +0.823 (0.640) | [-0.430, +2.077] | 7,000 episodes; 177 members; 128 months |
| Member persistence, pp/score SD | -0.190 (0.177) | [-0.537, +0.157] | 13,106 units; 123 months |
| Member calibration, pp/pp | -6.785 (5.959) | [-18.464, +4.894] | 13,106 units; 123 months |
| Stock adding-up, all stocks, pp/pp | -5.738 (4.953) | [-15.446, +3.969] | 14,037 units; 123 months |
| Stock adding-up, at least two buyers, pp/pp | -2.312 (2.423) | [-7.061, +2.436] | 2,567 units; 94 months |

The jurisdiction MDE is 1.791 pp, above the registered +1.00 pp threshold; its interval includes both zero and that threshold. Uncertainty is conditional on member/month clustering, not issuer- or overlapping-window-robust. All five are historical re-estimations, not fresh-holdout confirmation, and none gives a hypothesis verdict. The core diagnostics completed on computational start 2 and were not rerun after the later allocation-only memory fix; the jurisdiction contrast completed on start 4 after three unsuccessful empty attempts. All six starts are retained in the [run report](file:///home/ubuntu/worktrees/insider-postrepair-evaluation/data/reviews/postrepair-evaluation-20261107/report.md). The frozen statistical protocol remains identified by commit `d80c1f4805240b21e2f002be9550ec6688c2e9ec` and SHA-256 `108fcbeca3067c4eb54a4726f62ec953718eb69000eb8a2e6870146effff69b4`.

The old-list reconstruction reported August and July 90-day SPY-relative point estimates above, but does not establish actual follower profitability. `member-score-eval` separately reports Q1 member persistence/calibration and stock adding-up with uncertainty. None of these reports is an automatic hypothesis verdict.

## Documentation

- [`docs/core-algorithm.md`](docs/core-algorithm.md): member posterior, stock signal, and walk-forward validity checks.
- [`docs/house-data-parsing.md`](docs/house-data-parsing.md): current House parser and persistence behavior.
- [`docs/house-ingestion-error-catalog.md`](docs/house-ingestion-error-catalog.md): current ingestion risk register.
- [`docs/adr/001-refactoring.md`](docs/adr/001-refactoring.md): historical refactoring decision record.

## Tests

```bash
PYTHON="${PYTHON:-/home/ubuntu/insider-trading/.venv/bin/python}"
default_status=0; slow_status=0
PYTHONPATH=$PWD/src "$PYTHON" -m pytest -q || default_status=$?
PYTHONPATH=$PWD/src "$PYTHON" -m pytest -q -m slow || slow_status=$?
test "$default_status" -eq 0 && test "$slow_status" -eq 0
```
