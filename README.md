# PTR Alpha

PTR Alpha ingests **public congressional financial disclosures**, resolves transactions to members and tickers, joins market prices, and estimates member purchase performance. `recommend` has one stock-edge ranking; when tau² is zero or posterior estimation fails, it prints a warning, sets every edge to zero, and orders by buyer count rather than withholding the list. With no active buyers, it reports an empty list. These are research signals, not claims that any member used inside information or that a recommendation will be profitable.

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
| `src/analyzer/parsing/cascade.py`, `src/analyzer/parsing/` | Deterministic PDF/table text extraction |
| `src/analyzer/persistence/` | `database.py` (connection, bounded writer lock, snapshot publishing, in-place House carry-forward rebinding), `ownership.py` (exclusive `flock` lease and read snapshot resolution), `schema.py` (tables and migrations), `canonical_view.py` (the as-of canonical view), and one repository per table family |
| `src/analyzer/price_source.py`, `persistence/price_repository.py` | Price fetch, the generation store (the only price store), `2e-2` cross-fetch path check, `UNKNOWN` promotion on valid fetch, merge, and automatic pruning of unserved generations |
| `src/analyzer/excess_return.py` | The one return calculation (Q1, Q2) |
| `src/analyzer/member_score.py`, `src/analyzer/member_score_eval.py` | Bayesian member posterior, summed stock signal, and walk-forward validity measurements |
| `src/analyzer/trade_eligibility.py` | Which rows are usable equity or option trades, with the exclusion reason |
| `src/analyzer/ocr/` | Scanned-filing lane: coordinator, Z.AI client (`glm.py`), explicit re-read (`reread.py`), row validation and admission |
| `src/analyzer/freshness.py` | End-product freshness and candidate-window coverage metrics (`health`, `scripts/doctor.py`) |
| `scripts/` | On-demand price refresh/compaction/certification, `doctor.py`, Senate sweep, reread runner, and resource builders |
| `tests/` | Unit, integration, parser, database, and CLI checks |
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
| Vision-lane readings | stored model transcriptions of scanned House PDFs, row admission outcomes |

`canonical_transactions` exposes accepted rows from the active House generation plus canonical non-House sources. Normal reads exclude rows whose transaction date is after their disclosure date because those are usually OCR/date-order errors.

Official House and Senate sources remain authoritative and are stored together in the selected canonical DuckDB; `source` and `chamber` keep their refresh boundaries separate. Read-only analysis does not union sibling legacy databases automatically, so an older `data/senate/congress.duckdb` must be refreshed/ingested into the selected `--data-dir` before that selected database can be treated as unified.

## Member score and stock recommendation

`member-score` estimates a member's edge from **Q1**, the excess return of that member's own purchases over a benchmark, measured from the first market-session close on or after the transaction date through the last close on or before transaction date + 180 calendar days (`--horizon`). Stock and benchmark use the same dates and adjusted closes.

`--benchmark` (the same option on `member-score`, `member-score-eval` and `recommend`) chooses the benchmark: `sector` (default) is the Select Sector SPDR ETF of the stock's SIC industry on the transaction date, and SPY for a stock without one (8% of episodes; the count is printed); `spy` measures everything against SPY. The default is `sector` because against SPY about half of the measured persistence of the score is sector exposure (numbers in [`docs/core-algorithm.md`](docs/core-algorithm.md)). A stock whose price series ends inside the window (acquired, renamed, failed) is closed at its last close instead of being dropped.

`--sources` (same three commands) selects the filings: `all` (default: electronic House, scanned House, and Senate), `electronic` (electronic House + Senate only), or `scanned` (scanned House only).

The model is a two-level normal model on member-months (the mean Q1 of the tickers a member bought in one calendar month), fitted by empirical Bayes; episodes count only when disclosed and matured before the score date. The member's posterior mean is shrunk toward the population mean `mu` according to the number of months traded. This is a statistical estimate, not a causal finding that the member trades on inside information.

`member-score` prints the main data-quality number in its header: the share of purchase rows that have a person id, a resolved ticker and a price series (the ticker's served closes span the transaction date), in total and split into electronic and scanned filings.

For `recommend --as-of t`, a purchase (or sale) is active when it was disclosed by `t` and `t` is no later than 90 days after its **disclosure** date. The stock edge is

```text
edge = A_buy (m - mu) - A_put (m - mu) - A_sell max(m - mu, 0)
```

where `A_buy`, `A_put` and `A_sell` mark active member-stock purchases, put purchases and sales, and `m` is the member posterior mean (only an above-average seller counts against a stock). `recommend` ranks by this edge and prints `expected_excess` (`mu + edge`), `edge_sd`, `p_above_mu`, and entry/current prices. The entry rule is decided: `below_entry` is true when the current close is at or below the members' mean entry close. When tau^2 is 0 or no score can be estimated, `recommend` prints a warning, every edge is 0 and stocks are ordered by their number of buyers; the list is never withheld. `recommend` is strictly read-only on the database and writes no output files. The signal assumes conditionally independent buyers and a log-linear propensity model; herding can cause it to overcount.

## Return math and first-principles boundary

The model keeps two questions separate:

```text
Q1, member's own purchase:
  entry = first expected NYSE session close on or after transaction date
  exit  = expected NYSE session close on or before transaction date + 180 days

Q2, hypothetical public-time follower outcome:
  entry = first expected NYSE session close after disclosure date
  exit  = expected NYSE session close on or before disclosure date + 180 days

excess return = (stock_exit / stock_entry - 1)
              - (benchmark_exit / benchmark_entry - 1)  # same endpoints; sector ETF or SPY
```

Q1 is used to estimate and test member informedness. Q2 is a separate measure of what a follower might have experienced after public disclosure; `member-score-eval` reports it (check 2), the member score does not use it, and it is not a complete realized-portfolio return. A price label is complete only when both stock and benchmark have the required endpoints. An immature window stays missing. A window in which the stock's series ends is closed at the stock's last close for stock and benchmark alike (terminal exit); any other missing endpoint stays missing rather than becoming zero.

### What is mathematically solid

- Q2 starts no earlier than public disclosure;
- next-session entry avoids same-day hindsight execution for public-time returns;
- stock and benchmark use the same executable endpoints;
- incomplete forward windows remain censored/missing;
- member scores use only units disclosed and matured before the scored date;
- the score evaluation measures whether member history predicts later Q1 purchases; it does not produce an automatic hypothesis verdict.

### What remains heuristic research

- the normal-normal member hierarchy, winsorisation, and stock-signal assumptions;
- validation sensitivity results.

These are modeling assumptions and research choices, not laws of the data-generating process.

## Parsing: cheap vs expensive

### Cheap parsing

Text-layer extraction is relatively cheap and deterministic:

1. pdfplumber
2. Camelot lattice
3. Camelot stream
4. `pdftotext`

All four text engines are compared, and each aggregates transactions from **all** returned tables. Parser debug logs include per-engine row count, quality, and elapsed time.

When pdfplumber and `pdftotext` candidates nest by identity, the cascade requires page-text coverage and candidate-row checks before trusting the more complete result. Unproven coverage raises `ParserCascadeError`; the local parser does not fall back to image OCR.

### Scanned filings

Scanned House filings are images and use the explicitly enabled Z.AI vision lane (`glm` in code); there is no scheduled transcription job, and its provider worker count defaults to zero. Start it with `pipeline --glm-workers N`. Transcribed rows go through the same row-level validators as other filings.

The local deterministic cascade does not perform image OCR. See [`docs/house-data-parsing.md`](docs/house-data-parsing.md) for the current parser flow and [`docs/house-ingestion-error-catalog.md`](docs/house-ingestion-error-catalog.md) for known ingestion limitations.

## CLI

Run the CLI directly with system `python3` from the repository root (`PYTHONPATH=$PWD/src`):

Common commands:

| Command | Purpose |
| --- | --- |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli fetch --year 2026` | Acquire/reconcile official House archive PDFs |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli parse --year 2026` | Parse cached House PDFs into a generation |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli parse --year 2026 --glm-workers 1` | The same with one billable Z.AI vision lane slot for filings the parser cannot read |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli refresh --year 2026` | Official House fetch + deterministic parse (calls no vision model) |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli fill-tickers --manifest NEW.json [--sec-file FILE] [--data-dir data] [--dry-run]` | Fill missing canonical tickers by name against the current snapshot and SEC file; writes a new source-bound manifest and publishes one snapshot when a fill was applied (none when nothing changed) |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli fetch-senate-efd --start YYYY-MM-DD` | Fetch official Senate eFD records (optional `SENATE_EFD_PROXY` env var) |
| `PYTHONPATH=$PWD/src python3 scripts/refresh_prices.py --source-db data/congress.duckdb --db /tmp/prices.duckdb --force --merge-into data/congress.duckdb` | Refresh Yahoo adjusted closes and merge them into canonical |
| `PYTHONPATH=$PWD/src python3 scripts/doctor.py` | On-demand database health check (`prices.freshness`, `house.ingestion.freshness`, `prices.comparable`) |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli member-score --as-of 2026-11-01 [--sources S] [--benchmark B] [--horizon D]` | Estimate members' Q1 purchase-return posteriors; prints the data-quality share of usable purchase rows |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli recommend --as-of 2026-11-01 --top 25 [--sources S] [--benchmark B] [--horizon D]` | Rank active stocks by summed member posterior edge (read-only; prints `expected_excess` alongside `edge`) |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli member-score-eval [--sources S] [--benchmark B] [--horizon D]` | Measure member persistence, follower capture, calibration and stock adding-up (matching `recommend`, including active sales and per-stock buyer deduplication); reports measurements, not a verdict |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli pipeline --status [--year Y]` | Published document status; under `--year` every count covers the named years |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli pipeline --year 2026` | Run the durable document coordinator (Z.AI vision lane for scanned filings), or inspect its status |
| `PYTHONPATH=$PWD/src python3 -m analyzer.cli health` | Candidate-window coverage and end-product freshness |

`member-score`, `recommend`, `member-score-eval` and `health` read a pinned published
database version when publication is configured, not the writer's working file.
An active owner without a published snapshot is an error, not permission to
read the working database. Unowned standalone databases without publication
remain readable. Fetch/parse/refresh/fill-tickers are mutating paths; `fill-tickers` applies its new manifest and publishes one snapshot when at least one fill was applied.

The database is single-owner, not a collection of independent writer services.
Writable `Database` instances acquire ownership (`database_owner`) with a bounded
wait (`wait_seconds`, default 30s; 60s for `merge_price_database`) before
connecting. Raw repair and promotion tools acquire the same exclusive `flock`
lease. One writer at a time: if the lock remains busy past the timeout, wait and
retry, then publish a fresh snapshot. Never bypass the lease, remove the lock
file, or use `pgrep` to infer permission. Maintenance edits to a working database
do not by themselves replace an already published read version.

`scripts/certify_price_generations.py` dry-runs on a pinned published snapshot.
Its `--apply` mode instead acquires the writer lease, makes a reflink copy of
the database under `data/backups/`, then computes, validates, and applies its plan
using one working-database connection. A plan computed from an older published
version is never reused for mutation.

## Data quality and validation status

Current numbers and the latest validity measurements are in [`docs/core-algorithm.md`](docs/core-algorithm.md#results). Measurements are reported next to the ranking; they do not decide whether `recommend` prints one.

## Documentation

- [`docs/core-algorithm.md`](docs/core-algorithm.md): member posterior, stock signal, and walk-forward validity checks.
- [`docs/house-data-parsing.md`](docs/house-data-parsing.md): current House parser and persistence behavior.
- [`docs/house-ingestion-error-catalog.md`](docs/house-ingestion-error-catalog.md): current ingestion risk register.
- [`docs/option-scoring-spec.md`](docs/option-scoring-spec.md): option classification and delta-one scoring specification.

## Tests

```bash
default_status=0; slow_status=0
PYTHONPATH=$PWD/src python3 -m pytest -q || default_status=$?
PYTHONPATH=$PWD/src python3 -m pytest -q -m slow || slow_status=$?
test "$default_status" -eq 0 && test "$slow_status" -eq 0
```
