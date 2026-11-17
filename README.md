# PTR Alpha

PTR Alpha ingests **public congressional financial disclosures**, resolves transactions to members and tickers, joins market prices, and estimates member purchase performance. `recommend` has one stock-edge ranking; when tau² is zero or posterior estimation fails, it prints the reason and uses the raw fallback with the seller floor rather than withholding the list. With no matured units, it reports an empty list. These are research signals, not claims that any member used inside information or that a recommendation will be profitable.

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
| `src/analyzer/persistence/` | `database.py` (connection, writer lock, snapshot publishing), `schema.py` (tables and migrations), `canonical_view.py` (the as-of canonical view), and one repository per table family |
| `src/analyzer/price_source.py`, `persistence/price_repository.py` | Price fetch, the generation store (the only price store), the one scale-agreement check and merge |
| `src/analyzer/excess_return.py` | The one return calculation (Q1, Q2) |
| `src/analyzer/member_score.py`, `src/analyzer/member_score_eval.py` | Bayesian member posterior, summed stock signal, and walk-forward validity measurements |
| `src/analyzer/trade_eligibility.py` | Which rows are usable equity purchases or sales, with the exclusion reason |
| `src/analyzer/ocr/` | Scanned-filing lane: coordinator, Z.AI client (`glm.py`), row validation and admission |
| `src/analyzer/freshness.py` | End-product freshness and candidate-window coverage metrics (`health`, `scripts/doctor.py`) |
| `scripts/` | Price refresh and certification, doctor, rebuild and audit tools |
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
| OCR cache | optional validated Gemini OCR responses for unresolved House PDFs |

`canonical_transactions` exposes accepted rows from the active House generation plus canonical non-House sources. Normal reads exclude rows whose transaction date is after their disclosure date because those are usually OCR/date-order errors.

Official House and Senate sources remain authoritative and are stored together in the selected canonical DuckDB; `source` and `chamber` keep their refresh boundaries separate. Read-only analysis does not union sibling legacy databases automatically, so an older `data/senate/congress.duckdb` must be refreshed/ingested into the selected `--data-dir` before that selected database can be treated as unified.

## Member score and stock recommendation

`member-score` estimates a member's edge from **Q1**, the excess return of that member's own purchases, measured from the first market-session close on or after the transaction date through the last close on or before transaction date + 90 calendar days. Stock and SPY use the same dates and adjusted closes.

The model partially pools each member's matured Q1 observations under a normal-normal prior. A unit is a 90-day block: for one member and ticker, a block starts at the first purchase and absorbs later purchases less than 90 days after it, so units never share Q1 days. Its episodes must have been disclosed and their Q1 outcome windows must have closed before the score date. The member's posterior mean is shrunk toward the population mean `mu` according to the amount of history. This is a statistical estimate, not a causal finding that the member trades on inside information.

For `recommend --as-of t`, a purchase (or sale) is active when it was disclosed by `t` and `t` is no later than 90 days after its **disclosure** date. The stock edge is

```text
edge = A_buy (m - mu) - A_sell max(m - mu, 0)
```

where `A_buy` and `A_sell` mark active member-stock purchases and sales, and `m` is the member posterior mean (only an above-average seller counts against a stock). `recommend` ranks by this edge and reports uncertainty and entry/current prices. The entry rule is decided: `below_entry` is true when the current close is at or below the members' mean entry close. When tau^2 is 0 or posterior estimation fails but matured units exist, `recommend` prints a warning and ranks by its raw edge: buyers' unit-weighted mean excess over `mu`, with the seller floor applied. With no matured units, it reports an empty list. The signal assumes conditionally independent buyers, rare purchases, and a linear propensity model; herding can cause it to overcount.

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

### What is mathematically solid

- Q2 starts no earlier than public disclosure;
- next-session entry avoids same-day hindsight execution for public-time returns;
- stock and SPY use the same executable endpoints;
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
| `ptr-alpha refresh --year 2026` | Official House fetch + deterministic parse; never calls a vision model |
| `ptr-alpha fill-tickers --manifest NEW.json [--sec-file FILE] [--data-dir data] [--dry-run]` | Fill missing canonical tickers by name against the current snapshot and SEC file; writes a new source-bound manifest and publishes one snapshot |
| `ptr-alpha fetch-senate-efd ...` | Fetch official Senate eFD records |
| `ptr-alpha member-score --as-of 2026-11-01` | Estimate members' Q1 purchase-return posteriors |
| `ptr-alpha recommend --as-of 2026-11-01 --top 25` | Rank active stocks by summed member posterior edge |
| `ptr-alpha member-score-eval` | Measure member persistence, calibration, and stock adding-up; reports measurements, not a verdict |
| `ptr-alpha pipeline --year 2026` | Run the durable document coordinator (Z.AI vision lane for scanned filings), or inspect its status |
| `ptr-alpha health` | Candidate-window coverage and end-product freshness |

`member-score`, `recommend`, `member-score-eval` and `health` read a pinned published
database version when publication is configured, not the writer's working file.
An active owner without a published snapshot is an error, not permission to
read the working database. Unowned standalone databases without publication
remain readable. Fetch/parse/refresh/fill-tickers are mutating paths; `fill-tickers` applies its new manifest and publishes one snapshot.

The database is single-owner, not a collection of independent writer services.
Writable `Database` instances acquire ownership before connecting. Raw repair
and promotion tools acquire the same maintenance lease, including filesystem
replacement. If an owner is running, request an explicit maintenance handoff:
let that owner finish and release ownership before running the repair, then
resume the coordinator and publish a fresh snapshot. Do not bypass the lease
or infer permission from a process-name scan. Maintenance edits to a working
database do not by themselves replace an already published read version.

`scripts/certify_price_generations.py` dry-runs on a pinned published snapshot.
Its `--apply` mode instead acquires the maintenance lease, makes a reflink copy of
the database under `data/backups/`, then computes, validates, and applies its plan
using one working-database connection. A plan
computed from an older published version is never reused for mutation. If
ownership is busy, request a handoff; do not retry against a snapshot as a
write substitute.

`scripts/ocr_parallel.py` delegates to `analyzer.ocr.coordinator.run_pipeline`;
it no longer starts a competing database writer. Its supported arguments are
`--data-dir`, `--years`, and `--workers` (Gemini slots). Unsupported legacy
arguments fail rather than silently broadening work or forcing partial results.

## Data quality and validation status

Current numbers and the latest validity measurements are in [`docs/core-algorithm.md`](docs/core-algorithm.md#results-so-far) and `worklog.csv`. Measurements are reported next to the ranking; they do not decide whether `recommend` prints one.

## Documentation

- [`docs/core-algorithm.md`](docs/core-algorithm.md): member posterior, stock signal, and walk-forward validity checks.
- [`docs/house-data-parsing.md`](docs/house-data-parsing.md): current House parser and persistence behavior.
- [`docs/house-ingestion-error-catalog.md`](docs/house-ingestion-error-catalog.md): current ingestion risk register.

## Tests

```bash
PYTHON="${PYTHON:-/home/ubuntu/insider-trading/.venv/bin/python}"
default_status=0; slow_status=0
PYTHONPATH=$PWD/src "$PYTHON" -m pytest -q || default_status=$?
PYTHONPATH=$PWD/src "$PYTHON" -m pytest -q -m slow || slow_status=$?
test "$default_status" -eq 0 && test "$slow_status" -eq 0
```
