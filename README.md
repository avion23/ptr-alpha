# PTR Alpha

PTR Alpha ingests public US congressional financial disclosures (House PDFs and Senate eFD), resolves filings to members, tickers, and NYSE-session prices, and evaluates empirical-Bayes member purchase posteriors. Under the default `--benchmark sector` configuration, pre-registered falsification suites (snapshot `04477649`, 2026-11-29) resulted in **KILL** across all four tested signal families—no check separates the sector-adjusted ranking from an unranked list of disclosed purchases. All outputs are research measurements, not financial advice or claims of improper trading.

## How it works

At public disclosure time `t`, a congressional trade may already be days or weeks old, so the pipeline separates past member returns from hypothetical post-disclosure returns:

```mermaid
flowchart LR
    Filings["House PDFs & Senate eFD"] --> Parse["Text cascade or Z.AI vision"]
    Parse --> DB["Canonical DuckDB & prices"]
    DB --> Q1["Q1: Trade-date member posterior"]
    DB --> Q2["Q2: Disclosure-date follower check"]
    Q1 --> Rec["Read-only edge ranking"]
```

- **Q1 (member score):** Excess return of a member's own purchases over `--benchmark` (`sector` ETF via SIC industry by default, falling back to `SPY` when unmapped; `--benchmark spy` disables sector adjustment) from the first NYSE close on or after the transaction date through the last close on or before `+180` days (`--horizon`), shrunk in walk-forward empirical Bayes across member-months matured before `as_of`.
- **Q2 (follower evaluation):** Separate post-disclosure excess return starting at the first NYSE close after `disclosure_date` through `+180` days, used only in `member-score-eval` (never fed into member scores).
- **Stock ranking (`recommend --as-of t`):** Combines buyers, put buyers, and above-average sellers disclosed within the preceding 90 days via `edge = A_buy (m - mu) - A_put (m - mu) - A_sell max(m - mu, 0)`, reporting `expected_excess` (`mu + edge`) and `below_entry` (`current <= entry_ref`). If `tau^2` is zero or estimation fails, `recommend` prints a warning, sets `edge` to zero, orders by buyer count, and never withholds output.

## Setup

Requires Python 3.11+ plus `poppler` (`pdftotext`) and `ghostscript` (for `camelot-py` lattice/stream extraction).

```bash
pip install -e .
```

Optional environment variables:

- `VISION_B_API_KEY` — bearer token for Z.AI vision transcription of scanned House filings (`pipeline --glm-workers`).
- `SENATE_EFD_PROXY` — HTTP proxy for `fetch-senate-efd` when direct access is blocked.

## Project structure

| Path | Role |
| --- | --- |
| `src/analyzer/download.py`, `senate_efd.py` | House archive PDF acquisition and Senate eFD ingestion |
| `src/analyzer/parsing/` | Deterministic text-layer cascade (`pdfplumber`, Camelot lattice/stream, `pdftotext`) |
| `src/analyzer/ocr/` | Scanned-filing coordinator, Z.AI vision client (`glm.py`), and row validators |
| `src/analyzer/persistence/` | DuckDB schema, exclusive writer lease (`ownership.py`), published snapshot reader, price store |
| `src/analyzer/excess_return.py`, `trade_eligibility.py` | Shared Q1/Q2 return calculation and equity/option trade eligibility |
| `src/analyzer/member_score.py`, `member_score_eval.py` | Empirical-Bayes member posterior, stock signal, and walk-forward validity evaluation |
| `src/analyzer/freshness.py`, `scripts/` | Freshness telemetry (`health`, `scripts/doctor.py`) and on-demand price refresh utilities |
| `docs/` | Algorithm specification, House parsing contract, error catalog, and option scoring rules |

Core canonical tables store House/Senate filing metadata, normalized `transactions` (excluding rows where `transaction_date > disclosure_date`), parse telemetry, `source_reports`, and generation-backed adjusted prices with OHLCV (`open`, `high`, `low`, `close`, `adjusted_close`, `volume`).

## CLI

Run via the installed `ptr-alpha` entrypoint (or `PYTHONPATH=$PWD/src python3 -m analyzer.cli`):

| Command | Purpose |
| --- | --- |
| `ptr-alpha refresh --year 2026` | Fetch official House filings and run deterministic text parsing (no vision API calls) |
| `ptr-alpha fetch --year 2026` / `ptr-alpha parse --year 2026` | Separate House PDF acquisition and text-layer parse (`parse --glm-workers 1` enables vision) |
| `ptr-alpha pipeline --year 2026 --glm-workers 1` | Run the document coordinator with Z.AI vision slots for scanned filings (`--status` prints published status) |
| `ptr-alpha fill-tickers --manifest NEW.json [--dry-run]` | Resolve missing tickers against SEC company files and publish a new snapshot on change |
| `ptr-alpha fetch-senate-efd --start YYYY-MM-DD` | Ingest official Senate eFD disclosures |
| `PYTHONPATH=$PWD/src python3 scripts/refresh_prices.py --source-db data/congress.duckdb --db /tmp/prices.duckdb --force --merge-into data/congress.duckdb` | Refresh Yahoo OHLCV / adjusted closes and merge into canonical DB |
| `PYTHONPATH=$PWD/src python3 scripts/doctor.py` | Check database freshness (`prices.freshness`, `house.ingestion.freshness`, `prices.comparable`) |
| `ptr-alpha member-score --as-of 2026-11-01 [--sources S] [--benchmark B] [--horizon D]` | Estimate walk-forward member Q1 posteriors (`--sources` (`all`, `electronic`, `scanned`), `--benchmark` (`sector`, `spy`)) |
| `ptr-alpha recommend --as-of 2026-11-01 --top 25` | Print read-only stock ranking (`edge`, `expected_excess`, `below_entry`) from the pinned published snapshot |
| `ptr-alpha member-score-eval [--sources S] [--benchmark B] [--horizon D]` | Run walk-forward persistence, follower capture, calibration, and adding-up checks |
| `ptr-alpha health` | Print candidate-window coverage and end-product freshness |

When published snapshots are configured, read commands read the pinned published snapshot rather than an active writer's working file. Writable tools coordinate through a single-writer `flock` lease (`database_owner`).

## Documentation & Results

- [`docs/core-algorithm.md`](docs/core-algorithm.md#results): empirical results, walk-forward validity measurements, and the 2026-11-29 falsification suite (`KILL` details).
- [`docs/house-data-parsing.md`](docs/house-data-parsing.md): House parser cascade and canonical admission rules.
- [`docs/house-ingestion-error-catalog.md`](docs/house-ingestion-error-catalog.md): ingestion risk register.
- [`docs/option-scoring-spec.md`](docs/option-scoring-spec.md): option classification and delta-one scoring rules.

## Tests

```bash
PYTHONPATH=$PWD/src python3 -m pytest -q -m "slow or not slow"
```
