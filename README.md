# PTR Alpha

PTR Alpha ingests public US congressional financial disclosures (House PDFs and Senate eFD), resolves filings to members, tickers, and NYSE-session prices, and tests empirical-Bayes member purchase posteriors. In walk-forward out-of-sample evaluation under the default sector benchmark, none of the four tested signal families separated from an unranked list of disclosed purchases (see [results](docs/core-algorithm.md#results)). All outputs are research measurements, not financial advice or claims of improper trading.

## How it works

At public disclosure time `t`, a congressional trade is already days or weeks old, so the model separates past member outcomes from hypothetical post-disclosure returns:

```mermaid
flowchart LR
    Filings["House PDFs & Senate eFD"] --> Parse["Text cascade or Z.AI vision"]
    Parse --> DB["Canonical DuckDB & prices"]
    DB --> Q1["Q1: Trade-date member posterior"]
    DB --> Q2["Q2: Disclosure-date follower check"]
    Q1 --> Rec["Read-only edge ranking"]
```

- **Member score (`Q1`):** Walk-forward empirical-Bayes excess return of a member's own purchases from the first NYSE close on or after transaction date through `+180` days (`--horizon`), benchmarked against the stock's SIC Select Sector SPDR ETF (`--benchmark sector`, falling back to `SPY` when unmapped). Pass `--benchmark spy` to benchmark everything against `SPY`.
- **Follower check (`Q2`):** Separate post-disclosure excess return starting at the first NYSE close after `disclosure_date` through `+180` days. Reported only in `member-score-eval` and never fed back into member scores.
- **Stock ranking (`recommend`):** Combines recent buyers, put buyers, and above-average sellers disclosed within the prior 90 days into an expected-excess ranking (`below_entry` marks stocks at or below members' mean entry close). When variance shrinks to zero or estimation fails, it warns, sets edges to zero, and ranks by buyer count instead of withholding output. See [`docs/core-algorithm.md`](docs/core-algorithm.md) for the exact model specification.

## Setup

Requires Python 3.11+, `poppler` (`pdftotext`), and `ghostscript` (`camelot-py`):

```bash
pip install -e .
```

Optional environment variables:

- `VISION_B_API_KEY` — bearer token for Z.AI vision transcription of scanned House filings (`pipeline --glm-workers`).
- `SENATE_EFD_PROXY` — HTTP proxy for `fetch-senate-efd` when direct access is blocked.

## Usage

After `pip install -e .`, run the `ptr-alpha` CLI directly (or `PYTHONPATH=$PWD/src python3 -m analyzer.cli`):

```bash
# 1. Ingest House filings (text-layer only) and Senate eFD, then refresh Yahoo prices
ptr-alpha refresh --year 2026
ptr-alpha fetch-senate-efd --start 2026-01-01
PYTHONPATH=$PWD/src python3 scripts/refresh_prices.py --source-db data/congress.duckdb --db /tmp/prices.duckdb --force --merge-into data/congress.duckdb

# 2. Optional: enable Z.AI vision slots for scanned House filings or fill missing tickers
ptr-alpha pipeline --year 2026 --glm-workers 1   # add --status to inspect counts without running workers
ptr-alpha fill-tickers --manifest manifest.json   # add --dry-run to preview

# 3. Estimate posteriors, rank stocks, evaluate walk-forward, and check freshness
ptr-alpha member-score --as-of 2026-11-01        # supports --sources all|electronic|scanned, --benchmark sector|spy
ptr-alpha recommend --as-of 2026-11-01 --top 25
ptr-alpha member-score-eval
ptr-alpha health
PYTHONPATH=$PWD/src python3 scripts/doctor.py
```

Read commands query the pinned published DuckDB snapshot when publication is active; writable commands coordinate through an exclusive writer lease.

## Documentation & Tests

- [`docs/core-algorithm.md`](docs/core-algorithm.md#results): empirical results, walk-forward validity checks, and falsification details.
- [`docs/house-data-parsing.md`](docs/house-data-parsing.md): House parser cascade and canonical admission rules.
- [`docs/house-ingestion-error-catalog.md`](docs/house-ingestion-error-catalog.md): ingestion risk register.
- [`docs/option-scoring-spec.md`](docs/option-scoring-spec.md): option classification and delta-one scoring rules.

The default `pytest` config runs the fast suite (`-m "not slow"`); run the full suite with:

```bash
PYTHONPATH=$PWD/src python3 -m pytest -q -m "slow or not slow"
```
