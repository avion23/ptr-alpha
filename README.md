# PTR Alpha

PTR Alpha ingests public US congressional financial disclosures (House PDFs and Senate eFD), resolves filings to members, tickers, and NYSE-session prices, and tests empirical-Bayes member purchase posteriors. Under the default sector benchmark with overlap-adjusted Scaled-Bartlett GLS and conjugate Scaled-Inverse-chi² per-member variance (`180d`, snapshot `615b1839`, `2026-12-25`), between-member variance collapses to `tau = 0.000 pp` (`mu = -0.626 pp`, `124/133` walk-forward months at `tau = 0`, zero-overlap purged split-half Pearson `0.123 [-0.072, 0.308]`, Spearman `0.057 [-0.137, 0.247]`), none of the four validity checks separates the member score from an unranked list of disclosed purchases ([core algorithm & results](docs/core-algorithm.md#results)), and all four pre-registered families in the [falsification suite](docs/core-algorithm.md#first-principles-falsification-suite-2026-11-29-snapshot-04477649) resulted in `KILL`. All outputs are research measurements, not financial advice or claims of improper trading.

## How it works

At public disclosure time `t`, a congressional trade is already days or weeks old, so the model separates past member outcomes from hypothetical post-disclosure returns:

- **Member score (`Q1`):** Walk-forward two-level empirical-Bayes excess return (Scaled-Bartlett GLS with conjugate Scaled-Inverse-chi² per-member idiosyncratic variance accounting for overlapping `H`-month return windows, shared member-month shocks, and high-churn volatility skew) of a member's own purchases from the first NYSE close on or after transaction date through `+180` days (`--horizon`), benchmarked against the stock's SIC Select Sector SPDR ETF (`--benchmark sector`, falling back to `SPY` when unmapped). Pass `--benchmark spy` to benchmark everything against `SPY`.
- **Follower check (`Q2`):** Separate post-disclosure excess return starting at the first NYSE close after `disclosure_date` through `+180` days. Reported only in `member-score-eval` (alongside calibration, stock adding-up, and zero-overlap purged split-half checks) and never fed back into member scores.
- **Stock ranking (`recommend`):** Combines active long buyers, put buyers, and above-average sellers disclosed within the prior 90 days into an expected-excess ranking (`below_entry` marks stocks at or below active long buyers' mean entry close). When between-member variance shrinks to zero or estimation fails, it warns, sets edges to zero, and ranks by buyer count instead of withholding output.

## Setup

Requires Python 3.11+, `poppler` (`pdftotext`), and `ghostscript` (`camelot-py`):

```bash
pip install -e ".[dev]"
```

Environment variables:

- `GEMINI_AI_ULTRA_API_KEY` or `GEMINI_API_KEY` — Gemini vision transcription of scanned House filings (`pipeline --gemini-workers`; optional `GEMINI_MODEL`, default `gemini-4-hydrogen` with upright pre-rotation).
- `VISION_B_BASE_URL`, `VISION_B_MODEL` (required for `pipeline --glm-workers`), and `VISION_B_API_KEY` (optional bearer token) — Z.AI vision transcription of scanned House filings.
- `SENATE_EFD_PROXY` — optional HTTP proxy for `fetch-senate-efd` when direct access is blocked (cloud IPs currently receive Akamai HTTP 403).

## Usage

After `pip install -e ".[dev]"`, run the `ptr-alpha` CLI directly (or `PYTHONPATH=$PWD/src python3 -m analyzer.cli`):

```bash
# 1. Ingest House filings (text-layer only) and Senate eFD, then refresh Yahoo prices
ptr-alpha refresh --year 2026
ptr-alpha fetch-senate-efd --start 2026-01-01
PYTHONPATH=$PWD/src python3 scripts/refresh_prices.py --source-db data/congress.duckdb --db /tmp/prices.duckdb --force --merge-into data/congress.duckdb && rm -f /tmp/prices.duckdb

# 2. Optional: enable Gemini or Z.AI vision slots for scanned House filings or fill missing tickers
ptr-alpha pipeline --year 2026 --gemini-workers 4   # or --glm-workers 1; add --status to inspect counts
ptr-alpha fill-tickers --manifest manifest.json     # add --dry-run to preview

# 3. Estimate posteriors, rank stocks, evaluate walk-forward, and check freshness
ptr-alpha member-score --as-of 2026-12-25           # supports --sources all|electronic|scanned, --benchmark sector|spy, --horizon 180
ptr-alpha recommend --as-of 2026-12-25 --top 25
ptr-alpha member-score-eval
ptr-alpha health
PYTHONPATH=$PWD/src python3 scripts/doctor.py
```

Read commands query the pinned published DuckDB snapshot when publication is active; writable commands coordinate through an exclusive writer lease.

## Documentation & Tests

- [`docs/core-algorithm.md`](docs/core-algorithm.md#results): Scaled-Bartlett GLS model, empirical results, walk-forward validity checks, and falsification details.
- [`docs/house-data-parsing.md`](docs/house-data-parsing.md): House parser cascade and canonical admission rules.
- [`docs/house-ingestion-error-catalog.md`](docs/house-ingestion-error-catalog.md): ingestion risk register.
- [`docs/option-scoring-spec.md`](docs/option-scoring-spec.md): option classification and delta-one scoring rules.

The default `pytest` config runs the fast suite (`-m "not slow"`); run the full suite with:

```bash
PYTHONPATH=$PWD/src python3 -m pytest -q -m "slow or not slow"
```
