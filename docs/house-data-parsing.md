# House data parsing

This document describes the current House PTR ingestion implementation. It is not a claim that every House filing can be reconstructed perfectly.

## Data flow

Ingestion runs sequentially per annual filing set: House annual index ZIP validation (`HouseTransactionSource.fetch_metadata()`) -> PTR PDF download + SHA-256 verification -> per-document parser (`parse_pdf_worker()` / optional vision) -> consolidation & chronology admission -> atomic DuckDB persistence -> sealed read publication (`canonical_transactions`).

### 1. Metadata

`HouseTransactionSource.fetch_metadata()` reads the annual House index ZIP and normalizes the tab-separated metadata table.

Validation includes:

- UTF-8 BOM handling with Windows-1252 fallback for historical names;
- required `DocID`, `First`, `Last`, and `FilingDate` headers;
- duplicate-header rejection;
- duplicate/blank document-ID checks;
- row-width validation;
- filing-date validation;
- ambiguous ZIP text-member rejection.

House archive generations are tracked explicitly. An accepted, artifact-bound
document rowset can be admitted incrementally without calling its annual
archive complete. Mere file or row existence is not admission. Archive
completion still requires the archive-level inventory and terminal-outcome
checks; read publication does not establish that every filing was recovered.

### 2. PDF acquisition

PTR metadata rows (`FilingType == "P"`) drive the required PDF set.

Downloads:

- require HTTP success;
- require PDF signature/trailer validation;
- write through a temporary file and atomic rename;
- record artifact SHA-256 and HTTP metadata;
- retain generation identity;
- fail an incomplete archive acquisition instead of silently calling it complete.

Cached PDFs are reused only when they pass local PDF validation.

### 3. Parser cascade

`parse_pdf_worker()` tries `_try_pdftotext` + `count_transaction_anchors` first and returns immediately (`won:pdftotext_anchor_complete`) whenever layout row count equals the anchor count in the text layer.

Only when that anchor-completeness check fails does `_run_text_engines()` run the four deterministic text engines in order:

1. pdfplumber
2. Camelot lattice
3. Camelot stream
4. `pdftotext`

Each engine produces normalized candidates via `parse_pdf_table()` and aggregates rows across every table, recording row counts and identity-agreement telemetry in `engines_attempted`. Accept a candidate only when it covers observed rows and proves completeness (when pdfplumber and `pdftotext` candidates nest by identity, every PDF page must have extractable text). If unproven, `parse_pdf_worker()` raises `ParserCascadeError` so the per-document wrapper records the failure without aborting the batch.

### 4. Scanned filings

The deterministic cascade is a text-layer parser, not a local OCR path. For scanned or otherwise unresolved filings, use the separate Z.AI vision lane (named `glm` in code). Enable it explicitly with `pipeline --glm-workers`; provider workers default to zero.

Do not treat a failed text-layer parse as a successful empty result. Unproven coverage remains a per-document failure until a vision reading is run and admitted.

A per-document wall-clock watchdog bounds the local cascade. `PTR_SKIP_DOCS` is an explicit operator escape hatch for known pathological documents; skipped documents are recorded as failures, not successes. No transcription job is scheduled.

Manual visual readings use `analyzer.ocr.manual` and schema 4. If native PDF input is unsupported, render the unchanged PDF locally to PNG without OCR and let the same reader make its first visual pass. Preserve the exact transcript, source artifact hash, actual model and reader identity; do not obtain a second witness or reread the image to resolve uncertainty.

Admission is per row through the shared deterministic validators. A finding excludes that row, not its valid siblings. A filing with no admitted row remains `needs_review` with the reason; a model's `NO_TRANSACTIONS` claim does not establish verified absence. Valid JSON alone does not establish source fidelity. Stored readings can be replayed without another model call.

## Table parsing

`parse_pdf_table()` handles heterogeneous House layouts:

- searches introductory rows for a header;
- recognizes one- and two-row headers;
- maps asset/type/date/owner/amount columns;
- merges bounded continuation rows;
- extracts ticker, type, dates, owner code, amount interval/midpoint, instrument type, strike/expiry, and raw asset description;
- rejects rows that cannot establish a transaction type/date;
- preserves source-row identity where an extractor provides it.

Ticker extraction is intentionally conservative. Company-name fallback mappings and parser-artifact mappings are not equivalent to exchange verification; downstream candidate selection also applies asset and provenance checks.

House transaction IDs preceding an explicit owner code are row metadata, not
part of the asset name. Trailing `[Account: ...]` annotations remain available
as provenance but cannot supply an asset ticker or override transaction identity.
The `v7-deterministic-row-context` recipe uses a new cache fingerprint; earlier
terminal parses are not evidence that this changed recipe reproduced their rows.

## Consolidation and persistence

The unified coordinator owns the writable database. Extraction workers return
database-free results; they do not open canonical independently. Readers resolve one immutable
published version and keep it pinned for the read. Missing publication while
an owner is active is an explicit error.

Repair and ingestion tools acquire the same exclusive maintenance lease.
One writer at a time: if the lock is busy, wait until it is released and
retry; never bypass it, remove its lease file, or guess from process names.
Publish after maintenance: changing the
working file alone does not advance an existing publication pointer.

Ownership and publication do not replace source binding or row validation. Publish one snapshot after a completed batch, never one per filing. Normal replay never replaces an already-canonical filing's rows, and withdrawn admissions remain blocked.

`consolidate_transactions()` joins parsed document IDs to House metadata, assigns member/disclosure identity, normalizes dates, and rejects impossible rows.

Canonical admission is per row. A row is canonical when its filing has a
successful parse run of the row's source family for the same artifact and
generation, and the row's own dates are possible (both dates present,
transaction on or before disclosure; OCR rows also carry `official_filing_date`).
In the deterministic House path (`_row_findings()`), `notification < tx_date`,
`notification > disclosure`, or invalid notification dates drop the row cleanly;
only OCR normalization (`analyzer.ocr.normalization`) clears out-of-range
`notification_date` claims while keeping the row. A filing is resolved by a
`success` run with stored rows of its source, a `no_txs` run with none, or an
`invalid` run with none (admission reads stored rows, not `transaction_count`).
A filing whose only read failed stays `needs_review` until requeued via
`pipeline --refresh-recipe --extract-doc-id ...` (which also retries
`'extraction recipe changed'` `blocked` tasks, while missing-artifact or
wrong-document `blocked` states stay permanent). `pipeline --replay-stored`
re-ingests stored results for unresolved documents without canonical rows, and
`scripts/reread_run.py` re-reads named canonical scanned filings while archiving
replaced rows to `transaction_versions`. A fresh validated read replaces legacy
first-generation OCR rows (no ingestion generation or chamber).

When registering a new House archive generation, `_carry_forward_house_rowsets()`
rebinds unchanged filings' `transactions` and `ticker_overlay` rows in-place to
the new `generation_id` (preserving original row IDs, `created_at`, and overlay
`applied_at` rather than duplicating rows across generations). For explicit
reparses, `preserve_existing_fields()` can carry forward an existing ticker or
raw amount only when the old value is unambiguous for the transaction identity.
It does not guess across conflicting historical rows.

`Database.replace_transactions_for_docs()` is the persistence boundary:

- attempted document IDs and replacement document IDs are explicit and separate;
- deterministic ambiguous `zero_rows` results do **not** delete existing House rows;
- nonzero/verified replacement rows are deleted and reinserted for the same source/generation;
- replacement rows and parse-run telemetry are committed in the **same DuckDB transaction**;
- the parse run's `transaction_count` is overwritten with the actual persisted source-generation count before commit;
- any insert/parse-run failure rolls back the replacement transaction.

`raw_row_count` records the number of parser candidates before consolidation.

### Canonical producer priority

After artifact selection and source-family admission, deterministic text-layer rows always win over accepted vision rows for the same document, artifact hash, and generation (scanned filings with no deterministic rows use their accepted vision rowset). Both raw observations and parse history stay stored.

A row version is valid from `created_at` until the `retired_at` of its copy in `transaction_versions`; repairs must archive via `row_history.preserve_repair_history` before updating or deleting rather than issuing a bare `UPDATE`. Past-date recomputations apply this current priority with historical availability cutoffs as counterfactuals.

## Logging and diagnostics

Run:

```bash
PYTHONPATH=$PWD/src python3 -m analyzer.cli --verbose parse --year 2026
```

In the `_run_text_engines()` cascade, `_run_candidate()` logs debug summaries (`Parser pdfplumber completed 20012345.pdf in 0.083s: rows=17 quality=0.941`), while the `pdftotext` anchor-complete fast path skips the cascade debug log. The annual save summary reports parsed PDFs, zero-row documents, persisted transaction counts, and canonical/raw database totals.

After a parse, inspect latest outcomes:

```sql
WITH latest AS (
  SELECT *, row_number() OVER (PARTITION BY doc_id ORDER BY parsed_at DESC) AS rn
  FROM pdf_parse_runs
  WHERE year = 2026
)
SELECT status, count(*) AS documents,
       sum(raw_row_count) AS raw_rows,
       sum(transaction_count) AS persisted_rows
FROM latest
WHERE rn = 1
GROUP BY status
ORDER BY status;
```

Check parse-run/database agreement by source:

```sql
WITH latest AS (
  SELECT *, row_number() OVER (PARTITION BY doc_id, source ORDER BY parsed_at DESC) AS rn
  FROM pdf_parse_runs
  WHERE year = 2026
)
SELECT l.doc_id, l.source, l.status, l.raw_row_count, l.transaction_count,
       count(t.id) AS stored_generation_rows
FROM latest l
LEFT JOIN transactions t
  ON t.doc_id = l.doc_id
 AND t.ingestion_generation = l.ingestion_generation
 AND t.source = l.source
WHERE l.rn = 1
GROUP BY l.doc_id, l.source, l.status, l.raw_row_count, l.transaction_count
HAVING count(t.id) <> l.transaction_count
ORDER BY l.doc_id, l.source;
```

Check date reversals hidden from normal reads:

```sql
SELECT doc_id, member, ticker, transaction_date, disclosure_date
FROM transactions
WHERE transaction_date > disclosure_date
ORDER BY disclosure_date, doc_id;
```

## What parser success means

A parser success means the accepted cascade produced rows that survived normalization and were persisted consistently. It does **not** prove that the filing had no omitted rows or that every ticker/amount/owner field is semantically correct.

The canonical risk register is [`house-ingestion-error-catalog.md`](house-ingestion-error-catalog.md).
