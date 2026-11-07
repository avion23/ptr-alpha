> **Historical / superseded handoff.** For current status, see [`worklog.csv`](../worklog.csv). Historical decisions and results below are preserved.

# Row admission: handoff

Branch `row-admission` (from main `e8654a8d`), worktree `/home/ubuntu/worktrees/insider-row-admission`.
Proof copy (kept for inspection): `/home/ubuntu/tmp-row-admission/` (`pristine/` untouched copy; `data-open/` pristine after one DB open = BEFORE baseline; `data2/` replayed + normal-run copy; `tools/` scripts and JSON measurements).

## Commits
- 70ca1405 Admit validated OCR row subsets without document review or pixel audit
- b19dedbf Keep notification-cleared lots; update tests to the row-admission contract
- 763a64d8 Record row-admission cycle in worklog (removed again by 6ba87197)
- 6da2990b Never replace canonical documents from stored results; per-document quarantine; read annotated cells; keep rows on member-name disagreement
- 6ba87197 Remove the nightly transcription job: wrapper, doctor checks, README section, tracked worklog
- 7081dbfd Check canonical documents once per run and only when about to admit

## Contract
A row is admitted iff it passes the per-row validators. Failing rows are dropped and counted; document-level defects (invalid page evidence, obsolete schema) reject the document; zero admitted rows leaves it `needs_review` with a specific reason in `extraction_work.detail`. Parse runs of such admissions use `parser_version = row-validated-v1:<lane>:<digest>`; `raw_row_count` is the model's count, `transaction_count` the admitted count. The admission detail (`extraction_results.detail`, `schema: house-row-validated-admission-v1`, `document_review: "none"`) records dropped rows by reason, cleared notification claims and `member_disagreement`. `source_row_id` uses the row's original position in the model output.

## Per item (this round)
1. **Canonical documents are never replaced by a stored result.** `coordinator._stored_result_blocker`: before admitting, a non-local result is refused (reason recorded) when the document already has canonical rows or has any withdrawn admission. Covers fewer-rows, `verified_empty`, and house_pdf-canonical cases. Canonical doc set is computed once per run (`canonical_docs`) because the view is slow per document. Per-admission `publish_snapshot()` removed; a run publishes at start (existing) and end. Tests: `tests/test_row_admission.py` (fewer rows, verified_empty, house_pdf, one-snapshot) and `test_document_review.py::test_ocr_admission_replaces_only_semantically_invalid_local_rows`.
2. **Slow tier**: callers fixed; deleted `test_glm_audit_guard_holds_real_verdict_authorization_through_commit` (audit-guard, retired); rewrote 3 test_vision_dual tests and `test_legacy_promote_...` message. Slow files (glm_stage, vision_dual, plus all touched files): 177 passed, 0 failed.
3. **Quarantine per document**: any `admission_decision` event with state needs_review/blocked on any task of the document blocks every stored result for it. Test: sibling-task case. The five documents (9105978, 9107824, 9107904, 9107912, 9106099) have 0 canonical rows after replay.
4. `scripts/rebuild_staged.py`: parsed run requires `raw >= accepted > 0` and `persisted == accepted`; source report rows carry `rejected = raw - accepted`; `source_report_repository` and `scripts/audit_generation.py` parsed equation relaxed to `raw = accepted + rejected`.
5. Restored `test_ocr_mutations_preserve_accepted_historical_rows` (replacement/no_txs/error) driving `insert_transactions_outcome` with a real admission dict and receipt.
6. Replay picks, per document, the stored result with the most admitted rows (ties newest); documents where none admits keep all results so each refusal gets its reason (`coordinator._replay_order`).
7. Removed the self-comparison of `page_count` in `_insert_transactions` and the stale message in `scripts/glm_stage.py`.
8. **Raw-cell validator** (`normalization.annotated_amount`, `annotated_type`, nested repeated-label cells): annotated cells that agree give no finding; disagreeing or unparsable still do (7+7 parametrised tests). Latest vision result per filing (1,913 filings, 69,660 rows), rows by class, base vs branch: rows with any raw-cell finding 27,553 -> 16,428; `source_unreadable_or_ambiguous` 22,757 -> 10,550; `typed_source_mismatch` 375 -> 760; `source_blank_typed_populated` 1,355 -> 1,475; `multiple_source_selections` 187 -> 229; `amount_letters_without_source_legend` 4,148 -> 4,148; `typed_omission` 13 -> 13. Still-unreadable shapes (10.5k rows) were not analysed further.
9. **Member name**: `validate_transactions` no longer drops rows on a name disagreement; rows carry the filing-index member; `common.member_reading_disagrees` + `candidate["member_disagreement"]` record `{member_read, filing_index_member}` in the admission detail. Measured on the latest results: 280 filings / 7,745 rows disagree (same as the reviewer's figure). Note the helper flags name variants such as "Douglas L. Lamborn" vs "Doug Lamborn" as disagreement (recorded, not dropped). The detail lives in `extraction_results.detail` (the receipt of the parse run), not in a `pdf_parse_runs` column.
10. Cleanup commit: `cron/backlog_ocr.sh` deleted, doctor checks `cron.ocr.engagement`, `staging.backup.freshness`, `_backlog_ocr_crontab_status` and helpers deleted with their tests, README section removed, messages in `freshness.py`/`glm_stage.py` neutralised, `worklog.csv` `git rm`ed. `cron/crontab.txt` untouched.

## Proof (from `pristine`, fresh copy `data2`)
Replay: `cd <worktree> && PYTHONPATH=$PWD/src /home/ubuntu/insider-trading/.venv/bin/python -m analyzer.cli pipeline --data-dir <dir> --replay-stored` (19 min on the copy). Measure: `tools/measure.py <dir> out.json`; compare: `/tmp/row-admission/compare2.py before_open.json after2.json <db>` (copies in `tools/`).

| Measure | BEFORE (pristine, one open) | AFTER replay | AFTER normal run |
|---|---|---|---|
| canonical rows | 99,038 | 128,669 | 128,669 |
| gemini_ocr / house_pdf canonical | 55,412 / 23,269 | 85,043 / 23,269 | same |
| pre-existing canonical rows missing / changed | - | 0 / 0 | 0 / 0 vs BEFORE |
| documents with lower canonical count | - | 0 | 0 |
| double-family documents | 1 (20019320) | same 1 | same |
| snapshots | 0 | 1 | 3 (see below) |
| scanned filings canonical / needs_review (a1.py census) | 670 / 1,315 | 1,606 / 379 | - |
| text filings canonical / needs_review | 5,663 / 29 | 5,671 / 21 | - |

- Newly admitted: 944 filings, 29,631 rows (canonical delta). Split: GLM 911 filings, 28,835 of 32,748 raw rows (310 partial); Gemini 33 filings, 796 of 804 (4 partial).
- Dropped by reason in admitted filings: raw_cell_consistency 1,566; invalid_transaction_date 945; invalid_transaction_type 915; date_out_of_window 228; notification_before_transaction 208; invalid_amount 91; invalid_notification_date 66; invalid_asset 3. 1,134 notification claims after filing were cleared (rows kept). 174 admitted filings (2,933 rows) have a member-name disagreement recorded.
- Reference gap (previous round): ≈47,219 valid rows over 1,326 filings; replay adds only documents with no canonical rows, and the validators drop raw_cell_consistency and invalid dates/types as listed.
- Remaining scanned unresolved: 379 + 44 accepted-without-canon; reasons in `tools/after2.json` under `scan_unresolved`; main ones: provider extraction failures (parse/truncated/transient), `no row passed validation (0 of N): {...}`, model no-transactions without proof, quarantined documents.
- Normal run (b): no combination of CLI worker flags is both workerless and provider-free (`run_pipeline` requires one enabled lane), so `/tmp/row-admission/proof_b.py` calls `run_pipeline(local_workers=0, gemini_workers=1, extract_doc_ids=[<canonical doc with no pending work>])` with `workers.extract_document` replaced by a function that raises: 0 dispatch calls, 0 attempts. No pre-existing canonical row changed. 8,036 rows differ from the replay result only because the next DB open turns NULL `owner_code` into '' for the 944 newly admitted documents (existing migration in `Database.__init__`); none of them existed in BEFORE. **The normal run published 2 snapshots (start-of-run and end-of-run), not "at most one"**: the start-of-run publish is pre-existing behaviour and was kept; no per-document snapshots.
- Disk: `df -h /` 31G free before first copy, 29G after.

## Tests
- Default suite (final): 1,805 passed, 4 failed, 13 skipped. The 4 failures are all `tests/test_cron_contract.py` (`test_wrappers_are_portable_not_machine_hardcoded`, `test_wrappers_end_in_a_consumption_or_verification_step`, `test_wrappers_stamp_the_checked_out_git_sha` subtests, one more wrapper-exists subtest): the branch's untouched `cron/crontab.txt` still lists `backlog_ocr.sh`, which is deleted. Using main's `crontab.txt` in a scratch copy still fails 4 because main's crontab lists `cron/daily_setups.sh`, which does not exist on this branch. They should pass once the branch is merged with main's cron changes (not verifiable here).
- Slow tier for every touched file plus glm_stage and vision_dual: 177 passed, 0 failed.
- Earlier-round classification still stands: tests asserting review/pixel-audit/forced-partial policy were rewritten or deleted (list in the commit diffs: test_document_review, test_ocr_ops_regressions, test_ocr_lock_isolation, test_vision_dual, test_glm_stage, test_gemini_ocr, test_rebuild_staged, test_ocr_validation, test_doctor_ocr, test_cron_contract).

## Open issues / unverified
- Live DB never touched; no live replay run. Deploying edits recipe-hashed files (`workers.py`, `common.py`): every work item then looks like it has an old recipe, so run `--replay-stored` before a normal paid run.
- `OCR_BACKLOG_MAX_AGE_DAYS` check in `freshness.py` (`ocr.staging.freshness`) now has no producer since the nightly job is deleted; it will fail once staging is stale. Not changed.
- With `_stored_result_blocker`, a refresh (new recipe) can no longer replace a canonical document's rows from a stored or fresh API result; deliberate and conservative.
- `ingestion.py` replacement delete is still scoped by `doc_id` only; unreachable for canonical documents now, but a document with non-canonical OCR rows is replaced wholesale.
- `scripts/quarantine_model_admissions.py` was adapted to look up both parse-run versions; its full run was not exercised beyond the unit tests.
- `review.py`/`audit_sample.py`/review CLI left in place (follow-up).
