"""Fail closed on new transaction readers, including callers of thin loaders.

No database is opened. Inventory Python ASTs in src/ and scripts/ (not docs or
comments). Exemptions below are exact path:qualified-function -> site counts,
with an inline reason; never exempt a whole module. A new site in an existing
exempt function also requires review. Caller-owned loaders remain monitored at
every call site. Prefer an explicit `with db.canonical_as_of(day):` to new exemptions.

This is an architectural tripwire, not SQL/data-flow verification: dynamic SQL,
reflection, and cross-module aliases still require review and behavioral tests.
"""

import ast
from collections import Counter
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
TABLE_READ = re.compile(r"\b(?:FROM|JOIN)\s+(?:\w+\.)?[\"`]?"
                        r"(?:canonical_transactions|transactions)\b", re.I)

# Caller-owned scope: keep these names in the call-site inventory, not just SQL.
LOADERS = {
    "get_transactions", "get_house_transactions", "get_transactions_by_date_range",
    "get_skill_history", "get_by_year", "get_house_by_year", "get_by_date_range",
    "load_member_trades", "_member_variants", "_load_actor_members",
    "_unpromoted_transaction_source", "_load_unpromoted_rows",
    "_analysis_transactions",
    "get_for_doc", "get_transactions_for_doc",
}

# Exact exemptions, with reasons. Counts are AST sites, not source line numbers.
EXEMPT = {
    "scripts/audit_generation.py:_get_unresolved_house_doc_ids": 1,  # Current ingestion audit.
    "scripts/audit_generation.py:check_canary_counts": 1,  # Current canary inventory.
    "scripts/audit_generation.py:check_date_domain": 6,  # Validate stored date domains, not decisions.
    "scripts/audit_delta.py:read_house_db_sets": 2,  # Read-only delta audit: DB house rows vs official archives.
    "scripts/audit_delta.py:read_senate_db_docs": 2,  # Read-only delta audit: DB senate rows vs eFD window.
    "scripts/audit_delta.py:_read_ticker_tx": 2,  # Read-only delta audit: price coverage vs transaction spans.
    "scripts/audit_generation.py:check_duplicate_policy": 1,  # Economic-duplicate audit.
    "scripts/audit_generation.py:check_source_identity_duplicates": 2,  # Shared source-identity invariant.
    "scripts/audit_generation.py:check_house_generation_activation": 2,  # Current activation audit.
    "scripts/audit_generation.py:check_no_transaction_after_disclosure": 2,  # Stored-row invariant.
    "scripts/audit_generation.py:check_parse_counts_match_persisted": 1,  # Ingestion reconciliation.
    "scripts/audit_generation.py:check_source_report_equation": 4,  # Ingestion reconciliation.
    "scripts/audit_generation.py:check_source_row_ids": 4,  # Stored identity audit.
    "scripts/backfill_tickers.py:_backfill_owned": 3,  # Owner-held current repair with row archival.
    "src/analyzer/ocr/ingestion.py:record_failed_ocr_attempt": 1,  # Ingestion provenance.
    "src/analyzer/ocr/ingestion.py:get_ocr_work_items": 3,  # Current OCR work queue.
    "src/analyzer/ocr/ingestion.py:_insert_transactions": 1,  # Ingestion no-txs row retirement.
    "src/analyzer/ocr/ingestion.py:_replace_accepted_ocr_rows": 5,  # Persistence/deduplication/history repair.
    "src/analyzer/ocr/ingestion.py:_verified_final_admission": 1,  # Owner-held exact current SQL rowset verification inside admission transaction.
    "src/analyzer/ocr/ingestion.py:record_parse_run": 1,  # Ingestion provenance.
    "src/analyzer/ocr/coordinator.py:run_pipeline": 1,  # Replay selects documents that lack canonical rows.
    "scripts/reread_targets.py:reread_targets": 3,  # Read-only selection of filings that need a fresh vision read.
    "src/analyzer/ocr/coordinator.py:_has_canonical_rows": 1,  # Stored results and empty reads never replace a document that already has canonical rows.
    "src/analyzer/ocr/coordinator.py:_stored_result_blocker": 1,  # Determines whether only legacy first-gen rows are present.
    "scripts/repair_ocr_amounts_lane_2026-11-17.py:repair_amounts": 1,  # One-off data repair reads the stored transactions table it rewrites.
    "scripts/repair_ocr_rows_2026-11-17.py:main": 5,  # One-off data repair of stored OCR rows (archives what it removes).
    "scripts/rank_ocr_rereads_2026-11-17.py:main": 2,  # Read-only re-read ranking over stored OCR rows.
    "scripts/repair_ocr_amounts_lane_2026-11-17.py:main": 1,  # One-off data repair summary of the stored table.
    "scripts/rebuild_staged.py:_canonical_view_diff_counts": 1,  # View-equivalence audit.
    "scripts/rebuild_staged.py:_house_inventory_rows": 1,  # Ingestion inventory.
    "scripts/rebuild_staged.py:finalize": 2,  # Ingestion finalization counts.
    "scripts/rebuild_staged.py:prices": 1,  # Price-download universe, not decision selection.
    "scripts/rebuild_staged.py:repair_audit_gaps": 9,  # Current ingestion repair.
    "scripts/rebuild_staged.py:_verify_shared_database_audits": 2,  # Staged chronology and source identity only.
    "scripts/rebuild_staged.py:_verify_senate_phase": 4,  # Senate generation/report reconciliation only.
    "src/analyzer/ticker_fill_model.py:load_filler": 1,  # Name->ticker reference pairs from the published snapshot; fills rows, not a decision reader.
    "scripts/refresh_prices.py:_source_tickers": 1,  # Download universe, not decision selection.
    "scripts/refresh_prices.py:_recent_active_tickers": 1,  # Dividend-download universe, not decision selection.
    "scripts/import_dolthub_prices.py:missing_tickers": 1,  # Price-import universe, not decision selection.
    "scripts/correct_ticker_fills.py:plan": 2,  # Caller-owned scope: main binds canonical_as_of(today); selects name-derived tickers to repair.
    "scripts/correct_ticker_fills.py:apply": 1,  # Owner-held repair: archives the old row into transaction_versions.
    "src/analyzer/persistence/canonical_view.py:create_canonical_view": 4,  # Scope implementation itself.
    "src/analyzer/persistence/schema.py:_init_transactions_table": 1,  # Schema/history initialization.
    "src/analyzer/persistence/database.py:Database.get_transactions": 1,  # Caller-owned repository forwarding.
    "src/analyzer/persistence/database.py:Database.get_transactions_by_date_range": 1,  # Caller-owned repository forwarding.
    "src/analyzer/persistence/database.py:Database.get_transactions_for_doc": 1,  # Current document inspection.
    "src/analyzer/persistence/canonical_view.py:terminal_run_exists": 1,  # Shared acceptance predicate of the view and the readiness check.
    "src/analyzer/persistence/ticker_overlay_repository.py:TickerOverlayRepository.apply_ticker_fills": 2,  # Caller-owned scope: Database.apply_ticker_fills binds the date.
    "src/analyzer/persistence/database.py:Database.mark_house_generation_parse_complete": 2,  # Ingestion reconciliation.
    "src/analyzer/persistence/database.py:Database.promote_house_archive": 3,  # Current generation promotion.
    "src/analyzer/persistence/database.py:Database.replace_transactions_for_docs": 6,  # Persistence/history maintenance.
    "src/analyzer/download.py:preserve_existing_fields": 1,  # Reparse repair preserves existing fields.
    "src/analyzer/freshness.py:house_ingestion_freshness": 1,  # Monitoring aggregate: newest House disclosure date, not decision selection.
    "src/analyzer/house_refresh.py:complete_house_refresh": 1,  # Refresh reporting and generation finalization, not decision selection.
    "src/analyzer/house_refresh.py:house_refresh_counts": 2,  # Refresh before/after population counts, not decision selection.
    "src/analyzer/persistence/parse_run_repository.py:ParseRunRepository.upsert": 1,  # Ingestion timestamp provenance.
    "src/analyzer/row_history.py:accept_corrections": 2,  # Acceptance-history maintenance itself.
    "src/analyzer/persistence/transaction_repository.py:TransactionRepository.count_for_docs": 1,  # Current document audit.
    "src/analyzer/persistence/transaction_repository.py:TransactionRepository.get_by_date_range": 1,  # Caller-owned repository loader.
    "src/analyzer/persistence/transaction_repository.py:TransactionRepository.get_by_year": 1,  # Caller-owned repository loader.
    "src/analyzer/persistence/transaction_repository.py:TransactionRepository.get_for_doc": 1,  # Current document inspection.
    "src/analyzer/persistence/transaction_repository.py:TransactionRepository.get_skill_history": 1,  # Caller-owned skill loader.
    "src/analyzer/persistence/transaction_repository.py:TransactionRepository.merge_source_refresh": 3,  # Persistence/deduplication.
    "src/analyzer/persistence/transaction_repository.py:TransactionRepository.upsert": 4,  # Persistence/deduplication.
    "src/analyzer/persistence/transaction_repository.py:drop_already_stored": 1,  # Ingestion deduplication.
}


def _name(node):
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")


def inventory(source, path):
    """Yield (owner, line, protected) for SQL strings and loader calls."""
    tree = ast.parse(source, filename=path)

    def walk(node, owner="<module>", protected=False):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            owner = node.name if owner == "<module>" else f"{owner}.{node.name}"
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                protected = False
        if isinstance(node, (ast.With, ast.AsyncWith)):
            protected = protected or any(
                isinstance(item.context_expr, ast.Call)
                and _name(item.context_expr.func) == "canonical_as_of"
                for item in node.items
            )
        # JoinedStr must be inspected as one SQL fragment, without counting its
        # constituent Constants again (SELECT ... FROM {dynamic} is out of scope).
        if isinstance(node, (ast.Constant, ast.JoinedStr)):
            text = (node.value if isinstance(node, ast.Constant) else " ".join(
                part.value for part in node.values if isinstance(part, ast.Constant)
                and isinstance(part.value, str)))
            if isinstance(text, str) and TABLE_READ.search(text):
                yield f"{path}:{owner}", node.lineno, protected
            return
        if isinstance(node, ast.Call):
            if _name(node.func) in LOADERS:
                yield f"{path}:{owner}", node.lineno, protected
            elif _name(node.func) == "decision_history":
                # This helper owns its scope; inventory its backtest/CLI callers
                # as well as checking the helper's underlying read above.
                yield f"{path}:{owner}", node.lineno, True
        for child in ast.iter_child_nodes(node):
            yield from walk(child, owner, protected)

    yield from walk(tree)


def test_asof_consumer_inventory():
    sites = [site for directory in ("src", "scripts")
             for path in sorted((ROOT / directory).rglob("*.py"))
             for site in inventory(path.read_text(), path.relative_to(ROOT).as_posix())]
    unscoped = Counter(owner for owner, _, protected in sites if not protected)
    errors = [f"{owner.rsplit(':', 1)[0]}:{line}: {owner.split(':', 1)[1]} "
              "reads transaction history without canonical decision scope"
              for owner, line, protected in sites
              if not protected and unscoped[owner] != EXEMPT.get(owner)]
    stale = {owner: count for owner, count in EXEMPT.items()
             if unscoped[owner] != count}
    assert not errors and not stale, "\n".join([
        "Scope the reader or review an exact exemption with an inline reason.",
        *errors, f"Changed/stale exemptions: {stale}" if stale else "",
    ])


def test_inventory_detects_new_unscoped_readers():
    for source in (
        'def added(db, as_of):\n return db.conn.execute("SELECT * FROM canonical_transactions")',
        'def added(db, as_of):\n return db.get_transactions_by_date_range(None, as_of)',
        'def added(db, as_of):\n return db.transactions.get_skill_history(as_of, ())',
        'def added(db, as_of):\n return load_member_trades(db, "member")',
        'def added(db, as_of):\n return _load_unpromoted_rows(db, ["member"])',
        'def added(db, as_of):\n return _unpromoted_transaction_source(db)',
    ):
        sites = list(inventory(source, "synthetic.py"))
        assert sites and not any(protected for _, _, protected in sites)


def test_inventory_recognizes_only_explicit_scope_blocks():
    source = '''
def silent_fallback(db, as_of):
    scope = db.canonical_as_of(as_of) if hasattr(db, "canonical_as_of") else nullcontext()
    with scope:
        db.get_transactions(2025)

def direct(db, as_of):
    with db.canonical_as_of(as_of):
        db.conn.execute(f"SELECT * FROM canonical_transactions WHERE id = {1}")
    db.get_transactions(2025)
'''
    assert [protected for _, _, protected in inventory(source, "synthetic.py")] == [
        False, True, False,
    ]
