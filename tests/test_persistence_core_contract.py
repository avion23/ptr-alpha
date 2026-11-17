"""Persistence boundary regressions; all effects are confined to temporary storage."""
import os
from datetime import date
from pathlib import Path

import pytest

from analyzer.decision_receipts import LedgerError, _publish
from analyzer.ocr.contracts import ExtractionOutcome, ResultBundle
from analyzer.persistence.database import Database
from analyzer.persistence.ownership import publication_pointer
from .test_gemini_ocr import _bound_work


@pytest.mark.parametrize("damage", ["carriage_return", "invalid_utf8"])
def test_invalid_ledger_bytes_refuse_append(tmp_path, damage):
    _publish(tmp_path, {"decision_date": "2026-11-16", "kind": "test"})
    log = tmp_path / "recommendations" / "receipts.log"
    original = log.read_bytes()
    broken = original[:-1] + b"\r" if damage == "carriage_return" else b"\xff\n"
    log.write_bytes(broken)
    with pytest.raises(LedgerError):
        _publish(tmp_path, {"decision_date": "2026-11-17", "kind": "test"})
    assert log.read_bytes() == broken


def test_snapshot_reopen_preserves_nested_historical_scope(tmp_path):
    with Database(tmp_path / "scope.duckdb") as db:
        db.conn.execute("""INSERT INTO transactions
            (doc_id, source, created_at) VALUES ('later', 'senate_efd', '2026-11-17')""")
        with db.canonical_as_of(date(2026, 11, 16)):
            assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions").fetchone()[0] == 0
            db.publish_snapshot()
            assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions").fetchone()[0] == 0
            with db.canonical_as_of(date(2026, 11, 17)):
                assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions").fetchone()[0] == 1
            assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions").fetchone()[0] == 0
        assert db.conn.execute("SELECT COUNT(*) FROM canonical_transactions").fetchone()[0] == 1


def test_snapshot_directory_is_durable_before_pointer_replace(tmp_path, monkeypatch):
    path = tmp_path / "durable.duckdb"
    directory = path.with_suffix(".duckdb.snapshots")
    pointer = publication_pointer(path)
    events = []
    fsync, replace = os.fsync, os.replace

    def sync(fd):
        events.append(("sync", Path(os.readlink(f"/proc/self/fd/{fd}"))))
        return fsync(fd)

    def rename(source, target):
        events.append(("replace", Path(target)))
        return replace(source, target)

    with Database(path) as db:
        monkeypatch.setattr(os, "fsync", sync)
        monkeypatch.setattr(os, "replace", rename)
        db.publish_snapshot()
    assert events.index(("sync", directory)) < events.index(("replace", pointer))
    publication = events.index(("replace", pointer))
    assert ("sync", pointer.parent) in events[:publication]
    assert ("sync", pointer.parent) in events[publication + 1:]


def test_receipt_path_cannot_be_substituted(tmp_path):
    with Database(":memory:") as db:
        work = _bound_work(tmp_path)
        db.work.register(work)
        claimed = db.work.claim(work.task_id)
        bundle = ResultBundle(claimed, ExtractionOutcome.NEEDS_REVIEW, [])
        db.work.register_result(bundle, str(tmp_path / "original.json"))
        receipt = db.work.pending_results()[0]
        substituted = {**receipt, "path": str(tmp_path / "other.json")}
        with pytest.raises(ValueError, match="path"):
            db.work.validate_receipt(substituted)
        assert db.work.validate_receipt(receipt) == claimed
        db.work.finish(receipt, "needs_review")
        with pytest.raises(ValueError, match="path"):
            db.work.validate_receipt(substituted)
