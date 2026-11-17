"""Contract tests for the recommend decision-receipt ledger.

From the contract (src/analyzer/decision_receipts.py docstrings): identical
content is an idempotent no-op; different content on a date gets its own
receipt and ledger line; the ledger is a hash chain that detects any
tampering; appending preserves earlier lines byte-for-byte.
"""

from pathlib import Path
import json
import os

import pandas as pd
import pytest

from analyzer.decision_receipts import (
    LedgerError,
    date_index,
    record_recommend_decision,
    verify_decision,
)


def ranked_frame(seed: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": [f"T{seed}A", f"T{seed}B"],
            "edge": [1.5 + seed, 0.5],
            "buyers": ["member one(+0.40) member two(+1.10)", "member three(+0.20)"],
            "ratio": [0.95, float("nan")],
            "below_entry": [True, "no_current"],
        }
    )


def header(seed: int) -> dict:
    return {
        "mu": -0.217,
        "tau": 1.351,
        "sigma": 14.267,
        "between_member_variance_detected": True,
        "funnel": {"purchase_rows": 11, "eligible_rows": 3},
        "snapshot_path": "/snap/test.duckdb",
        "roster_label": "packaged",
        "episodes": 100 + seed,
        "active_purchases": 9,
        "active_call_options": 2,
        "active_sales": 5,
        "stocks_with_signal": 2,
        "shown_rows": 2,
    }


def test_first_receipt_creates_chain_and_verifies(tmp_path: Path):
    path = record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    assert path.exists() and path.read_text() != ""
    ledger = (tmp_path / "recommendations" / "receipts.log").read_text().splitlines()
    assert len(ledger) == 1
    entry = json.loads(ledger[0])
    assert entry["prev_line_hash"] == "0" * 64
    assert entry["decision_date"] == "2026-11-16"
    result = verify_decision(path)
    assert result["agreement"] and result["replay"]["status"] == "integrity-only"


def test_short_ledger_write_completes_line_and_publication(tmp_path, monkeypatch):
    import analyzer.decision_receipts as receipts

    real_write = receipts.os.write
    buffers = []

    def short_first_write(fd, buffer):
        buffers.append(bytes(buffer))
        return real_write(fd, buffer[:7] if len(buffers) == 1 else buffer)

    monkeypatch.setattr(receipts.os, "write", short_first_write)
    first = record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    log = tmp_path / "recommendations" / "receipts.log"
    assert len(buffers) >= 2
    assert log.read_bytes() == buffers[0]
    assert log.read_bytes().endswith(b"\n")
    assert verify_decision(first)["agreement"]
    second = record_recommend_decision(tmp_path, "2026-11-17", ranked_frame(2), header(2))
    assert verify_decision(second)["agreement"]


def test_zero_progress_ledger_write_raises(tmp_path, monkeypatch):
    import analyzer.decision_receipts as receipts

    monkeypatch.setattr(receipts.os, "write", lambda fd, buffer: 0)
    with pytest.raises(LedgerError, match="wrote no bytes"):
        record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))


def test_identical_rerun_is_idempotent_no_op(tmp_path: Path):
    first = record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    before = (tmp_path / "recommendations" / "receipts.log").read_text()
    second = record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    assert first == second
    assert (tmp_path / "recommendations" / "receipts.log").read_text() == before
    assert len(date_index(tmp_path, "2026-11-16")) == 1


def test_different_content_same_date_gets_own_line_and_chain_links(tmp_path: Path):
    record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(2), header(2))
    record_recommend_decision(tmp_path, "2026-11-17", ranked_frame(3), header(3))
    ledger = (tmp_path / "recommendations" / "receipts.log").read_text().splitlines()
    assert len(ledger) == 3
    assert sorted(date_index(tmp_path, "2026-11-16")) != []
    entries = [json.loads(line) for line in ledger]
    assert entries[0]["decision_date"] == "2026-11-16"
    assert entries[2]["decision_date"] == "2026-11-17"
    for path_ in (tmp_path / "recommendations").rglob("*.json"):
        assert verify_decision(path_)["agreement"]


def test_appending_preserves_earlier_lines_byte_for_byte(tmp_path: Path):
    log = tmp_path / "recommendations" / "receipts.log"
    record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    before = log.read_bytes()
    record_recommend_decision(tmp_path, "2026-11-17", ranked_frame(2), header(2))
    after = log.read_bytes()
    assert after.startswith(before)


def test_tampered_history_breaks_verification_and_blocks_publication(tmp_path: Path):
    """Tampering line 1 of a two-line chain rewrites its line_hash; line 2's
    prev_line_hash then no longer matches — the loud, documented detection."""
    record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    record_recommend_decision(tmp_path, "2026-11-17", ranked_frame(2), header(2))
    log = tmp_path / "recommendations" / "receipts.log"
    lines = log.read_text().splitlines()
    entry = json.loads(lines[0])
    entry["published_at"] = "2030-01-01T00:00:00Z"
    canonical = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    lines[0] = canonical
    log.write_text("\n".join(lines) + "\n")
    receipt = next((tmp_path / "recommendations" / "2026-11-16").glob("*.json"))
    result = verify_decision(receipt)
    assert not result["agreement"]
    assert any("breaks the hash chain" in m for m in result["mismatches"])
    with pytest.raises(LedgerError):
        record_recommend_decision(tmp_path, "2026-11-18", ranked_frame(4), header(4))


def test_receipt_collision_is_detected(tmp_path: Path):
    path = record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    path.chmod(0o644)
    content = path.read_text()
    rewritten = json.loads(content)
    del rewritten["git_sha"]
    path.write_text(
        json.dumps(rewritten, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    from analyzer.decision_receipts import DecisionConflict

    with pytest.raises(DecisionConflict):
        record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))


def test_nan_and_nat_freeze_replay_safe(tmp_path: Path):
    frame = ranked_frame(1)
    frame.loc[0, "ratio"] = float("nan")
    path = record_recommend_decision(tmp_path, "2026-11-16", frame, header(1))
    assert verify_decision(path)["agreement"]


@pytest.mark.parametrize("damage", ["blank_line", "unterminated_line"])
def test_malformed_line_boundaries_block_append_without_changing_ledger(tmp_path, damage):
    record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    log = tmp_path / "recommendations" / "receipts.log"
    text = log.read_text()
    damaged = text + "\n" if damage == "blank_line" else text.rstrip("\n")
    log.write_text(damaged)
    with pytest.raises(LedgerError):
        record_recommend_decision(tmp_path, "2026-11-17", ranked_frame(2), header(2))
    assert log.read_text() == damaged


def test_short_writes_still_publish_one_complete_ledger_line(tmp_path, monkeypatch):
    write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: write(fd, data[:17]))
    path = record_recommend_decision(tmp_path, "2026-11-16", ranked_frame(1), header(1))
    assert verify_decision(path)["agreement"]


def test_reusing_manifest_does_not_change_content_address(tmp_path):
    from analyzer.decision_receipts import _publish

    manifest = {"decision_date": "2026-11-16", "kind": "test"}
    original = dict(manifest)
    first = _publish(tmp_path, manifest)
    second = _publish(tmp_path, manifest)
    assert manifest == original
    assert first == second
    assert len(date_index(tmp_path, "2026-11-16")) == 1


def test_receipt_failure_does_not_withhold_recommendation(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from typer.testing import CliRunner
    from analyzer.cli import app
    from .test_member_score import simulate

    episodes, _ = simulate(n_persons=4)
    episodes["option"] = False
    funnel = header(1)["funnel"] | {
        "invalid_dates": 0, "below_ptr_floor": 0, "no_person_id": 0,
        "no_person_id_by_reason": {}, "excluded_by_reason": {}, "option_rows": {}, "episodes": len(episodes),
        "episodes_scanned": 0,
        "row_quality": {part: {"rows": 0, "usable": 0, "no_person_id": 0, "no_ticker": 0, "no_price_series": 0}
                          for part in ("all", "electronic", "scanned")},
    }
    db = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(
        "analyzer.cli._load_member_score_inputs",
        lambda *args: (episodes, {}, funnel, "snapshot", "test roster", db),
    )
    monkeypatch.setattr("analyzer.member_score_data.load_roster", lambda *args: ([], "test"))
    monkeypatch.setattr(
        "analyzer.member_score_data.load_sale_episodes",
        lambda *args: (episodes.iloc[:0], {"episodes": 0, "excluded_by_reason": {}}),
    )
    monkeypatch.setattr(
        "analyzer.member_score_data.latest_closes",
        lambda db, tickers, day: pd.Series(95.0, index=tickers),
    )

    def fail(*args, **kwargs):
        raise LedgerError("broken ledger")

    monkeypatch.setattr("analyzer.decision_receipts.record_recommend_safely", fail)
    result = CliRunner().invoke(app, [
        "recommend", "--as-of", "2018-12-01", "--data-dir", str(tmp_path),
    ])
    assert isinstance(result.exception, LedgerError)
    assert "entry_ref" in result.output and "T33_0" in result.output
