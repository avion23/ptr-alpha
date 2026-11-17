import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from analyzer.ticker_fill_model import Fill
from analyzer.cli import app
from analyzer.persistence.database import Database
from analyzer.persistence.ownership import publication_state


@pytest.mark.parametrize("stale", [False, True])
def test_fill_tickers_publishes_only_source_matching_batches(tmp_path, monkeypatch, stale):
    path = tmp_path / "congress.duckdb"
    with Database(path) as db:
        rows = [
            dict(source_record_id="missing", ticker=None, instrument_type="stock"),
            dict(source_record_id="existing", ticker="ORIG", instrument_type="stock"),
            dict(source_record_id="bond", ticker=None, instrument_type="bond"),
        ]
        for row in rows:
            row.update(member="Jane Doe", chamber="senate", source_row_id="1",
                       transaction_date=date(2024, 6, 4), disclosure_date=date(2024, 6, 12),
                       transaction_type="Purchase", asset_description="Example Corp", raw_asset_description="")
        db.upsert_transactions(pd.DataFrame(rows), source="senate_efd")
        before = db.conn.execute("SELECT * FROM transactions ORDER BY id").fetchall()

    calls = []

    provenance = dict(method_version="name-fill-v2", sec_sha256="b" * 64, snapshot_path=str(tmp_path))

    def fill(description, day, instrument, candidate):
        calls.append((description, day, instrument))
        return (Fill("EX", "sec_exact", 7), "ok") if instrument == "stock" else (None, "debt")

    monkeypatch.setattr("analyzer.ticker_fill_model.load_filler",
                        lambda *_: (SimpleNamespace(fill=fill), provenance))
    if stale:
        apply = Database.apply_ticker_fills

        def changed_source(db, manifest, as_of):
            db.conn.execute("UPDATE transactions SET instrument_type='option' WHERE source_record_id='missing'")
            return apply(db, manifest, as_of)

        monkeypatch.setattr(Database, "apply_ticker_fills", changed_source)
    manifest = tmp_path / "fills.json"
    result = CliRunner().invoke(app, [
        "fill-tickers", "--data-dir", str(tmp_path), "--manifest", str(manifest),
    ])

    if stale:
        assert result.exit_code == 1, result.output
        assert json.loads(result.stdout)["overlay"]["stale"] == 1
        assert "rejected" in result.stderr
        assert not (tmp_path / "congress.duckdb.snapshots").exists()
        assert not publication_state(path)["owner_active"]
        with Database(path) as db:
            assert db.conn.execute("SELECT COUNT(*) FROM ticker_overlay").fetchone() == (0,)
        return

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["rows_considered"] == 2
    assert report["overlay"]["applied"] == 1
    assert len(calls) == 2
    saved = json.loads(manifest.read_text())
    assert saved["resolver"] == provenance
    assert len(saved["fills"]) == 1
    assert saved["fills"][0]["raw_asset_description"] == ""
    assert saved["fills"][0]["resolution_reason"] == "sec_exact"
    assert len(list((tmp_path / "congress.duckdb.snapshots").glob("*.duckdb"))) == 1
    assert not publication_state(path)["owner_active"]
    with Database(path, read_only=True) as db:
        assert db.conn.execute("SELECT * FROM transactions ORDER BY id").fetchall() == before
        assert db.conn.execute("""SELECT source_record_id, ticker FROM canonical_transactions
                                  ORDER BY source_record_id""").fetchall() == [
            ("bond", None), ("existing", "ORIG"), ("missing", "EX"),
        ]


def test_fill_tickers_never_overwrites_an_existing_manifest(tmp_path, monkeypatch):
    manifest = tmp_path / "fills.json"
    manifest.write_text("user content")

    def unexpected(*_):
        raise AssertionError("existing manifest must be rejected before loading or writing")

    monkeypatch.setattr("analyzer.ticker_fill_model.load_filler", unexpected)
    result = CliRunner().invoke(app, [
        "fill-tickers", "--data-dir", str(tmp_path), "--manifest", str(manifest),
    ])
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert manifest.read_text() == "user content"
    assert not (tmp_path / "congress.duckdb").exists()


def test_fill_tickers_publishes_nothing_when_no_fill_applies(tmp_path, monkeypatch):
    path = tmp_path / "congress.duckdb"
    with Database(path) as db:
        row = dict(source_record_id="bond", ticker=None, instrument_type="bond", member="Jane Doe",
                   chamber="senate", source_row_id="1", transaction_date=date(2024, 6, 4),
                   disclosure_date=date(2024, 6, 12), transaction_type="Purchase",
                   asset_description="Example Corp", raw_asset_description="")
        db.upsert_transactions(pd.DataFrame([row]), source="senate_efd")
    monkeypatch.setattr(
        "analyzer.ticker_fill_model.load_filler",
        lambda *_: (SimpleNamespace(fill=lambda *args: (None, "debt")), dict(method_version="name-fill-v2", sec_sha256="b" * 64, snapshot_path=str(tmp_path))),
    )
    result = CliRunner().invoke(app, [
        "fill-tickers", "--data-dir", str(tmp_path), "--manifest", str(tmp_path / "fills.json"),
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["overlay"]["applied"] == 0 and report["snapshot"] is None
    assert not (tmp_path / "congress.duckdb.snapshots").exists()
