import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from analyzer.asset_ticker_map import AssetResolution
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

    def resolve(description, day, instrument):
        calls.append((description, day, instrument))
        return AssetResolution("EX", "longest_usable_class", 7) if instrument == "stock" else AssetResolution(None, "non_equity")

    reference = tmp_path / "reference.duckdb"
    provenance = dict(kind="reconstruction", accepted_model_revision="8ab89a5e",
                      train_sha256="a" * 64, sec_sha256="b" * 64, split_sha256="c" * 64,
                      snapshot_path=str(reference), model_dir=str(tmp_path / "model"))
    monkeypatch.setattr("analyzer.ticker_fill_model.load_frozen_resolver",
                        lambda *_: (SimpleNamespace(resolve=resolve), provenance))
    if stale:
        apply = Database.apply_ticker_fills

        def changed_source(db, manifest):
            db.conn.execute("UPDATE transactions SET instrument_type='option' WHERE source_record_id='missing'")
            return apply(db, manifest)

        monkeypatch.setattr(Database, "apply_ticker_fills", changed_source)
    manifest = tmp_path / "fills.json"
    result = CliRunner().invoke(app, [
        "fill-tickers", "--data-dir", str(tmp_path), "--model-dir", str(tmp_path / "model"),
        "--reference-snapshot", str(reference), "--manifest", str(manifest),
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
    assert saved["fills"][0]["resolution_support"] == 7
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

    monkeypatch.setattr("analyzer.ticker_fill_model.load_frozen_resolver", unexpected)
    result = CliRunner().invoke(app, [
        "fill-tickers", "--data-dir", str(tmp_path), "--model-dir", str(tmp_path / "model"),
        "--reference-snapshot", str(tmp_path / "reference.duckdb"), "--manifest", str(manifest),
    ])
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert manifest.read_text() == "user content"
    assert not (tmp_path / "congress.duckdb").exists()
