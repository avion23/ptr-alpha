import hashlib
import json
from datetime import date

import duckdb
import pytest

import analyzer.ticker_fill_model as model
from analyzer.ticker_fill_model import load_frozen_resolver


def fixture(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    train = [
        {"description": "Example Corp Common Stock", "ticker": "EX", "day": "2024-01-08", "instrument": "stock"},
        {"description": "Ford Motor Company", "ticker": "F", "day": "2024-01-08", "instrument": "Corporate Bond"},
    ]
    sec = {"0": {"cik_str": 1, "ticker": "EX", "title": "Example Corp"}}
    train_bytes, sec_bytes = json.dumps(train).encode(), json.dumps(sec).encode()
    (model_dir / "train.json").write_bytes(train_bytes)
    (model_dir / "sec-company-tickers.json").write_bytes(sec_bytes)
    snapshot = tmp_path / "reference.duckdb"
    with duckdb.connect(str(snapshot)) as conn:
        conn.execute("CREATE TABLE prices (ticker VARCHAR, date DATE, close DOUBLE)")
        conn.execute("INSERT INTO prices VALUES ('EX', DATE '2024-01-08', 10)")
    split_bytes = json.dumps({
        "snapshot": str(snapshot.resolve()),
        "sec_sha256": hashlib.sha256(sec_bytes).hexdigest(),
    }).encode()
    (model_dir / "split.json").write_bytes(split_bytes)
    return (model_dir, snapshot, hashlib.sha256(train_bytes).hexdigest(),
            hashlib.sha256(sec_bytes).hexdigest(), hashlib.sha256(split_bytes).hexdigest())


def test_loads_frozen_resolver_and_provenance_from_synthetic_snapshot(tmp_path, monkeypatch):
    model_dir, snapshot, train_hash, sec_hash, split_hash = fixture(tmp_path)
    monkeypatch.setattr(model, "_TRAIN_SHA256", train_hash)
    monkeypatch.setattr(model, "_SEC_SHA256", sec_hash)
    monkeypatch.setattr(model, "_SPLIT_SHA256", split_hash)

    resolver, provenance = load_frozen_resolver(model_dir, snapshot)

    assert resolver.resolve("Example Corp", date(2024, 1, 8), "stock").ticker == "EX"
    assert provenance == {
        "kind": "reconstruction",
        "accepted_model_revision": "8ab89a5e",
        "model_dir": str(model_dir.resolve()),
        "train_sha256": train_hash,
        "sec_sha256": sec_hash,
        "split_sha256": split_hash,
        "snapshot_path": str(snapshot.resolve()),
    }


def test_rejects_mismatched_snapshot_and_stale_inputs(tmp_path, monkeypatch):
    model_dir, snapshot, train_hash, sec_hash, split_hash = fixture(tmp_path)
    monkeypatch.setattr(model, "_TRAIN_SHA256", train_hash)
    monkeypatch.setattr(model, "_SEC_SHA256", sec_hash)
    monkeypatch.setattr(model, "_SPLIT_SHA256", split_hash)
    with pytest.raises(FileNotFoundError):
        load_frozen_resolver(model_dir / "missing", snapshot)
    with pytest.raises(ValueError, match="snapshot"):
        load_frozen_resolver(model_dir, tmp_path / "other.duckdb")

    monkeypatch.setattr(model, "_TRAIN_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="train.json hash"):
        load_frozen_resolver(model_dir, snapshot)

    monkeypatch.setattr(model, "_TRAIN_SHA256", train_hash)
    (model_dir / "sec-company-tickers.json").write_text("{}")
    with pytest.raises(ValueError, match="SEC ticker file hash"):
        load_frozen_resolver(model_dir, snapshot)

    (model_dir / "split.json").write_text("{}")
    with pytest.raises(ValueError, match="split.json hash"):
        load_frozen_resolver(model_dir, snapshot)
