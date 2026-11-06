"""Reconstruct the accepted frozen ticker resolver from its pinned inputs."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import duckdb

from analyzer.asset_ticker_map import _without_account_metadata, asset_reason
from analyzer.issuer_resolution import IssuerCatalog, IssuerNameResolver

ACCEPTED_MODEL_REVISION = "8ab89a5e"
_TRAIN_SHA256 = "04f9c4fef2b0f64f1c0f233d3962563f3f61dcf0081d80dcc3329dd5a70c8467"
_SEC_SHA256 = "a716516506b2ba47a483a9bf2d5f27a9721a980d8e2de6d4f6b5ba5a55dc30f9"
_SPLIT_SHA256 = "ebf0aa25e17b454cb8a557d4fb6b6d7dab80e8bee2b4f13ca8c4f75c2636f2cb"


def load_frozen_resolver(model_dir: Path, reference_snapshot: Path) -> tuple[IssuerNameResolver, dict]:
    model_dir, reference_snapshot = Path(model_dir), Path(reference_snapshot)
    train_path, sec_path, split_path = (model_dir / name for name in ("train.json", "sec-company-tickers.json", "split.json"))
    for path in (train_path, sec_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    split_bytes = split_path.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != _SPLIT_SHA256:
        raise ValueError("Frozen split.json hash mismatch")
    split = json.loads(split_bytes)
    if reference_snapshot.resolve() != Path(split["snapshot"]).resolve():
        raise ValueError("Reference snapshot does not match frozen split")
    if not reference_snapshot.is_file():
        raise FileNotFoundError(reference_snapshot)

    train_bytes, sec_bytes = train_path.read_bytes(), sec_path.read_bytes()
    train_hash, sec_hash = hashlib.sha256(train_bytes).hexdigest(), hashlib.sha256(sec_bytes).hexdigest()
    if train_hash != _TRAIN_SHA256:
        raise ValueError("Frozen train.json hash mismatch")
    if sec_hash != split["sec_sha256"] or sec_hash != _SEC_SHA256:
        raise ValueError("Frozen SEC ticker file hash mismatch")

    train, sec_rows = json.loads(train_bytes), json.loads(sec_bytes)
    if not isinstance(train, list) or not train or not isinstance(sec_rows, dict) or not sec_rows:
        raise ValueError("Frozen training or SEC ticker input is empty or malformed")
    with duckdb.connect(str(reference_snapshot), read_only=True, config={"threads": 2}) as conn:
        price_days = dict(conn.execute("""SELECT ticker,
            list(CAST(date - DATE '1970-01-01' AS INTEGER) ORDER BY date)
            FROM prices WHERE isfinite(close) AND close > 0 GROUP BY ticker""").fetchall())
    if not price_days:
        raise ValueError("Frozen reference snapshot has no positive-close price days")

    pairs = [(row["description"], row["ticker"], date.fromisoformat(row["day"]) if row.get("day") else None,
              row["instrument"] or "") for row in train
             if asset_reason(_without_account_metadata(row["description"]), row["instrument"] or "") is None]
    if not pairs:
        raise ValueError("Frozen train.json has no usable training examples")
    resolver = IssuerNameResolver(pairs, IssuerCatalog(sec_rows.values(), price_days))
    return resolver, {
        "kind": "reconstruction",
        "accepted_model_revision": ACCEPTED_MODEL_REVISION,
        "model_dir": str(model_dir.resolve()),
        "train_sha256": train_hash,
        "sec_sha256": sec_hash,
        "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "snapshot_path": str(reference_snapshot.resolve()),
    }
