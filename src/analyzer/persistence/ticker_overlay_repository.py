from __future__ import annotations

import json
from datetime import date
from pathlib import Path


_SOURCES = {"house_pdf", "gemini_ocr", "senate_efd"}
_RESOLVER_FIELDS = ("method_version", "sec_sha256", "snapshot_path")
_IDENTITY_FIELDS = (
    "doc_id",
    "source",
    "chamber",
    "source_record_id",
    "source_row_id",
    "ingestion_generation",
    "artifact_sha256",
    "transaction_date",
    "asset_description",
    "raw_asset_description",
    "instrument_type",
)
_FILL_FIELDS = set(_IDENTITY_FIELDS) | {
    "id",
    "ticker",
    "resolution_reason",
    "resolution_support",
}


def _read_manifest(path: str | Path) -> list[tuple]:
    with Path(path).open(encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict) or not isinstance(payload.get("resolver"), dict):
        raise ValueError("Ticker fill manifest requires resolver provenance")
    if not isinstance(payload.get("fills"), list):
        raise ValueError("Ticker fill manifest requires a fills list")

    resolver = payload["resolver"]
    missing = [
        name for name in _RESOLVER_FIELDS
        if not isinstance(resolver.get(name), str) or not resolver[name]
    ]
    if missing:
        raise ValueError("Resolver provenance is missing required fields: " + ", ".join(missing))
    provenance = json.dumps(resolver, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    rows = []
    seen = set()
    for index, fill in enumerate(payload["fills"]):
        if not isinstance(fill, dict):
            raise ValueError(f"Ticker fill {index} must be an object")
        missing = _FILL_FIELDS - fill.keys()
        if missing:
            raise ValueError(f"Ticker fill {index} is missing identity/result fields: " + ", ".join(sorted(missing)))

        transaction_id = fill["id"]
        if isinstance(transaction_id, bool) or not isinstance(transaction_id, int):
            raise ValueError(f"Ticker fill {index} id must be an integer")
        if transaction_id in seen:
            raise ValueError(f"Duplicate transaction id {transaction_id} in ticker fill manifest")
        seen.add(transaction_id)

        identity = [fill[name] for name in _IDENTITY_FIELDS]
        for position, (name, value) in enumerate(zip(_IDENTITY_FIELDS, identity, strict=True)):
            if name == "transaction_date":
                if value is not None:
                    if not isinstance(value, str):
                        raise ValueError(f"Ticker fill {index} transaction_date must be ISO text or null")
                    try:
                        identity[position] = date.fromisoformat(value)
                    except ValueError as error:
                        raise ValueError(f"Ticker fill {index} has an invalid transaction_date") from error
            elif value is not None and not isinstance(value, str):
                raise ValueError(f"Ticker fill {index} {name} must be text or null")

        if fill["source"] not in _SOURCES:
            raise ValueError(f"Ticker fill {index} has an unsupported source")
        ticker = fill["ticker"]
        if not isinstance(ticker, str) or not ticker or ticker.strip() != ticker:
            raise ValueError(f"Ticker fill {index} has an invalid ticker")
        reason = fill["resolution_reason"]
        support = fill["resolution_support"]
        if not isinstance(reason, str) or not reason:
            raise ValueError(f"Ticker fill {index} requires resolution_reason")
        if isinstance(support, bool) or not isinstance(support, int) or support < 0:
            raise ValueError(f"Ticker fill {index} requires a nonnegative integer resolution_support")
        rows.append((transaction_id, *identity, ticker, reason, support, provenance))
    return rows


class TickerOverlayRepository:
    """Append-only, knowledge-time overlay for resolver-derived ticker fills."""

    def __init__(self, conn):
        self.conn = conn

    def init_schema(self) -> None:
        self.conn.execute("CREATE SEQUENCE IF NOT EXISTS ticker_overlay_id_seq START 1")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS ticker_overlay (
                overlay_id BIGINT PRIMARY KEY DEFAULT nextval('ticker_overlay_id_seq'),
                transaction_id BIGINT NOT NULL,
                doc_id VARCHAR,
                source VARCHAR,
                chamber VARCHAR,
                source_record_id VARCHAR,
                source_row_id VARCHAR,
                ingestion_generation VARCHAR,
                artifact_sha256 VARCHAR,
                transaction_date DATE,
                asset_description VARCHAR,
                raw_asset_description VARCHAR,
                instrument_type VARCHAR,
                ticker VARCHAR NOT NULL,
                resolver_provenance JSON NOT NULL,
                resolution_reason VARCHAR NOT NULL,
                resolution_support INTEGER NOT NULL,
                applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

    def apply_ticker_fills(self, manifest: str | Path) -> dict[str, int]:
        """Fill tickers on the connection's current canonical rows; the caller scopes the date."""
        rows = _read_manifest(manifest)
        counts = {
            "manifest_rows": len(rows),
            "applied": 0,
            "already_applied": 0,
            "existing_ticker": 0,
            "stale": 0,
            "conflict": 0,
        }
        if not rows:
            return counts

        self.conn.execute("""
            CREATE TEMP TABLE ticker_fill_manifest (
                transaction_id BIGINT,
                doc_id VARCHAR,
                source VARCHAR,
                chamber VARCHAR,
                source_record_id VARCHAR,
                source_row_id VARCHAR,
                ingestion_generation VARCHAR,
                artifact_sha256 VARCHAR,
                transaction_date DATE,
                asset_description VARCHAR,
                raw_asset_description VARCHAR,
                instrument_type VARCHAR,
                ticker VARCHAR,
                resolution_reason VARCHAR,
                resolution_support INTEGER,
                resolver_provenance VARCHAR
            )
        """)
        try:
            self.conn.executemany(
                "INSERT INTO ticker_fill_manifest VALUES (" + ", ".join("?" for _ in range(16)) + ")",
                rows,
            )
            self.conn.execute("BEGIN TRANSACTION")
            try:
                comparisons = " AND ".join(
                    f"m.{field} IS NOT DISTINCT FROM c.{field}"
                    for field in _IDENTITY_FIELDS
                )
                states = self.conn.execute(f"""
                    SELECT m.transaction_id,
                           CASE
                             WHEN c.id IS NULL OR NOT ({comparisons}) THEN 'stale'
                             WHEN raw.ticker IS NOT NULL THEN 'existing_ticker'
                             WHEN c.ticker IS NULL THEN 'apply'
                             WHEN c.ticker = m.ticker THEN 'already_applied'
                             ELSE 'conflict'
                           END
                    FROM ticker_fill_manifest m
                    LEFT JOIN canonical_transactions c ON c.id = m.transaction_id
                    LEFT JOIN transactions raw ON raw.id = m.transaction_id
                    ORDER BY m.transaction_id
                """).fetchall()
                for _, state in states:
                    if state != "apply":
                        counts[state] += 1

                # Reject the complete snapshot rather than partially applying stale rows.
                if counts["stale"] or counts["conflict"]:
                    self.conn.execute("COMMIT")
                    return counts

                applied = self.conn.execute(f"""
                    INSERT INTO ticker_overlay (
                        transaction_id, doc_id, source, chamber, source_record_id,
                        source_row_id, ingestion_generation, artifact_sha256,
                        transaction_date, asset_description, raw_asset_description,
                        instrument_type, ticker, resolver_provenance,
                        resolution_reason, resolution_support, applied_at
                    )
                    SELECT m.transaction_id, m.doc_id, m.source, m.chamber,
                           m.source_record_id, m.source_row_id, m.ingestion_generation,
                           m.artifact_sha256, m.transaction_date, m.asset_description,
                           m.raw_asset_description, m.instrument_type, m.ticker,
                           CAST(m.resolver_provenance AS JSON), m.resolution_reason,
                           m.resolution_support, CURRENT_TIMESTAMP
                    FROM ticker_fill_manifest m
                    JOIN canonical_transactions c ON c.id = m.transaction_id
                    JOIN transactions raw ON raw.id = m.transaction_id
                    WHERE raw.ticker IS NULL
                      AND c.ticker IS NULL
                      AND {comparisons}
                    RETURNING transaction_id
                """).fetchall()
                applied_ids = [row[0] for row in applied]
                if applied_ids:
                    overlay_mismatch = " OR ".join(
                        f"ticker_overlay.{field} IS DISTINCT FROM m.{field}"
                        for field in _IDENTITY_FIELDS
                    )
                    self.conn.execute(f"""
                        DELETE FROM ticker_overlay
                        USING ticker_fill_manifest m
                        WHERE ticker_overlay.transaction_id = m.transaction_id
                          AND m.transaction_id IN (SELECT UNNEST(?))
                          AND ({overlay_mismatch})
                    """, [applied_ids])
                self.conn.execute("COMMIT")
                counts["applied"] = len(applied)
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
        finally:
            self.conn.execute("DROP TABLE IF EXISTS ticker_fill_manifest")
        return counts
