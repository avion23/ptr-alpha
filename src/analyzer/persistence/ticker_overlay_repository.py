from __future__ import annotations

import csv
from datetime import date
from pathlib import Path


_SOURCES = {"house_pdf", "gemini_ocr", "senate_efd"}
_MANIFEST_COLUMNS = {
    "id",
    "doc_id",
    "source",
    "chamber",
    "source_record_id",
    "source_row_id",
    "ingestion_generation",
    "artifact_sha256",
    "trade_date",
    "description",
    "raw_description",
    "ticker",
}
_IDENTITY_COLUMNS = (
    ("doc_id", "doc_id", "doc_id"),
    ("source", "source", "source"),
    ("chamber", "chamber", "chamber"),
    ("source_record_id", "source_record_id", "source_record_id"),
    ("source_row_id", "source_row_id", "source_row_id"),
    ("ingestion_generation", "ingestion_generation", "ingestion_generation"),
    ("artifact_sha256", "artifact_sha256", "artifact_sha256"),
    ("transaction_date", "transaction_date", "trade_date"),
    ("asset_description", "asset_description", "description"),
    ("raw_asset_description", "raw_asset_description", "raw_description"),
)


def _cell(value: str | None) -> str | None:
    return value if value not in (None, "") else None


def _read_manifest(path: str | Path) -> list[tuple]:
    with Path(path).open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        columns = set(reader.fieldnames or ())
        missing = _MANIFEST_COLUMNS - columns
        if missing:
            raise ValueError(
                "Ticker fill manifest is missing identity columns: "
                + ", ".join(sorted(missing))
            )

        rows = []
        seen = set()
        for line, row in enumerate(reader, start=2):
            try:
                transaction_id = int(row["id"])
                trade_date = date.fromisoformat(row["trade_date"]) if row["trade_date"] else None
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid ticker fill identity on manifest line {line}") from error
            if transaction_id in seen:
                raise ValueError(f"Duplicate transaction id {transaction_id} in ticker fill manifest")
            seen.add(transaction_id)

            ticker = row["ticker"].strip()
            if not ticker:
                raise ValueError(f"Missing ticker on manifest line {line}")
            identity = list(
                _cell(row[manifest_name])
                for _, _, manifest_name in _IDENTITY_COLUMNS
            )
            identity[7] = trade_date
            if identity[1] not in _SOURCES:
                raise ValueError(f"Unsupported ticker fill source on manifest line {line}")
            rows.append((transaction_id, *identity, ticker))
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
                ticker VARCHAR NOT NULL,
                applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

    def apply_ticker_fills(self, manifest: str | Path, *, canonical_as_of) -> dict[str, int]:
        rows = _read_manifest(manifest)
        counts = {
            "manifest_rows": len(rows),
            "applied": 0,
            "already_applied": 0,
            "existing_ticker": 0,
            "stale": 0,
            "conflict": 0,
        }
        with canonical_as_of(date.today()):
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
                    ticker VARCHAR
                )
            """)
            try:
                self.conn.executemany(
                    "INSERT INTO ticker_fill_manifest VALUES (" + ", ".join("?" for _ in range(12)) + ")",
                    rows,
                )
                self.conn.execute("BEGIN TRANSACTION")
                try:
                    comparisons = " AND ".join(
                        f"m.{stage_name} IS NOT DISTINCT FROM c.{canonical_name}"
                        for stage_name, canonical_name, _ in _IDENTITY_COLUMNS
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

                    # A stale row or contradictory existing overlay invalidates
                    # the batch; don't partially apply a stale snapshot.
                    if counts["stale"] or counts["conflict"]:
                        self.conn.execute("COMMIT")
                        return counts

                    applied = self.conn.execute(f"""
                        INSERT INTO ticker_overlay (
                            transaction_id, doc_id, source, chamber, source_record_id,
                            source_row_id, ingestion_generation, artifact_sha256,
                            transaction_date, asset_description, raw_asset_description,
                            ticker, applied_at
                        )
                        SELECT m.transaction_id, m.doc_id, m.source, m.chamber,
                               m.source_record_id, m.source_row_id, m.ingestion_generation,
                               m.artifact_sha256, m.transaction_date, m.asset_description,
                               m.raw_asset_description, m.ticker, CURRENT_TIMESTAMP
                        FROM ticker_fill_manifest m
                        JOIN canonical_transactions c ON c.id = m.transaction_id
                        JOIN transactions raw ON raw.id = m.transaction_id
                        WHERE raw.ticker IS NULL
                          AND c.ticker IS NULL
                          AND {comparisons}
                        RETURNING transaction_id
                    """).fetchall()
                    self.conn.execute("COMMIT")
                    counts["applied"] = len(applied)
                except Exception:
                    self.conn.execute("ROLLBACK")
                    raise
            except Exception:
                # The connection owns no persistent writes before the batch
                # transaction; this handles failures during temporary staging.
                raise
            finally:
                self.conn.execute("DROP TABLE IF EXISTS ticker_fill_manifest")
        return counts
