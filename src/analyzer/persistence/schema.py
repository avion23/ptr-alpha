"""Table definitions and idempotent migrations for the canonical database."""

from __future__ import annotations

import duckdb

from analyzer.persistence.parse_run_repository import backfill_parse_run_sources
from analyzer.row_history import archive_rows

_SOURCE_REPORTS_COLUMNS = """
    ingestion_generation VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    chamber VARCHAR NOT NULL,
    source_record_id VARCHAR NOT NULL,
    report_path VARCHAR,
    member VARCHAR,
    official_filing_date DATE,
    outcome VARCHAR NOT NULL CHECK (
        outcome IN ('parsed', 'no_txs', 'paper_only', 'unavailable', 'failed')
    ),
    artifact_sha256 VARCHAR,
    landing_sha256 VARCHAR,
    paper_artifact_url VARCHAR,
    paper_artifact_sha256 VARCHAR,
    error_message VARCHAR,
    raw_row_count INTEGER NOT NULL,
    accepted_row_count INTEGER NOT NULL,
    rejected_row_count INTEGER NOT NULL,
    UNIQUE (ingestion_generation, source, chamber, source_record_id)
"""


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    """Create missing tables and bring an older database up to the current columns."""
    _init_metadata_table(conn)
    _init_house_archive_tables(conn)
    _init_pdf_tables(conn)
    _init_source_reports_table(conn)
    # DuckDB retains a dropped unique index's checks until commit.
    for index in ("idx_tx_unique", "idx_tx_unique_v2", "idx_tx_unique_v3"):
        conn.execute(f"DROP INDEX IF EXISTS {index}")
    conn.execute("BEGIN TRANSACTION")
    try:
        _init_transactions_table(conn)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    _init_prices_table(conn)
    _init_dividends_table(conn)


def _init_metadata_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS metadata (
            doc_id VARCHAR PRIMARY KEY,
            archive_year INTEGER,
            first_name VARCHAR,
            last_name VARCHAR,
            filing_date TIMESTAMP,
            filing_type VARCHAR,
            fetched_at TIMESTAMP
        )
    """)
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info('metadata')").fetchall()
    }
    if "archive_year" not in columns:
        conn.execute("ALTER TABLE metadata ADD COLUMN archive_year INTEGER")
    # No index on archive_year. metadata is ~33k rows (a seq scan is
    # microseconds), and on DuckDB 1.5.5 the ART index corrupts under the
    # bulk delete/upsert cycle in MetadataRepository.replace_archive: the
    # index silently stops matching rows the table still holds, so
    # `WHERE archive_year = ?` returns fewer rows than `GROUP BY` sees,
    # and replace_archive then reads a stale id set through the same
    # index. Dropping it removes the failure class entirely.
    conn.execute("DROP INDEX IF EXISTS idx_metadata_archive_year")


def _init_house_archive_tables(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS house_archive_generations (
            archive_year INTEGER,
            generation_id VARCHAR,
            metadata_sha256 VARCHAR,
            metadata_http_status INTEGER,
            metadata_etag VARCHAR,
            metadata_last_modified VARCHAR,
            metadata_count INTEGER,
            ptr_count INTEGER,
            parse_status VARCHAR DEFAULT 'incomplete',
            promoted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (archive_year, generation_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS house_generation_metadata (
            archive_year INTEGER,
            generation_id VARCHAR,
            doc_id VARCHAR,
            first_name VARCHAR,
            last_name VARCHAR,
            filing_date TIMESTAMP,
            filing_type VARCHAR,
            fetched_at TIMESTAMP,
            PRIMARY KEY (archive_year, generation_id, doc_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS house_pdf_artifacts (
            archive_year INTEGER,
            doc_id VARCHAR,
            generation_id VARCHAR,
            artifact_sha256 VARCHAR,
            http_status INTEGER,
            etag VARCHAR,
            last_modified VARCHAR,
            content_length BIGINT,
            acquired_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (archive_year, doc_id, generation_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS house_archive_quarantine (
            archive_year INTEGER,
            doc_id VARCHAR,
            generation_id VARCHAR,
            reason VARCHAR,
            artifact_sha256 VARCHAR,
            quarantine_path VARCHAR,
            removed_house_rows INTEGER,
            quarantined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS house_transaction_quarantine (
            archive_year INTEGER,
            doc_id VARCHAR,
            generation_id VARCHAR,
            transaction_id BIGINT,
            transaction_json JSON,
            reason VARCHAR,
            quarantined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    generation_columns = {
        row[1]
        for row in conn.execute(
            "PRAGMA table_info('house_archive_generations')"
        ).fetchall()
    }
    if "parse_status" not in generation_columns:
        conn.execute(
            "ALTER TABLE house_archive_generations "
            "ADD COLUMN parse_status VARCHAR DEFAULT 'incomplete'"
        )
    if "completed_at" not in generation_columns:
        conn.execute("ALTER TABLE house_archive_generations ADD COLUMN completed_at TIMESTAMP")


def _init_transactions_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE SEQUENCE IF NOT EXISTS tx_id_seq START 1
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY DEFAULT nextval('tx_id_seq'),
            doc_id VARCHAR,
            member VARCHAR,
            ticker VARCHAR,
            transaction_date DATE,
            disclosure_date DATE,
            transaction_type VARCHAR,
            owner_code VARCHAR,
            amount_raw VARCHAR,
            amount_midpoint DOUBLE,
            instrument_type VARCHAR,
            strike_price DOUBLE,
            expiry_date VARCHAR,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            chamber VARCHAR,
            source_record_id VARCHAR,
            source_row_id VARCHAR,
            official_filing_date DATE,
            available_date DATE,
            notification_date DATE,
            amends_source_record_id VARCHAR,
            raw_transaction_subtype VARCHAR,
            ticker_origin VARCHAR,
            raw_asset_class VARCHAR,
            raw_asset_description VARCHAR,
            ingestion_generation VARCHAR,
            artifact_sha256 VARCHAR
        )
    """)
    conn.execute("DROP INDEX IF EXISTS idx_tx_unique")
    conn.execute("DROP INDEX IF EXISTS idx_tx_unique_v2")
    conn.execute("DROP INDEX IF EXISTS idx_tx_unique_v3")
    _ensure_transaction_columns(conn)
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_tx_source_row_unique "
        "ON transactions(source, chamber, source_record_id, source_row_id, ingestion_generation)"
    )

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tx_year ON transactions(EXTRACT(YEAR FROM disclosure_date))"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tx_ticker ON transactions(ticker)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tx_member ON transactions(member)"
    )
    conn.execute("CREATE TABLE IF NOT EXISTS transaction_versions AS "
                      "SELECT *, CURRENT_TIMESTAMP AS retired_at FROM transactions WHERE FALSE")


def _ensure_transaction_columns(conn: duckdb.DuckDBPyConnection) -> None:
    existing_columns = {
        row[1]
        for row in conn.execute("PRAGMA table_info('transactions')").fetchall()
    }
    required_columns = {
        "acceptance_datetime": "TIMESTAMP",
        "owner_code": "VARCHAR",
        "amount_raw": "VARCHAR",
        "amount_midpoint": "DOUBLE",
        "instrument_type": "VARCHAR",
        "strike_price": "DOUBLE",
        "expiry_date": "VARCHAR",
        "asset_description": "VARCHAR",
        "source": "VARCHAR",
        "chamber": "VARCHAR",
        "source_record_id": "VARCHAR",
        "source_row_id": "VARCHAR",
        "source_report_path": "VARCHAR",
        "member_key": "VARCHAR",
        "chamber_member_key": "VARCHAR",

        "official_filing_date": "DATE",
        "available_date": "DATE",
        "notification_date": "DATE",
        "amends_source_record_id": "VARCHAR",
        "raw_transaction_subtype": "VARCHAR",
        "ticker_origin": "VARCHAR",
        "raw_ticker": "VARCHAR",
        "ticker_candidate": "VARCHAR",
        "raw_asset_class": "VARCHAR",
        "raw_asset_description": "VARCHAR",
        "raw_owner": "VARCHAR",

        "ingestion_generation": "VARCHAR",
        "artifact_sha256": "VARCHAR",
    }
    for column, column_type in required_columns.items():
        if column not in existing_columns:
            conn.execute(
                f"ALTER TABLE transactions ADD COLUMN {column} {column_type}"
            )
            tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
            if "transaction_versions" in tables:
                conn.execute(
                    f"ALTER TABLE transaction_versions ADD COLUMN {column} {column_type}"
                )
                # Archives use SELECT *: retired_at must remain last.
                conn.execute(
                    "CREATE OR REPLACE TABLE transaction_versions AS "
                    "SELECT * EXCLUDE (retired_at), retired_at FROM transaction_versions"
                )

    archive_rows(conn, "transactions", """source IS NULL AND (doc_id IN (
        SELECT doc_id FROM pdf_parse_runs WHERE parser_version LIKE 'v4-gemini%')
        OR doc_id LIKE 'ct-%')""")
    conn.execute("""
        UPDATE transactions
        SET source = 'gemini_ocr', created_at = CURRENT_TIMESTAMP
        WHERE source IS NULL
          AND doc_id IN (
              SELECT doc_id FROM pdf_parse_runs
              WHERE parser_version LIKE 'v4-gemini%'
          )
    """)
    conn.execute("""
        UPDATE transactions
        SET source = 'capitol_trades', created_at = CURRENT_TIMESTAMP
        WHERE source IS NULL
          AND doc_id LIKE 'ct-%'
    """)


def _init_pdf_tables(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS pdf_parse_runs (
            doc_id VARCHAR,
            year INTEGER,
            parser_version VARCHAR,
            status VARCHAR,
            engines_attempted VARCHAR,
            raw_row_count INTEGER,
            transaction_count INTEGER,
            error_message VARCHAR,
            artifact_sha256 VARCHAR,
            ingestion_generation VARCHAR,
            parsed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    columns = {
        row[1]
        for row in conn.execute(
            "PRAGMA table_info('pdf_parse_runs')"
        ).fetchall()
    }
    if "artifact_sha256" not in columns:
        conn.execute(
            "ALTER TABLE pdf_parse_runs ADD COLUMN artifact_sha256 VARCHAR"
        )
    if "ingestion_generation" not in columns:
        conn.execute(
            "ALTER TABLE pdf_parse_runs "
            "ADD COLUMN ingestion_generation VARCHAR"
        )
    if "rowset_created_at" not in columns:
        conn.execute("ALTER TABLE pdf_parse_runs ADD COLUMN rowset_created_at TIMESTAMP")
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        if "parse_run_versions" in tables:
            conn.execute("ALTER TABLE parse_run_versions ADD COLUMN rowset_created_at TIMESTAMP")
            # Keep INSERT ... SELECT * archives in base-table column order.
            conn.execute("CREATE OR REPLACE TABLE parse_run_versions AS SELECT * EXCLUDE (retired_at), retired_at FROM parse_run_versions")
    if "source" not in columns:
        conn.execute("ALTER TABLE pdf_parse_runs ADD COLUMN source VARCHAR")
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        if "parse_run_versions" in tables:
            conn.execute("ALTER TABLE parse_run_versions ADD COLUMN source VARCHAR")
            conn.execute("CREATE OR REPLACE TABLE parse_run_versions AS SELECT * EXCLUDE (retired_at), retired_at FROM parse_run_versions")
    conn.execute("CREATE TABLE IF NOT EXISTS parse_run_versions AS "
                      "SELECT *, CURRENT_TIMESTAMP AS retired_at FROM pdf_parse_runs WHERE FALSE")
    for table in ("pdf_parse_runs", "parse_run_versions"):
        backfill_parse_run_sources(conn, table)
        nullable = conn.execute(
            f"SELECT NOT \"notnull\" FROM pragma_table_info('{table}') WHERE name = 'source'"
        ).fetchone()[0]
        if nullable:
            conn.execute(f"ALTER TABLE {table} ALTER COLUMN source SET NOT NULL")


def _init_source_reports_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS source_reports (
            {_SOURCE_REPORTS_COLUMNS}
        )
    """)
    source_columns = {
        row[1]
        for row in conn.execute(
            "PRAGMA table_info('source_reports')"
        ).fetchall()
    }
    if "source" not in source_columns:
        _rebuild_source_reports(conn, add_source_identity=True)
    _migrate_source_reports_outcome_constraint(conn)


def _migrate_source_reports_outcome_constraint(conn: duckdb.DuckDBPyConnection) -> None:
    """Rebuild source_reports when its outcome CHECK lacks ``no_txs``."""
    checks = conn.execute(
        """
        SELECT expression
        FROM duckdb_constraints()
        WHERE table_name = 'source_reports' AND constraint_type = 'CHECK'
        """
    ).fetchall()
    if any("no_txs" in str(expression).lower() for (expression,) in checks):
        return

    _rebuild_source_reports(conn)


def _rebuild_source_reports(conn: duckdb.DuckDBPyConnection, add_source_identity: bool = False) -> None:
    conn.execute("BEGIN TRANSACTION")
    try:
        if add_source_identity:
            conn.execute(
                "ALTER TABLE source_reports ADD COLUMN source VARCHAR"
            )
            conn.execute(
                "UPDATE source_reports SET source = 'legacy' WHERE source IS NULL"
            )
        conn.execute(f"""
            CREATE TABLE source_reports_migration (
                {_SOURCE_REPORTS_COLUMNS}
            )
        """)
        conn.execute("""
            INSERT INTO source_reports_migration
            SELECT
                ingestion_generation, source, chamber, source_record_id,
                report_path, member, official_filing_date, outcome,
                artifact_sha256, landing_sha256, paper_artifact_url,
                paper_artifact_sha256, error_message, raw_row_count,
                accepted_row_count, rejected_row_count
            FROM source_reports
        """)
        conn.execute("DROP TABLE source_reports")
        conn.execute(
            "ALTER TABLE source_reports_migration RENAME TO source_reports"
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def _init_prices_table(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prices (
            ticker VARCHAR,
            date DATE,
            close DOUBLE,
            PRIMARY KEY (ticker, date)
        )
    """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_prices_ticker ON prices(ticker)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_prices_date ON prices(date)")


def _init_dividends_table(conn: duckdb.DuckDBPyConnection) -> None:
    """Cash ex-dividend events for the ex-div entry gate (R9).

    Populated at refresh from provider corporate actions; scoring blocks
    tickers with an ex-div inside the contamination window. Missing rows
    mean unknown, never clean — the gate only fires on known events.
    """
    conn.execute("""
        CREATE TABLE IF NOT EXISTS dividends (
            ticker VARCHAR,
            ex_date DATE,
            cash_amount DOUBLE,
            PRIMARY KEY (ticker, ex_date)
        )
    """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_dividends_ticker ON dividends(ticker)"
    )
