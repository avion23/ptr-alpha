"""Pure checks a source refresh must pass before it is written."""

from __future__ import annotations

import re
from typing import assert_never

import pandas as pd

from analyzer.member_names import canonical_member_key
from analyzer.models import TickerOrigin
from analyzer.persistence.transaction_repository import SOURCE_TRANSACTION_COLUMNS

_SENATE_REPORT_PATH = re.compile(
    r"^/search/view/ptr/"
    r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/$"
)
_TICKER = re.compile(r"^[A-Z]{1,5}(?:[.-][A-Z]{1,2})?$")
_RESERVED_WORDS = frozenset({"COUPON", "BOND", "BONDS", "NOTE", "NOTES", "STOCK", "TICKER"})


def _is_null(value: object) -> bool:
    return bool(pd.isna(value))


def _is_ticker(value: object) -> bool:
    return isinstance(value, str) and _TICKER.fullmatch(value) is not None


def validate_source_refresh_transactions(
    *,
    transactions: pd.DataFrame,
    reports: pd.DataFrame,
    source: str,
    chamber: str,
    ingestion_generation: str,
) -> None:
    """Reject a refresh whose transactions do not bind exactly to its report inventory."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")

    actual_columns = set(transactions.columns)
    expected_columns = set(SOURCE_TRANSACTION_COLUMNS)
    missing = expected_columns - actual_columns
    unexpected = actual_columns - expected_columns
    if missing or unexpected:
        raise ValueError(
            "source transaction columns must match the persistence schema; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    if not transactions["chamber"].eq(chamber).all():
        raise ValueError(
            "all source transactions must match the persistence chamber"
        )
    if not transactions["ingestion_generation"].eq(ingestion_generation).all():
        raise ValueError(
            "all source transactions must match the ingestion generation"
        )

    required_values = [
        "doc_id",
        "source_record_id",
        "source_row_id",
        "source_report_path",
        "member",
        "member_key",
        "chamber_member_key",
        "transaction_date",
        "disclosure_date",
        "official_filing_date",
        "available_date",
        "transaction_type",
        "raw_transaction_subtype",
        "amount_raw",
        "raw_asset_description",
        "ticker_origin",
        "artifact_sha256",
    ]
    if transactions[required_values].isna().any().any():
        raise ValueError("source transaction provenance values are incomplete")

    for column in [
        "source_record_id",
        "source_row_id",
        "source_report_path",
        "member",
    ]:
        invalid = transactions[column].map(
            lambda value: not isinstance(value, str) or not value.strip()
        )
        if invalid.any():
            raise ValueError(f"{column} must be a non-empty string")

    duplicate_rows = transactions.duplicated(
        subset=["source_record_id", "source_row_id"], keep=False
    )
    if duplicate_rows.any():
        duplicates = transactions.loc[
            duplicate_rows, ["source_record_id", "source_row_id"]
        ].drop_duplicates()
        rendered = [
            f"{row.source_record_id}/{row.source_row_id}"
            for row in duplicates.itertuples(index=False)
        ]
        raise ValueError(
            "duplicate source row identities are not allowed: "
            + ", ".join(rendered[:10])
        )

    validate_ticker_origin_matrix(transactions)

    report_index = reports.set_index("source_record_id")
    transaction_report_ids = set(transactions["source_record_id"])
    unknown_reports = transaction_report_ids - set(report_index.index)
    if unknown_reports:
        raise ValueError(
            "source transactions have no report inventory entry: "
            + ", ".join(sorted(str(value) for value in unknown_reports)[:10])
        )

    if source == "senate_efd":
        for report in reports.itertuples(index=False):
            match = _SENATE_REPORT_PATH.fullmatch(str(report.report_path))
            if match is None or match.group(1) != report.source_record_id:
                raise ValueError(
                    "Senate report_path must be the canonical path for "
                    f"source_record_id: {report.source_record_id}"
                )

    binding_columns = [
        "source_record_id",
        "source_report_path",
        "doc_id",
        "member",
        "member_key",
        "chamber_member_key",
        "artifact_sha256",
        "official_filing_date",
        "available_date",
        "disclosure_date",
    ]
    for row in transactions[binding_columns].itertuples(index=False):
        report = report_index.loc[row.source_record_id]
        if row.source_report_path != report["report_path"]:
            raise ValueError(
                "source transaction report path does not match inventory: "
                f"{row.source_record_id}"
            )
        if row.member != report["member"]:
            raise ValueError(
                "source transaction member does not match report inventory: "
                f"{row.source_record_id}"
            )
        expected_member_key = canonical_member_key(row.member)
        expected_chamber_key = f"{chamber.strip().lower()}:{expected_member_key}"
        if (
            row.member_key != expected_member_key
            or row.chamber_member_key != expected_chamber_key
        ):
            raise ValueError(
                "source transaction member keys do not match bound member"
            )
        if source == "senate_efd" and row.doc_id != row.source_record_id:
            raise ValueError(
                "Senate source transaction doc_id must equal source_record_id"
            )
        if row.artifact_sha256 != report["landing_sha256"]:
            raise ValueError(
                "source transaction artifact hash does not match report landing hash: "
                f"{row.source_record_id}"
            )

        report_date = pd.to_datetime(
            report["official_filing_date"], errors="coerce"
        )
        bound_dates = [
            pd.to_datetime(value, errors="coerce")
            for value in (
                row.official_filing_date,
                row.available_date,
                row.disclosure_date,
            )
        ]
        if pd.isna(report_date) or any(pd.isna(value) for value in bound_dates):
            raise ValueError("report-bound dates must be valid dates")
        if any(value.date() != report_date.date() for value in bound_dates):
            raise ValueError(
                "source transaction dates do not match report inventory: "
                f"{row.source_record_id}"
            )

    actual_counts = transactions["source_record_id"].value_counts().to_dict()
    for report in reports.itertuples(index=False):
        actual = int(actual_counts.get(report.source_record_id, 0))
        accepted = int(report.accepted_row_count)
        if actual != accepted:
            raise ValueError(
                "accepted transaction count does not match report inventory: "
                f"{report.source_record_id} expected={accepted} actual={actual}"
            )
        if actual and report.outcome != "parsed":
            raise ValueError(
                "transactions may only map to parsed report outcomes: "
                f"{report.source_record_id}"
            )


def validate_ticker_origin_matrix(transactions: pd.DataFrame) -> None:
    """Each ticker_origin permits exactly one shape of (ticker, candidate, raw_ticker)."""
    for row in transactions[
        ["ticker", "ticker_candidate", "ticker_origin", "raw_ticker"]
    ].itertuples(index=False):
        ticker = row.ticker
        candidate = row.ticker_candidate
        raw_ticker = (
            row.raw_ticker.strip().upper()
            if isinstance(row.raw_ticker, str) and row.raw_ticker.strip()
            else None
        )
        raw_absent = raw_ticker in {None, "--"}
        try:
            origin = TickerOrigin(row.ticker_origin)
        except ValueError:
            raise ValueError(f"unknown ticker_origin: {row.ticker_origin}") from None
        match origin:
            case TickerOrigin.OFFICIAL:
                consistent = _is_ticker(ticker) and _is_null(candidate) and raw_ticker == ticker
            case TickerOrigin.ASSET_DESCRIPTION:
                consistent = (
                    _is_ticker(ticker)
                    and ticker not in _RESERVED_WORDS
                    and _is_null(candidate)
                    and raw_absent
                )
            case TickerOrigin.UNVERIFIED:
                consistent = (
                    _is_null(ticker)
                    and _is_ticker(candidate)
                    and candidate not in _RESERVED_WORDS
                    and raw_absent
                )
            case TickerOrigin.NON_EQUITY | TickerOrigin.MISSING:
                consistent = _is_null(ticker) and _is_null(candidate) and raw_absent
            case TickerOrigin.INVALID:
                _validate_invalid_origin(ticker, candidate, raw_ticker)
                continue
            case _:
                assert_never(origin)
        if not consistent:
            raise ValueError(f"{origin} ticker origin has inconsistent raw values")


def _validate_invalid_origin(ticker: object, candidate: object, raw_ticker: str | None) -> None:
    if not _is_null(ticker):
        raise ValueError("invalid ticker origin must not set canonical ticker")
    if _is_ticker(candidate) and candidate not in _RESERVED_WORDS:
        raise ValueError("invalid ticker origin has a valid ticker candidate")
    if not _is_null(candidate):
        if raw_ticker not in {None, "--"}:
            raise ValueError("invalid inferred candidate contradicts raw_ticker")
        return
    if (
        raw_ticker is None
        or raw_ticker == "--"
        or (_is_ticker(raw_ticker) and raw_ticker not in _RESERVED_WORDS)
    ):
        raise ValueError("invalid ticker origin requires a rejected raw ticker")
