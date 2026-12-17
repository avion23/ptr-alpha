from enum import StrEnum
from pydantic import BaseModel


class Chamber(StrEnum):
    HOUSE = "house"
    SENATE = "senate"


class TickerOrigin(StrEnum):
    OFFICIAL = "official"
    ASSET_DESCRIPTION = "asset_description"
    UNVERIFIED = "unverified"
    NON_EQUITY = "non_equity"
    INVALID = "invalid"
    MISSING = "missing"


class ReportOutcome(StrEnum):
    PARSED = "parsed"
    NO_TXS = "no_txs"
    PAPER_ONLY = "paper_only"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class SourceCoverageState(StrEnum):
    UNKNOWN = "unknown"
    IN_WINDOW = "in_window"
    OUTSIDE_WINDOW = "outside_window"
    MISSING = "missing"


class TransactionType(StrEnum):
    PURCHASE = "Purchase"
    SALE = "Sale"
    EXCHANGE = "Exchange"


class FilingType(StrEnum):
    PTR = "P"
    AMENDMENT = "A"


class DownloadStatus(StrEnum):
    SUCCESS = "success"
    SKIPPED = "skipped"
    FAILED = "failed"
    ERROR = "error"


class DownloadResult(BaseModel):
    doc_id: str
    status: DownloadStatus
    error_message: str = ""
    status_code: int = 0
