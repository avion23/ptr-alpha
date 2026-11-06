from __future__ import annotations

import hashlib
import json
import os
import subprocess  # nosec B404
import sys
import uuid
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from analyzer.price_index import normalize_price_index


def get_git_sha() -> str | None:
    """Revision of the EXECUTING analyzer package, not the process CWD.

    Provenance must identify the code that produced the artifact. Resolving
    via the process working directory records whatever repo the operator
    happened to cd into (a reviewer once ran branch code with CWD=main and
    the receipt recorded main's SHA). Resolve against the package's own
    checkout instead; fall back to GIT_SHA from the environment; return None
    (never a guess) when unresolvable so provenance fails closed.
    """
    package_root = Path(__file__).resolve().parent
    try:
        result = subprocess.run(  # nosec B603 B607
            ["git", "-C", str(package_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        sha = result.stdout.strip()
        if sha:
            return sha
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        pass
    env_sha = os.environ.get("GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    return None


def _get_yfinance_version() -> str:
    try:
        import yfinance

        return yfinance.__version__
    except ImportError:
        return "not installed"


@dataclass(frozen=True, slots=True)
class PriceSnapshot:
    snapshot_id: str
    created_at: str
    git_sha: str | None
    yfinance_version: str
    python_version: str
    requested_tickers: int
    resolved_tickers: int
    unresolved_tickers: tuple[str, ...]
    price_rows: int
    first_date: str
    last_date: str
    value_hash: str = ""
    coverage_by_ticker: dict[str, dict] = field(default_factory=dict)


def _compute_ticker_coverage(
    prices: pd.DataFrame, ticker: str, requested_start: date, requested_end: date
) -> dict:
    # Use the full requested window so missing leading and trailing sessions
    # count alongside internal gaps. These are coverage gaps only; no lifecycle
    # or terminal status is inferred from a missing quote.
    from analyzer.persistence.price_repository import nyse_sessions

    expected_dates = nyse_sessions(requested_start, requested_end)
    expected_set = set(expected_dates)
    if ticker in prices.columns:
        series = prices[ticker].dropna()
        normalized_dates = pd.DatetimeIndex(series.index).normalize()
        start_ts = pd.Timestamp(requested_start).normalize()
        end_ts = pd.Timestamp(requested_end).normalize()
        in_window = (normalized_dates >= start_ts) & (normalized_dates <= end_ts)
        series = series.loc[in_window]
        normalized_dates = normalized_dates[in_window]
        actual_dates = sorted(set(normalized_dates) & expected_set)
        first = normalized_dates.min() if len(normalized_dates) else None
        last = normalized_dates.max() if len(normalized_dates) else None
        days = len(series)
    else:
        actual_dates = []
        first = last = None
        days = 0

    if actual_dates:
        first_session = actual_dates[0]
        last_session = actual_dates[-1]
        first_pos = expected_dates.get_loc(first_session)
        last_pos = expected_dates.get_loc(last_session)
        leading_gaps = first_pos
        trailing_gaps = len(expected_dates) - last_pos - 1
        internal_gaps = last_pos - first_pos + 1 - len(actual_dates)
    else:
        # With no observed sessions, the requested window is entirely an
        # unobserved leading span; this does not mean the series is terminal.
        leading_gaps = len(expected_dates)
        internal_gaps = 0
        trailing_gaps = 0
    gaps = leading_gaps + internal_gaps + trailing_gaps

    return {
        "first": first.date().isoformat() if first is not None else None,
        "last": last.date().isoformat() if last is not None else None,
        "days": days,
        "gaps": gaps,
        "leading_gaps": leading_gaps,
        "internal_gaps": internal_gaps,
        "trailing_gaps": trailing_gaps,
    }


def hash_price_values(prices: pd.DataFrame) -> str:
    """Hash sorted ticker/date/value triples for reproducibility."""
    digest = hashlib.sha256()
    digest.update(b"ptr-alpha-price-snapshot-v1\n")
    for ticker in sorted(prices.columns, key=str):
        series = prices[ticker].dropna().sort_index()
        for price_date, value in series.items():
            canonical = (
                f"{ticker}\t{pd.Timestamp(price_date).date().isoformat()}\t"
                f"{float(value).hex()}\n"
            )
            digest.update(canonical.encode("utf-8"))
    return digest.hexdigest()


def create_snapshot(
    db,
    tickers: list[str],
    start: date,
    end: date,
    *,
    prices: pd.DataFrame | None = None,
) -> PriceSnapshot:
    if prices is None:
        prices = db.get_prices(tickers, start, end)
    prices = normalize_price_index(prices)
    wanted = [ticker for ticker in tickers if ticker in prices.columns]
    prices = prices.loc[
        (prices.index >= pd.Timestamp(start)) & (prices.index <= pd.Timestamp(end)),
        wanted,
    ].copy()
    prices = prices.dropna(axis=0, how="all")

    if prices.empty:
        coverage_by_ticker = {
            ticker: _compute_ticker_coverage(prices, ticker, start, end)
            for ticker in tickers
        }
        resolved = 0
        unresolved = tuple(tickers)
        total_rows = 0
        first_date = ""
        last_date = ""
        value_hash = hash_price_values(prices)
    else:
        resolved_tickers_set = {
            ticker for ticker in prices.columns if prices[ticker].notna().any()
        }
        unresolved = tuple(t for t in tickers if t not in resolved_tickers_set)
        resolved = len(resolved_tickers_set)
        total_rows = int(prices.notna().sum().sum())

        coverage_by_ticker = {}
        for t in tickers:
            coverage_by_ticker[t] = _compute_ticker_coverage(prices, t, start, end)

        all_dates = prices.index
        first_date = str(all_dates.min().date())
        last_date = str(all_dates.max().date())
        value_hash = hash_price_values(prices)

    snapshot = PriceSnapshot(
        snapshot_id=str(uuid.uuid4()),
        created_at=datetime.now().isoformat(),
        git_sha=get_git_sha(),
        yfinance_version=_get_yfinance_version(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        requested_tickers=len(tickers),
        resolved_tickers=resolved,
        unresolved_tickers=unresolved,
        price_rows=total_rows,
        first_date=first_date,
        last_date=last_date,
        value_hash=value_hash,
        coverage_by_ticker=coverage_by_ticker,
    )
    return snapshot


def save_snapshot(snapshot: PriceSnapshot, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(asdict(snapshot), f, indent=2)


def load_snapshot(path: str = "data/price_snapshot.json") -> PriceSnapshot:
    with open(path) as f:
        data = json.load(f)
    # JSON arrays deserialize as lists; convert to tuple for frozen dataclass
    if isinstance(data.get("unresolved_tickers"), list):
        data["unresolved_tickers"] = tuple(data["unresolved_tickers"])
    return PriceSnapshot(**data)


def compare_snapshots(old: PriceSnapshot, new: PriceSnapshot) -> dict:
    old_tickers = set(old.coverage_by_ticker.keys())
    new_tickers = set(new.coverage_by_ticker.keys())

    added = sorted(new_tickers - old_tickers)
    removed = sorted(old_tickers - new_tickers)

    changed = []
    for ticker in sorted(old_tickers & new_tickers):
        old_cov = old.coverage_by_ticker[ticker]
        new_cov = new.coverage_by_ticker[ticker]
        if old_cov != new_cov:
            changed.append(
                {
                    "ticker": ticker,
                    "old": old_cov,
                    "new": new_cov,
                }
            )

    return {
        "old_snapshot_id": old.snapshot_id,
        "new_snapshot_id": new.snapshot_id,
        "old_created_at": old.created_at,
        "new_created_at": new.created_at,
        "added_tickers": added,
        "removed_tickers": removed,
        "changed_coverage": changed,
        "requested_tickers_diff": new.requested_tickers - old.requested_tickers,
        "resolved_tickers_diff": new.resolved_tickers - old.resolved_tickers,
        "price_rows_diff": new.price_rows - old.price_rows,
        "old_value_hash": old.value_hash,
        "new_value_hash": new.value_hash,
        "value_hash_changed": old.value_hash != new.value_hash,
    }
