"""Yahoo price fetches and the generation store they are written to.

A generation is one adjusted-close history of a ticker (close and adjustment
factor per session). ``price_generation_state`` names the generation served to
readers and whether its returns are certified comparable.
"""

import logging
import hashlib
import math
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from analyzer.price_index import normalize_price_index
from analyzer.persistence.database import Database
from analyzer.persistence.ownership import resolve_read_path
from analyzer.persistence.price_repository import (
    PRICE_BASIS,
    Comparability,
    PriceRepository,
    nyse_sessions,
)
from analyzer.exceptions import DataSourceError
from analyzer.settings import Settings
from analyzer.ticker_resolver import TickerResolver

logger = logging.getLogger(__name__)

_VALID_TICKER_RE = re.compile(r"^[A-Z]{1,5}([.-][A-Z]{1,2})?$")
# Provider-only continuity aliases not owned by TickerResolver. These keep
# historical filing symbols addressable without changing actor/ticker policy.
_PRICE_PROVIDER_ALIAS_MAP = {
    "ANTM": "ELV",  # Elevance branding/ticker change effective 2022-06-28.
    "WLTW": "WTW",  # WTW ticker change effective 2022-01-10.
    # Same CUSIP; https://marshmclennan.com/news-events/2025/december/marsh-mclennan-to-change-nyse-symbol-to-mrsh.html
    "MMC": "MRSH",  # Ticker-only change effective 2026-01-14.
}
# Yahoo re-rounds adjusted closes after every dividend, so two fetches of the
# same ticker routinely disagree by ~0.1% (median) to ~1% (p90) even on
# identical data. 2% accepts routine provider dividend re-rounding while still
# rejecting unadjusted splits (typically >=50%) and corrupted price feeds.
# Excess-return labels have ~14.5 percentage points of noise over 90 days.
_PRICE_CERTIFICATION_REL_TOL = 2e-2
# Single-session dividend adjustment-factor transitions are checked locally
# inside one fetch at 0.1%, so a missing ~1% quarterly dividend step is still
# caught as an unexplained factor break.
_DIVIDEND_STEP_REL_TOL = 1e-3
_RECENT_PATH_OVERLAP_SESSIONS = 252
_PING_PONG_RATIO = 3.0
_PING_PONG_MIN_COUNT = 3
_EXTREME_PING_PONG_RATIO = 10.0
_PING_PONG_WINDOW_SESSIONS = 10
_CATASTROPHIC_UP_RATIO = 20.0
_CATASTROPHIC_DOWN_RATIO = 0.02
_MAX_DIVIDEND_RATIO = 0.5
_SPLIT_FRACTION_RATIOS = ((3, 2), (5, 2), (4, 3))


def _compare_price_paths(
    old: pd.Series, new: pd.Series, tolerance: float
) -> dict:
    """Compare two positive price paths after removing their level scale.

    Verifies stepwise session-to-session return agreement across the entire
    overlap plus recent ``_RECENT_PATH_OVERLAP_SESSIONS`` (252) overlap path
    agreement anchored at the latest shared session, so multi-year cumulative
    dividend re-rounding does not freeze active tickers while structural breaks
    anywhere in the overlap are still rejected.
    """
    overlap = old.index.intersection(new.index).sort_values()
    result = {
        "comparable": False,
        "scale": None,
        "max_normalized_error": None,
        "overlap_count": len(overlap),
        "reason": "",
    }
    if old.index.has_duplicates or new.index.has_duplicates:
        result["reason"] = "price paths contain duplicate dates"
        return result
    if len(overlap) < 2:
        result["reason"] = (
            f"only {len(overlap)} overlapping dates; at least 2 required"
        )
        return result

    old_values = pd.to_numeric(old.reindex(overlap), errors="coerce").to_numpy(
        dtype="float64"
    )
    new_values = pd.to_numeric(new.reindex(overlap), errors="coerce").to_numpy(
        dtype="float64"
    )
    if (
        not np.isfinite(old_values).all()
        or not np.isfinite(new_values).all()
        or (old_values <= 0).any()
        or (new_values <= 0).any()
    ):
        result["reason"] = "overlapping values must be finite and positive"
        return result

    scale = float(old_values[-1] / new_values[-1])
    if not math.isfinite(scale) or scale <= 0:
        result["reason"] = "overlapping values produce an invalid level scale"
        return result
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        old_steps = old_values[1:] / old_values[:-1]
        new_steps = new_values[1:] / new_values[:-1]
        step_error = float(np.abs(old_steps / new_steps - 1.0).max())
        recent_len = min(len(old_values), _RECENT_PATH_OVERLAP_SESSIONS)
        old_recent = old_values[-recent_len:] / old_values[-1]
        new_recent = new_values[-recent_len:] / new_values[-1]
        recent_error = float(np.abs(old_recent / new_recent - 1.0).max())
    error = max(step_error, recent_error)
    comparable = math.isfinite(error) and error <= tolerance
    result.update(
        scale=scale,
        max_normalized_error=error,
        comparable=comparable,
        reason=(
            f"max normalized relative difference {error:.8g} "
            f"{'within' if comparable else 'exceeds'} {tolerance:.1g}"
        ),
    )
    return result


@dataclass(frozen=True, slots=True)
class PathAgreement:
    """Outcome of comparing two adjusted histories of one ticker."""

    agrees: bool
    scale: float | None  # old level / new level at the last shared session
    overlap_count: int
    max_close_error: float | None
    max_factor_error: float | None
    reason: str
    factor_scale: float | None = None  # old factor / new factor at the last shared session


def adjusted_paths_agree(old: pd.DataFrame, new: pd.DataFrame) -> PathAgreement:
    """The one scale-agreement check between two adjusted histories.

    ``old`` and ``new`` are indexed by session with ``close`` and
    ``adjustment_factor``. They agree when, on their shared sessions, the
    close return paths match, the adjustment-factor paths match, and both
    paths imply the same level scale, each within
    ``_PRICE_CERTIFICATION_REL_TOL``. A constant level scale changes no return.
    """
    tolerance = _PRICE_CERTIFICATION_REL_TOL
    close = _compare_price_paths(old["close"], new["close"], tolerance)
    factor = _compare_price_paths(
        old["adjustment_factor"], new["adjustment_factor"], tolerance
    )
    if not close["comparable"]:
        agrees, reason = False, close["reason"]
    elif not factor["comparable"]:
        agrees = False
        reason = f"adjustment-factor paths do not verify ({factor['reason']})"
    else:
        scale_error = abs(factor["scale"] / close["scale"] - 1.0)
        agrees = scale_error <= tolerance
        reason = (
            close["reason"]
            if agrees
            else "adjusted-close and adjustment-factor scales disagree "
            f"({scale_error:.8g})"
        )
    return PathAgreement(
        agrees=agrees,
        scale=close["scale"],
        overlap_count=close["overlap_count"],
        max_close_error=close["max_normalized_error"],
        max_factor_error=factor["max_normalized_error"],
        reason=reason,
        factor_scale=factor["scale"],
    )


# ── YFinancePriceSource: fetch missing sessions and merge them into the store ──


class YFinancePriceSource:
    def __init__(
        self, settings: Settings, read_only: bool = False, db: Database | None = None
    ):
        self.settings = settings
        self.data_dir = Path(settings.data.data_dir)
        self._owns_db = db is None
        self.db = (
            db
            if db is not None
            else Database(self.data_dir / "congress.duckdb", read_only=read_only)
        )
        if not self.db.is_read_only:
            ensure_price_generation_schema(self.db)

    def close(self) -> None:
        if self._owns_db:
            self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def get_prices(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        if len(tickers) == 0:
            raise DataSourceError("No tickers provided for price fetching")

        clean_tickers = _clean_tickers(tickers)
        all_tickers = sorted(
            list(
                set(
                    t
                    for t in _expand_rename_aliases(clean_tickers)
                    if _VALID_TICKER_RE.match(str(t))
                )
                | {"SPY"}
            )
        )

        raw_to_yf, yf_to_raw = _resolve_tickers(all_tickers)
        cached_prices = PriceRepository(self.db.conn).close_matrix(
            all_tickers, start, end
        )
        if not cached_prices.empty:
            logger.info(
                f"Loaded cached prices: {len(cached_prices.columns)} tickers, "
                f"{len(cached_prices)} dates"
            )

        sessions = nyse_sessions(start, end)
        missing_tickers = [
            ticker
            for ticker in all_tickers
            if ticker not in cached_prices.columns
            or cached_prices[ticker].reindex(sessions).isna().any()
        ]
        if sessions.empty or not missing_tickers:
            logger.info(f"Using fully cached prices for {len(all_tickers)} tickers")
            return _validate_and_log_prices(cached_prices, all_tickers)

        return self._fetch_and_merge_prices(
            all_tickers,
            raw_to_yf,
            yf_to_raw,
            cached_prices,
            start,
            end,
            missing_tickers,
        )

    def _extract_download_frames(
        self,
        data: pd.DataFrame,
        fetch_resolved: list[str],
        raw_to_yf: dict[str, str],
        start: date,
        end: date,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
        raw_prices = self._extract_close_prices(data, fetch_resolved)
        adjusted_prices = self._extract_field_prices(
            data, "Adj Close", fetch_resolved, required=False
        )
        if adjusted_prices is None:
            # Raw closes are not adjusted prices: without factors nothing is
            # stored or served (_merge_fetched_generations skips them).
            new_prices = raw_prices
            adjustment_factors = pd.DataFrame(
                np.nan, index=raw_prices.index, columns=raw_prices.columns
            )
        else:
            adjustment_factors = adjusted_prices.divide(raw_prices).replace(
                [np.inf, -np.inf], np.nan
            )
            new_prices = adjusted_prices
        adjustment_factors = self._normalize_price_index(adjustment_factors)
        new_prices = self._normalize_price_index(new_prices)
        new_prices = _clip_price_window(new_prices, start, end)
        adjustment_factors = _clip_price_window(adjustment_factors, start, end)
        new_prices = new_prices.apply(pd.to_numeric, errors="coerce")
        invalid_mask = new_prices.notna() & (
            ~np.isfinite(new_prices) | new_prices.le(0)
        )
        invalid = invalid_mask.sum().sum()
        new_prices = new_prices.mask(invalid_mask)
        if invalid:
            logger.warning(
                "Rejected %d non-finite or non-positive fetched prices", invalid
            )
        new_prices = new_prices.dropna(axis=1, how="all")
        new_prices = _as_frame(new_prices)
        new_prices = self._rename_yf_columns(new_prices, raw_to_yf)
        adjustment_factors = self._rename_yf_columns(
            adjustment_factors, raw_to_yf
        ).reindex(index=new_prices.index, columns=new_prices.columns)

        ohlcv_fields: dict[str, pd.DataFrame] = {}
        for yf_field, col_name in (
            ("Open", "open"),
            ("High", "high"),
            ("Low", "low"),
            ("Volume", "volume"),
        ):
            extracted = self._extract_field_prices(
                data, yf_field, fetch_resolved, required=False
            )
            if extracted is None:
                continue
            extracted = self._normalize_price_index(extracted)
            extracted = _clip_price_window(extracted, start, end)
            extracted = extracted.apply(pd.to_numeric, errors="coerce")
            extracted = self._rename_yf_columns(extracted, raw_to_yf).reindex(
                index=new_prices.index, columns=new_prices.columns
            )
            if col_name == "volume":
                invalid_vol = extracted.notna() & (
                    ~np.isfinite(extracted) | extracted.lt(0)
                )
                ohlcv_fields[col_name] = extracted.mask(invalid_vol)
            else:
                adjusted_field = extracted.multiply(adjustment_factors).replace(
                    [np.inf, -np.inf], np.nan
                )
                invalid_field = adjusted_field.notna() & (
                    ~np.isfinite(adjusted_field) | adjusted_field.le(0)
                )
                ohlcv_fields[col_name] = adjusted_field.mask(invalid_field)
        return new_prices, adjustment_factors, ohlcv_fields

    def _fetch_and_merge_prices(
        self,
        all_tickers,
        raw_to_yf,
        yf_to_raw,
        cached_prices,
        start,
        end,
        missing_tickers,
    ) -> pd.DataFrame:
        """Fetch missing data from yfinance and merge with the cache.

        A ticker that needs any data is re-fetched over the **full** analysis
        window. yfinance ``auto_adjust`` prices are only self-consistent within
        a single download; a narrow gap repair would mix a stale pre-action
        cached basis with the post-action basis after a split. Re-fetching the
        full window keeps every ticker on one adjustment basis. Gaps are
        counted against the NYSE calendar, so complete tickers are never
        fetched again.
        """
        fetch_resolved = sorted({raw_to_yf.get(t, t) for t in missing_tickers})

        logger.info(
            f"Fetching price data for {len(fetch_resolved)} tickers using yfinance"
        )

        data = self._download_yfinance(fetch_resolved, start, end)
        if data.empty:
            if not cached_prices.empty:
                logger.warning("yfinance failed, using cached data")
                return _validate_and_log_prices(cached_prices, all_tickers)
            raise DataSourceError(
                "No price data could be fetched from yfinance. Data source may be blocked or down."
            )

        new_prices, adjustment_factors, ohlcv_fields = self._extract_download_frames(
            data, fetch_resolved, raw_to_yf, start, end
        )
        refetch_tickers: list[str] = []
        prices = _merge_fetched_generations(
            self.db,
            new_prices,
            adjustment_factors,
            cached_prices,
            persist=not self.db.is_read_only,
            ohlcv_fields=ohlcv_fields or None,
            refetch_tickers=refetch_tickers,
        )
        if refetch_tickers:
            served_bounds = _served_min_dates(self.db.conn, refetch_tickers)
            full_start = min([start, *served_bounds.values()]) if served_bounds else start
            if full_start < start:
                sub_raw_to_yf = {
                    t: raw_to_yf.get(t, t) for t in refetch_tickers
                }
                sub_resolved = sorted(set(sub_raw_to_yf.values()))
                logger.info(
                    "Escalating %d ticker(s) to full-history fetch (%s..%s) due to spanned dividend(s)",
                    len(refetch_tickers),
                    full_start,
                    end,
                )
                full_data = self._download_yfinance(sub_resolved, full_start, end)
                if not full_data.empty:
                    full_prices, full_factors, full_ohlcv = self._extract_download_frames(
                        full_data, sub_resolved, sub_raw_to_yf, full_start, end
                    )
                    keep_cols = [c for c in full_prices.columns if c in refetch_tickers]
                    if keep_cols:
                        full_prices = full_prices[keep_cols]
                        full_factors = full_factors.reindex(
                            index=full_prices.index, columns=keep_cols
                        )
                        full_ohlcv = {
                            k: v.reindex(index=full_prices.index, columns=keep_cols)
                            for k, v in full_ohlcv.items()
                        }
                        prices = _merge_fetched_generations(
                            self.db,
                            full_prices,
                            full_factors,
                            prices,
                            persist=not self.db.is_read_only,
                            ohlcv_fields=full_ohlcv or None,
                        )
                        prices = _clip_price_window(prices, start, end)
        return _validate_and_log_prices(prices, all_tickers)

    def _download_yfinance(self, fetch_resolved: list[str], start, end) -> pd.DataFrame:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # yfinance treats ``end`` as exclusive while this public API
                # and the repository treat it as inclusive.
                download_end = pd.Timestamp(end) + timedelta(days=1)
                data = yf.download(
                    fetch_resolved,
                    start=start,
                    end=download_end,
                    progress=False,
                    threads=True,
                    auto_adjust=False,
                )
                if not isinstance(data, pd.DataFrame):
                    raise DataSourceError("yfinance returned no downloadable frame")
                return data
            except Exception as e:
                if attempt < max_retries - 1:
                    delay = 2 ** (attempt + 1)
                    logger.warning(
                        f"yfinance request failed (attempt {attempt + 1}/{max_retries}: {e}), "
                        f"retrying in {delay}s"
                    )
                    time.sleep(delay)
                else:
                    logger.warning(
                        f"yfinance request failed after {max_retries} attempts ({e}), "
                        "falling back to cached data"
                    )
                    return pd.DataFrame()
        raise DataSourceError("yfinance download retries exhausted")

    @staticmethod
    def _extract_close_prices(
        data: pd.DataFrame, fetch_resolved: list[str]
    ) -> pd.DataFrame:
        """Normalize yfinance Close output for one or many symbols."""
        return YFinancePriceSource._extract_field_prices(
            data, "Close", fetch_resolved, required=True
        )

    @staticmethod
    def _extract_field_prices(
        data: pd.DataFrame, field: str, fetch_resolved: list[str], *, required: bool
    ) -> pd.DataFrame | None:
        try:
            close = data[field]
        except KeyError as exc:
            if not required:
                return None
            raise DataSourceError(
                f"yfinance response did not contain {field} prices"
            ) from exc
        if isinstance(close, pd.Series):
            if len(fetch_resolved) != 1:
                raise DataSourceError("yfinance returned unlabeled multi-symbol Close prices")
            return close.to_frame(fetch_resolved[0])
        if not isinstance(close, pd.DataFrame):
            raise DataSourceError(f"Unsupported yfinance {field} response shape")
        # Labeled provider symbols establish identity; never relabel an
        # unexpected security just because only one symbol was requested.
        return close.loc[:, close.columns.isin(fetch_resolved)].copy()

    @staticmethod
    def _normalize_price_index(prices: pd.DataFrame) -> pd.DataFrame:
        return normalize_price_index(
            prices,
            invalid_error=DataSourceError,
            duplicate_error=DataSourceError,
            duplicate_message="yfinance returned duplicate calendar dates",
        )

    def _rename_yf_columns(
        self, new_prices: pd.DataFrame, raw_to_yf: dict
    ) -> pd.DataFrame:
        """Expose provider prices under every requested market-symbol alias.

        Data providers commonly retain a renamed security's full history only
        under its current symbol. The decision layer still needs the symbol that
        was tradable when the filing became public. Materialize both column
        names from the one provider series; row-level temporal resolution still
        decides which market symbol is eligible on a given disclosure date.
        """
        result = new_prices.copy()
        for raw, provider_symbol in raw_to_yf.items():
            if provider_symbol in new_prices.columns:
                result[raw] = new_prices[provider_symbol]
        return result


_OHLCV_COLUMNS = ("open", "high", "low", "volume")


def ensure_price_generation_schema(db: Database) -> None:
    """Create additive, versioned price evidence tables (never rewrite prices)."""
    db.conn.execute("""
        CREATE TABLE IF NOT EXISTS price_generations (
            ticker VARCHAR,
            generation VARCHAR,
            basis VARCHAR,
            value_hash VARCHAR,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (ticker, generation)
        )
    """)
    db.conn.execute("""
        CREATE TABLE IF NOT EXISTS price_generation_values (
            ticker VARCHAR,
            generation VARCHAR,
            date DATE,
            close DOUBLE,
            adjustment_factor DOUBLE,
            basis VARCHAR,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            volume DOUBLE,
            PRIMARY KEY (ticker, generation, date)
        )
    """)
    existing_cols = {
        row[1]
        for row in db.conn.execute(
            "PRAGMA table_info('price_generation_values')"
        ).fetchall()
    }
    for col in _OHLCV_COLUMNS:
        if col not in existing_cols:
            db.conn.execute(
                f"ALTER TABLE price_generation_values ADD COLUMN {col} DOUBLE"
            )
    db.conn.execute("""
        CREATE TABLE IF NOT EXISTS price_generation_state (
            ticker VARCHAR PRIMARY KEY,
            served_generation VARCHAR,
            comparability VARCHAR,
            alternate_generation VARCHAR,
            reason VARCHAR
        )
    """)


def _clean_ohlcv_frame(
    frame: pd.DataFrame | None, index: pd.Index
) -> pd.DataFrame | None:
    """Normalize optional OHLCV columns onto ``index`` without dropping closes."""
    if frame is None:
        return None
    present = [col for col in _OHLCV_COLUMNS if col in frame.columns]
    if not present:
        return None
    source = frame[present]
    if not isinstance(source.index, pd.DatetimeIndex) and isinstance(
        index, pd.DatetimeIndex
    ):
        source = source.copy()
        source.index = pd.DatetimeIndex(pd.to_datetime(source.index))
    aligned = source.reindex(index).copy()
    for col in present:
        series = pd.to_numeric(aligned[col], errors="coerce").astype("float64")
        valid = np.isfinite(series) & (series >= 0 if col == "volume" else series > 0)
        aligned[col] = series.where(valid, np.nan)
    return aligned


def _extract_ohlcv_columns(
    ohlcv_frame: pd.DataFrame | None, index: pd.Index
) -> tuple[list[float | None], list[float | None], list[float | None], list[float | None]]:
    """Extract aligned (open, high, low, volume) Python float-or-None lists."""
    n = len(index)
    if ohlcv_frame is None or n == 0:
        return ([None] * n, [None] * n, [None] * n, [None] * n)
    cleaned = _clean_ohlcv_frame(ohlcv_frame, index)
    if cleaned is None:
        return ([None] * n, [None] * n, [None] * n, [None] * n)
    cols: list[list[float | None]] = []
    for col in _OHLCV_COLUMNS:
        if col not in cleaned.columns:
            cols.append([None] * n)
            continue
        arr = cleaned[col].to_numpy(dtype="float64")
        cols.append([float(v) if math.isfinite(float(v)) else None for v in arr])
    return (cols[0], cols[1], cols[2], cols[3])


def canonical_price_hash(
    ticker: str, prices: pd.Series, basis: str, generation: str
) -> str:
    """Hash date/close/basis/generation tuples in a canonical order."""
    digest = hashlib.sha256()
    for day, close in prices.dropna().sort_index().items():
        digest.update(
            f"{ticker}\t{pd.Timestamp(day).date().isoformat()}\t"
            f"{float(close).hex()}\t{basis}\t{generation}\n".encode()
        )
    return digest.hexdigest()


def _generation_id(ticker: str, prices: pd.Series, factors: pd.Series, basis: str) -> str:
    digest = hashlib.sha256()
    digest.update(f"{ticker}\t{basis}\n".encode())
    for day, close in prices.dropna().sort_index().items():
        factor = factors.get(day, np.nan)
        factor_text = float(factor).hex() if pd.notna(factor) else "unknown"
        digest.update(
            f"{pd.Timestamp(day).date().isoformat()}\t{float(close).hex()}\t"
            f"{factor_text}\n".encode()
        )
    return f"yahoo:{digest.hexdigest()[:24]}"


def store_generations(
    db, entries, ohlcv: dict[tuple[str, str], pd.DataFrame] | None = None
) -> list[str]:
    """Upsert generations given as (ticker, generation, closes, factors, basis).

    One batch of header upserts and one set-based values insert; a later entry
    for the same (ticker, generation) wins. Optional ``ohlcv`` maps
    ``(ticker, generation)`` to a DataFrame with any of ``open``, ``high``,
    ``low``, ``volume`` indexed by session date. The caller owns the transaction.
    """
    entries = list(entries)
    if not entries:
        return []
    headers: dict = {}
    values: dict = {}
    for ticker, generation, series, factors, basis in entries:
        value_hash = canonical_price_hash(ticker, series, basis, generation)
        headers[(str(ticker), str(generation))] = (
            ticker, generation, basis, value_hash
        )
        ordered = series.dropna().sort_index()
        ohlcv_frame = ohlcv.get((str(ticker), str(generation))) if ohlcv else None
        o_vals, h_vals, l_vals, v_vals = _extract_ohlcv_columns(
            ohlcv_frame, ordered.index
        )
        for (day, close), o_val, h_val, l_val, v_val in zip(
            ordered.items(), o_vals, h_vals, l_vals, v_vals
        ):
            factor = factors.get(day, np.nan)
            factor_val = float(factor) if pd.notna(factor) else None
            if basis == PRICE_BASIS and (
                factor_val is None
                or not math.isfinite(factor_val)
                or factor_val <= 0
            ):
                raise ValueError(
                    f"{ticker} ({generation}) on {pd.Timestamp(day).date()}: "
                    f"{PRICE_BASIS} requires finite positive adjustment_factor"
                )
            values[(str(ticker), str(generation), pd.Timestamp(day).date())] = (
                ticker,
                generation,
                pd.Timestamp(day).date(),
                float(close),
                factor_val,
                basis,
                o_val,
                h_val,
                l_val,
                v_val,
            )
    ensure_price_generation_schema(db)
    if headers:
        db.conn.executemany(
            "INSERT INTO price_generations(ticker,generation,basis,value_hash) "
            "VALUES (?,?,?,?) ON CONFLICT(ticker,generation) DO UPDATE "
            "SET value_hash=excluded.value_hash,basis=excluded.basis",
            list(headers.values()),
        )
        del_tickers = [t for t, _ in headers]
        del_gens = [g for _, g in headers]
        db.conn.execute(
            "DELETE FROM price_generation_values v "
            "USING (SELECT UNNEST(?::VARCHAR[]) AS ticker, "
            "UNNEST(?::VARCHAR[]) AS generation) target "
            "WHERE v.ticker = target.ticker AND v.generation = target.generation",
            [del_tickers, del_gens],
        )
    if values:
        db.conn.execute(
            "INSERT INTO price_generation_values "
            "(ticker, generation, date, close, adjustment_factor, basis, "
            "open, high, low, volume) "
            "SELECT unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), "
            "unnest(?::DATE[]), unnest(?::DOUBLE[]), "
            "unnest(?::DOUBLE[]), unnest(?::VARCHAR[]), "
            "unnest(?::DOUBLE[]), unnest(?::DOUBLE[]), "
            "unnest(?::DOUBLE[]), unnest(?::DOUBLE[])",
            [list(column) for column in zip(*values.values())],
        )
    return [header[3] for header in headers.values()]


def extend_generations(
    db, extensions, ohlcv: dict[tuple[str, str], pd.DataFrame] | None = None
) -> None:
    """Append sessions to existing generations given as (ticker, generation, closes, factors).

    Only the listed sessions are written; the generation's other rows and its
    header are untouched, and a session it already holds keeps its value. The
    caller owns the transaction.
    """
    values = {}
    for ticker, generation, closes, factors in extensions:
        ordered = closes.dropna().sort_index()
        ohlcv_frame = ohlcv.get((str(ticker), str(generation))) if ohlcv else None
        o_vals, h_vals, l_vals, v_vals = _extract_ohlcv_columns(
            ohlcv_frame, ordered.index
        )
        for (day, close), o_val, h_val, l_val, v_val in zip(
            ordered.items(), o_vals, h_vals, l_vals, v_vals
        ):
            close_val = float(close)
            if not math.isfinite(close_val) or close_val <= 0:
                raise ValueError(
                    f"{ticker} ({generation}) on {pd.Timestamp(day).date()}: "
                    f"{PRICE_BASIS} requires finite positive close"
                )
            factor = factors.get(day, np.nan)
            factor_val = float(factor) if pd.notna(factor) else None
            if (
                factor_val is None
                or not math.isfinite(factor_val)
                or factor_val <= 0
            ):
                raise ValueError(
                    f"{ticker} ({generation}) on {pd.Timestamp(day).date()}: "
                    f"{PRICE_BASIS} requires finite positive adjustment_factor"
                )
            values[(str(ticker), str(generation), pd.Timestamp(day).date())] = (
                ticker,
                generation,
                pd.Timestamp(day).date(),
                close_val,
                factor_val,
                PRICE_BASIS,
                o_val,
                h_val,
                l_val,
                v_val,
            )
    if not values:
        return
    ensure_price_generation_schema(db)
    db.conn.execute(
        "INSERT INTO price_generation_values "
        "(ticker, generation, date, close, adjustment_factor, basis, "
        "open, high, low, volume) "
        "SELECT unnest(?::VARCHAR[]), unnest(?::VARCHAR[]), "
        "unnest(?::DATE[]), unnest(?::DOUBLE[]), "
        "unnest(?::DOUBLE[]), unnest(?::VARCHAR[]), "
        "unnest(?::DOUBLE[]), unnest(?::DOUBLE[]), "
        "unnest(?::DOUBLE[]), unnest(?::DOUBLE[]) "
        "ON CONFLICT DO NOTHING",
        [list(column) for column in zip(*values.values())],
    )


def _detect_price_corruption(frame: pd.DataFrame) -> str | None:
    """Detect reversible ping-pong spikes or unexplained catastrophic single-day jumps."""
    if len(frame) < 2:
        return None
    dates = frame.index
    close = frame["close"].to_numpy(dtype="float64")
    factors = frame["adjustment_factor"].to_numpy(dtype="float64")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        raw = close / factors
    if not np.isfinite(raw).all() or (raw <= 0).any():
        return "invalid reconstructed raw closes"
    for label, arr in (("raw", raw), ("adjusted", close)):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            ratios = arr[1:] / arr[:-1]
        if not np.isfinite(ratios).all() or (ratios <= 0).any():
            return f"invalid {label} price transitions"
        catastrophic = np.flatnonzero(
            (ratios >= _CATASTROPHIC_UP_RATIO)
            | (ratios <= _CATASTROPHIC_DOWN_RATIO)
        )
        if len(catastrophic):
            idx = int(catastrophic[0])
            return (
                f"catastrophic {label} single-day jump ({ratios[idx]:.4g}x) "
                f"on {dates[idx + 1].date()}"
            )
        spikes = np.flatnonzero(
            (ratios >= _PING_PONG_RATIO) | (ratios <= 1.0 / _PING_PONG_RATIO)
        )
        ping_pongs: list[str] = []
        for idx in spikes.tolist():
            base = float(arr[idx])
            spike_val = float(arr[idx + 1])
            lookahead = arr[idx + 2 : idx + 2 + _PING_PONG_WINDOW_SESSIONS]
            if len(lookahead) == 0:
                continue
            ratio = spike_val / base
            if ratio >= _PING_PONG_RATIO:
                reversals = np.flatnonzero(lookahead <= 2.0 * base)
                if len(reversals):
                    rev_day = dates[idx + 2 + int(reversals[0])].date()
                    msg = (
                        f"reversible {label} ping-pong spike ({ratio:.4g}x) "
                        f"on {dates[idx + 1].date()} reversed by {rev_day}"
                    )
                    if ratio >= _EXTREME_PING_PONG_RATIO:
                        return msg
                    ping_pongs.append(msg)
            else:
                reversals = np.flatnonzero(lookahead >= 0.5 * base)
                if len(reversals):
                    rev_day = dates[idx + 2 + int(reversals[0])].date()
                    msg = (
                        f"reversible {label} ping-pong drop ({ratio:.4g}x) "
                        f"on {dates[idx + 1].date()} reversed by {rev_day}"
                    )
                    if ratio <= 1.0 / _EXTREME_PING_PONG_RATIO:
                        return msg
                    ping_pongs.append(msg)
        if len(ping_pongs) >= _PING_PONG_MIN_COUNT:
            return f"{len(ping_pongs)} repeated ping-pong spikes (first: {ping_pongs[0]})"
    return None


def _generation_break(
    generation: str, frame: pd.DataFrame, actions: pd.DataFrame
) -> tuple[str | None, float]:
    """Return (reason, max dividend residual): a reason means the fetch has a real break.

    For dividend event d, Yahoo's adjustment is
    ``factor[t] = prod(1 - cash_d / raw_close_before_ex_date_d)`` for d > t.
    The prior session close is used because the cash distribution is removed
    from the pre-ex-date share price. ``raw = adjusted_close / adjustment_factor``
    recovers Yahoo's split-adjusted Close for that generation. Yahoo Close is
    already split-adjusted, so a non-dividend adjustment-factor step is not
    accepted as split evidence.
    """
    dates = frame.index
    close = frame["close"].to_numpy(dtype="float64")
    factors = frame["adjustment_factor"].to_numpy(dtype="float64")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        raw = close / factors
    if not np.isfinite(raw).all() or (raw <= 0).any():
        return f"{generation}: invalid reconstructed raw closes", 0.0
    in_range = actions.loc[
        actions["ex_date"].between(dates[0], dates[-1], inclusive="both")
    ].sort_values("ex_date")
    expected_dividend_step = np.ones(len(frame), dtype="float64")
    for action in in_range.itertuples(index=False):
        position = dates.get_indexer([action.ex_date])[0]
        if position < 0:
            return f"{generation}: dividend {action.ex_date.date()} lacks an ex-date price", 0.0
        # The first stored session has no in-generation prior close, so the
        # event's factor transition is outside this generation's evidence.
        if position == 0:
            continue
        cash_amount = float(action.cash_amount)
        prior_raw = float(raw[position - 1])
        if (
            not math.isfinite(cash_amount)
            or cash_amount <= 0
            or cash_amount > _MAX_DIVIDEND_RATIO * prior_raw
        ):
            logger.warning(
                "%s: impossible dividend on %s (cash=%s, prior_raw=%.4g)",
                generation,
                action.ex_date.date(),
                cash_amount,
                prior_raw,
            )
            return (
                f"{generation}: impossible dividend on {action.ex_date.date()} "
                f"({cash_amount:g} vs prior raw close {prior_raw:.4g})",
                0.0,
            )
        event_factor = 1.0 - cash_amount / prior_raw
        if not math.isfinite(event_factor) or event_factor <= 0:
            return (
                f"{generation}: invalid dividend reconstruction on {action.ex_date.date()}",
                0.0,
            )
        # Adj Close's factor rises on the ex-date by the inverse of the
        # dividend haircut applied to the previous session's raw close.
        expected_dividend_step[position] = 1.0 / event_factor

    # Verify each closed-session transition locally. This avoids summing
    # tiny cash-amount/quote-rounding differences over years: on a dividend
    # date compare factor[d]/factor[prev] with 1/(1-D/raw_prev); on any other
    # date the factor must not move.
    max_dividend_error = 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        factor_changes = factors[1:] / factors[:-1]
    if not np.isfinite(factor_changes).all() or (factor_changes <= 0).any():
        return f"{generation}: invalid adjustment-factor transitions", 0.0
    for offset, observed_factor_change in enumerate(factor_changes):
        transition = offset + 1
        local_error = abs(
            float(observed_factor_change / expected_dividend_step[transition]) - 1.0
        )
        if not math.isfinite(local_error) or local_error > _DIVIDEND_STEP_REL_TOL:
            return (
                f"{generation}: unexplained adjustment-factor step on "
                f"{dates[transition].date()}",
                max_dividend_error,
            )
        max_dividend_error = max(max_dividend_error, local_error)

    corruption = _detect_price_corruption(frame)
    if corruption is not None:
        return f"{generation}: {corruption}", max_dividend_error

    return None, max_dividend_error


def _raw_jump_dates(frame: pd.DataFrame) -> list[str]:
    """Dates where the raw close moved by a factor of 2 or more in one session."""
    raw = (frame["close"] / frame["adjustment_factor"]).to_numpy(dtype="float64")
    ratio = raw[1:] / raw[:-1]
    return [
        str(frame.index[offset + 1].date())
        for offset in np.flatnonzero((ratio <= 0.5) | (ratio >= 2.0))
    ]


def certify_adjusted_price_generations(
    generations: dict[str, pd.DataFrame], dividends: pd.DataFrame, *, min_rows: int = 1
) -> dict:
    """Certify the latest valid adjusted fetch of a ticker.

    A price generation is scale-free for return labels: multiplying every close
    in a generation by one constant changes no return. One valid fetch is
    enough. A fetch is invalid when it has duplicate dates, non-finite or
    non-positive values, or a real break (see ``_generation_break``); invalid
    fetches are skipped, and the latest valid one is certified.

    Every other valid fetch is compared with the certified one on return paths
    (normalized on the latest shared session, relative tolerance
    ``_PRICE_CERTIFICATION_REL_TOL``) for close, adjustment factor and their
    scales. Yahoo re-rounds adjusted closes after each dividend, so older
    fetches may differ beyond the tolerance; they are reported in
    ``disagreeing_generations`` and do not block certification.
    """
    stats: dict = {"fetch_count": len(generations)}

    def refuse(reason, invalid=()):
        return {
            "certified": False, "generation_id": None, "reason": reason,
            "stats": stats, "invalid_generations": sorted(invalid),
            "disagreeing_generations": [],
        }

    if not generations:
        return refuse("no adjusted fetch to certify")
    actions = dividends.copy()
    if not {"ex_date", "cash_amount"}.issubset(actions.columns):
        return refuse("dividend evidence is missing ex_date/cash_amount")
    actions["ex_date"] = (
        pd.to_datetime(actions["ex_date"], errors="coerce")
        .dt.tz_localize(None).dt.normalize()
    )
    actions["cash_amount"] = pd.to_numeric(actions["cash_amount"], errors="coerce")
    if (
        actions["ex_date"].isna().any()
        or not np.isfinite(actions["cash_amount"].to_numpy(dtype="float64")).all()
        or actions["cash_amount"].le(0).any()
    ):
        return refuse("dividend evidence contains invalid dates or amounts")
    if actions["ex_date"].duplicated().any():
        return refuse("dividend evidence has duplicate ex-dates")

    normalized: dict[str, pd.DataFrame] = {}
    invalid: dict[str, str] = {}
    max_dividend_error: dict[str, float] = {}
    for generation, source in generations.items():
        generation = str(generation)
        if not {"date", "close", "adjustment_factor"}.issubset(source.columns):
            invalid[generation] = (
                f"{generation}: missing date/close/adjustment_factor evidence"
            )
            continue
        frame = source[["date", "close", "adjustment_factor"]].copy()
        frame["date"] = (
            pd.to_datetime(frame["date"], errors="coerce")
            .dt.tz_localize(None).dt.normalize()
        )
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        frame["adjustment_factor"] = pd.to_numeric(
            frame["adjustment_factor"], errors="coerce"
        )
        if frame["date"].isna().any():
            invalid[generation] = f"{generation}: invalid session dates"
            continue
        frame = frame.set_index("date").sort_index()
        if (
            frame.empty
            or len(frame) < min_rows
            or frame.index.has_duplicates
            or not np.isfinite(frame[["close", "adjustment_factor"]].to_numpy()).all()
            or (frame[["close", "adjustment_factor"]] <= 0).any().any()
        ):
            invalid[generation] = (
                f"{generation}: fewer than {min_rows} valid sessions"
                if len(frame) < min_rows
                else f"{generation}: duplicate dates or invalid close/adjustment factor"
            )
            continue
        reason, residual = _generation_break(generation, frame, actions)
        if reason is not None:
            invalid[generation] = reason
            continue
        normalized[generation] = frame
        max_dividend_error[generation] = residual
    if not normalized:
        return refuse(next(iter(invalid.values())), invalid)

    selected = max(
        normalized,
        key=lambda generation: (
            normalized[generation].index[-1],
            len(normalized[generation]),
            generation,
        ),
    )
    chosen = normalized[selected]
    disagreeing: list[str] = []
    max_fetch_error = 0.0
    max_factor_fetch_error = 0.0
    min_overlap: int | None = None
    for generation, other in normalized.items():
        if generation == selected:
            continue
        overlap = len(chosen.index.intersection(other.index))
        min_overlap = overlap if min_overlap is None else min(min_overlap, overlap)
        agreement = adjusted_paths_agree(other, chosen)
        if agreement.max_close_error is not None:
            max_fetch_error = max(max_fetch_error, agreement.max_close_error)
        if agreement.max_factor_error is not None:
            max_factor_fetch_error = max(
                max_factor_fetch_error, agreement.max_factor_error
            )
        if not agreement.agrees:
            disagreeing.append(generation)

    stats.update(
        valid_fetch_count=len(normalized),
        min_pair_overlap=min_overlap,
        max_normalized_fetch_error=max_fetch_error,
        max_normalized_factor_error=max_factor_fetch_error,
        max_dividend_reconstruction_error=max_dividend_error[selected],
        raw_jump_dates=_raw_jump_dates(chosen),
    )
    reason = (
        f"certified yfinance-adjusted-close-v1: latest of {len(normalized)} valid "
        f"fetches ({len(invalid)} invalid, {len(disagreeing)} differing beyond "
        f"{_PRICE_CERTIFICATION_REL_TOL:.1g}), max normalized fetch error "
        f"{max_fetch_error:.8g}, factor fetch error {max_factor_fetch_error:.8g}, "
        f"local dividend residual {max_dividend_error[selected]:.8g}"
    )
    return {
        "certified": True, "generation_id": selected, "reason": reason, "stats": stats,
        "invalid_generations": sorted(invalid),
        "disagreeing_generations": sorted(disagreeing),
    }


def certify_generations_jointly(
    generations: dict[str, pd.DataFrame], dividends: pd.DataFrame
) -> dict:
    """Certify only when every given generation is valid and they agree.

    A return window is read from one generation but verified against another,
    so unlike :func:`certify_adjusted_price_generations` (latest valid fetch
    wins) it needs the whole set to hold up together.
    """
    result = certify_adjusted_price_generations(generations, dividends)
    if result["certified"] and (
        result["invalid_generations"] or result["disagreeing_generations"]
    ):
        return {
            **result,
            "certified": False,
            "reason": (
                f"generations do not certify jointly: invalid "
                f"{result['invalid_generations']}, differing beyond "
                f"{_PRICE_CERTIFICATION_REL_TOL:.1g} {result['disagreeing_generations']}"
            ),
        }
    return result


def publish_price_generation_certification(
    db, ticker: str, certification: dict, old_state: dict
) -> dict:
    """Write the served state a certification result implies; return it.

    A valid comparable served generation stays served; if a ``COMPARABLE``
    ``served_generation`` fails certification, it is demoted to
    ``Comparability.UNKNOWN`` (or replaced if another generation certifies).
    """
    served = old_state.get("generation_id")
    invalid_gens = set(certification.get("invalid_generations") or ())
    was_comparable = (
        Comparability(old_state["comparability_status"]) is Comparability.COMPARABLE
    )
    keep_served = was_comparable and bool(served) and served not in invalid_gens
    alternate = None
    if certification.get("certified"):
        generation = served if keep_served else certification["generation_id"]
        if keep_served:
            # Keep the newest valid fetch whose history extends beyond the
            # served generation.  Certification can select a newer fetch (or
            # report it as disagreeing with another fetch); dropping this
            # pointer here makes pruning erase the evidence needed to detect a
            # frozen served ticker.
            candidates = set(certification.get("disagreeing_generations") or ())
            selected_gen = certification.get("generation_id")
            if selected_gen:
                candidates.add(selected_gen)
            previous_alternate = old_state.get("alternate_generation")
            if previous_alternate and previous_alternate not in invalid_gens:
                candidates.add(previous_alternate)
            candidates.discard(served)
            candidates.difference_update(invalid_gens)
            if candidates:
                rows = db.conn.execute(
                    "SELECT generation, MAX(date) FROM price_generation_values "
                    "WHERE ticker = ? AND basis = ? "
                    "AND generation IN (SELECT UNNEST(?)) "
                    "GROUP BY generation",
                    [ticker, PRICE_BASIS, sorted(candidates)],
                ).fetchall()
                max_dates = {str(gen): max_date for gen, max_date in rows}
                served_row = db.conn.execute(
                    "SELECT MAX(date) FROM price_generation_values "
                    "WHERE ticker = ? AND generation = ? AND basis = ?",
                    [ticker, served, PRICE_BASIS],
                ).fetchone()
                served_max = served_row[0] if served_row else None
                fresher = [
                    (max_date, candidate)
                    for candidate, max_date in max_dates.items()
                    if max_date is not None
                    and served_max is not None
                    and max_date > served_max
                ]
                if fresher:
                    alternate = max(fresher)[1]
        status = Comparability.COMPARABLE
        reason = certification["reason"]
        if was_comparable and not keep_served and served and served != generation:
            logger.warning(
                "%s: replaced invalid comparable served generation %s with certified %s",
                ticker,
                served,
                generation,
            )
    else:
        generation = served
        alternate = certification.get("generation_id")
        detail = certification.get("reason", "no evidence")
        if was_comparable:
            status = Comparability.UNKNOWN
            reason = (
                "demoted comparable served generation to unknown: "
                f"adjusted-generation certification failed: {detail}"
            )
            logger.warning("%s: %s", ticker, reason)
        else:
            status = Comparability.UNKNOWN
            reason = (
                "price comparability unknown: adjusted-generation certification "
                f"failed: {detail}"
            )
    set_generation_states(db, [(ticker, generation, status, alternate, reason)])
    return {
        "generation_id": generation,
        "comparability_status": status,
        "alternate_generation": alternate,
        "reason": reason,
    }


def set_generation_states(db, rows) -> None:
    """Upsert (ticker, served, comparability, alternate, reason) state rows.

    The caller owns the transaction.
    """
    rows = [
        (ticker, served, Comparability(status).value, alternate, reason)
        for ticker, served, status, alternate, reason in rows
    ]
    if not rows:
        return
    db.conn.executemany(
        "INSERT INTO price_generation_state VALUES (?,?,?,?,?) "
        "ON CONFLICT(ticker) DO UPDATE SET served_generation=excluded.served_generation, "
        "comparability=excluded.comparability, "
        "alternate_generation=excluded.alternate_generation, reason=excluded.reason",
        rows,
    )


def spinoff_factor(
    parent_raw_before: float, parent_raw_ex_day: float, market_return: float
) -> float:
    """Fraction of the parent's pre-ex-date value that stays in the parent.

    The parent's ex-date return net of the market's return that day: the
    distribution is the only large move left. The error is the parent's
    idiosyncratic one-day move (about 1-2 pp). Valuing the distributed child at
    its first close instead missed by 7 pp on KAR/IAA, because that close is
    not the value at distribution. It is the factor Yahoo folds into ``Close``
    (like a split) when it adjusts a spin-off.
    """
    if min(parent_raw_before, parent_raw_ex_day, market_return) <= 0:
        raise ValueError("spin-off inputs must be positive")
    factor = parent_raw_ex_day / parent_raw_before / market_return
    if not 0.0 < factor < 1.0:
        raise ValueError(f"spin-off factor {factor:.4f} outside (0, 1)")
    return factor


def apply_spinoff(frame: pd.DataFrame, ex_date: pd.Timestamp, factor: float) -> pd.DataFrame:
    """Put sessions before ``ex_date`` on the post-spin-off level.

    Like a split, a spin-off scales the split-adjusted ``close`` of every
    earlier session; ``adjustment_factor`` carries dividends only, so it is
    unchanged and ``close / adjustment_factor`` stays free of a jump. Dividends
    before ``ex_date`` must be scaled by the same ``factor`` (per-share cash on
    the new level) for the dividend-step certification to hold.
    """
    out = frame.copy()
    before = out.index < ex_date
    out.loc[before, "close"] = out.loc[before, "close"] * factor
    return out


# ── Merging an incoming generation into the served one ──


@dataclass(frozen=True, slots=True)
class ServedGeneration:
    """The generation readers see for one ticker; ``frame`` is indexed by session."""

    generation: str
    basis: str
    comparability: Comparability
    frame: pd.DataFrame  # close, adjustment_factor


class MergeAction(Enum):
    PROMOTED = "promoted"  # no served history: the incoming generation is served
    EXTENDED = "extended"  # agrees: its new sessions are appended on the served scale
    UNCHANGED = "unchanged"  # agrees and adds no session
    REJECTED = "rejected"  # stored as the alternate; the served generation stays


@dataclass(frozen=True, slots=True)
class GenerationMerge:
    """What merging one incoming generation writes, and why."""

    action: MergeAction
    added: pd.Series  # closes of the sessions new to the served history
    generations: tuple[tuple, ...]  # store_generations entries
    extension: tuple | None  # (ticker, generation, closes, factors): sessions appended to the served generation
    state: tuple | None  # set_generation_states row
    agreement: PathAgreement | None
    reason: str | None
    ohlcv: pd.DataFrame | None = None
    requires_full_refetch: bool = False


def _valid_adjusted_frame(frame: pd.DataFrame, *, min_rows: int = 2) -> bool:
    values = frame[["close", "adjustment_factor"]].to_numpy(dtype="float64")
    return bool(
        len(values) >= min_rows
        and isinstance(frame.index, pd.DatetimeIndex)
        and frame.index.tz is None
        and not frame.index.hasnans
        and not frame.index.has_duplicates
        and frame.index.is_monotonic_increasing
        and frame.index.equals(frame.index.normalize())
        and np.isfinite(values).all()
        and (values > 0).all()
    )


def _is_clean_split_ratio(scale: float) -> bool:
    if not math.isfinite(scale) or scale <= 0:
        return False
    ratio = max(scale, 1.0 / scale)
    if ratio < 1.2:
        return False
    nearest = round(ratio)
    if nearest >= 2 and abs(ratio / nearest - 1.0) <= _PRICE_CERTIFICATION_REL_TOL:
        return True
    for num, den in _SPLIT_FRACTION_RATIOS:
        if abs(ratio / (num / den) - 1.0) <= _PRICE_CERTIFICATION_REL_TOL:
            return True
    return False


def _detect_retroactive_split(
    old: pd.DataFrame, new: pd.DataFrame
) -> tuple[bool, float | None, float | None]:
    """Return ``(is_split, close_ratio, factor_ratio)`` for clean constant-ratio splits."""
    overlap = old.index.intersection(new.index).sort_values()
    if len(overlap) < 2:
        return False, None, None
    close_cmp = _compare_price_paths(
        old["close"], new["close"], _PRICE_CERTIFICATION_REL_TOL
    )
    factor_cmp = _compare_price_paths(
        old["adjustment_factor"],
        new["adjustment_factor"],
        _PRICE_CERTIFICATION_REL_TOL,
    )
    if not (close_cmp["comparable"] and factor_cmp["comparable"]):
        return False, None, None
    close_scale = close_cmp["scale"]
    factor_scale = factor_cmp["scale"]
    if close_scale is None or factor_scale is None:
        return False, None, None
    if abs(factor_scale - 1.0) > _PRICE_CERTIFICATION_REL_TOL:
        return False, None, None
    if not _is_clean_split_ratio(close_scale):
        return False, None, None
    old_c = pd.to_numeric(old["close"].reindex(overlap), errors="coerce").to_numpy(dtype="float64")
    new_c = pd.to_numeric(new["close"].reindex(overlap), errors="coerce").to_numpy(dtype="float64")
    ratios = old_c / new_c
    if float(np.abs(ratios / close_scale - 1.0).max()) > max(5e-2, _PRICE_CERTIFICATION_REL_TOL):
        return False, None, None
    return True, close_scale, factor_scale


def _scale_ohlcv_extension(
    ohlcv: pd.DataFrame | None, sessions: pd.Index, scale: float
) -> pd.DataFrame | None:
    """Scale ``open``, ``high``, ``low`` by ``scale`` for appended sessions; leave ``volume`` unscaled."""
    if ohlcv is None:
        return None
    ext_ohlcv = ohlcv.loc[sessions].copy()
    for col in ("open", "high", "low"):
        if col not in ext_ohlcv.columns:
            continue
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled_col = ext_ohlcv[col] * scale
        ext_ohlcv[col] = scaled_col.where(
            np.isfinite(scaled_col) & (scaled_col > 0), np.nan
        )
    return ext_ohlcv


def _spanned_dividend_ex_dates(
    dividends: pd.DataFrame | None,
    after_date: pd.Timestamp,
    up_to_date: pd.Timestamp,
) -> list[date]:
    """Return sorted ex-dates strictly in ``(after_date, up_to_date]``."""
    if dividends is None or dividends.empty or "ex_date" not in dividends.columns:
        return []
    ex_dates = (
        pd.to_datetime(dividends["ex_date"], errors="coerce")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    mask = ex_dates.notna() & (ex_dates > after_date) & (ex_dates <= up_to_date)
    return sorted({ts.date() for ts in ex_dates.loc[mask]})


def _clean_dividend_actions(dividends: pd.DataFrame | None) -> pd.DataFrame | None:
    """Return deduplicated positive finite ``(ex_date, cash_amount)`` rows, or None."""
    if (
        dividends is None
        or dividends.empty
        or not {"ex_date", "cash_amount"}.issubset(dividends.columns)
    ):
        return None
    actions = dividends[["ex_date", "cash_amount"]].copy()
    actions["ex_date"] = (
        pd.to_datetime(actions["ex_date"], errors="coerce")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    actions["cash_amount"] = pd.to_numeric(actions["cash_amount"], errors="coerce")
    actions = actions.loc[
        actions["ex_date"].notna()
        & np.isfinite(actions["cash_amount"].to_numpy(dtype="float64"))
        & (actions["cash_amount"] > 0)
    ]
    if actions.empty:
        return None
    return (
        actions.groupby("ex_date", as_index=False, sort=True)["cash_amount"]
        .max()
        .sort_values("ex_date")
        .reset_index(drop=True)
    )


def _unadjusted_spanned_dividend_reason(
    incoming: pd.DataFrame,
    dividends: pd.DataFrame | None,
    after_date: pd.Timestamp,
    up_to_date: pd.Timestamp,
) -> str | None:
    """Detect incoming ex-date bars whose adjustment_factor was not adjusted yet."""
    if (
        dividends is None
        or dividends.empty
        or not {"ex_date", "cash_amount"}.issubset(dividends.columns)
    ):
        return None
    actions = dividends[["ex_date", "cash_amount"]].copy()
    actions["ex_date"] = (
        pd.to_datetime(actions["ex_date"], errors="coerce")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    actions["cash_amount"] = pd.to_numeric(actions["cash_amount"], errors="coerce")
    actions = actions.loc[
        actions["ex_date"].notna()
        & (actions["ex_date"] > after_date)
        & (actions["ex_date"] <= up_to_date)
        & np.isfinite(actions["cash_amount"].to_numpy(dtype="float64"))
        & (actions["cash_amount"] > 0)
    ].sort_values("ex_date")
    if actions.empty:
        return None
    dates = incoming.index
    close = incoming["close"].to_numpy(dtype="float64")
    factors = incoming["adjustment_factor"].to_numpy(dtype="float64")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        raw = close / factors
    if not np.isfinite(raw).all() or (raw <= 0).any():
        return None
    for action in actions.itertuples(index=False):
        position = dates.get_indexer([action.ex_date])[0]
        if position <= 0:
            continue
        prior_raw = float(raw[position - 1])
        cash_amount = float(action.cash_amount)
        if prior_raw <= 0 or cash_amount > _MAX_DIVIDEND_RATIO * prior_raw:
            continue
        event_factor = 1.0 - cash_amount / prior_raw
        if not math.isfinite(event_factor) or event_factor <= 0:
            continue
        expected_step = 1.0 / event_factor
        observed_step = float(factors[position] / factors[position - 1])
        local_error = abs(observed_step / expected_step - 1.0)
        if not math.isfinite(local_error) or local_error > _DIVIDEND_STEP_REL_TOL:
            return (
                f"incoming fetch has unadjusted dividend step on {action.ex_date.date()} "
                f"(observed factor step {observed_step:.6g}, expected {expected_step:.6g})"
            )
    return None


def merge_generation(
    ticker: str,
    served: ServedGeneration | None,
    incoming_generation: str,
    incoming: pd.DataFrame,
    incoming_ohlcv: pd.DataFrame | None = None,
    *,
    dividends: pd.DataFrame | None = None,
) -> GenerationMerge:
    """Decide how a valid adjusted fetch joins a ticker's served history.

    ``incoming`` is indexed by session with finite positive ``close`` and
    ``adjustment_factor`` on the adjusted basis. Corrupt or truncated served
    histories and clean constant-ratio retroactive splits self-heal by promoting
    the valid incoming generation.
    """
    if not _valid_adjusted_frame(incoming):
        raise ValueError(
            "incoming generation must have unique ordered session dates "
            "and finite positive values"
        )
    incoming_corruption = _detect_price_corruption(incoming)
    if incoming_corruption is not None:
        raise ValueError(f"incoming generation failed validation: {incoming_corruption}")
    clean_ohlcv = _clean_ohlcv_frame(incoming_ohlcv, incoming.index)
    incoming_entry = (
        ticker, incoming_generation, incoming["close"],
        incoming["adjustment_factor"], PRICE_BASIS,
    )
    if served is None:
        return GenerationMerge(
            MergeAction.PROMOTED,
            incoming["close"],
            (incoming_entry,),
            None,
            (ticker, incoming_generation, Comparability.COMPARABLE, None, None),
            None,
            None,
            ohlcv=clean_ohlcv,
        )

    agreement = None

    def _rejected(
        rej_reason: str, *, use_unique_alt: bool, requires_full_refetch: bool = False
    ) -> GenerationMerge:
        alt_generation = incoming_generation
        if use_unique_alt and alt_generation == served.generation:
            alt_generation = _generation_id(
                ticker, incoming["close"], incoming["adjustment_factor"], PRICE_BASIS
            )
            if alt_generation == served.generation:
                alt_generation = f"{incoming_generation}:alt"
        alt_entry = (
            ticker,
            alt_generation,
            incoming["close"],
            incoming["adjustment_factor"],
            PRICE_BASIS,
        )
        return GenerationMerge(
            MergeAction.REJECTED,
            incoming["close"].iloc[0:0],
            (alt_entry,),
            None,
            (ticker, served.generation, served.comparability, alt_generation, rej_reason),
            agreement,
            rej_reason,
            ohlcv=clean_ohlcv,
            requires_full_refetch=requires_full_refetch,
        )

    match served.comparability:
        case Comparability.UNKNOWN:
            if (
                _valid_adjusted_frame(served.frame)
                and incoming.index.min() > served.frame.index.min()
            ):
                return _rejected(
                    f"unknown served generation ({served.frame.index.min().date()}.."
                    f"{served.frame.index.max().date()}) requires full-history re-fetch "
                    f"rather than partial slice ({incoming.index.min().date()}.."
                    f"{incoming.index.max().date()})",
                    use_unique_alt=True,
                    requires_full_refetch=True,
                )
            return GenerationMerge(
                MergeAction.PROMOTED,
                incoming["close"],
                (incoming_entry,),
                None,
                (
                    ticker,
                    incoming_generation,
                    Comparability.COMPARABLE,
                    None,
                    "promoted valid adjusted fetch over unknown served generation",
                ),
                None,
                None,
                ohlcv=clean_ohlcv,
            )
        case Comparability.COMPARABLE:
            if served.basis != PRICE_BASIS:
                return GenerationMerge(
                    MergeAction.PROMOTED,
                    incoming["close"],
                    (incoming_entry,),
                    None,
                    (
                        ticker,
                        incoming_generation,
                        Comparability.COMPARABLE,
                        None,
                        f"promoted valid adjusted fetch over legacy basis {served.basis}",
                    ),
                    None,
                    None,
                    ohlcv=clean_ohlcv,
                )
            served_issue = (
                None
                if _valid_adjusted_frame(served.frame)
                else "served history lacks valid adjusted-close frame (<2 rows or invalid adjustment factors)"
            )
            if served_issue is None:
                served_issue = _detect_price_corruption(served.frame)
            if served_issue is None:
                clean_divs = _clean_dividend_actions(dividends)
                if clean_divs is not None:
                    served_break, _ = _generation_break(
                        served.generation, served.frame, clean_divs
                    )
                    if served_break is not None:
                        if incoming.index.min() > served.frame.index.min():
                            return _rejected(
                                f"served generation has adjustment break ({served_break}) "
                                f"and incremental fetch ({incoming.index.min().date()}.."
                                f"{incoming.index.max().date()}) requires a full-history re-fetch",
                                use_unique_alt=True,
                                requires_full_refetch=True,
                            )
                        incoming_break, _ = _generation_break(
                            incoming_generation, incoming, clean_divs
                        )
                        if incoming_break is None:
                            served_issue = served_break
            if served_issue is not None:
                promo_reason = (
                    f"promoted valid adjusted fetch over invalid served generation "
                    f"{served.generation}: {served_issue}"
                )
                logger.warning("%s: %s", ticker, promo_reason)
                return GenerationMerge(
                    MergeAction.PROMOTED,
                    incoming["close"],
                    (incoming_entry,),
                    None,
                    (
                        ticker,
                        incoming_generation,
                        Comparability.COMPARABLE,
                        None,
                        promo_reason,
                    ),
                    None,
                    None,
                    ohlcv=clean_ohlcv,
                )
            agreement = adjusted_paths_agree(served.frame, incoming)
            if not agreement.agrees:
                is_split, close_ratio, factor_ratio = _detect_retroactive_split(
                    served.frame, incoming
                )
                if is_split:
                    promo_reason = (
                        f"promoted retroactive split-adjusted fetch over "
                        f"{served.generation} (close ratio={close_ratio:.6g}, "
                        f"factor ratio={factor_ratio:.6g})"
                    )
                    logger.warning("%s: %s", ticker, promo_reason)
                    return GenerationMerge(
                        MergeAction.PROMOTED,
                        incoming["close"],
                        (incoming_entry,),
                        None,
                        (
                            ticker,
                            incoming_generation,
                            Comparability.COMPARABLE,
                            None,
                            promo_reason,
                        ),
                        agreement,
                        None,
                        ohlcv=clean_ohlcv,
                    )
            reason = (
                None
                if agreement.agrees
                else "served generation remains comparable; new fetch stored "
                f"as alternate, not merged: {agreement.reason}"
            )

    if reason is not None:
        return _rejected(reason, use_unique_alt=True)

    new_sessions = incoming.index.difference(served.frame.index)
    if new_sessions.empty:
        return GenerationMerge(
            MergeAction.UNCHANGED, incoming["close"].iloc[0:0], (), None, None, agreement, None
        )

    served_min = served.frame.index.min()
    served_max = served.frame.index.max()
    incoming_min = incoming.index.min()
    incoming_max = incoming.index.max()
    spanned_divs = _spanned_dividend_ex_dates(dividends, served_max, incoming_max)
    if spanned_divs and incoming_min > served_min:
        sample = ", ".join(d.isoformat() for d in spanned_divs[:5]) + (
            "..." if len(spanned_divs) > 5 else ""
        )
        return _rejected(
            "served generation remains comparable; incremental fetch "
            f"({incoming_min.date()}..{incoming_max.date()}) spans dividend ex-date(s) "
            f"({sample}) after {served_max.date()} and requires a full-history re-fetch",
            use_unique_alt=True,
            requires_full_refetch=True,
        )
    if spanned_divs:
        unadjusted_reason = _unadjusted_spanned_dividend_reason(
            incoming, dividends, served_max, incoming_max
        )
        if unadjusted_reason is not None:
            return _rejected(
                f"served generation remains comparable; {unadjusted_reason}",
                use_unique_alt=True,
            )

    # One constant puts the fetch on the served level; returns are unchanged.
    # Use factor_scale (not close scale) so single-session OTC quote noise on
    # the stitch boundary never injects an artificial adjustment-factor step.
    ext_scale = (
        agreement.factor_scale
        if agreement.factor_scale is not None
        else agreement.scale
    )
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = incoming.loc[new_sessions, ["close", "adjustment_factor"]] * ext_scale
    if not _valid_adjusted_frame(scaled, min_rows=1):
        return _rejected(
            "served generation remains comparable; incoming scale produces invalid values",
            use_unique_alt=False,
        )
    # Served rows are never rewritten and the history is not stored again: the
    # new sessions are appended to the served generation, which keeps its id.
    # (Storing the merged history under a new id left a full copy behind on
    # every refresh: 43.6M of 103.1M value rows were such copies.)
    return GenerationMerge(
        MergeAction.EXTENDED,
        scaled["close"],
        (),
        (ticker, served.generation, scaled["close"], scaled["adjustment_factor"]),
        (
            ticker, served.generation, Comparability.COMPARABLE, None,
            f"verified adjusted return paths; level scale={ext_scale:.12g}",
        ),
        agreement,
        None,
        ohlcv=_scale_ohlcv_extension(clean_ohlcv, new_sessions, ext_scale),
    )


def served_generations(
    conn, tickers: list[str], *, catalog: str | None = None
) -> dict[str, ServedGeneration]:
    """Served generation of each ticker that has one with stored values.

    ``catalog`` names an attached database; the default is the connection's own.
    """
    prefix = f"{catalog}." if catalog else ""
    if not (
        _table_exists(conn, "price_generation_state", catalog=catalog)
        and _table_exists(conn, "price_generation_values", catalog=catalog)
        and _table_exists(conn, "price_generations", catalog=catalog)
    ):
        return {}
    table_cols = {
        row[1]
        for row in conn.execute(
            f"PRAGMA table_info('{prefix}price_generation_values')"
        ).fetchall()
    }
    ohlcv_cols = [col for col in _OHLCV_COLUMNS if col in table_cols]
    ohlcv_select = "".join(f", v.{col}" for col in ohlcv_cols)
    rows = conn.execute(
        "SELECT s.ticker, s.served_generation, s.comparability, g.basis, "
        f"v.date, v.close, v.adjustment_factor{ohlcv_select} "
        f"FROM {prefix}price_generation_state s "
        f"JOIN {prefix}price_generations g ON g.ticker=s.ticker "
        "AND g.generation=s.served_generation "
        f"JOIN {prefix}price_generation_values v ON v.ticker=s.ticker "
        "AND v.generation=s.served_generation "
        "WHERE s.ticker IN (SELECT UNNEST(?)) ORDER BY s.ticker, v.date",
        [list(tickers)],
    ).fetchdf()
    served = {}
    for ticker, group in rows.groupby("ticker", sort=False):
        data = {
            "close": pd.to_numeric(group["close"], errors="coerce").to_numpy(),
            "adjustment_factor": pd.to_numeric(
                group["adjustment_factor"], errors="coerce"
            ).to_numpy(dtype="float64"),
        }
        for col in ohlcv_cols:
            data[col] = pd.to_numeric(group[col], errors="coerce").to_numpy(
                dtype="float64"
            )
        frame = pd.DataFrame(
            data,
            index=pd.DatetimeIndex(pd.to_datetime(group["date"])),
        )
        served[str(ticker)] = ServedGeneration(
            generation=str(group["served_generation"].iloc[0]),
            basis=str(group["basis"].iloc[0]),
            comparability=Comparability(group["comparability"].iloc[0]),
            frame=frame,
        )
    return served


def _clear_alternates(conn, tickers: list[str]) -> None:
    if not tickers:
        return
    conn.execute(
        "UPDATE price_generation_state SET alternate_generation = NULL "
        "WHERE ticker IN (SELECT UNNEST(?)) AND alternate_generation IS NOT NULL",
        [tickers],
    )


class _MergeWriteBatch:
    """Accumulates generation/extension/state/OHLCV mutations across tickers."""

    def __init__(self) -> None:
        self.generations: list[tuple] = []
        self.extensions: list[tuple] = []
        self.gen_ohlcv: dict[tuple[str, str], pd.DataFrame] = {}
        self.ext_ohlcv: dict[tuple[str, str], pd.DataFrame] = {}
        self.states: list[tuple] = []
        self.unchanged_tickers: list[str] = []
        self.touched_tickers: list[str] = []

    def add(self, ticker: str, merge: GenerationMerge) -> None:
        self.touched_tickers.append(str(ticker))
        if merge.action is MergeAction.UNCHANGED:
            self.unchanged_tickers.append(str(ticker))
        for entry in merge.generations:
            self.generations.append(entry)
            if merge.ohlcv is not None:
                self.gen_ohlcv[(str(entry[0]), str(entry[1]))] = merge.ohlcv
        if merge.extension is not None:
            self.extensions.append(merge.extension)
            if merge.ohlcv is not None:
                self.ext_ohlcv[
                    (str(merge.extension[0]), str(merge.extension[1]))
                ] = merge.ohlcv
        if merge.state is not None:
            self.states.append(merge.state)

    def apply(self, db: Database, *, in_transaction: bool = False) -> None:
        store_generations(db, self.generations, ohlcv=self.gen_ohlcv or None)
        extend_generations(db, self.extensions, ohlcv=self.ext_ohlcv or None)
        set_generation_states(db, self.states)
        if self.touched_tickers:
            if not in_transaction:
                ensure_price_generation_schema(db)
            _clear_alternates(db.conn, self.unchanged_tickers)
            PriceRepository(db.conn).prune_unserved_price_generations(
                sorted(set(self.touched_tickers)), _in_transaction=in_transaction
            )


def _table_exists(
    conn, table_name: str, *, catalog: str | None = None
) -> bool:
    """Return True if ``table_name`` exists in ``catalog`` (or current database)."""
    if catalog is not None:
        return bool(
            conn.execute(
                "SELECT COUNT(*) FROM duckdb_tables() "
                "WHERE database_name = ? AND table_name = ?",
                [catalog, table_name],
            ).fetchone()[0]
        )
    return bool(
        conn.execute(
            "SELECT COUNT(*) FROM duckdb_tables() "
            "WHERE database_name = current_database() AND table_name = ?",
            [table_name],
        ).fetchone()[0]
    )


def _served_min_dates(conn, tickers: list[str]) -> dict[str, date]:
    """Return earliest served session date per ticker when the generation store exists."""
    clean = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    if not clean or not PriceRepository(conn).has_generation_store():
        return {}
    rows = conn.execute(
        "SELECT s.ticker, MIN(v.date) "
        "FROM price_generation_state s "
        "JOIN price_generation_values v "
        "  ON v.ticker = s.ticker AND v.generation = s.served_generation "
        "WHERE s.ticker IN (SELECT UNNEST(?)) "
        "GROUP BY s.ticker",
        [clean],
    ).fetchall()
    return {
        str(ticker): pd.Timestamp(min_d).date()
        for ticker, min_d in rows
        if min_d is not None
    }


def _load_dividends_by_ticker(
    conn,
    tickers: list[str],
    *,
    extra_catalog: str | None = None,
    extra_table: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Load positive finite dividend events per ticker from main and optional attached/temp table."""
    clean = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    if not clean:
        return {}
    frames: list[pd.DataFrame] = []
    sources: list[str] = []
    if _table_exists(conn, "dividends"):
        sources.append("dividends")
    if extra_catalog is not None and _table_exists(conn, "dividends", catalog=extra_catalog):
        sources.append(f"{extra_catalog}.dividends")
    if extra_table is not None:
        sources.append(extra_table)
    for table_ref in sources:
        df = conn.execute(
            f"SELECT ticker, ex_date, cash_amount FROM {table_ref} "
            "WHERE ticker IN (SELECT UNNEST(?)) "
            "AND cash_amount IS NOT NULL AND isfinite(cash_amount) AND cash_amount > 0 "
            "ORDER BY ticker, ex_date",
            [clean],
        ).fetchdf()
        if not df.empty:
            frames.append(df)
    if not frames:
        return {}
    combined = pd.concat(frames, ignore_index=True)
    combined["ticker"] = combined["ticker"].astype(str).str.strip().str.upper()
    combined["ex_date"] = pd.to_datetime(combined["ex_date"], errors="coerce").dt.normalize()
    combined["cash_amount"] = pd.to_numeric(combined["cash_amount"], errors="coerce")
    combined = combined.dropna(subset=["ticker", "ex_date", "cash_amount"])
    combined = (
        combined.groupby(["ticker", "ex_date"], as_index=False, sort=True)["cash_amount"]
        .max()
        .sort_values(["ticker", "ex_date"])
    )
    return {
        str(t): frame[["ex_date", "cash_amount"]].reset_index(drop=True)
        for t, frame in combined.groupby("ticker", sort=False)
    }


def _impossible_dividend_rows(conn, source_sql: str) -> list[tuple]:
    """Return ``(ticker, ex_date, cash_amount, prev_raw_close)`` exceeding 50% of prior raw close.

    Prefers ``served_generation`` when it holds a valid session before
    ``ex_date`` and falls back to any generation in ``price_generation_values``.
    Uses DuckDB ``ASOF LEFT JOIN`` for O((D + P) log P) execution instead of a
    quadratic range join.
    """
    if not _table_exists(conn, "price_generation_values"):
        return []
    has_state = _table_exists(conn, "price_generation_state")
    if has_state:
        query = f"""
        WITH div_src AS (
            SELECT ticker, CAST(ex_date AS DATE) AS ex_date, cash_amount
            FROM ({source_sql})
        ),
        valid_prices AS (
            SELECT v.ticker,
                   v.generation,
                   CAST(v.date AS DATE) AS date,
                   TRY_CAST(v.close AS DOUBLE) / TRY_CAST(v.adjustment_factor AS DOUBLE) AS raw_close
            FROM price_generation_values v
            WHERE v.ticker IN (SELECT DISTINCT ticker FROM div_src)
              AND TRY_CAST(v.close AS DOUBLE) IS NOT NULL
              AND isfinite(TRY_CAST(v.close AS DOUBLE))
              AND TRY_CAST(v.close AS DOUBLE) > 0
              AND TRY_CAST(v.adjustment_factor AS DOUBLE) IS NOT NULL
              AND isfinite(TRY_CAST(v.adjustment_factor AS DOUBLE))
              AND TRY_CAST(v.adjustment_factor AS DOUBLE) > 0
        ),
        served_prices AS (
            SELECT p.ticker, p.date, p.raw_close
            FROM valid_prices p
            JOIN price_generation_state s
              ON s.ticker = p.ticker AND s.served_generation = p.generation
        ),
        fallback_prices AS (
            SELECT ticker, date, arg_max(raw_close, generation) AS raw_close
            FROM valid_prices
            GROUP BY ticker, date
        ),
        matched AS (
            SELECT d.ticker,
                   d.ex_date,
                   d.cash_amount,
                   COALESCE(sp.raw_close, fp.raw_close) AS prev_raw_close
            FROM div_src d
            ASOF LEFT JOIN served_prices sp
              ON sp.ticker = d.ticker AND d.ex_date > sp.date
            ASOF LEFT JOIN fallback_prices fp
              ON fp.ticker = d.ticker AND d.ex_date > fp.date
        )
        SELECT ticker, ex_date, cash_amount, prev_raw_close
        FROM matched
        WHERE prev_raw_close IS NOT NULL
          AND prev_raw_close > 0
          AND cash_amount > ? * prev_raw_close
        ORDER BY ticker, ex_date
        """
    else:
        query = f"""
        WITH div_src AS (
            SELECT ticker, CAST(ex_date AS DATE) AS ex_date, cash_amount
            FROM ({source_sql})
        ),
        valid_prices AS (
            SELECT v.ticker,
                   v.generation,
                   CAST(v.date AS DATE) AS date,
                   TRY_CAST(v.close AS DOUBLE) / TRY_CAST(v.adjustment_factor AS DOUBLE) AS raw_close
            FROM price_generation_values v
            WHERE v.ticker IN (SELECT DISTINCT ticker FROM div_src)
              AND TRY_CAST(v.close AS DOUBLE) IS NOT NULL
              AND isfinite(TRY_CAST(v.close AS DOUBLE))
              AND TRY_CAST(v.close AS DOUBLE) > 0
              AND TRY_CAST(v.adjustment_factor AS DOUBLE) IS NOT NULL
              AND isfinite(TRY_CAST(v.adjustment_factor AS DOUBLE))
              AND TRY_CAST(v.adjustment_factor AS DOUBLE) > 0
        ),
        fallback_prices AS (
            SELECT ticker, date, arg_max(raw_close, generation) AS raw_close
            FROM valid_prices
            GROUP BY ticker, date
        ),
        matched AS (
            SELECT d.ticker,
                   d.ex_date,
                   d.cash_amount,
                   fp.raw_close AS prev_raw_close
            FROM div_src d
            ASOF LEFT JOIN fallback_prices fp
              ON fp.ticker = d.ticker AND d.ex_date > fp.date
        )
        SELECT ticker, ex_date, cash_amount, prev_raw_close
        FROM matched
        WHERE prev_raw_close IS NOT NULL
          AND prev_raw_close > 0
          AND cash_amount > ? * prev_raw_close
        ORDER BY ticker, ex_date
        """
    return conn.execute(query, [_MAX_DIVIDEND_RATIO]).fetchall()


def _quarantine_impossible_dividends(conn, stage_table: str) -> list[tuple]:
    """Delete impossible (>50% prior raw close) rows from ``stage_table`` and log a warning."""
    bad_rows = _impossible_dividend_rows(
        conn, f"SELECT ticker, ex_date, cash_amount FROM {stage_table}"
    )
    if bad_rows:
        sample = ", ".join(
            f"{t}({d}: {amt:g} > 50% of {raw:.4g})"
            for t, d, amt, raw in bad_rows[:5]
        )
        logger.warning(
            "Quarantined %d impossible dividend(s) (>50%% of prior raw close): %s",
            len(bad_rows),
            sample,
        )
        bad_tickers = [str(r[0]) for r in bad_rows]
        bad_dates = [r[1] for r in bad_rows]
        conn.execute(
            f"DELETE FROM {stage_table} d "
            "USING (SELECT UNNEST(?::VARCHAR[]) AS ticker, UNNEST(?::DATE[]) AS ex_date) b "
            "WHERE d.ticker = b.ticker AND d.ex_date = b.ex_date",
            [bad_tickers, bad_dates],
        )
    return bad_rows


def _merge_fetched_generations(
    db,
    new_prices,
    new_factors,
    cached_prices,
    *,
    persist: bool,
    ohlcv_fields: dict[str, pd.DataFrame] | None = None,
    refetch_tickers: list[str] | None = None,
) -> pd.DataFrame:
    """Merge one fetch per ticker into the store; return cached plus added closes.

    A fetch without finite positive adjustment factors is not an adjusted
    price history: it is logged and neither stored nor returned.
    """
    output = (
        cached_prices.copy()
        if not cached_prices.empty
        else pd.DataFrame(index=pd.DatetimeIndex([]))
    )
    tickers = list(new_prices.columns)
    served = (
        served_generations(db.conn, tickers)
        if PriceRepository(db.conn).has_generation_store()
        else {}
    )
    dividends_by_ticker = _load_dividends_by_ticker(db.conn, tickers)
    batch = _MergeWriteBatch()
    for ticker in tickers:
        close = new_prices[ticker].dropna().astype(float)
        if close.empty:
            continue
        incoming = pd.DataFrame(
            {
                "close": close,
                "adjustment_factor": pd.to_numeric(
                    new_factors[ticker].reindex(close.index), errors="coerce"
                ),
            }
        )
        if not _valid_adjusted_frame(incoming):
            logger.warning(
                "%s: fetch lacks valid >=2-session adjusted history; not stored", ticker
            )
            continue
        corruption = _detect_price_corruption(incoming)
        if corruption is not None:
            logger.warning(
                "%s: fetch quarantined due to price corruption (%s); not stored",
                ticker,
                corruption,
            )
            continue
        incoming_ohlcv = None
        if ohlcv_fields:
            ohlcv_cols = {
                col: pd.to_numeric(
                    field_df[ticker].reindex(close.index), errors="coerce"
                )
                for col, field_df in ohlcv_fields.items()
                if ticker in field_df.columns
            }
            if ohlcv_cols:
                incoming_ohlcv = pd.DataFrame(ohlcv_cols, index=close.index)
        merge = merge_generation(
            ticker,
            served.get(ticker),
            _generation_id(ticker, close, incoming["adjustment_factor"], PRICE_BASIS),
            incoming,
            incoming_ohlcv=incoming_ohlcv,
            dividends=dividends_by_ticker.get(str(ticker)),
        )
        if merge.reason:
            logger.warning("%s: %s", ticker, merge.reason)
        if merge.requires_full_refetch and refetch_tickers is not None:
            refetch_tickers.append(str(ticker))
        batch.add(str(ticker), merge)
        if not merge.added.empty:
            output = output.reindex(
                index=output.index.union(merge.added.index),
                columns=output.columns.union([ticker], sort=False),
            )
            if merge.action is MergeAction.PROMOTED:
                output[ticker] = np.nan
            output.loc[merge.added.index, ticker] = merge.added
    if persist:
        batch.apply(db)
    return output.sort_index()


def merge_price_generations(
    canon: Database, temp_db: Path, tickers: list[str], *, dry_run: bool = False
) -> dict:
    """Merge a refresh database's served generations and dividends into ``canon``.

    Each ticker's refreshed generation goes through :func:`merge_generation`
    against the served generation of ``canon``, so the merge adds sessions and
    never rewrites or demotes served history. Missing dividend keys are
    inserted. Merging the same database twice changes nothing. The caller owns
    the database lock and the snapshot publication.
    """
    con = canon.conn
    # duckdb 1.5.x cannot bind ATTACH paths as parameters.
    attach_path = str(resolve_read_path(temp_db)).replace("'", "''")
    con.execute(f"ATTACH '{attach_path}' AS merge_src (READ_ONLY)")
    try:
        con.execute("BEGIN TRANSACTION")
        try:
            if not dry_run:
                ensure_price_generation_schema(canon)
            source = served_generations(con, tickers, catalog="merge_src")
            served = (
                served_generations(con, sorted(source))
                if PriceRepository(con).has_generation_store()
                else {}
            )
            if _table_exists(con, "dividends", catalog="merge_src"):
                con.execute(
                    "CREATE OR REPLACE TEMP TABLE _merge_div_stage AS "
                    "SELECT ticker, ex_date, MAX(cash_amount) AS cash_amount "
                    "FROM merge_src.dividends "
                    "WHERE cash_amount IS NOT NULL AND isfinite(cash_amount) AND cash_amount > 0 "
                    "  AND ticker IN (SELECT UNNEST(?)) "
                    "GROUP BY ticker, ex_date",
                    [tickers],
                )
                _quarantine_impossible_dividends(con, "_merge_div_stage")
            else:
                con.execute(
                    "CREATE OR REPLACE TEMP TABLE _merge_div_stage "
                    "(ticker VARCHAR, ex_date DATE, cash_amount DOUBLE)"
                )
            dividends_by_ticker = _load_dividends_by_ticker(
                con, sorted(source), extra_table="_merge_div_stage"
            )
            batch = _MergeWriteBatch()
            conflicts: dict[str, GenerationMerge] = {}
            unknown: dict[str, str] = {}
            full_refetch_tickers: list[str] = []
            added_rows = 0
            for ticker, incoming in source.items():
                valid_frame = (
                    incoming.comparability is Comparability.COMPARABLE
                    and incoming.basis == PRICE_BASIS
                    and _valid_adjusted_frame(incoming.frame)
                )
                corruption = _detect_price_corruption(incoming.frame) if valid_frame else None
                usable = valid_frame and corruption is None
                if not usable:
                    unknown[ticker] = (
                        f"price comparability unknown: {corruption}"
                        if corruption
                        else "price comparability unknown: refreshed generation is "
                        "not a comparable adjusted history"
                    )
                    continue
                ohlcv_cols = [
                    col for col in _OHLCV_COLUMNS if col in incoming.frame.columns
                ]
                incoming_ohlcv = incoming.frame[ohlcv_cols] if ohlcv_cols else None
                merge = merge_generation(
                    ticker,
                    served.get(ticker),
                    incoming.generation,
                    incoming.frame[["close", "adjustment_factor"]],
                    incoming_ohlcv=incoming_ohlcv,
                    dividends=dividends_by_ticker.get(str(ticker)),
                )
                batch.add(str(ticker), merge)
                added_rows += len(merge.added)
                if merge.requires_full_refetch:
                    full_refetch_tickers.append(str(ticker))
                if merge.action is not MergeAction.REJECTED or merge.reason is None:
                    continue
                logger.warning("%s: %s", ticker, merge.reason)
                if merge.agreement is not None and merge.agreement.overlap_count >= 2:
                    conflicts[ticker] = merge
                else:
                    unknown[ticker] = merge.reason
            stats = {
                "price_candidates": added_rows,
                "price_conflict_tickers": len(conflicts),
                "price_conflict_rows": sum(
                    merge.agreement.overlap_count for merge in conflicts.values()
                ),
                "price_conflict_reasons": {
                    ticker: merge.reason for ticker, merge in conflicts.items()
                },
                "price_unknown_tickers": len(unknown),
                "price_unknown_reasons": unknown,
                "full_refetch_tickers": sorted(full_refetch_tickers),
                "max_relative_divergence": max(
                    (
                        float(merge.agreement.max_close_error or 0.0)
                        for merge in conflicts.values()
                    ),
                    default=0.0,
                ),
            }
            if not dry_run:
                batch.apply(canon, in_transaction=True)
            stats["dividend_candidates"] = int(
                con.execute(
                    "SELECT COUNT(*) FROM _merge_div_stage s "
                    "WHERE NOT EXISTS ("
                    "SELECT 1 FROM dividends d "
                    "WHERE d.ticker=s.ticker AND d.ex_date=s.ex_date)"
                ).fetchone()[0]
            )
            if not dry_run and stats["dividend_candidates"]:
                con.execute(
                    "INSERT INTO dividends (ticker, ex_date, cash_amount) "
                    "SELECT s.ticker, s.ex_date, s.cash_amount FROM _merge_div_stage s "
                    "WHERE NOT EXISTS ("
                    "SELECT 1 FROM dividends d "
                    "WHERE d.ticker=s.ticker AND d.ex_date=s.ex_date)"
                )
            con.execute("DROP TABLE IF EXISTS _merge_div_stage")
            con.execute("ROLLBACK" if dry_run else "COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        stats["prices_added"] = 0 if dry_run else stats["price_candidates"]
        stats["dividends_added"] = 0 if dry_run else stats["dividend_candidates"]
        stats["dry_run"] = dry_run
    finally:
        con.execute("DETACH merge_src")
    return stats


def merge_price_database(
    temp_db: Path,
    canonical_db: Path,
    eligible: list[str],
    *,
    dry_run: bool = False,
    wait_seconds: float = 60.0,
) -> dict:
    """Merge a refresh database's served generations and dividends into canonical.

    Each eligible ticker's refreshed generation goes through
    :func:`merge_generation` against the canonical served generation, so the
    merge adds sessions and never rewrites or demotes served history. Missing
    dividend keys are inserted. Merging the same database twice changes nothing.
    One snapshot is published after a real merge.
    """
    canonical_db = Path(canonical_db)
    if not canonical_db.exists():
        raise FileNotFoundError(f"canonical database not found: {canonical_db}")
    if canonical_db.resolve() == Path(temp_db).resolve():
        raise ValueError("merge source and target must be different files")
    tickers = sorted({str(ticker).strip().upper() for ticker in eligible})

    canon = Database(canonical_db, read_only=dry_run, wait_seconds=wait_seconds)
    try:
        stats = merge_price_generations(canon, temp_db, tickers, dry_run=dry_run)
        if not dry_run:
            canon.publish_snapshot()
        return stats
    finally:
        canon.close()


def unmerged_keys(temp_db: Path, canonical_db: Path, eligible: list[str]) -> int:
    """Count refreshed keys absent from canonical's served generations; 0 means served.

    Read from a fresh read-only connection, so "the merge happened" is checked
    rather than assumed. A price key counts when the refreshed ticker is
    comparable and its session is absent from the canonical ``served_generation``
    (rejected alternates do not count as served); a dividend key counts when
    canonical lacks it.
    """
    tickers = sorted({str(ticker).strip().upper() for ticker in eligible})
    if not tickers:
        return 0
    canon = Database(canonical_db, read_only=True)
    try:
        con = canon.conn
        attach_path = str(resolve_read_path(temp_db)).replace("'", "''")
        con.execute(f"ATTACH '{attach_path}' AS verify_src (READ_ONLY)")
        try:
            missing = 0
            if (
                _table_exists(con, "price_generation_state", catalog="verify_src")
                and _table_exists(con, "price_generation_values", catalog="verify_src")
                and PriceRepository(con).has_generation_store()
            ):
                missing = con.execute(
                    "SELECT COUNT(*) FROM verify_src.price_generation_state ss "
                    "JOIN verify_src.price_generation_values sv ON sv.ticker=ss.ticker "
                    "AND sv.generation=ss.served_generation "
                    "WHERE ss.comparability=? AND ss.ticker IN (SELECT UNNEST(?)) "
                    "AND NOT EXISTS (SELECT 1 FROM price_generation_state s "
                    "JOIN price_generation_values v ON v.ticker=s.ticker "
                    "AND v.generation=s.served_generation "
                    "WHERE s.ticker=sv.ticker AND v.date=sv.date)",
                    [Comparability.COMPARABLE.value, tickers],
                ).fetchone()[0]
            if not _table_exists(con, "dividends", catalog="verify_src"):
                return int(missing)
            con.execute(
                "CREATE OR REPLACE TEMP TABLE _verify_div_stage AS "
                "SELECT ticker, ex_date, MAX(cash_amount) AS cash_amount "
                "FROM verify_src.dividends "
                "WHERE cash_amount IS NOT NULL AND isfinite(cash_amount) AND cash_amount > 0 "
                "  AND ticker IN (SELECT UNNEST(?)) "
                "GROUP BY ticker, ex_date",
                [tickers],
            )
            try:
                bad = _impossible_dividend_rows(
                    con,
                    "SELECT ticker, ex_date, cash_amount FROM _verify_div_stage",
                )
                if bad:
                    con.execute(
                        "DELETE FROM _verify_div_stage d "
                        "USING (SELECT UNNEST(?::VARCHAR[]) AS ticker, UNNEST(?::DATE[]) AS ex_date) b "
                        "WHERE d.ticker = b.ticker AND d.ex_date = b.ex_date",
                        [[str(r[0]) for r in bad], [r[1] for r in bad]],
                    )
                missing += con.execute(
                    "SELECT COUNT(*) FROM _verify_div_stage s "
                    "WHERE NOT EXISTS ("
                    "SELECT 1 FROM dividends d "
                    "WHERE d.ticker=s.ticker AND d.ex_date=s.ex_date)"
                ).fetchone()[0]
            finally:
                con.execute("DROP TABLE IF EXISTS _verify_div_stage")
            return int(missing)
        finally:
            con.execute("DETACH verify_src")
    finally:
        canon.close()


# ── Helpers ──


def _clean_tickers(tickers: list[str]) -> list[str]:
    """Normalize symbols and filter empty values and parser-token quarantines."""
    resolver = TickerResolver()
    clean: list[str] = []
    quarantined: list[str] = []
    for ticker in tickers:
        if isinstance(ticker, bool):
            continue
        normalized = str(ticker).strip().upper() if ticker is not None else ""
        if not normalized or normalized == "NAN":
            continue
        if resolver.resolve(normalized).status == "quarantined":
            quarantined.append(normalized)
            continue
        clean.append(normalized)
    if quarantined:
        logger.debug(
            "Excluded %d quarantined ticker tokens from price fetch: %s",
            len(quarantined),
            ", ".join(sorted(set(quarantined))),
        )
    return clean


def _clip_price_window(
    prices: pd.DataFrame, start: date, end: date
) -> pd.DataFrame:
    """Keep fetched observations inside the inclusive requested window."""
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if start_ts.tz is not None:
        start_ts = start_ts.tz_localize(None)
    if end_ts.tz is not None:
        end_ts = end_ts.tz_localize(None)
    return prices.loc[(prices.index >= start_ts) & (prices.index <= end_ts)]


def _expand_rename_aliases(tickers: list[str]) -> set[str]:
    """Expand rename aliases into both temporal price symbols.

    A price acquisition window spans many disclosure dates, so a rename alias
    can require both its pre-rename and post-rename market symbols. Fetch both
    series and let per-row entry-price resolution choose the symbol tradable at
    public disclosure time.
    """
    resolver = TickerResolver()
    expanded: set[str] = set()
    for t in tickers:
        normalized = str(t).strip().upper()
        provider_alias = _price_provider_alias(normalized, resolver)
        if provider_alias:
            expanded.add(t)
            expanded.add(provider_alias)
        else:
            expanded.add(t)
    return expanded


def _price_provider_alias(ticker: str, resolver: TickerResolver) -> str | None:
    normalized = str(ticker).strip().upper()
    if normalized in _PRICE_PROVIDER_ALIAS_MAP:
        return _PRICE_PROVIDER_ALIAS_MAP[normalized]
    rename = resolver.RENAME_MAP.get(normalized)
    if rename:
        return rename[0]
    resolution = resolver.resolve(normalized)
    if resolution.status == "class_share" and resolution.price_symbol != normalized:
        return resolution.price_symbol
    return None


def _resolve_tickers(all_tickers: list[str]) -> tuple[dict, dict]:
    """Build raw-market-symbol -> provider-symbol mappings.

    Rename aliases use the current provider symbol because Yahoo no longer
    serves historical data under symbols such as FB or SQ. This is a provider
    addressing choice only; TickerResolver still controls the tradable symbol
    at each disclosure date.
    """
    resolver = TickerResolver()
    resolutions = resolver.resolve_batch(all_tickers)
    raw_to_yf: dict[str, str] = {}
    for raw, resolution in resolutions.items():
        normalized = str(raw).strip().upper()
        provider_alias = _price_provider_alias(normalized, resolver)
        if provider_alias:
            raw_to_yf[raw] = provider_alias
        else:
            raw_to_yf[raw] = resolution.price_symbol
    yf_to_raw: dict[str, str] = {}
    for raw, sym in raw_to_yf.items():
        if sym not in yf_to_raw:
            yf_to_raw[sym] = raw
    status_counts = Counter(r.status for r in resolutions.values())
    logger.debug("Ticker resolution summary: %s", dict(sorted(status_counts.items())))
    for resolution in resolutions.values():
        if resolution.status not in {"unverified", "class_share"}:
            logger.debug("Ticker resolution: %s", resolution.notes)
    return raw_to_yf, yf_to_raw


def _validate_and_log_prices(
    prices: pd.DataFrame, all_tickers: list[str]
) -> pd.DataFrame:
    """Quarantine invalid observations and report unresolved tickers."""
    prices = _as_frame(prices.apply(pd.to_numeric, errors="coerce"))
    invalid_mask = prices.notna() & (~np.isfinite(prices) | prices.le(0))
    if invalid_mask.any().any():
        logger.warning(
            "Quarantined %d invalid cached price observations",
            invalid_mask.sum().sum(),
        )
        prices = prices.mask(invalid_mask)
    prices = prices.dropna(axis=1, how="all")

    failed_tickers = sorted(set(all_tickers) - set(prices.columns))
    success_count = len([t for t in all_tickers if t in prices.columns])
    success_rate = success_count / len(all_tickers)

    if failed_tickers:
        logger.warning(
            f"Failed to fetch price data for {len(failed_tickers)} tickers: "
            f"{', '.join(failed_tickers[:10])}"
            f"{'...' if len(failed_tickers) > 10 else ''}"
        )

    logger.info(
        f"Successfully fetched prices for {success_count}/{len(all_tickers)} "
        f"tickers ({success_rate * 100:.1f}% success)"
    )
    return _select_columns(prices, all_tickers)


def _select_columns(prices: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Column-select in ticker order and drop all-empty columns."""
    available = [t for t in tickers if t in prices.columns]
    return _as_frame(prices[available]).dropna(axis=1, how="all")


def _as_frame(value: object) -> pd.DataFrame:
    """Narrow pandas ``apply`` results that stubs type as a union."""
    if not isinstance(value, pd.DataFrame):
        raise DataSourceError("unexpected price-table shape")
    return value


def _is_dividend_rate_limit(exc: BaseException) -> bool:
    msg = str(exc)
    name = type(exc).__name__
    return (
        "Too Many Requests" in msg
        or "429" in msg
        or "Rate limit" in msg
        or "RateLimit" in name
    )


def _fetch_provider_dividends(
    provider: str, aliases: tuple[str, ...], sleep_s: float
) -> list[dict]:
    rows: list[dict] = []
    backoffs = (0.5, 1.5)
    for attempt in range(len(backoffs) + 1):
        try:
            actions = yf.Ticker(provider).actions
            if actions is not None and not actions.empty and "Dividends" in actions.columns:
                pays = actions.loc[actions["Dividends"].fillna(0) > 0, "Dividends"]
                for ex_date, cash in pays.items():
                    day = pd.to_datetime(ex_date, errors="coerce")
                    amount = float(cash)
                    if pd.isna(day) or not math.isfinite(amount) or amount <= 0:
                        continue
                    rows.extend(
                        {
                            "ticker": alias,
                            "ex_date": day.date(),
                            "cash_amount": amount,
                        }
                        for alias in aliases
                    )
            break
        except Exception as exc:  # noqa: BLE001 - per-ticker fetch isolation
            if attempt < len(backoffs) and _is_dividend_rate_limit(exc):
                time.sleep(backoffs[attempt])
                continue
            logger.warning("Dividend fetch failed for %s: %s", provider, exc)
            break
    if sleep_s > 0:
        time.sleep(sleep_s)
    return rows


def fetch_dividend_events(
    tickers: list[str], *, sleep_s: float = 0.0, max_workers: int = 8
) -> pd.DataFrame:
    """Cash dividend ex-dates per ticker from provider corporate actions.

    Full history per ticker (ex-dates years back still contaminate old cost
    bases at replay). Fetch each provider symbol once and materialize its
    events under both the provider symbol and any requested historical alias.
    Per-provider failures are logged; a missing row means unknown, never clean.
    Never raises for fetch issues.
    """
    resolver = TickerResolver()
    provider_aliases: dict[str, set[str]] = {}
    for ticker in sorted({str(t).strip().upper() for t in tickers if str(t).strip()}):
        provider = _price_provider_alias(ticker, resolver) or ticker
        provider_aliases.setdefault(provider, set()).update({ticker, provider})

    providers = sorted(provider_aliases)
    if not providers:
        return pd.DataFrame(columns=["ticker", "ex_date", "cash_amount"])

    rows: list[dict] = []
    if max_workers > 1 and len(providers) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(providers))) as pool:
            for chunk in pool.map(
                lambda p: _fetch_provider_dividends(p, tuple(sorted(provider_aliases[p])), sleep_s),
                providers,
            ):
                rows.extend(chunk)
    else:
        for provider in providers:
            rows.extend(
                _fetch_provider_dividends(provider, tuple(sorted(provider_aliases[provider])), sleep_s)
            )
    return pd.DataFrame(rows, columns=["ticker", "ex_date", "cash_amount"])


def upsert_dividends(db: Database, events: pd.DataFrame) -> int:
    """Persist validated dividend events idempotently; returns rows present afterwards.

    Rejects non-finite or non-positive ``cash_amount`` values and drops
    impossible dividends exceeding 50% of the prior served raw close.
    """
    if events.empty:
        return 0
    clean = events.dropna(subset=["ticker", "ex_date"]).copy()
    clean["ticker"] = clean["ticker"].astype(str).str.strip().str.upper()
    clean["ex_date"] = pd.to_datetime(clean["ex_date"], errors="coerce").dt.date
    clean["cash_amount"] = pd.to_numeric(clean["cash_amount"], errors="coerce")
    valid_amt = np.isfinite(clean["cash_amount"].to_numpy(dtype="float64")) & (
        clean["cash_amount"] > 0
    )
    dropped_invalid = int((~valid_amt).sum())
    if dropped_invalid:
        logger.warning(
            "Dropped %d dividend row(s) with non-finite or non-positive cash_amount",
            dropped_invalid,
        )
    clean = clean.loc[valid_amt].dropna(subset=["ex_date"]).drop_duplicates(["ticker", "ex_date"])
    if clean.empty:
        return int(db.conn.execute("SELECT COUNT(*) FROM dividends").fetchone()[0])
    db.conn.execute("CREATE TEMP TABLE _div_stage AS SELECT * FROM clean")
    try:
        _quarantine_impossible_dividends(db.conn, "_div_stage")
        db.conn.execute("""
            INSERT INTO dividends (ticker, ex_date, cash_amount)
            SELECT ticker, ex_date, cash_amount FROM _div_stage
            ON CONFLICT DO NOTHING
        """)
    finally:
        db.conn.execute("DROP TABLE IF EXISTS _div_stage")
    return db.conn.execute("SELECT COUNT(*) FROM dividends").fetchone()[0]


def certify_price_generations(
    db: Database, tickers: list[str] | None = None, *, batch_size: int = 100
) -> dict[str, int]:
    """Certify stored adjusted generations and publish updated state rows.

    Demotes any ``COMPARABLE`` ``served_generation`` that fails certification
    to ``Comparability.UNKNOWN`` and promotes valid alternatives when available.
    Caller owns snapshot publication.
    """
    conn = db.conn
    if not PriceRepository(conn).has_generation_store():
        return {"checked": 0, "certified": 0, "promoted": 0, "demoted": 0, "unknown": 0}
    filter_tickers = sorted({str(t).strip().upper() for t in tickers}) if tickers is not None else None
    if filter_tickers is not None and not filter_tickers:
        return {"checked": 0, "certified": 0, "promoted": 0, "demoted": 0, "unknown": 0}

    state_query = (
        "SELECT ticker, served_generation, comparability, alternate_generation, reason "
        "FROM price_generation_state"
    )
    gen_query = (
        "SELECT DISTINCT ticker FROM price_generations WHERE basis = ?"
    )
    if filter_tickers is not None:
        state_rows = conn.execute(
            state_query + " WHERE ticker IN (SELECT UNNEST(?))", [filter_tickers]
        ).fetchall()
        gen_tickers = [
            r[0]
            for r in conn.execute(
                gen_query + " AND ticker IN (SELECT UNNEST(?))",
                [PRICE_BASIS, filter_tickers],
            ).fetchall()
        ]
    else:
        state_rows = conn.execute(state_query).fetchall()
        gen_tickers = [r[0] for r in conn.execute(gen_query, [PRICE_BASIS]).fetchall()]

    states = {
        str(ticker): {
            "generation_id": served,
            "comparability_status": Comparability(status),
            "alternate_generation": alternate,
            "reason": reason,
        }
        for ticker, served, status, alternate, reason in state_rows
    }
    target_tickers = sorted(set(states) | set(gen_tickers))
    if not target_tickers:
        return {"checked": 0, "certified": 0, "promoted": 0, "demoted": 0, "unknown": 0}

    div_df = conn.execute(
        "SELECT ticker, ex_date, cash_amount FROM dividends "
        "WHERE ticker IN (SELECT UNNEST(?)) ORDER BY ticker, ex_date",
        [target_tickers],
    ).fetchdf()
    dividends_by_ticker = {
        str(t): frame[["ex_date", "cash_amount"]].reset_index(drop=True)
        for t, frame in div_df.groupby("ticker", sort=False)
    }
    empty_divs = pd.DataFrame(columns=["ex_date", "cash_amount"])

    counts = {"checked": 0, "certified": 0, "promoted": 0, "demoted": 0, "unknown": 0}
    conn.execute("BEGIN TRANSACTION")
    try:
        for start_idx in range(0, len(target_tickers), batch_size):
            batch = target_tickers[start_idx : start_idx + batch_size]
            batch_rows = conn.execute(
                "SELECT ticker, generation, date, close, adjustment_factor "
                "FROM price_generation_values "
                "WHERE ticker IN (SELECT UNNEST(?)) AND basis = ? "
                "ORDER BY ticker, generation, date",
                [batch, PRICE_BASIS],
            ).fetchdf()
            by_ticker = {
                str(t): frame for t, frame in batch_rows.groupby("ticker", sort=False)
            }
            for ticker in batch:
                rows = by_ticker.get(ticker)
                generations = (
                    {
                        str(gen): frame[["date", "close", "adjustment_factor"]].reset_index(drop=True)
                        for gen, frame in rows.groupby("generation", sort=False)
                    }
                    if rows is not None and not rows.empty
                    else {}
                )
                cert = certify_adjusted_price_generations(
                    generations, dividends_by_ticker.get(ticker, empty_divs), min_rows=2
                )
                old_state = states.get(
                    ticker,
                    {
                        "generation_id": None,
                        "comparability_status": Comparability.UNKNOWN,
                        "alternate_generation": None,
                        "reason": "price comparability unknown: persisted state missing",
                    },
                )
                new_state = publish_price_generation_certification(db, ticker, cert, old_state)
                counts["checked"] += 1
                old_status = old_state["comparability_status"]
                new_status = new_state["comparability_status"]
                if new_status is Comparability.COMPARABLE:
                    counts["certified"] += 1
                    if old_status is Comparability.UNKNOWN:
                        counts["promoted"] += 1
                else:
                    counts["unknown"] += 1
                    if old_status is Comparability.COMPARABLE:
                        counts["demoted"] += 1
        PriceRepository(conn).prune_unserved_price_generations(
            target_tickers, _in_transaction=True
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return counts
