"""Hunt: per-member search for informed trading, with a frozen confirmation and placebo runs.

Protocol (docs/core-algorithm.md, "Hunt"):

1. DISCOVERY = trades disclosed before 2023-01-01, CONFIRMATION = on or after.
   ``discover`` and ``placebo`` never read a confirmation trade.
2. ``freeze`` writes frozen.json from the discovery output; it is committed
   before ``confirm`` is run. ``confirm`` refuses to run without it.
3. ``confirm`` runs the frozen tests once on the confirmation trades.
4. ``placebo`` runs the unchanged discovery search on data that cannot hold
   information (random same-sector stock on the same date; or every member's
   trades moved by one random number of months).

One score per trade and horizon h (5, 10, 20, 60 sessions): X = the normal
score of the stock's h-session return in excess of its sector ETF, ranked
among all priced stocks of the same sector on the same entry session
("same date, random same-sector stock" has X ~ N(0,1) by construction),
the excess return first divided by the stock's trailing volatility so that a
quiet and a volatile stock are equally likely to rank high. The score is
signed: +1 for a purchase, -1 for a sale or a purchased put.

One null per statistic: the member's trades moved together by k sessions,
h < |k| <= 504 ("same stocks, other dates"). The statistic's centre is the
larger of the cross-section null centre and the mean over the moved copies,
its scale the standard deviation over the moved copies:
    Z = (T(0) - max(c0, mean_k T(k))) / sd_k T(k)
so a member must beat both nulls. Input files come from scripts/hunt_extract.py
and scripts/hunt_fetch_8k.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr

from analyzer.committees import committee_assignments
from analyzer.sectors import _SUCCESSORS, SECTOR_ETFS, XLC_START, XLRE_START, sector_benchmark, ticker_sic

SPLIT = pd.Timestamp("2023-01-01")
HORIZONS = (5, 10, 20, 60)
SHIFT_MAX = 504
SHIFT_STEP = 3
HIT = float(norm.ppf(0.95))  # a trade is a "hit" when it lands in the top 5% of its sector that window
VOL_WINDOW = 120
VOL_MIN = 40
RHO = 0.1  # assumed correlation of one member's trades inside a calendar month (weights only)
MIN_TRADES = 10
MIN_SHIFTS = 50
Q_LEVEL = 0.10
EVENT_GROUPS = {"deal": ("1.01", "2.01"), "earn": ("2.02",), "other": ("7.01", "8.01")}
EVENT_WINDOW = {"deal": 10, "earn": 5, "other": 10}
FEATURES = ("large", "first", "late", "option", "family", "committee", "solo", "pre_deal", "pre_earn", "pre_other")
_COMMITTEE_ETF = {
    "HSBA": {"XLF", "XLRE"}, "SSBK": {"XLF", "XLRE"}, "HSIF": {"XLE", "XLU", "XLV", "XLC"},
    "SSEG": {"XLE", "XLU"}, "HSII": {"XLE"}, "SSHR": {"XLV"}, "SSCM": {"XLC"},
}
_TRANSPORT = {"SSCM", "HSPW"}
_DEFENCE = {"HSAS", "SSAS"}


@dataclass
class Market:
    sessions: pd.DatetimeIndex
    tickers: list[str]
    column: dict[str, int]
    valid: np.ndarray  # sessions x tickers: an entry close exists
    score: dict[int, np.ndarray]  # horizon -> sessions x tickers normal scores
    market_score: dict[int, np.ndarray]  # horizon -> sessions x 1 normal scores of SPY's own return
    group: np.ndarray  # eras x tickers: sector group id
    era: np.ndarray  # session -> era
    events: dict[str, np.ndarray]  # group -> sessions x tickers bool: 8-K filed in (t, t+window]
    sic: np.ndarray
    excess20: np.ndarray  # sessions x tickers: 20-session return in excess of the sector ETF (reporting only)


def _eras(sessions: pd.DatetimeIndex) -> np.ndarray:
    return (sessions >= pd.Timestamp(XLRE_START)).astype(int) + (sessions >= pd.Timestamp(XLC_START)).astype(int)


def load_market(folder: Path) -> Market:
    prices = pd.read_parquet(folder / "prices.parquet")
    prices = prices.loc[prices["SPY"].notna()]
    sessions = pd.DatetimeIndex(prices.index)
    tickers = list(prices.columns)
    column = {ticker: i for i, ticker in enumerate(tickers)}
    raw = prices.to_numpy(dtype="float64")
    n = len(sessions)
    seen = np.isfinite(raw)
    first = np.where(seen.any(0), seen.argmax(0), n)
    last = np.where(seen.any(0), n - 1 - seen[::-1].argmax(0), -1)
    filled = prices.ffill().to_numpy(dtype="float64")  # interior gaps and the terminal close carried forward
    row = np.arange(n)[:, None]
    valid = (row >= first[None, :]) & (row <= last[None, :])
    era = _eras(sessions)
    era_day = [pd.Timestamp("2015-01-01").date(), pd.Timestamp("2017-01-01").date(), pd.Timestamp("2020-01-01").date()]
    names = ["SPY", *SECTOR_ETFS]
    group = np.array(
        [[names.index(sector_benchmark(t, day) or "SPY") for t in tickers] for day in era_day], dtype=int
    )
    table = ticker_sic()
    sic = np.array([table.get(t) or table.get(_SUCCESSORS.get(t, ""), 0) or 0 for t in tickers], dtype=int)
    bench = np.array([column[name] for name in names])
    blocks = [
        (np.flatnonzero(era == e), np.flatnonzero(group[e] == g), bench[g])
        for e in range(3)
        for g in range(len(names))
        if (era == e).any()
    ]
    # Trailing volatility of the daily excess return (120 sessions up to the entry close,
    # at least 40; daily moves clipped at 50% against bad prints). A stock without one
    # (new listing) takes its sector's median that day.
    daily = np.full_like(filled, np.nan)
    daily[1:] = filled[1:] / filled[:-1] - 1.0
    daily[~valid] = np.nan
    daily_excess = np.full_like(filled, np.nan)
    for rows, cols, b in blocks:
        daily_excess[np.ix_(rows, cols)] = daily[np.ix_(rows, cols)] - daily[rows, b][:, None]
    vol = (
        pd.DataFrame(np.clip(daily_excess, -0.5, 0.5)).rolling(VOL_WINDOW, min_periods=VOL_MIN).std().to_numpy(copy=True)
    )
    vol[~(vol > 0)] = np.nan
    for rows, cols, _ in blocks:
        block = vol[np.ix_(rows, cols)]
        with np.errstate(all="ignore"):
            median = np.nanmedian(block, axis=1, keepdims=True)
        vol[np.ix_(rows, cols)] = np.where(np.isfinite(block), block, median)
    score: dict[int, np.ndarray] = {}
    market_score: dict[int, np.ndarray] = {}
    excess20 = np.full(filled.shape, np.nan, dtype="float32")
    for h in HORIZONS:
        ret = np.full_like(filled, np.nan)
        ret[:-h] = filled[h:] / filled[:-h] - 1.0
        ret[~valid] = np.nan  # no entry close: not a trade that could be made
        out = np.full(ret.shape, np.nan, dtype="float32")
        for rows, cols, b in blocks:
            plain = ret[np.ix_(rows, cols)] - ret[rows, b][:, None]
            if h == 20:
                excess20[np.ix_(rows, cols)] = plain
            excess = plain / vol[np.ix_(rows, cols)]
            ranks = rankdata(excess, axis=1, nan_policy="omit")
            count = np.isfinite(excess).sum(1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[np.ix_(rows, cols)] = norm.ppf((ranks - 0.5) / count)
        score[h] = out
        spy = ret[:, column["SPY"]]
        ranks = rankdata(spy, nan_policy="omit")
        market_score[h] = norm.ppf((ranks - 0.5) / np.isfinite(spy).sum()).astype("float32")[:, None]
    events = _load_events(folder, sessions, column)
    return Market(sessions, tickers, column, valid, score, market_score, group, era, events, sic, excess20)


def _load_events(folder: Path, sessions: pd.DatetimeIndex, column: dict[str, int]) -> dict[str, np.ndarray]:
    path = folder / "eightk.jsonl"
    if not path.exists():
        return {}
    n = len(sessions)
    filed = {name: np.zeros((n + 1, len(column)), dtype=np.int32) for name in EVENT_GROUPS}
    for line in path.open():
        record = json.loads(line)
        cols = [column[t] for t in record["tickers"] if t in column]
        for day, items in record.get("filings", []):
            at = int(sessions.searchsorted(pd.Timestamp(day)))  # first session on or after the filing
            if at >= n:
                continue
            listed = set(items.split(","))
            for name, wanted in EVENT_GROUPS.items():
                if listed & set(wanted):
                    for col in cols:
                        filed[name][at + 1, col] += 1
    events = {}
    for name, counts in filed.items():
        total = counts.cumsum(0)  # total[t + 1] = filings on sessions <= t
        window = EVENT_WINDOW[name]
        ahead = np.minimum(np.arange(n) + window, n - 1)
        events[name] = (total[ahead + 1] - total[np.arange(n) + 1]) > 0  # filed in (t, t + window]
    return events


def load_trades(folder: Path, market: Market, sources: str) -> pd.DataFrame:
    """Every priced trade of the source set with its metadata features. No outcome is read."""
    trades = pd.read_parquet(folder / "trades.parquet")
    every = trades  # "first position" looks at every source
    first_trade = every.groupby(["person_id", "ticker"])["transaction_date"].transform("min")
    member_start = every.groupby("person_id")["transaction_date"].transform("min")
    trades = trades.assign(
        first=(trades["transaction_date"] == first_trade)
        & (trades["transaction_date"] >= member_start + pd.Timedelta(days=180))
    )
    match sources:
        case "electronic":
            trades = trades.loc[~trades["scanned"]]
        case "scanned":
            trades = trades.loc[trades["scanned"]]
        case "all":
            pass
        case _:
            raise ValueError(sources)
    trades = trades.loc[trades["ticker"].isin(market.column)].copy()
    trades["s"] = trades["ticker"].map(market.column).astype(int)
    trades["t"] = market.sessions.searchsorted(trades["transaction_date"].to_numpy())
    trades = trades.loc[trades["t"] < len(market.sessions)]
    trades = trades.loc[market.valid[trades["t"].to_numpy(), trades["s"].to_numpy()]].copy()
    trades["signed"] = np.where(trades["kind"] == "buy", 1, -1) * trades["direction"]
    median = trades.groupby("person_id")["amount"].transform("median")
    trades["large"] = (trades["amount"] >= 50_000) & (trades["amount"] > median)
    trades["late"] = (trades["disclosure_date"] - trades["transaction_date"]).dt.days > 45
    owners = trades["owner"].str.split(",")
    trades["family"] = [bool({"SP", "DC"} & set(tokens)) for tokens in owners]
    per_year = trades.groupby(["person_id", trades["transaction_date"].dt.year]).size().groupby("person_id").mean()
    trades["high_volume"] = trades["person_id"].map(per_year >= 100)
    return trades.reset_index(drop=True)


def add_placement_features(trades: pd.DataFrame, market: Market) -> pd.DataFrame:
    """Features that depend on where and when a trade sits (recomputed for placebo data)."""
    t = trades["t"].to_numpy()
    s = trades["s"].to_numpy()
    days = market.sessions[t]
    trades = trades.assign(month=days.year * 12 + days.month)
    per_day = trades.groupby(["person_id", "t"])["s"].transform("nunique")
    trades["solo"] = per_day <= 2
    for name in EVENT_GROUPS:
        trades[f"pre_{name}"] = market.events[name][t, s] if market.events else False
    sector = market.group[market.era[t], s]
    names = ["SPY", *SECTOR_ETFS]
    cache: dict = {}
    inside = []
    for person, day, g, sic in zip(trades["person_id"], days, sector, market.sic[s]):
        key = (person, day.year, (day.month - 1) // 3)
        if key not in cache:
            committees = committee_assignments(person, day.date())
            cache[key] = None if committees is None else {c[:4] for c in committees}
        full = cache[key]
        if full is None or g == 0:
            inside.append(False)
            continue
        inside.append(
            any(names[g] in _COMMITTEE_ETF.get(c, ()) for c in full)
            or bool(full & _TRANSPORT and 4000 <= sic <= 4799)
            or bool(full & _DEFENCE and (3720 <= sic <= 3729 or 3760 <= sic <= 3769 or sic in (3795, 3812)))
        )
    trades["committee"] = inside
    return trades


def shifts_for(h: int) -> np.ndarray:
    side = np.arange(h + 1, SHIFT_MAX + 1, SHIFT_STEP)
    return np.concatenate([[0], -side[::-1], side])


def gather(panel: np.ndarray, t: np.ndarray, s: np.ndarray, shifts: np.ndarray) -> np.ndarray:
    """panel[t + k, s] for every shift k (NaN outside the panel)."""
    at = t[:, None] + shifts[None, :]
    inside = (at >= 0) & (at < panel.shape[0])
    values = panel[np.clip(at, 0, panel.shape[0] - 1), s[:, None]].astype("float64")
    values[~inside] = np.nan
    return values


def cell_statistic(values: np.ndarray, month: np.ndarray, centre: float) -> dict | None:
    """Z of the weighted mean in column 0 against the shifted columns.

    ``values``: trades x (1 + shifts), column 0 the real placement. A trade
    without a real value is dropped. Weights: a member-month with k trades
    counts k / (1 + RHO (k - 1)).
    """
    keep = np.isfinite(values[:, 0])
    if keep.sum() < MIN_TRADES:
        return None
    values = values[keep]
    _, inverse, counts = np.unique(month[keep], return_inverse=True, return_counts=True)
    weight = 1.0 / (1.0 + RHO * (counts[inverse] - 1))
    present = np.isfinite(values)
    covered = (weight[:, None] * present).sum(0)
    total = np.where(covered > 0, (weight[:, None] * np.where(present, values, 0.0)).sum(0) / np.maximum(covered, 1e-12), np.nan)
    null = total[1:][covered[1:] >= 0.5 * covered[0]]
    if len(null) < MIN_SHIFTS:
        return None
    spread = float(null.std(ddof=1))
    if not spread > 0:
        return None
    shifted_mean = float(null.mean())
    z = (float(total[0]) - max(centre, shifted_mean)) / spread
    return {
        "n": int(keep.sum()),
        "months": int(len(counts)),
        "stat": float(total[0]),
        "shift_mean": shifted_mean,
        "shift_sd": spread,
        "z": float(z),
        "z_rank": float((total[0] > null).mean()),
    }


def _side_mask(kind: np.ndarray, side: str) -> np.ndarray:
    match side:
        case "buy":
            return kind == "buy"
        case "sale":
            return kind == "sale"
        case "both":
            return np.ones(len(kind), dtype=bool)
    raise ValueError(side)


def cell_specs() -> list[tuple[str, str, str, int, str | None]]:
    """(name, statistic, side, horizon, feature) for every per-member cell."""
    specs = []
    for stat in ("mean", "hit"):
        for side in ("buy", "sale", "both"):
            for h in HORIZONS:
                specs.append((f"{stat}|{side}|{h}|all", stat, side, h, None))
    for feature in FEATURES:
        h = {"pre_earn": 5, "pre_deal": 10, "pre_other": 10}.get(feature, 20)
        specs.append((f"mean|both|{h}|{feature}", "mean", "both", h, feature))
    specs.append(("rate|buy|10|deal", "rate", "buy", 10, "deal"))
    # market timing: SPY's own return after the trade (selling before a market fall), which the
    # sector-adjusted score removes by construction
    for side in ("buy", "sale", "both"):
        for h in (20, 60):
            specs.append((f"mkt|{side}|{h}|all", "mkt", side, h, None))
    return specs


def evaluate(trades: pd.DataFrame, market: Market, specs, group_label: str) -> list[dict]:
    """Every cell of ``specs`` for one group of trades (a member, or the pool)."""
    kind = trades["kind"].to_numpy()
    month = trades["month"].to_numpy()
    if group_label == "POOL":
        # in the pool the weight unit stays the member-month
        month = trades["person_id"].factorize()[0] * 100_000 + month
    t = trades["t"].to_numpy()
    s = trades["s"].to_numpy()
    sign = trades["signed"].to_numpy(dtype=float)[:, None]
    rows = []
    cache: dict[int, np.ndarray] = {}
    for name, stat, side, h, feature in specs:
        mask = _side_mask(kind, side)
        if stat == "rate":
            if not market.events:
                continue
            if mask.sum() < MIN_TRADES:
                continue
            values = gather(market.events[feature].astype("float32"), t[mask], s[mask], shifts_for(h))
            # an event flag needs a priced stock at the moved date, like a score does
            values[~np.isfinite(gather(market.score[h], t[mask], s[mask], shifts_for(h)))] = np.nan
            result = cell_statistic(values, month[mask], -np.inf)
        elif stat == "mkt":
            if mask.sum() < MIN_TRADES:
                continue
            values = sign[mask] * gather(market.market_score[h], t[mask], np.zeros(mask.sum(), dtype=int), shifts_for(h))
            result = cell_statistic(values, month[mask], -np.inf)
        else:
            if feature is not None:
                if feature.startswith("pre_") and not market.events:
                    continue
                mask = mask & trades[feature].to_numpy(dtype=bool)
            if mask.sum() < MIN_TRADES:
                continue
            if h not in cache:
                cache[h] = sign * gather(market.score[h], t, s, shifts_for(h))
            values = cache[h][mask]
            if stat == "hit":
                values = np.where(np.isfinite(values), (values > HIT).astype(float), np.nan)
            result = cell_statistic(values, month[mask], 0.05 if stat == "hit" else 0.0)
        if result is not None:
            rows.append({"group": group_label, "cell": name, **result})
    return rows


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1.0)
    return out


def search(trades: pd.DataFrame, market: Market, pooled: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The whole discovery search: per-member cells with BH across all of them, and pooled cells."""
    specs = cell_specs()
    rows = []
    for person, mine in trades.groupby("person_id", sort=True):
        if len(mine) >= MIN_TRADES:
            rows.extend(evaluate(mine, market, specs, person))
    cells = pd.DataFrame(rows)
    if len(cells):
        cells["p"] = norm.sf(cells["z"])
        cells["q"] = benjamini_hochberg(cells["p"].to_numpy())
    pool = pd.DataFrame()
    if pooled:
        pool_specs = [
            (f"mean|{side}|{h}|{feature or 'all'}", "mean", side, h, feature)
            for side in ("buy", "sale", "both")
            for h in HORIZONS
            for feature in (None, *FEATURES, "high_volume", "low_volume")
        ] + [(f"rate|{side}|{EVENT_WINDOW[g]}|{g}", "rate", side, EVENT_WINDOW[g], g) for side in ("buy", "sale") for g in EVENT_GROUPS]
        pool_specs += [(f"mkt|{side}|{h}|all", "mkt", side, h, None) for side in ("buy", "sale", "both") for h in HORIZONS]
        trades = trades.assign(low_volume=~trades["high_volume"].astype(bool))
        pool = pd.DataFrame(evaluate(trades, market, pool_specs, "POOL"))
        if len(pool):
            pool["p"] = norm.sf(pool["z"])
    return cells, pool


def summarise(cells: pd.DataFrame) -> dict:
    if not len(cells):
        return {"cells": 0, "members": 0, "flagged_cells": 0, "flagged_members": 0}
    flagged = cells.loc[cells["q"] <= Q_LEVEL]
    return {
        "cells": int(len(cells)),
        "members": int(cells["group"].nunique()),
        "flagged_cells": int(len(flagged)),
        "flagged_members": int(flagged["group"].nunique()),
        "min_p": float(cells["p"].min()),
        "max_z": float(cells["z"].max()),
        "z_mean": float(cells["z"].mean()),
        "z_sd": float(cells["z"].std()),
        "cells_p_below_0.01": int((cells["p"] < 0.01).sum()),
        "cells_p_below_0.001": int((cells["p"] < 0.001).sum()),
        "members_p_below_0.001": int(cells.loc[cells["p"] < 0.001, "group"].nunique()),
        "primary_z_sd": float(cells.loc[cells["cell"] == "mean|both|20|all", "z"].std()),
    }


def placebo_stock(trades: pd.DataFrame, market: Market, rng: np.random.Generator) -> pd.DataFrame:
    """Each (member, stock) becomes one random stock of the same sector priced on all those dates."""
    t = trades["t"].to_numpy()
    s = trades["s"].to_numpy().copy()
    groups = trades.groupby(["person_id", "s"]).indices
    for (_, col), index in groups.items():
        era = market.era[t[index[0]]]
        candidates = np.flatnonzero(
            (market.group[era] == market.group[era, col]) & market.valid[t[index]].all(0)
        )
        s[index] = rng.choice(candidates)
    return trades.assign(s=s)


def placebo_shift(trades: pd.DataFrame, market: Market, rng: np.random.Generator) -> pd.DataFrame:
    """All trades of a member move by one random offset of 3 to 24 months, either way."""
    people = trades["person_id"].unique()
    offset = dict(zip(people, rng.integers(63, SHIFT_MAX + 1, len(people)) * rng.choice([-1, 1], len(people))))
    t = trades["t"].to_numpy() + trades["person_id"].map(offset).to_numpy()
    inside = (t >= 0) & (t < len(market.sessions))
    moved = trades.loc[inside].assign(t=t[inside])
    return moved.loc[market.valid[moved["t"].to_numpy(), moved["s"].to_numpy()]].reset_index(drop=True)


def discovery_trades(folder: Path, market: Market, sources: str) -> pd.DataFrame:
    trades = load_trades(folder, market, sources)
    return trades.loc[trades["disclosure_date"] < SPLIT].reset_index(drop=True)


def confirmation_trades(folder: Path, market: Market, sources: str, frozen_path: Path) -> pd.DataFrame:
    if not frozen_path.exists():
        raise SystemExit("frozen.json is missing: freeze and commit before confirmation")
    trades = load_trades(folder, market, sources)
    return trades.loc[trades["disclosure_date"] >= SPLIT].reset_index(drop=True)


def cmd_discover(args) -> None:
    folder = Path(args.dir)
    market = load_market(folder)
    trades = add_placement_features(discovery_trades(folder, market, args.sources), market)
    cells, pool = search(trades, market)
    names = trades.drop_duplicates("person_id").set_index("person_id")["name"]
    cells["name"] = cells["group"].map(names)
    volume = trades.groupby("person_id")["high_volume"].first()
    cells["high_volume"] = cells["group"].map(volume)
    tag = f"discovery_{args.sources}"
    cells.to_csv(folder / f"{tag}_cells.csv", index=False)
    pool.to_csv(folder / f"{tag}_pool.csv", index=False)
    summary = {"sources": args.sources, "trades": int(len(trades)), **summarise(cells)}
    (folder / f"{tag}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    top = cells.sort_values("p").head(args.top)
    print(top[["name", "cell", "n", "months", "stat", "shift_mean", "shift_sd", "z", "p", "q", "high_volume"]].to_string(index=False))
    columns = ["cell", "n", "stat", "shift_mean", "shift_sd", "z"]
    print(pool.loc[pool["cell"].str.endswith("|all") | pool["cell"].str.startswith("rate")][columns].to_string(index=False))
    print(pool.sort_values("z", ascending=False).head(25)[columns].to_string(index=False))


def cmd_placebo(args) -> None:
    folder = Path(args.dir)
    market = load_market(folder)
    base = discovery_trades(folder, market, args.sources)
    out = folder / f"placebo_{args.kind}_{args.sources}.jsonl"
    (folder / "placebo_cells").mkdir(exist_ok=True)
    make = {"stock": placebo_stock, "shift": placebo_shift}[args.kind]
    for rep in range(args.start, args.start + args.reps):
        rng = np.random.default_rng([args.seed, rep, 0 if args.kind == "stock" else 1])
        trades = add_placement_features(make(base, market, rng), market)
        cells, pool = search(trades, market, pooled=True)
        cells[["group", "cell", "n", "months", "z"]].assign(rep=rep, kind=args.kind).to_parquet(
            folder / "placebo_cells" / f"{args.kind}_{args.sources}_{rep:04d}.parquet"
        )
        record = {"rep": rep, "kind": args.kind, "trades": int(len(trades)), **summarise(cells)}
        if len(pool):
            record["pool_max_z"] = float(pool["z"].max())
            record["pool_z"] = dict(zip(pool["cell"], pool["z"].round(3)))
        with out.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps({k: v for k, v in record.items() if k != "pool_z"}), flush=True)


MONTH_BINS = (3, 6, 12, 24)
CELL_BINS = (10, 20, 30)
CONTROLS = (
    "Kelly Loeffler", "David Perdue", "James M. Inhofe", "Nancy Pelosi", "Tommy Tuberville", "Dan Crenshaw",
    "Chris Collins", "Tom Price", "Richard Burr", "Dianne Feinstein", "Mark E. Green", "Kevin Hern",
    "Pat Fallon", "Tom Malinowski", "Brian J. Mast", "Marjorie Taylor Greene", "Josh Gottheimer",
)


def _strata(cells: pd.DataFrame) -> np.ndarray:
    stat = cells["cell"].str.split("|").str[0].to_numpy()
    return np.char.add(np.char.add(stat.astype(str), ":"), np.digitize(cells["months"].to_numpy(), MONTH_BINS).astype(str))


def empirical_p(values, strata, ref_values, ref_strata, self_included: bool = False) -> np.ndarray:
    """P(reference value >= value) inside the value's stratum.

    (1 + count) / (1 + size) for values outside the reference; count / size
    when the values are the reference itself (each counts itself).
    """
    values = np.asarray(values, dtype=float)
    out = np.ones(len(values))
    order = pd.Series(np.asarray(ref_values, dtype=float)).groupby(np.asarray(ref_strata)).apply(lambda v: np.sort(v.to_numpy()))
    for key in np.unique(strata):
        mask = strata == key
        pool = order.get(key)
        if pool is None or not len(pool):
            continue
        count = len(pool) - np.searchsorted(pool, values[mask], side="left")
        out[mask] = count / len(pool) if self_included else (1 + count) / (1 + len(pool))
    return out


def member_table(cells: pd.DataFrame, reference: pd.DataFrame, member_reference: pd.DataFrame) -> pd.DataFrame:
    """Two-stage placebo calibration; one row per member.

    Stage 1: a cell's p is the share of placebo cells of the same statistic and
    month-count bin (``reference``) with a Z at least as large. Stage 2: a
    member's p is the share of placebo members (``member_reference``, one per
    placebo run and member, with a similar number of cells) whose smallest
    stage-1 p is at least as small. BH across members.
    """
    cells = cells.assign(p1=empirical_p(cells["z"], _strata(cells), reference["z"], _strata(reference)))
    best = cells.loc[cells.groupby("group")["p1"].idxmin()].set_index("group")
    best["cells"] = cells.groupby("group").size()
    ref = member_reference.assign(
        p1=empirical_p(member_reference["z"], _strata(member_reference), reference["z"], _strata(reference), self_included=True)
    )
    ref_best = ref.groupby(["kind", "rep", "group"]).agg(p1=("p1", "min"), cells=("p1", "size"))
    best["p_member"] = empirical_p(
        -np.log10(best["p1"]),
        np.digitize(best["cells"], CELL_BINS),
        -np.log10(ref_best["p1"]),
        np.digitize(ref_best["cells"], CELL_BINS),
    )
    best["q_member"] = benjamini_hochberg(best["p_member"].to_numpy())
    return best.reset_index()


def _is_market(cells: pd.DataFrame) -> pd.Series:
    return cells["cell"].str.startswith("mkt|")


def cmd_calibrate(args) -> None:
    """Placebo-calibrated member list, the same procedure on every placebo run, pooled cells, controls."""
    folder = Path(args.dir)
    real = pd.read_csv(folder / f"discovery_{args.sources}_cells.csv")
    placebo = pd.concat(
        [pd.read_parquet(path) for path in sorted((folder / "placebo_cells").glob(f"*_{args.sources}_*.parquet"))],
        ignore_index=True,
    )
    # the stock placebo keeps the real dates, so its market-timing cells are not null
    placebo = placebo.loc[~((placebo["kind"] == "stock") & _is_market(placebo))].reset_index(drop=True)
    shift = placebo.loc[placebo["kind"] == "shift"]
    stock = placebo.loc[placebo["kind"] == "stock"]
    table = member_table(real, placebo, shift)
    table.to_csv(folder / f"discovery_{args.sources}_members.csv", index=False)
    no_market = member_table(real.loc[~_is_market(real)], placebo, stock)
    report: dict = {
        "sources": args.sources,
        "placebo_runs": {kind: int(frame["rep"].nunique()) for kind, frame in (("shift", shift), ("stock", stock))},
        "real": {
            "members": int(len(table)),
            "flagged_members_q10": int((table["q_member"] <= Q_LEVEL).sum()),
            "members_p_below_0.05": int((table["p_member"] < 0.05).sum()),
            "members_p_below_0.01": int((table["p_member"] < 0.01).sum()),
            "min_p_member": float(table["p_member"].min()),
        },
        "real_without_market_cells": {
            "flagged_members_q10": int((no_market["q_member"] <= Q_LEVEL).sum()),
            "members_p_below_0.05": int((no_market["p_member"] < 0.05).sum()),
            "members_p_below_0.01": int((no_market["p_member"] < 0.01).sum()),
        },
    }
    runs = []
    for kind, frame in (("shift", shift), ("stock", stock)):
        for rep in sorted(frame["rep"].unique()):
            own = (placebo["kind"] == kind) & (placebo["rep"] == rep)
            others = placebo.loc[~own]
            fake = member_table(placebo.loc[own], others, others.loc[others["kind"] == kind])
            runs.append(
                {
                    "kind": kind,
                    "rep": int(rep),
                    "flagged_members_q10": int((fake["q_member"] <= Q_LEVEL).sum()),
                    "members_p_below_0.05": int((fake["p_member"] < 0.05).sum()),
                    "members_p_below_0.01": int((fake["p_member"] < 0.01).sum()),
                    "min_p_member": float(fake["p_member"].min()),
                }
            )
    runs = pd.DataFrame(runs)
    runs.to_csv(folder / f"placebo_{args.sources}_runs.csv", index=False)
    for kind, frame in runs.groupby("kind"):
        report[f"placebo_{kind}"] = {
            column: {
                "mean": float(frame[column].mean()),
                "median": float(frame[column].median()),
                "p95": float(frame[column].quantile(0.95)),
                "max": float(frame[column].max()),
                "runs_with_any": int((frame[column] > 0).sum()),
            }
            for column in ("flagged_members_q10", "members_p_below_0.05", "members_p_below_0.01")
        }
    # uncalibrated (normal p, BH over cells) counts, real against the placebo runs
    raw = json.loads((folder / f"discovery_{args.sources}_summary.json").read_text())
    report["uncalibrated"] = {"real": {k: raw[k] for k in ("flagged_cells", "flagged_members", "cells_p_below_0.001", "max_z", "primary_z_sd")}}
    for kind in ("shift", "stock"):
        lines = [json.loads(line) for line in (folder / f"placebo_{kind}_{args.sources}.jsonl").open()]
        frame = pd.DataFrame([{k: v for k, v in line.items() if k != "pool_z"} for line in lines])
        report["uncalibrated"][kind] = {
            k: {"mean": float(frame[k].mean()), "p95": float(frame[k].quantile(0.95)), "max": float(frame[k].max())}
            for k in ("flagged_cells", "flagged_members", "cells_p_below_0.001", "max_z", "primary_z_sd")
        }
        pool = pd.DataFrame([line["pool_z"] for line in lines])
        report.setdefault("_pool", {})[kind] = pool
    pool_real = pd.read_csv(folder / f"discovery_{args.sources}_pool.csv").set_index("cell")
    pools = report.pop("_pool")
    rows = []
    for cell, row in pool_real.iterrows():
        draws = pools["shift"][cell].dropna().to_numpy() if cell in pools["shift"] else np.array([])
        if not cell.startswith("mkt|") and cell in pools["stock"]:
            draws = np.concatenate([draws, pools["stock"][cell].dropna().to_numpy()])
        if not len(draws):
            continue
        rows.append(
            {
                "cell": cell,
                "n": int(row["n"]),
                "stat": row["stat"],
                "shift_mean": row["shift_mean"],
                "z": row["z"],
                "placebo_mean": float(draws.mean()),
                "placebo_sd": float(draws.std()),
                "p_placebo": float((1 + (draws >= row["z"]).sum()) / (1 + len(draws))),
                "p_scaled": float(norm.sf((row["z"] - draws.mean()) / draws.std())),
                "p_normal": float(norm.sf(row["z"])),
            }
        )
    # A pooled cell must beat both nulls: all trades moved together (its Z, which keeps what
    # members did in common, e.g. buying in March 2020) and the placebo runs.
    pooled = pd.DataFrame(rows)
    pooled["p_both"] = pooled[["p_scaled", "p_normal", "p_placebo"]].max(axis=1)
    pooled = pooled.sort_values("p_both")
    pooled.to_csv(folder / f"discovery_{args.sources}_pool_calibrated.csv", index=False)
    report["pooled"] = {
        "cells": int(len(pooled)),
        "p_both_below_0.01": int((pooled["p_both"] < 0.01).sum()),
        "p_both_below_0.05": int((pooled["p_both"] < 0.05).sum()),
        "min_p_both": float(pooled["p_both"].min()),
        "bh_q10": int((benjamini_hochberg(pooled["p_both"].to_numpy()) <= Q_LEVEL).sum()),
    }
    controls = table.loc[table["name"].isin(CONTROLS), ["name", "cells", "cell", "n", "months", "z", "p1", "p_member", "q_member"]]
    report["controls_present"] = controls["name"].tolist()
    report["controls_absent"] = sorted(set(CONTROLS) - set(controls["name"]))
    report["controls_flagged_q10"] = controls.loc[controls["q_member"] <= Q_LEVEL, "name"].tolist()
    report["controls_p_below_0.05"] = controls.loc[controls["p_member"] < 0.05, "name"].tolist()
    (folder / f"calibration_{args.sources}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    columns = ["name", "cells", "cell", "n", "months", "stat", "shift_mean", "z", "p1", "p_member", "q_member"]
    print(table.sort_values("p_member").head(20)[columns].to_string(index=False))
    print(controls.sort_values("p_member").to_string(index=False))
    print(pooled.head(15).to_string(index=False))


def cmd_plant(args) -> None:
    """Sensitivity: plant informed members into placebo data and count how many the search flags.

    Base: the stock placebo (no information). Ten random members with at least
    30 trades each get a share ``f`` of their trades replaced by a same-sector
    stock whose signed 20-session score is in the top decile that day. The
    search and the calibration run unchanged (market-timing cells left out,
    as for every stock placebo).
    """
    folder = Path(args.dir)
    market = load_market(folder)
    base = discovery_trades(folder, market, "electronic")
    placebo = pd.concat(
        [pd.read_parquet(path) for path in sorted((folder / "placebo_cells").glob("*_electronic_*.parquet"))],
        ignore_index=True,
    )
    placebo = placebo.loc[~((placebo["kind"] == "stock") & _is_market(placebo))].reset_index(drop=True)
    stock = placebo.loc[placebo["kind"] == "stock"]
    cut = float(norm.ppf(0.9))
    out = folder / "plant.jsonl"
    for fraction in args.fractions:
        for rep in range(args.reps):
            rng = np.random.default_rng([args.seed, rep, int(fraction * 1000)])
            trades = placebo_stock(base, market, rng)
            sizes = trades.groupby("person_id").size()
            planted = rng.choice(sizes.index[sizes >= 30].to_numpy(), 10, replace=False)
            t = trades["t"].to_numpy()
            s = trades["s"].to_numpy().copy()
            sign = trades["signed"].to_numpy()
            informed = np.zeros(len(trades), dtype=bool)
            for person in planted:
                index = np.flatnonzero(trades["person_id"].to_numpy() == person)
                for i in rng.choice(index, max(1, round(fraction * len(index))), replace=False):
                    era = market.era[t[i]]
                    good = np.flatnonzero(
                        (market.group[era] == market.group[era, s[i]]) & (sign[i] * market.score[20][t[i]] >= cut)
                    )
                    if len(good):
                        s[i] = rng.choice(good)
                        informed[i] = True
            trades = add_placement_features(trades.assign(s=s), market)
            cells, _ = search(trades, market, pooled=False)
            table = member_table(cells.loc[~_is_market(cells)], placebo, stock).set_index("group")
            gain = sign * market.excess20[t, s]
            for person in planted:
                mine = trades["person_id"].to_numpy() == person
                row = table.loc[person] if person in table.index else None
                record = {
                    "fraction": fraction,
                    "rep": rep,
                    "person_id": person,
                    "trades": int(mine.sum()),
                    "informed": int((mine & informed).sum()),
                    "informed_mean_excess20": float(np.nanmean(gain[mine & informed])) if (mine & informed).any() else None,
                    "member_mean_excess20": float(np.nanmean(gain[mine])),
                    "p_member": None if row is None else float(row["p_member"]),
                    "flagged": bool(row is not None and row["q_member"] <= Q_LEVEL),
                    "best_cell": None if row is None else row["cell"],
                    "false_flags": int((table["q_member"] <= Q_LEVEL).sum() - table.loc[table.index.isin(planted), "q_member"].le(Q_LEVEL).sum()),
                }
                with out.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
            print(fraction, rep, "flagged", int(table.loc[table.index.isin(planted), "q_member"].le(Q_LEVEL).sum()), "of 10", flush=True)
    frame = pd.DataFrame([json.loads(line) for line in out.open()])
    frame["size"] = pd.cut(frame["trades"], [0, 60, 150, 400, 100000], labels=["30-60", "61-150", "151-400", "400+"])
    print(frame.groupby("fraction").agg(members=("flagged", "size"), flagged=("flagged", "mean"), p05=("p_member", lambda v: (v < 0.05).mean()), informed_excess20=("informed_mean_excess20", "mean"), member_excess20=("member_mean_excess20", "mean"), false_flags=("false_flags", "mean")).to_string())
    print(frame.groupby(["fraction", "size"], observed=True).agg(members=("flagged", "size"), flagged=("flagged", "mean")).to_string())


def cmd_freeze(args) -> None:
    """Write frozen.json from the calibrated discovery output. Fixed rules, no outcome of a confirmation trade."""
    folder = Path(args.dir)
    table = pd.read_csv(folder / "discovery_electronic_members.csv").sort_values(["p_member", "p1"])
    cells = pd.read_csv(folder / "discovery_electronic_cells.csv")
    pooled = pd.read_csv(folder / "discovery_electronic_pool_calibrated.csv")
    significant = table.loc[table["q_member"] <= Q_LEVEL]
    # Counts only: which members have confirmation trades at all. No price of a confirmation trade is read.
    market = load_market(folder)
    later = load_trades(folder, market, "electronic")
    later = later.loc[later["disclosure_date"] >= SPLIT].groupby("person_id").size()
    testable = table.loc[table["group"].map(later).fillna(0) >= MIN_TRADES]
    chosen = significant if len(significant) >= 5 else testable.head(10)
    members = [
        {
            "person_id": row["group"],
            "name": row["name"],
            "cell": row["cell"],
            "significant_in_discovery": bool(row["q_member"] <= Q_LEVEL),
            "discovery": {
                "n": int(row["n"]),
                "months": int(row["months"]),
                "stat": float(row["stat"]),
                "shift_mean": float(row["shift_mean"]),
                "shift_sd": float(row["shift_sd"]),
                "centre": 0.05 if row["cell"].startswith("hit|") else (0.0 if row["cell"].startswith("mean|") else -1e9),
                "z": float(row["z"]),
                "p_cell_placebo": float(row["p1"]),
                "p_member": float(row["p_member"]),
                "q_member": float(row["q_member"]),
            },
        }
        for _, row in chosen.iterrows()
    ]
    primary = "mean|both|20|all"
    discovery_z = cells.loc[cells["cell"] == primary].set_index("group")["z"].round(6).to_dict()
    pooled_pick = pooled.sort_values("p_both").head(3)
    pooled_cells = pooled_pick["cell"].tolist()
    alpha = {"flagged_members": 0.015, "continuity": 0.015, "pooled_each": 0.02 / len(pooled_cells)}
    frozen = {
        "frozen_on": "2026-11-18",
        "split": "discovery = disclosure_date < 2023-01-01; confirmation = disclosure_date >= 2023-01-01",
        "sources": "electronic",
        "snapshot": json.loads((folder / "extract.json").read_text())["snapshot"],
        "seed": 20261118,
        "statistic": {
            "score": "normal score, within entry session and sector, of the h-session return in excess of the sector ETF divided by the stock's trailing 120-session volatility; +1 purchase, -1 sale or purchased put",
            "mean": "weighted mean of the signed score (weights: member-month with k trades counts k / (1 + 0.1 (k - 1)))",
            "hit": "weighted share of trades with signed score above the 95% normal quantile",
            "rate": "weighted share of purchases followed within the window by an 8-K with item 1.01 or 2.01",
            "mkt": "weighted mean of the signed normal score of SPY's own h-session return",
            "z": "(T(0) - max(centre, mean over shifts)) / sd over shifts; shifts move all the member's trades by k sessions, h < |k| <= 504, step 3; centre 0 (mean), 0.05 (hit), none (rate, mkt)",
            "constants": {"horizons": HORIZONS, "min_trades": MIN_TRADES, "rho": RHO, "vol_window": VOL_WINDOW, "shift_max": SHIFT_MAX, "shift_step": SHIFT_STEP},
        },
        "flagged_rule": "members with q_member <= 0.10 (two-stage placebo calibration, BH across members); when fewer than 5, the 10 members with the smallest p_member among those with at least 10 priced confirmation trades (a count, no outcome), each with its best cell",
        "discovery_summary": json.loads((folder / "calibration_electronic.json").read_text()),
        "pooled_rule": "the three pooled cells with the smallest p_both in discovery",
        "flagged_members": members,
        "continuity": {"cell": primary, "discovery_z": discovery_z},
        "pooled_cells": pooled_cells,
        "pooled_discovery": pooled_pick.to_dict("records"),
        "tests": {
            "flagged_members": {
                "statistic": "Stouffer sum of the confirmation Z of each flagged member's frozen cell over the members with at least 10 priced confirmation trades in that cell, divided by the square root of their number",
                "p": "the larger of the normal p and the placebo p (400 member-level date shifts of the confirmation trades)",
                "alpha": alpha["flagged_members"],
                "rule": "one-sided; confirmed when p <= alpha",
            },
            "continuity": {
                "statistic": f"Spearman correlation across members between the discovery Z and the confirmation Z of {primary} (members with the cell in both periods)",
                "p": "one-sided permutation p, 10,000 permutations",
                "alpha": alpha["continuity"],
                "rule": "one-sided; confirmed when p <= alpha",
            },
            "pooled": {
                "statistic": "Z of each listed pooled cell on the confirmation trades",
                "p": "the larger of the normal p and the placebo p",
                "alpha_each": alpha.get("pooled_each"),
                "rule": "one-sided; confirmed when p <= alpha_each",
            },
            "family_alpha": 0.05,
        },
    }
    path = folder / "frozen.json"
    if path.exists():
        raise SystemExit("frozen.json already exists; a new idea is a new frozen round, not an overwrite")
    path.write_text(json.dumps(frozen, indent=1))
    print(json.dumps({"flagged": [(m["name"], m["cell"], m["discovery"]["p_member"]) for m in members], "pooled": pooled_cells, "alpha": alpha, "sha256": file_sha(path)}, indent=1))


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def member_cell(trades: pd.DataFrame, market: Market, person: str, cell: str) -> dict | None:
    spec = next(spec for spec in cell_specs() if spec[0] == cell)
    mine = trades.loc[trades["person_id"] == person]
    rows = evaluate(mine, market, [spec], person) if len(mine) else []
    return rows[0] if rows else None


def stouffer(z: list[float]) -> float:
    return float(np.sum(z) / np.sqrt(len(z))) if z else float("nan")


def run_frozen_tests(trades: pd.DataFrame, market: Market, frozen: dict) -> dict:
    """The frozen statistics on one set of trades (the confirmation set or a placebo of it)."""
    out: dict = {}
    per_member = []
    for entry in frozen["flagged_members"]:
        result = member_cell(trades, market, entry["person_id"], entry["cell"])
        per_member.append({**entry, "confirmation": result})
    available = [m["confirmation"]["z"] for m in per_member if m["confirmation"]]
    out["flagged"] = {"members": per_member, "available": len(available), "stouffer_z": stouffer(available)}
    primary = frozen["continuity"]["cell"]
    spec = [next(spec for spec in cell_specs() if spec[0] == primary)]
    conf = {
        person: rows[0]["z"]
        for person, mine in trades.groupby("person_id")
        if len(mine) >= MIN_TRADES and (rows := evaluate(mine, market, spec, person))
    }
    disc = frozen["continuity"]["discovery_z"]
    common = sorted(set(conf) & set(disc))
    rho = float(spearmanr([disc[p] for p in common], [conf[p] for p in common]).statistic) if len(common) > 3 else float("nan")
    out["continuity"] = {"members": len(common), "spearman": rho, "confirmation_z": conf}
    pooled = []
    for cell in frozen["pooled_cells"]:
        stat, side, h, feature = cell.split("|")
        if stat == "rate":
            spec = (cell, "rate", side, int(h), feature)
        else:
            spec = (cell, "mean", side, int(h), None if feature == "all" else feature)
        frame = trades.assign(low_volume=~trades["high_volume"].astype(bool))
        rows = evaluate(frame, market, [spec], "POOL")
        pooled.append({"cell": cell, "confirmation": rows[0] if rows else None})
    out["pooled"] = pooled
    return out


def cmd_confirm(args) -> None:
    folder = Path(args.dir)
    frozen_path = folder / "frozen.json"
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else None
    market = load_market(folder)
    base = confirmation_trades(folder, market, frozen["sources"] if frozen else "electronic", frozen_path)
    trades = add_placement_features(base, market)
    real = run_frozen_tests(trades, market, frozen)
    rng = np.random.default_rng(frozen["seed"])
    disc = frozen["continuity"]["discovery_z"]
    conf = real["continuity"]["confirmation_z"]
    common = sorted(set(conf) & set(disc))
    x = np.array([disc[p] for p in common])
    y = np.array([conf[p] for p in common])
    perms = np.array([spearmanr(x, rng.permutation(y)).statistic for _ in range(args.perms)])
    real["continuity"]["p_permutation"] = float((1 + (perms >= real["continuity"]["spearman"]).sum()) / (1 + args.perms))
    z = real["flagged"]["stouffer_z"]
    real["flagged"]["p_normal"] = float(norm.sf(z)) if np.isfinite(z) else None
    for row in real["pooled"]:
        row["p_normal"] = float(norm.sf(row["confirmation"]["z"])) if row["confirmation"] else None
    # placebo distribution of every frozen statistic on the confirmation trades
    null = {"stouffer": [], "pooled": {row["cell"]: [] for row in real["pooled"]}}
    for rep in range(args.placebos):
        fake = add_placement_features(placebo_shift(base, market, np.random.default_rng([frozen["seed"], rep])), market)
        result = run_frozen_tests_light(fake, market, frozen)
        null["stouffer"].append(result["stouffer_z"])
        for cell, value in result["pooled"].items():
            null["pooled"][cell].append(value)
    draws = np.array([v for v in null["stouffer"] if np.isfinite(v)])
    real["flagged"]["placebo_runs"] = int(len(draws))
    real["flagged"]["p_placebo"] = float((1 + (draws >= z).sum()) / (1 + len(draws))) if np.isfinite(z) and len(draws) else None
    real["flagged"]["placebo_sd"] = float(draws.std()) if len(draws) else None
    for row in real["pooled"]:
        draws = np.array([v for v in null["pooled"][row["cell"]] if v is not None])
        if row["confirmation"] and len(draws):
            row["p_placebo"] = float((1 + (draws >= row["confirmation"]["z"]).sum()) / (1 + len(draws)))
            row["placebo_sd"] = float(draws.std())
    # power of the flagged-member test for an effect of the discovery size, and of half that size
    alpha = frozen["tests"]["flagged_members"]["alpha"]
    expected = [
        (m["discovery"]["stat"] - max(m["discovery"]["centre"], m["discovery"]["shift_mean"])) / m["confirmation"]["shift_sd"]
        for m in real["flagged"]["members"]
        if m["confirmation"]
    ]
    if expected:
        scale = real["flagged"]["placebo_sd"] or 1.0
        for label, factor in (("power_discovery_size", 1.0), ("power_half_size", 0.5)):
            shift = factor * float(np.sum(expected) / np.sqrt(len(expected)))
            real["flagged"][label] = float(norm.cdf((shift - norm.isf(alpha) * max(scale, 1.0)) / max(scale, 1.0)))
        real["flagged"]["expected_stouffer_at_discovery_size"] = float(np.sum(expected) / np.sqrt(len(expected)))
    real["frozen_sha256"] = file_sha(frozen_path)
    real["confirmation_trades"] = int(len(trades))
    (folder / "confirmation.json").write_text(json.dumps(real, indent=1, default=float))
    printable = {k: v for k, v in real.items()}
    printable["continuity"] = {k: v for k, v in real["continuity"].items() if k != "confirmation_z"}
    print(json.dumps(printable, indent=1, default=float))


def run_frozen_tests_light(trades: pd.DataFrame, market: Market, frozen: dict) -> dict:
    available = []
    for entry in frozen["flagged_members"]:
        result = member_cell(trades, market, entry["person_id"], entry["cell"])
        if result:
            available.append(result["z"])
    pooled = {}
    frame = trades.assign(low_volume=~trades["high_volume"].astype(bool))
    for cell in frozen["pooled_cells"]:
        stat, side, h, feature = cell.split("|")
        spec = (cell, "rate" if stat == "rate" else "mean", side, int(h), feature if stat == "rate" else (None if feature == "all" else feature))
        rows = evaluate(frame, market, [spec], "POOL")
        pooled[cell] = rows[0]["z"] if rows else None
    return {"stouffer_z": stouffer(available), "pooled": pooled}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="/home/ubuntu/worktrees/scratch-20261117/hunt")
    sub = parser.add_subparsers(dest="command", required=True)
    discover = sub.add_parser("discover")
    discover.add_argument("--sources", default="electronic")
    discover.add_argument("--top", type=int, default=40)
    discover.set_defaults(run=cmd_discover)
    placebo = sub.add_parser("placebo")
    placebo.add_argument("--kind", choices=["stock", "shift"], required=True)
    placebo.add_argument("--sources", default="electronic")
    placebo.add_argument("--reps", type=int, default=20)
    placebo.add_argument("--start", type=int, default=0)
    placebo.add_argument("--seed", type=int, default=20261118)
    placebo.set_defaults(run=cmd_placebo)
    confirm = sub.add_parser("confirm")
    confirm.add_argument("--perms", type=int, default=10000)
    confirm.add_argument("--placebos", type=int, default=400)
    confirm.set_defaults(run=cmd_confirm)
    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("--sources", default="electronic")
    calibrate.set_defaults(run=cmd_calibrate)
    plant = sub.add_parser("plant")
    plant.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.2, 0.4])
    plant.add_argument("--reps", type=int, default=6)
    plant.add_argument("--seed", type=int, default=20261118)
    plant.set_defaults(run=cmd_plant)
    freeze = sub.add_parser("freeze")
    freeze.set_defaults(run=cmd_freeze)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
