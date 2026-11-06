"""Copy-only price coverage experiment using the frozen shared Q1 calculation."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from analyzer.price_source import (
    _PRICE_BASIS,
    certify_adjusted_price_generations,
    price_generation_states,
    publish_price_generation_certification,
    store_generations,
    set_generation_states,
)
from analyzer.persistence.price_repository import (
    PriceRepository,
    TerminalClose,
    TerminalEventEvidence,
    TerminalEventKind,
    ComparablePriceWindow,
    WindowUnavailable,
)
from analyzer.ticker_resolver import TickerResolver
from analyzer.price_index import historical_price_exclusion


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def reference_module(reference):
    # Reuse the exact calculation; do not copy or modify the protected scorer.
    name = "analyzer.excess_return"
    spec = importlib.util.spec_from_file_location(name, reference)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def frame_series(frame, column):
    return pd.Series(frame[column].to_numpy(), index=pd.to_datetime(frame["date"]))


def certify_existing(conn, before):
    db = SimpleNamespace(conn=conn)
    states = price_generation_states(db)
    priority = before.loc[before.q1_status.ne("ok"), "ticker"].value_counts()
    results, attempts = [], []
    for ticker, episodes in priority.items():
        state = states.get(ticker)
        if not state or state["comparability_status"] == "comparable":
            continue
        source = conn.execute("""SELECT v.generation,v.date,v.close,v.adjustment_factor,
            g.created_at FROM price_generation_values v JOIN price_generations g
            ON g.ticker=v.ticker AND g.generation=v.generation AND g.basis=v.basis
            WHERE v.ticker=? AND g.basis=? ORDER BY g.created_at DESC,v.date""", [ticker, _PRICE_BASIS]).fetchdf()
        action_ticker = TickerResolver.RENAME_MAP.get(ticker, (ticker, ""))[0]
        dividends = conn.execute("SELECT ex_date,cash_amount FROM dividends WHERE ticker=? ORDER BY ex_date", [action_ticker]).fetchdf()
        groups = {g: f[["date", "close", "adjustment_factor"]] for g, f in source.groupby("generation", sort=False)}
        outcome = None
        # Fixed source-quality selection: newest generation pairs first, never
        # inspect episode returns when selecting evidence. Keep every failure.
        for first, second in itertools.combinations(groups, 2):
            certificate = certify_adjusted_price_generations({first: groups[first], second: groups[second]}, dividends)
            attempts.append({"ticker": ticker, "dividend_source_ticker": action_ticker, "first": first, "second": second, **certificate})
            if certificate["certified"]:
                outcome = publish_price_generation_certification(db, ticker, certificate, state)
                break
        results.append({"ticker": ticker, "episodes": int(episodes), "recovered_basis": outcome is not None,
                        "before_reason": state["reason"], "after_state": outcome,
                        "reason": None if outcome else attempts[-1]["reason"] if groups and len(groups) > 1 else "fewer_than_two_adjusted_generations"})
    return results, attempts


def import_aliases(conn, aliases):
    """Materialize only explicitly evidenced same-security histories, never acquirers."""
    db = SimpleNamespace(conn=conn)
    states = price_generation_states(db)
    results = []
    for item in aliases:
        ticker, provider = item["ticker"], item["provider"]
        if item["relation"] not in {"same_security_rename", "verified_preterminal_history"}:
            raise ValueError(f"Not an authorized same-security history: {ticker}")
        if not item.get("evidence_url"):
            raise ValueError(f"Alias lacks issuer evidence: {ticker}")
        old_count = conn.execute("SELECT count(*) FROM price_generation_values WHERE ticker=?", [ticker]).fetchone()[0]
        if old_count:
            results.append({"ticker": ticker, "provider": provider, "reason": "existing_generation_not_overwritten"})
            continue
        state = states.get(provider)
        if not state or state["comparability_status"] != "comparable":
            results.append({"ticker": ticker, "provider": provider, "reason": "provider_history_not_comparable"})
            continue
        frame = conn.execute("""SELECT v.date,v.close,v.adjustment_factor FROM price_generation_values v
            JOIN price_generations g ON g.ticker=v.ticker AND g.generation=v.generation AND g.basis=v.basis
            WHERE v.ticker=? AND v.generation=? AND g.basis=? ORDER BY v.date""",
                             [provider, state["generation_id"], _PRICE_BASIS]).fetchdf()
        if item.get("last_session"):
            frame = frame.loc[frame.date.le(pd.Timestamp(item["last_session"]))]
        if frame.empty or frame.adjustment_factor.isna().any():
            results.append({"ticker": ticker, "provider": provider, "reason": "no_verified_adjusted_history"})
            continue
        generation = f"alias:{provider}:{state['generation_id']}"
        store_generations(db, [(ticker, generation, frame_series(frame, "close"), frame_series(frame, "adjustment_factor"), _PRICE_BASIS)])
        set_generation_states(db, [(ticker, generation, "comparable", None, f"verified price alias {provider}; {item['evidence_url']}")])
        conn.execute("INSERT INTO prices SELECT ?,date,close FROM price_generation_values WHERE ticker=? AND generation=? ON CONFLICT DO NOTHING", [ticker, ticker, generation])
        results.append({"ticker": ticker, "provider": provider, "rows": len(frame), "generation": generation, "evidence_url": item["evidence_url"]})
    return results


def needed_prices(conn, keys):
    wanted = pd.DataFrame([(ticker, day.date()) for ticker, day in sorted(keys)], columns=["ticker", "date"])
    conn.register("coverage_needed", wanted)
    try:
        return conn.execute("""SELECT v.ticker,v.date,v.close,v.generation AS price_generation_id,
            s.comparability AS comparability_status,g.basis AS price_generation_basis
            FROM price_generation_values v JOIN coverage_needed w USING(ticker,date)
            JOIN price_generation_state s ON s.ticker=v.ticker AND s.served_generation=v.generation
            JOIN price_generations g ON g.ticker=v.ticker AND g.generation=v.generation AND g.basis=v.basis""").fetchdf()
    finally:
        conn.unregister("coverage_needed")


def evaluate_copy(conn, before, reference, events, use_windows=False):
    keys, windows = set(), {}
    for day in before.transaction_date.unique():
        timestamp = pd.Timestamp(day)
        windows[timestamp] = reference.return_window(timestamp, reference.StartRule.ON_OR_AFTER)
    for row in before.itertuples(index=False):
        for session in windows[row.transaction_date]:
            keys.add((row.ticker, session))
            keys.add(("SPY", session))
    repository = PriceRepository(conn)
    evidence = None
    if use_windows:
        evidence = repository.prepare_comparable_windows(
            sorted(before.loc[before.q1_status.ne("ok"),"ticker"].unique()),
            min(pair[0] for pair in windows.values()), max(pair[1] for pair in windows.values()),
        )
        if isinstance(evidence, WindowUnavailable):
            raise ValueError(f"Batch window evidence unavailable: {evidence.reason}: {evidence.detail}")
    terminal = {}
    for row in before.itertuples(index=False):
        if row.ticker not in events:
            continue
        key = row.ticker, row.transaction_date
        if key not in terminal:
            evidence = events[row.ticker]
            event = TerminalEventEvidence(
                TerminalEventKind(evidence["kind"]), pd.Timestamp(evidence["event_date"]).date(),
                pd.Timestamp(evidence["last_trade_date"]).date(), evidence["source"], evidence["reference"],
            )
            terminal[key] = repository.get_terminal_close(
                row.ticker, entry_date=windows[row.transaction_date][0],
                horizon_end=row.transaction_date + pd.Timedelta(days=90), event_evidence=event,
            )
        result = terminal[key]
        if isinstance(result, TerminalClose):
            keys.add((row.ticker, pd.Timestamp(result.exit_date)))
            keys.add(("SPY", pd.Timestamp(result.exit_date)))
    prices = needed_prices(conn, keys)
    closes = reference.endpoint_closes(prices, keys)
    after = before.copy()
    values, statuses, entry_dates, exit_dates, entries, exits, spy_entries, spy_exits, reasons, terminal_flags, generation_ids, details = [], [], [], [], [], [], [], [], [], [], [], []
    window_cache = {}
    maximum = conn.execute("""SELECT max(v.date) FROM price_generation_values v JOIN price_generation_state s
        ON s.ticker=v.ticker AND s.served_generation=v.generation WHERE v.ticker='SPY'""").fetchone()[0]
    for row in before.itertuples(index=False):
        entry, exit_date = windows[row.transaction_date]
        value, status = reference.excess_return(closes, row.ticker, row.transaction_date, reference.StartRule.ON_OR_AFTER)
        identity_issue = historical_price_exclusion(row.ticker, entry)
        if identity_issue:
            value, status = float("nan"), reference.ReturnStatus.NONCOMPARABLE
        row_closes = {} if identity_issue else closes
        local_reason = None
        if use_windows and status.value != "ok" and exit_date.date() <= maximum and not identity_issue:
            key = row.ticker, entry, exit_date
            if key not in window_cache:
                window_cache[key] = repository.get_comparable_window(row.ticker, entry_date=entry, exit_date=exit_date, evidence=evidence)
            local = window_cache[key]
            if isinstance(local, ComparablePriceWindow):
                row_closes = {(row.ticker,entry.value):(local.entry_close,local.generation_id,"comparable",local.basis),
                              (row.ticker,exit_date.value):(local.exit_close,local.generation_id,"comparable",local.basis)}
                for session in (entry,exit_date):
                    if ("SPY",session.value) in closes: row_closes["SPY",session.value] = closes["SPY",session.value]
                value,status = reference.excess_return(row_closes,row.ticker,row.transaction_date,reference.StartRule.ON_OR_AFTER)
                local_reason = "window_certified_generation" if status.value == "ok" else "window_benchmark_unavailable"
            else:
                local_reason = local.reason.value
        details.append(local_reason)
        is_terminal = False
        terminal_close = terminal.get((row.ticker, row.transaction_date))
        if status.value != "ok" and isinstance(terminal_close, TerminalClose):
            actual_exit = pd.Timestamp(terminal_close.exit_date)
            terminal_value, terminal_status = reference.excess_return(
                closes, row.ticker, row.transaction_date, reference.StartRule.ON_OR_AFTER,
                horizon_days=(actual_exit - row.transaction_date).days,
            )
            if terminal_status.value == "ok":
                value, status, exit_date, is_terminal = terminal_value, terminal_status, actual_exit, True
        values.append(value); statuses.append(status.value); entry_dates.append(entry)
        exit_dates.append(exit_date); terminal_flags.append(is_terminal)
        entries.append(reference.session_close(row_closes, row.ticker, entry)); exits.append(reference.session_close(row_closes, row.ticker, exit_date))
        spy_entries.append(reference.session_close(row_closes, "SPY", entry)); spy_exits.append(reference.session_close(row_closes, "SPY", exit_date))
        generation_ids.append(row_closes.get((row.ticker,entry.value),(None,None))[1])
        if status.value == "ok":
            reason = "terminal_" + terminal_close.event_kind.value if is_terminal else "existing_priced" if row.q1_status == "ok" else local_reason or "certified_or_verified_alias_history"
        elif exit_date.date() > maximum:
            reason = "outcome_not_yet_observable"
        elif identity_issue:
            reason = identity_issue
        elif status.value == "noncomparable":
            reason = local_reason or "generation_not_comparable"
        elif (row.ticker, entry.value) not in closes:
            reason = "missing_security_entry"
        elif (row.ticker, exit_date.value) not in closes:
            reason = "missing_security_exit"
        else:
            reason = "missing_benchmark_endpoint"
        reasons.append(reason)
    after["q1"] = values; after["q1_status"] = statuses; after["q1_entry_date"] = entry_dates
    after["q1_exit"] = exit_dates
    after["q1_entry_close"] = entries; after["q1_exit_close"] = exits
    after["spy_entry_close"] = spy_entries; after["spy_exit_close"] = spy_exits
    after["q1_cause"] = reasons; after["q1_terminal"] = terminal_flags
    after["q1_generation"] = generation_ids; after["window_detail"] = details
    return after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--aliases", type=Path)
    parser.add_argument("--terminal-events", type=Path)
    parser.add_argument("--window-certify", action="store_true")
    parser.add_argument("--skip-global-certification", action="store_true")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    target = args.scratch / "congress.duckdb"
    if target.exists():
        raise ValueError("Scratch target already exists; preserve it and use a new attempt directory")
    before = pd.read_parquet(args.artifacts / "episodes-before.parquet")
    reference = reference_module(args.reference)
    subprocess.run(["cp", "--reflink=always", str(args.snapshot), str(target)], check=True)
    target.chmod(0o600)
    with duckdb.connect(str(target), config={"threads": 2}) as conn:
        conn.execute("CREATE TEMP TABLE before_canonical AS SELECT * FROM canonical_transactions")
        conn.execute("CREATE TEMP TABLE before_raw AS SELECT * FROM transactions")
        conn.execute("BEGIN TRANSACTION")
        try:
            certified, attempts = ([],[]) if args.skip_global_certification else certify_existing(conn, before)
            imported = import_aliases(conn, json.loads(args.aliases.read_text())) if args.aliases else []
            proof = {}
            for table, baseline in [("canonical_transactions", "before_canonical"), ("transactions", "before_raw")]:
                proof[table + "_lost_or_changed"] = conn.execute(f"SELECT count(*) FROM (SELECT * FROM {baseline} EXCEPT ALL SELECT * FROM {table})").fetchone()[0]
                proof[table + "_added_or_changed"] = conn.execute(f"SELECT count(*) FROM (SELECT * FROM {table} EXCEPT ALL SELECT * FROM {baseline})").fetchone()[0]
            if any(proof.values()):
                raise ValueError(f"Canonical source preservation failed: {proof}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        events = json.loads(args.terminal_events.read_text()) if args.terminal_events else {}
        after = evaluate_copy(conn, before, reference, events,args.window_certify)
    after.to_parquet(args.artifacts / "episodes-after.parquet", index=False)
    save(args.artifacts / "certification-attempts.json", attempts)
    save(args.artifacts / "certification-results.json", certified)
    save(args.artifacts / "alias-results.json", imported)
    summary = {"scratch": str(target), "episodes": len(before), "before": before.q1_status.value_counts().to_dict(),
               "after": after.q1_status.value_counts().to_dict(), "exclusions": after.q1_cause.value_counts().to_dict(), "preservation": proof}
    save(args.artifacts / "result.json", summary)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
