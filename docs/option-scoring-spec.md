# Option scoring: requirements derived from first principles

Status: implementation and the pre-registered evaluation are complete. This document preserves the requirements, measurements and validity rule as a record; it does not itself run code or write to the database.
Derived 2026-11-16 through the nine-step first-principles directive
(`~/.config/opencode/skills/first-principles-implementation/SKILL.md`), applied as
requirements (what must exist, what must be deleted, what cannot be measured).

Chain link improved: **filings -> rows -> ticker, member, price** — the admission and
classification of option rows that feed the existing member score. The member score,
stock signal, Q1 return and `recommend` rule are not redefined; they receive a
corrected universe.

All numbers below were measured read-only against the published snapshot
`cbd32857a9e34160b08976532d9029b0` (watermark 2026-11-16T15:10:23Z), restricted to the
scoring sources `house_pdf`, `gemini_ocr`, `senate_efd` and today's canonical scope,
unless stated otherwise. Anything not measured is marked unverified.

## 0. Verified state of the data (queries and measurements)

Connection used for every query:

```python
import duckdb, json
pub = json.load(open('data/congress.duckdb.published.json'))
c = duckdb.connect(pub['path'], read_only=True)   # never data/congress.duckdb
```

Scoring frame (the rows `member_score_data.load_priced_episodes` sees): 139,834 rows;
69,936 purchases; 43,252 admitted purchase rows; 38,013 episodes.

### (a) Option rows, purchases vs sales

Corpus-wide (`canonical_transactions`, all sources):

```sql
SELECT transaction_type, count(*)
FROM canonical_transactions
WHERE lower(instrument_type) = 'option'
GROUP BY 1;
-- Sale 454, Purchase 259  (total 713)
```

Option-family incl. spelled-out variants (`call`, `put`, `call option`, `put option`,
`calls`, `call (option)`, `put (option)`, or `[OP]` in the description): 464 purchase
rows, 875 sale rows corpus-wide. The brief's figure "top option holders: Gottheimer 96,
Langevin 74, Pelosi 63, Van Taylor 29" did not reproduce under any grouping tried
(strict `option`, variants, or member_key); verified strict-`option` holder counts are
Tuberville 453, Loeffler 113, Gottheimer 42, Langevin 24, Khanna 22, Pelosi 17,
Bresnahan 15. Those four figures are **unverified**; everything else in this document
was measured on this snapshot.

### The current funnel is not what the brief says

`member_score_data.load_priced_episodes` calls `prepare_trades(..., options=True)`:
call-type option rows are **already admitted** as purchases of the underlying
(episode flag `option`, Q1 on the underlying; core-algorithm.md "+130 call-option
purchases", now 132). Measured exclusion reasons on the purchase side with
`options=True`: `put_option 13`, and reason `option` is **unreachable** (0 rows). The
brief's `option: 158` reproduces only under `options=False` (the legacy funnel);
`put_option: 13` matches. Current admitted, option-flagged rows: 198, giving **132
option episodes = 0.35%** of 38,013 episodes (Langevin 43, Pelosi 42, Gottheimer 21,
Welch 8, Tuberville 3, Khanna 3, Bresnahan 3, others ≤2).

### (b) A proposed classification grammar and its measured coverage

Tested against all 1,055 option-ish purchase rows in the scoring frame (regexes in
section 7; run as a plain script over the snapshot). Classification v2 produces:

| class | purchase rows |
|---|---|
| call | 526 |
| put | 406 |
| short-sale option type (ambiguous direction) | 8 |
| not an option | 68,996 |

Contract-term coverage of the 932 call+put rows (fields live in free text; the
`strike_price`/`expiry_date` columns are populated on only 65/46 of the 403
option-family purchase rows that have them corpus-wide):

| field | parseable | share |
|---|---|---|
| contract count | 261 / 932 | 28.0% |
| strike | 616 / 932 | 66.1% |
| expiry | 736 / 932 | 79.0% |

Restricted to the 263 with-ticker call rows — the subset that can actually enter the
scoring frame — coverage is *worse*: count 16.0%, strike 34.2%, expiry 52.9%. The rows
that can enter are the rows with the fewest parseable terms.

### (c) Usable underlying ticker and price series (526 call rows)

| outcome | rows |
|---|---|
| no ticker value in `ticker` | 263 |
| index/aggregate underlying (SPX, XSP, ASP, KSP, DJIA — no share series) | 10 |
| resolver rejection (`malformed_ticker`) | 10 |
| with resolvable ticker | 243 |
| …of which priced at both Q1 endpoints (served-generation `prices` proxy) | 230 (94.7% of 243; 43.7% of 526) |

Of the 263 no-ticker rows, ~70 carry the underlying as an explicit `CALL/{SYM}` or
`PUT/{SYM}` token (AAPL, MSFT, TTE, ING, CCEP, UBS, SHEL, TSM, JNJ, SMFG, NVDA, MS…);
47 of the 132 `CALL|PUT/{SYM}` rows in the frame are XSP (index, unusable). The
no-ticker population is concentrated in Judy Chu (~113 rows) and Rohit Khanna (~78).

### (d) Sample-size change and measurement power

Status quo at registration: 132 option episodes (0.35% of 38,013). Grammar-corrected admission was projected to add at
most ~194 structured rows currently excluded as `unsupported_asset` (section 1, defect
D2) plus ~70 `CALL/{SYM}` unlocks, minus 36 misclassified put-as-stock rows and ~10
index rows. Upper bound ≈ 250 newly priced rows ≈ 90 episodes ≈ 60–90 units on the
latest published 19,862 units. The pre-run power estimate used Fama-MacBeth SE scaling
as ~1/√N and projected a change under ~0.5%, so sample size alone was not expected to
flip the persistence verdict. The completed evaluation covered 234 option episodes in
a 38,078-episode frame and found that options did not change the verdict: persistence
remains NOT CONFIRMED (CI contains 0; MDE 0.382; worklog `option_scoring_impl`).
The relevant change is member-level: Chu, Khanna and Tuberville gain first-time or
materially larger unit counts; a member's shrink factor is
tau²/(tau²+sigma²/n) = 2.07/(2.07+206/n) at the published hyperparameters (tau
1.44 pp, sigma 14.35 pp): n=10 → 0.09, n=30 → 0.23, n=100 → 0.49. Adding ~20 units to
a member with ~30 moves that member's posterior materially; adding 90 units to a
19,862-unit frame does not.

### (e) Disclosure lag (notification_date − transaction_date, days)

| rows | n | median | p25 | p75 |
|---|---|---|---|---|
| option-classified calls | 526 | 7 | 0 | 22 |
| plain stock rows | 17,755 | 7 | 0 | 21 |

No material difference; 21 stock rows have negative lag (minimum −32,858 days — a
data artifact, present on stock rows only, unchanged by this spec).

### Amount bands on the 526 call rows

341/526 are in the lowest band (`A`/`B` letter codes or "$1,001–$15,000"), 19 in
"$15,001–$50,000", 18 in "$500,001–$1,000,000", 34 in "$1,000,001–$5,000,000". The
premium is nowhere disclosed; only these bands exist.

## 1. Necessity & Deletions

The transform under requirement: which disclosed option rows enter the member score,
with which underlying, direction and outcome — and the measured real-world failures
that omitting or mis-doing it causes:

- **D1 (wrong sign).** 36 admitted purchase rows say `PUT` in the description with a
  resolved underlying ticker and are scored today as *bullish stock purchases*
  ("PUT (AMD) ADVANCED MICRO SEP 18 26 $170 (100 SHS)"; Khanna 30, Moore 2, Black 2,
  Lee 2). A put purchase is a bet on the underlying falling; scoring its underlying's
  90-day gain rewards the member for being wrong. This is not missing data, it is
  inverted evidence in the live score.
- **D2 (format apartheid).** 194 purchase rows of the structured House form
  (`raw_asset_class` "Stock Option", description "…Option Type: CallStrike
  price:$20.00Expires:11/15/2024") are excluded as `unsupported_asset` because the
  asset-class label matches the `stock option` token, while economically identical
  `[OP]`-marked rows (Gottheimer's MSFT, Langevin's GNRC) are admitted. Same event,
  opposite admission, decided by filing format. Tuberville's 2024–25 call streak is in
  the excluded set.
- **D3 (lost underlying).** 263 call rows have no ticker; ~70 carry the symbol in the
  text (`CALL/MSFT FLEX EURO PM 460 EXP 09/04/2026`). They are dropped as `no_ticker`
  although the underlying is stated.

The same directive deletes the following because they have no consumer or no honest
input:

- **Option-native payoff yardstick (premium-weighted option return): deleted.** The
  premium is a band (341/526 calls in the $1,001–$15,000 band; letter codes carry no
  dollar range at all), the contract count parses on 16% of enterable rows, and
  exercises/expirations are generally not disclosed, so the position's realized
  outcome is unobservable. A payoff computed on band midpoints would fabricate
  precision (cf. portfolio return: "band midpoints are off by up to 87%"). What
  remains measurable is stated in section 3.
- **Strike and contract-count parsing in the scoring path: deleted.** No consumer: the
  member score, entry reference and validity measurements use (person, ticker, date,
  y) only. Coverage measured and reported here; the parsing itself is not required.
- **Expiry-based horizon truncation: deleted.** Shortening the window to the option's
  life would mix 30-day and 90-day excess returns inside one sigma². Expiry is
  reported as a measurement (113 of 184 dated call rows expire before day 90), never
  as a gate.
- **Leverage/premium weighting of units: deleted.** Weighting one member's unit by
  notional requires the premium and the count; both are bands or absent.
- **Puts as negative signal: deleted.** The honest put proxy would be the *inverse*
  underlying return, a second yardstick; 406 measured put rows are excluded with a
  named reason instead (13 today; 36 of them are currently scored as stock — defect
  D1).
- **Index options as exposures: deleted** (10 rows, no share series). Excluded with a
  named reason, counted in the funnel.
- **Exercises as option rows: deleted.** `[ST]` rows describing exercises (7 measured)
  stay stock rows; changing them is a different link.
- **No new tables, columns or files.** The episode `option` flag and the funnel reason
  dict already exist.

## 2. Domain Model & Time Contract

Invariants of the domain (PTR disclosures of congressional option trades):

- Disclosed amounts are bands, never premiums. Any quantity derived from a band
  midpoint is an interval, not a measurement; it must not enter arithmetic that
  claims precision.
- Exercises, expirations and rolls are generally not separate disclosures, so an
  option position's exit is unobservable. The only dated, priced events are the
  disclosed entries.
- House filings mark instruments inline (`[OP]`, `[ST]`, `OT`/`CS`/`GS`/`HN`); the
  `[ST]` marker is authoritative: an `[ST]` row is a stock row even when its text
  mentions options.
- Time is an ingress parameter, never an ambient call. All maturity and activity
  rules are unchanged: an episode is matured at `t` when `disclosure_date < t` and
  Q1 exit `< t`; a purchase is active in `[disclosure_date, disclosure_date + 90d]`;
  `as_of` remains an explicit argument of `member-score`/`recommend`. This spec adds
  no clock call and no new scheduled job.
- Conservation: every purchase row in the scoring frame is either admitted (with
  option flag) or excluded with exactly one named reason. Reason counts must sum to
  the row count and be printed — no silent row loss.

## 3. Mathematical Model

The mapping stays `f: row -> (person, underlying ticker, transaction date, y, option
flag)` with the identical codomain as stock episodes:

- `y` = existing Q1: underlying adjusted-close excess return vs SPY, first session
  close on or after the transaction date to the last session close on or before
  transaction date + 90 days, from one certified price generation. One implementation
  (`excess_return.py`); this spec adds **zero new arithmetic** — no new float path, so
  no new NaN/Inf/denormal surface beyond the existing `ReturnStatus` handling.
- Direction consistency is the admission criterion: a call is a long claim on the
  underlying, so underlying Q1 is direction-consistent with the member's bet. A put is
  direction-inverted and is excluded. A short-sale-typed option is direction-unknown
  and is excluded. No guessed directions.
- The honest yardstick and what it cannot say. What **can** be concluded from a
  band-disclosed call purchase: that the member took leveraged long exposure to the
  underlying at a known date, so Q1 of the underlying measures the member's
  direction-and-timing informedness at entry. What **cannot** be concluded: the
  option trade's own return, the leverage multiple, or any premium-based magnitude.
  Failure modes of the chosen proxy, stated in advance:
  - F1: options expiring before day 90 are scored over a window longer than the
    member's actual exposure (measured: 113 of 184 dated call rows; 61%). Bias:
    proxy measures post-expiry drift the member did not trade.
  - F2: leverage is ignored, so a deeply-in-the-money 6-month call counts like an
    unlevered stock buy. Bias: dilutes option-informed members toward the average;
    direction-preserving, magnitude-understating.
  - F3: early sales/rolls/assignments are unobserved. Bias: unknown, unmeasurable
    from PTR; the proxy never claims to price them.

## 4. Functional Core & I/O Edge

Pure core (no I/O, no clock), all as data transforms over the existing frame:

1. `classify_option(instrument_type, raw_asset_class, asset_description,
   raw_asset_description) -> {call, put, short_sale_ambiguous, none}` — a total,
   exhaustive function (section 7). Extends today's `_option_context`; same inputs it
   already receives.
2. `extract_underlying_symbol(description) -> str | None` — the `CALL/{SYM}`,
   `PUT/{SYM}` and OCC-symbol extractions; its output feeds the existing
   `TickerResolver` at the transaction date and becomes `no_ticker` on failure, like
   any unresolved row.

Everything else stays at the edge where it already is: the shell
(`prepare_trades`, `build_episodes`, `price_episodes`) keeps doing I/O, resolution and
frame plumbing; `member_score.py` receives the same episode table shape and is not
modified. Determinism: the core is a pure function of the row text, so replay of the
same snapshot reproduces the same admission byte-for-byte.

## 5. Module Boundaries & Interface Surface

- One implementation of option classification, in `src/analyzer/trade_eligibility.py`
  (where eligibility lives today). No new module, no options package, no passthrough:
  the function replaces token checks that already exist there.
- One implementation of underlying extraction, same file, feeding the one existing
  resolver. No second resolver.
- `member_score.py`, `excess_return.py`, `member_score_eval.py`: **unchanged**. The
  episode boolean `option` and funnel reason strings are the only surface that grows
  (new reason values; POD strings in an existing dict).
- `recommend`/`member-score` CLIs: unchanged arguments, unchanged print contract; the
  funnel line and `put purchases excluded` line print the new counts automatically.
- No interface accepts or returns framework objects; additions are strings and
  booleans in existing columns.

## 6. Data Layout & Memory Geometry

Nothing new is stored. Rows remain column-major frames (SoA) processed in one pass;
the classification runs inside the existing per-row loop of `prepare_trades` — no
second pass over the frame, no new allocation pattern beyond the flag/reason lists it
already builds. Database: no schema change, no new table; the published-snapshot /
single-writer discipline is untouched. The regex cache stays a plain dict keyed by
text, as the resolver cache already does.

## 7. Algorithm & Control Flow

Classification grammar (order is normative; first match wins; every terminal state is
a named outcome, no catch-all):

1. `[ST]` present in the joined description → `none` (stock wins; exercises stay
   stock).
2. Guard tokens — `make whole`, `rev call`, `capital call`, `covered call`,
   `options fund`, `note/notes/bond/bonds/mtn/debenture`, `[CS]`, `[GS]`, `[HN]`,
   `partial call`, `exercis*` — suppress the *word-based* rule only (an explicit
   `[OP]`/instrument token still classifies; measured: bond-call false positives and
   covered-call funds exist in the corpus).
3. Marker/token rule: `[OP]` (without `[ST]`), or `[OT]` **plus** an option word
   (`[OT]` alone marks "other" — measured: "Oaktree Strategic Credit Fund Class S
   [OT]"), or normalized `instrument_type` in {call, put, option, calls, call option,
   put option, call options, put options, call (option), put (option)}, or an OCC
   symbol `[A-Z]{1,5}\d{6}[CP]\d{1,8}(?:\.\d+)?` (strike ≥ 100000 means ×1/1000,
   `SPY160219P00180000` → 180.000).
4. Type resolution within a matched row, exhaustive:
   - `option type: short sale` → `short_sale_ambiguous` (8 measured rows; excluded,
     named reason).
   - `option type: put`, or instrument starts with `put`, or a put word without a
     call word → `put`.
   - `option type: call`, instrument starts with `call`, instrument `option`,
     `[OP]`/OCC marker, or a call word → `call`.
   - matched but none of the above → excluded as unclassifiable (named reason), never
     defaulted to call.

Underlying extraction (only for rows the resolver would otherwise reject as
`no_ticker`): `CALL/{SYM}` / `PUT/{SYM}` token, and OCC-symbol prefix; uppercase; must
pass the existing ticker validator and resolver at the transaction date. Index/aggregate
symbols {SPX, SPXW, XSP, ASP, KSP, SPXPM, DJIA, RUT, NANOS, VIX, GXSP} → excluded with
named reason before resolution.

Control flow inside `prepare_trades` keeps its single pass: rejection reason, option
flag, resolution, member identity — in that order, per row. All failures are explicit
named reasons; no silent fallback to "treat as stock".

## 8. Concurrency & Queue Architecture

None added. The transform is a pure batch function over a frame inside one process;
no thread boundaries, no queues, no shared mutable state. The vision lane's queue
discipline (AGENTS.md) is untouched: this spec adds no model call, no scheduled job,
no writer. Database remains one-writer/many-snapshot-readers as today.

## 9. Concrete Verification (evidence the implementation must produce)

Tests are written from this contract, not from the implementation. Required evidence:

- **T1 Truth table.** One test row per observed format family, each with its expected
  class: "Purchased 50 call options with a strike price of $20 …" → call;
  "…Common StockOption Type: PutStrike price:$45.00Expires:09/20/2024" (+`Stock
  Option` asset class) → put; "PUT (AMD) ADVANCED MICRO SEP 18 26 $170 (100 SHS)" →
  put; "CALL/MSFT FLEX EURO PM 460 EXP 09/04/2026" → call;
  "Microsoft Corporation - Common Stock (MSFT) [OP]" → call;
  "SPY Option [OT]" → call; "Oaktree Strategic Credit Fund Class S [OT]" → none;
  "…NOTE CALL MAKE WHOLE 5.62500% …[CS]" → none; "Exercised 500 call options …[ST]" →
  none; "JNL/FAMCO Flex Core Covered Call" → none; "TLT MAY 10 124.5 CALL" → call
  (ETF underlying); "Call (SPX) New S&P 500 JUN 21 24 $4700" → call, index-excluded;
  "Option Type: Short Sale…" → short_sale_ambiguous; "CALL SEP 23 CBT SOYBEANS" →
  guard/none-for-equity; empty/None description and empty frame → no crash, all
  excluded.
- **T2 Funnel conservation.** On the snapshot frame: reason counts sum to purchase
  rows; with R2's direction-first precedence `put_option` = 406 (measured grammar
  put-classified count on this snapshot; re-measure at implementation); the eligible
  frame contains zero put-classified rows; `option`-reason stays 0; the new reasons
  appear with their measured counts (short-sale 8, index 10).
- **T3 Sign fix.** The 36 put-as-stock rows of D1 are excluded; the 38,013-episode
  frame loses them; Khanna's episode set no longer contains them.
- **T4 Format parity.** The 194 D2 rows reclassify as calls (or index/named
  exclusions), none as `unsupported_asset`.
- **T5 No-regression replay.** On the same snapshot, every stock-only row keeps its
  current admission, flag, episode membership and Q1 bit-for-bit; a full
  `member-score --as-of` replay on the corrected frame differs from today's output
  **only** through option-row changes. Record both outputs as the evidence.
- **T6 Puts never score.** No put-classified row reaches `matured_units`, in any
  as-of.
- **T7 Determinism.** Same snapshot + same as-of → byte-identical table on repeated
  runs (core is pure; no clock).

## Pre-registered validity rule (executed; outcome: options did not change the verdict)

The persistence hypothesis is measured NOT CONFIRMED on the stock-only universe (two
independent specs agree; worklog `scoring_verdict_powered`, `persistence_v2`, 2026-11-08,
slope −0.137 pp per SD, SE 0.167, CI [−0.463, +0.190]; log/no-winsor form CI
[−0.889, +0.662]).

The rule below was registered before option-inclusive results existed and was executed
for the completed evaluation. Its outcome was that options did not change the verdict:
the persistence hypothesis remains NOT CONFIRMED, with a reported CI containing 0 and
MDE 0.382 (worklog `option_scoring_impl`).

1. The evaluation re-ran **both existing persistence forms (winsorised v1 and
   log/no-winsor v2) and the split-half check** on the option-inclusive universe at
   that run's `as_of`, with the existing estimators, monthly cross-sections,
   Newey-West lag 3 and CI construction. No new estimator, option-specific estimator,
   or threshold was introduced.
2. The registered reporting rule put the option-inclusive and stock-only slopes side
   by side on every evaluation run; the completed evaluation made that comparison.
   Validity measurements inform and never suppress: `recommend` prints its ranked list
   regardless of any of these numbers.
3. The fixed decision rule was: if the option-inclusive CI contains 0 in both forms,
   the persistence hypothesis stays not-confirmed on the enlarged universe and the
   result is recorded as "options did not change the verdict". If a CI excludes 0 in
   either direction, the universe change is what moved the measurement; identify which
   members' units drive it (prior expectation from the measured concentrations: Chu,
   Khanna, Tuberville, Langevin, Gottheimer, Pelosi) before any further spec change.
   Either outcome is reported, not acted on by suppression. The evaluation recorded
   "options did not change the verdict".
4. The pre-registered power note projected that the corrected universe would add
   ≤ ~90 episodes on a 38,013-episode frame and that the slope SE would move < ~0.5%.
   This was a pre-run estimate about a *universe* change, not a measured post-change
   count. The completed evaluation did not change the verdict on volume alone.

## Requirements

Each requirement: exact data transformation, inputs/outputs, and the real-world
failure it prevents. All are testable against a snapshot.

1. **R1 — One classification grammar.** Transform: `classify_option(instrument_type,
   raw_asset_class, asset_description, raw_asset_description) -> {call, put,
   short_sale_ambiguous, none}` per section 7, replacing the exact-match token sets
   (`_CALL_INSTRUMENTS` = {call, option} misses `call option`, `calls`, `call
   options`, `call (option)`, `put option`, `put (option)`) and the word-rule guard
   gap. In: the four POD text fields already on every row. Out: class enum per row.
   Prevents: the same disclosed event admitted or rejected depending on spelling; the
   measured 36-row wrong-signed population (D1) and 194-row excluded population (D2).
2. **R2 — Puts never enter the score, direction first.** Transform: in the
   classification order, a put-classified row is excluded with reason `put_option`
   *before* ticker and asset checks (the same precedence that lets call-classified
   rows override the unsupported-asset token in R3); only `[ST]` precedence (R7)
   outranks it. In: class `put`. Out: row absent from the eligible frame; measured
   `put_option` on this snapshot becomes 406 (13 today + 36 currently admitted as
   stock + 357 currently excluded under other reasons). Prevents: inverted evidence —
   members rewarded in the score for trades that bet against their own information;
   and direction hidden behind unrelated exclusion reasons in the funnel.
3. **R3 — Structured option rows admitted.** Transform: option classification (R1)
   runs *before* the unsupported-asset token rejection; a row classifying as call/put
   via `[OP]`, instrument token, or the `Stock Option`/`Option Type:` structured
   fields is not excluded for the `stock option` asset-class token; non-option
   bond/fund assets keep their `unsupported_asset` exclusion. In/out: same row frame,
   changed `_exclusion_reason`/`_is_option`. Prevents: format-based double standard
   (D2) — 194 measured disclosures missing from member histories (Tuberville's 2024–25
   calls among them).
4. **R4 — Ambiguous direction is excluded, never guessed.** Transform: rows whose
   option type field says `Short Sale` (8 measured) are excluded with named reason
   `option_short_sale_type`; a matched row with unresolvable type is excluded with
   `option_unclassifiable`. Prevents: option writing scored as a bullish purchase.
5. **R5 — Underlying symbol extraction.** Transform: for rows otherwise failing with
   `no_ticker`, extract `CALL/{SYM}` / `PUT/{SYM}` / OCC prefix from the description,
   uppercase, and feed the existing resolver at the transaction date; resolver failure
   keeps `no_ticker`. In: description string. Out: resolved ticker or the existing
   exclusion. Prevents: ~70 measured disclosures (Chu/Khanna FLEX rows) dropped for a
   ticker the filing text states.
6. **R6 — Index underlyings excluded by name.** Transform: option rows whose
   underlying ∈ {SPX, SPXW, XSP, ASP, KSP, SPXPM, DJIA, RUT, NANOS, VIX, GXSP} are
   excluded with `option_no_underlying_series` (10 measured today). Prevents:
   unpriceable rows entering as `missing_price` noise and mislabeled funnel counts.
7. **R7 — False-positive guards and `[ST]` precedence.** Transform: guard tokens
   (bond/muni/covered-call/capital-call/fund/exercise) suppress the word rule;
   `[ST]` always wins over `[OP]`/`[OT]`/words; `[OT]` requires an option word.
   Prevents: bond call-features and covered-call funds entering as equity options;
   exercises (7 measured `[ST]` rows) reclassified as option trades.
8. **R8 — Outcome identity.** Transform: none — admitted call episodes reuse the
   existing Q1 (`excess_return.py`), existing entry close, existing maturity. No new
   arithmetic. Prevents: a second return implementation (project rule: one per
   instrument) and yardstick drift between stock and option episodes.
9. **R9 — Episode, block and walk-forward identity.** Transform: none — option
   episodes flow through `build_episodes` (`option = all rows call`), `assign_blocks`
   (90-day blocks) and `matured_units` (disclosure < t, exit < t) unchanged; no
   expiry-based truncation. Prevents: two horizons inside one sigma²; any
   look-ahead; the brief's rule that time is an ingress parameter.
10. **R10 — No leverage or premium weighting.** Transform: units stay unweighted;
    strike/count/expiry/premium are never parsed in the scoring path (their measured
    coverage — 16–28% of enterable rows — and the band-only premium are reported
    here, not computed in code). Prevents: fabricated precision from band midpoints;
    speculative machinery with no honest input.
11. **R11 — Funnel conservation and reporting.** Transform: every purchase row gets
    exactly one named reason or admission; reason counts (including the three new
    names) are printed by `member-score`/`recommend` as today; `docs/core-algorithm.md`
    Observations are updated in the same change. Prevents: silent row loss;
    unmeasurable universe changes.
12. **R12 — Display contract unchanged.** Transform: none — `recommend` keeps edge
    ranking, `(call)` markers from the episode flag, the `below_entry` owner rule on
    the underlying's price, and the put-exclusion printout. Prevents: the owner's
    entry rule being applied to a price the member never paid (option premium).
13. **R13 — Pre-registered validity re-run (completed).** The evaluation executed
    section "Pre-registered validity rule": both persistence forms + split-half on the
    option-inclusive universe, with the registered decision rule. Outcome: options did
    not change the persistence verdict (NOT CONFIRMED; CI contains 0; MDE 0.382;
    worklog `option_scoring_impl`). Prevents: post-hoc universe shopping and goalpost
    moving after results exist.
14. **R14 — Replay determinism and no stock-row regression.** Transform: none —
    required evidence per T5/T7: stock-only admission/flags/episodes/Q1 identical
    bit-for-bit on the same snapshot; repeated runs byte-identical. Prevents: silent
    history rewrite of the canonical scoring frame.
15. **R15 — Tests from the contract.** Transform: the T1 truth table over the
    measured format families, T2 conservation, T3/T4 counts, T6 put-leak probe,
    boundary vectors (empty description, None instrument, `[ST]+[OP]`, lowercase
    `[op]`, empty frame) — written from this document before the implementation, in
    the existing test suite. Prevents: tests that encode today's bugs
    (`stock option` exclusion, exact-match instrument sets).
16. **R16 — Scope fence.** Transform: none — no change to the vision lane, refresh,
    cron, price certification or any scheduled job; no database write outside the
    existing pipeline; the live writer lock is not touched (all verification against
    published snapshots). Prevents: scope creep into the running transcription
    system.

## Explicitly unverifiable from this data (stated, not solved)

- Option-trade profitability, premium multiples, leverage-adjusted skill,
  position management after entry (section 3, F1–F3). The chosen proxy measures
  direction-and-timing informedness at entry on the underlying and claims nothing
  else.
- The brief's option-holder counts for Gottheimer/Langevin/Pelosi/Van Taylor
  (96/74/63/29) — not reproduced on this snapshot (section 0a).
- The exact post-change unit count and persistence slope are not reported in this
  specification. The completed R13 outcome is recorded above and in worklog
  `option_scoring_impl`.
