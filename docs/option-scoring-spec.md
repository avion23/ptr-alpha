# Option scoring

Chain link: filings -> rows -> ticker, member, price -> member score -> stock signal. Option rows enter the same member score and stock signal as stock rows; there is no second path. Code: `classify_option`, `prepare_trades` (`trade_eligibility.py`), `add_returns` and `stock_signal` (`member_score.py`). Baseline measurements below are from 2026-11-17 on snapshot `71ce7f8a` (sources `house_pdf`, `gemini_ocr`, `senate_efd`). Note: subsequent hardening changed bare `[OP]`/`option` rows without explicit call/put direction from defaulting to `call` to `OptionClass.UNCLASSIFIABLE` (excluded as `option_unclassifiable`).

## Measurements

Rows classified by `classify_option` (all 141,475 Congress rows), by class, type and source set:

| Class | Purchase (electronic / scanned) | Sale (electronic / scanned) | Exchange |
|---|---|---|---|
| call | 376 / 153 | 511 / 155 | 1 |
| put | 310 / 96 | 528 / 212 | 0 |
| exercise (text says "exercised") | 7 | not measured | |
| short-sale-typed | 8 / 0 | 68 / 0 | |
| unclassifiable | 0 / 2 | 7 / 11 | |

Members: Tuberville 512 rows, Chu 466 (+97 as "JUDY CHU"), Khanna 406, Trott 147, Gottheimer 127, Langevin 120, Loeffler 113, Fallon 92, Pelosi 60. Six members hold most put rows.

Terms in the text: canonical `strike_price` is non-null for 106 option rows and `expiry_date` for 138. A regex over the description recovers strike for 292 of 529 call purchases (55%) and 299 of 406 put purchases (74%), expiry for 277 and 302. Forms seen: Senate `Option Type: CallStrike price:$160.00Expires:06/21/2024`; House `Purchased 50 call options with a strike price of $150 and an expiration date of 1/16/26`; flex `CALL/TTE FLEX EURO PM @ 59 EXP 02/14/2025`; OCC `CAT150821C82.5`; scanned `GLD OCT 6 124 PUT` (no year). Ticker present for 263 of 529 call purchases and 196 of 406 put purchases; the rest name an index (SPX, S&P 500, ASP, KSP), a currency or commodity, or a company without a ticker.

Funnel for the 70,720 purchase rows (`member-score` header, `option purchase rows by class and outcome`): call 529 rows -> 374 admitted, 77 no_ticker, 34 index underlying, 28 rejected ticker origin, 10 malformed ticker; put 406 -> 242 admitted, 81 index, 67 no_ticker, 11 malformed, 5 rejected origin. Admitted rows give 448 option episodes (285 call, 163 put; 376 priced, 72 without a price series) among 38,295.

## Decisions

**Direction.** A call purchase is long the underlying (`side` +1). A put purchase is short it (`side` -1). The episode key includes `side`, so a put and stock bought the same day are two episodes; in a member-month the same ticker's long and short returns average, i.e. net exposure.

**Sales.** The PTR does not say whether a sale opens or closes. A call sale counts as a sale of the underlying (existing rule: counts against the stock only for an above-average seller). A put sale is excluded (`put_sale`, 740 rows): a written put is bullish and the close of a bought put is the end of a bearish bet, and the row cannot tell which. Sales never enter the member score.

**Exercise and expiry.** An exercise buys or sells the stock at the strike; the bet was made when the option was bought, so exercise rows are excluded (`option_exercise`, 7 purchase rows; they were admitted as call purchases at the exercise date before). Expiry is not disclosed and not modelled: a call that expires worthless shows only as a purchase.

**Return.** Delta-one: `q1 = side x (excess return of the underlying over its benchmark from the transaction date, 180 days)`. No premium, strike or expiry enters. This is an approximation that (a) ignores that an option that expires before the horizon ends is a different position, (b) ignores leverage. It was chosen over leverage by measurement (below). The entry close is the underlying's close at the transaction date.

**Stock signal.** A member counts once per stock: long if the net `side` of the active purchases is positive, put buyer if negative, nothing if they cancel. Edge = long buyers (m - mu) - put buyers (m - mu) - above-average sellers. A put is a deliberate bearish bet and is not clipped at zero. A stock with only put buyers or sellers is not listed by `recommend` (nothing to buy; the count is printed). `entry_ref` is the long buyers' mean entry close of the underlying; the `below_entry` rule (current close at or below the members' mean entry close) applies to the underlying's close at the transaction date for a call buyer. Put buyers have no entry.

**Exclusions named** (each option row has one outcome): `put_sale`, `option_exercise`, `option_short_sale_type` (typed as a short sale), `option_unclassifiable` (bare `[OP]`/`option` without explicit `call` or `put` direction, conflicting call and put markers, or unknown `Option Type`), `option_no_underlying_series` (index options: SPX, XSP and similar), then the ordinary ticker reasons (`no_ticker`, `malformed_ticker`, ...). `member-score` prints the option rows by class and outcome.

## Leverage: measured, not used in the score

Black-Scholes repricing (r 3%, no dividend, trailing 63-session realised volatility clipped to 15-150%, exit at the earlier of horizon end and expiry, intrinsic value at expiry, option return minus delta-elasticity x SPY return) for the 164 priced option episodes with strike and expiry (51 call, 113 put; the rest have no terms). Strikes are nominal and closes split-adjusted, so a few moneyness values are off.

- Standard deviation of the 180-day outcome: delta-one 16.8 pp (puts) and 24.3 pp (calls); leveraged 107 pp and 665 pp. Elasticity (delta x S / premium) averages 9 for calls, -7 for puts, up to 52 and -69. Median option return -4% (calls) and -29% (puts); mean +104% (calls), pulled by one +4,772%.
- Equal-weighted member-months: with leverage a handful of option traders would carry the cross-section; winsorising at 1/99 of all episodes cuts them, which then makes the leverage mostly a clip.
- Persistence (check 1, each member once, pp per SD; table in "Results") is not better with leverage and is worse when option episodes without terms are dropped. Where terms exist, the stock-only score predicts leveraged option outcomes with a negative slope (-21, SE 7.5) on 39 member-months of 7 members; delta-one gives +2.3, SE 12.7. The samples are too small to say more.

So leverage enters neither the score nor the signal; only the sign does.

## Results

See `docs/core-algorithm.md` ("Options") for the evaluation table. Option-only persistence (score fitted on stock history, outcome the member's option episodes, month fixed effects): 77 member-months of 14 members (electronic), slope +4.7, SE 8.2; 100 of 16 members with scanned rows, +6.2, SE 5.2. Not estimable at useful precision: options are 1.2% of episodes.

## Not done

- Expiry and exercise outcomes of the member's own option (needs the matching later row).
- Strike/expiry parsing is not in the product code: with delta-one nothing consumes them.
- Index options (SPX and similar, 115 rows) have no share series; SPY could stand in for them.
- Company-name-only option rows ("Microsoft Call Options") need the name resolver (ticker module).
