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

Terms in the text: canonical `strike_price` is non-null for 106 option rows and `expiry_date` for 138. Description regex recovers strike for 292 of 529 call purchases (55%) and 299 of 406 put purchases (74%), expiry for 277 and 302; ticker is present for 263 calls and 196 puts (others name indexes like SPX/S&P 500, commodities, or tickerless companies). Six members hold most put rows.

Funnel for the 70,720 purchase rows (`member-score` header, `option purchase rows by class and outcome`): call 529 rows -> 374 admitted, 77 no_ticker, 34 index underlying, 28 rejected ticker origin, 10 malformed ticker; put 406 -> 242 admitted, 81 index, 67 no_ticker, 11 malformed, 5 rejected origin. Admitted rows give 448 option episodes (285 call, 163 put; 376 priced, 72 without a price series) among 38,295 (`38,417` post-reconciliation on snapshot `71ce7f8a`, [`docs/core-algorithm.md#options`](core-algorithm.md#options)).

## Decisions

**Direction.** A call purchase is long the underlying (`side` +1). A put purchase is short it (`side` -1). The episode key includes `side`, so a put and stock bought the same day are two episodes; in a member-month the same ticker's long and short returns average, i.e. net exposure.

**Sales.** The PTR does not say whether a sale opens or closes. A call sale counts as a sale of the underlying (existing rule: counts against the stock only for an above-average seller). A put sale is excluded (`put_sale`, 740 rows): a written put is bullish and the close of a bought put is the end of a bearish bet, and the row cannot tell which. Sales never enter the member score.

**Exercise and expiry.** An exercise buys or sells the stock at the strike; the bet was made when the option was bought, so exercise rows are excluded (`option_exercise`, 7 purchase rows; they were admitted as call purchases at the exercise date before). Expiry is not disclosed and not modelled: a call that expires worthless shows only as a purchase.

**Return.** Delta-one: `q1 = side x (excess return of the underlying over its benchmark from the transaction date, 180 days)`. No premium, strike or expiry enters. This is an approximation that (a) ignores that an option that expires before the horizon ends is a different position, (b) ignores leverage. It was chosen over leverage by measurement (below). The entry close is the underlying's close at the transaction date.

**Stock signal.** A member counts once per stock: long/put purchases aggregate via `net_side` (long if positive, put buyer if negative, canceling if zero), while active sales run in a separate loop over active sell pairs. Edge = long buyers `(m - mu)` - put buyers `(m - mu)` - above-average sellers `max(m - mu, 0)`. Put buyers and stocks with only sellers/puts are omitted from `recommend`'s listed longs (hidden count is printed). `entry_ref` averages the mean entry close across members with positive-side (`s > 0`) episodes; put-only members have no entry.

**Exclusions named** (each option row has one outcome): `put_sale`, `option_exercise`, `option_short_sale_type`, `option_unclassifiable` (bare `[OP]`/`option` without call/put direction, conflicting markers, or unknown `Option Type`), `option_no_underlying_series` (index options: SPX, XSP, etc.), plus ordinary ticker reasons (`no_ticker`, `malformed_ticker`, ...). `member-score` prints `option purchase rows by class and outcome` (purchase exclusions), whereas `put_sale` exclusions appear in `recommend`'s `sale rows excluded:` summary.

## Leverage & Results

Black-Scholes repricing (`r = 3%`, no dividend, trailing 63-session realised vol clipped to `15–150%`, exit at earlier of horizon or expiry) across the `164` priced option episodes with terms (`51` call, `113` put) shows why leverage is excluded:

- Outcome SD explodes from `16.8 pp` (puts) / `24.3 pp` (calls) delta-one to `107 pp` / `665 pp` leveraged (elasticity averages `+9` / `-7`, up to `+52` / `-69`; call median `-4%`, mean `+104%` pulled by one `+4,772%`). Winsorising at `1/99` leaves leverage dominated by the clip.
- **Check 1 (each member once, pp per SD, electronic / all, snapshot `71ce7f8a`):** stock-only `+0.66 / +0.73` -> calls long, puts excluded `+0.73 / +0.83` -> signed delta-one `+0.78 / +0.89` (SE `0.54 / 0.45`; [`docs/core-algorithm.md#options`](core-algorithm.md#options)). Leverage degrades persistence, and where terms exist (`39` member-months, `7` members) the stock-only score predicts leveraged option returns negatively (`-21`, SE `7.5`) vs `+2.3` (SE `12.7`) delta-one.
- **Option-only persistence** (stock-fitted score predicting option outcomes, month FE): `77` member-months of `14` members electronic (`+4.7`, SE `8.2`; `78` after reconciliation in `core-algorithm.md#options`), `100` of `16` members with scanned rows (`+6.2`, SE `5.2`). Not estimable at useful precision: options are `1.2%` of episodes.

## Not done

- Expiry and exercise outcomes of the member's own option (needs the matching later row).
- Consuming parsed strike/expiry fields in scoring (House PDFs and OCR normalization already extract `strike_price`/`expiry_date`; Senate eFD sets `None`).
- Index options (SPX and similar, 115 rows) have no share series; SPY could stand in for them.
- Company-name-only option rows ("Microsoft Call Options") need the name resolver (ticker module).
