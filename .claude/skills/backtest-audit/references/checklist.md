# The twelve checks: what each tests and how its status is decided

`audit_backtest.py` decides each status from data where it can. Where it cannot (the code was not
read, the trial count is unknown), the check warns until the user or another skill supplies the
evidence through a flag. The verdict is "invalid" if any check fails, "valid with caveats" if any
warns, "valid as stated" otherwise.

All comparisons with the backtest's own output are made per bar, as a fraction of capital (or of
equity before the bar, under compounding), so a sizing difference does not look like a bug.

| # | Check | FAIL when | WARN when | PASS when |
|---|---|---|---|---|
| 1 | Timing | the backtest's gross PnL matches positions earning the return of the bar that produced their signal (relative RMS difference under 5% and under half that of next-bar fills) | it matches fills at the signal bar's close (zero latency); or no timing reproduces it; or no `--results`; or positions were given as held | it matches next-bar-open fills |
| 2 | Look-ahead | (never from data) | until `--lookahead-audited` | `--lookahead-audited` |
| 3 | Universe | symbols eligible at the start were delisted before the end and the positions file has no row for any of them | no universe file; symbols traded that the file does not list | universe given and consistent |
| 4 | Costs | the backtest has fills but charges no fee; its fees track abs(PnL) (correlation over 0.9 and above the correlation with traded notional); its net PnL equals the recomputed gross | no cost schedule given; its fees differ from the recomputed fees by more than 0.8x-1.25x | fees match |
| 5 | Funding (perps) | positions are held at settlement times but no funding series is given; the backtest books no funding; over 20% of the funding it books sits at settlements no position was held through (a position opened at the settlement instant); its funding has the wrong sign for shorts (over 80% of short settlements sign-flipped while longs match) or for every settlement; its net PnL matches the recomputation without funding | funding booked but not verifiable; over 20% of it booked between settlements (accrued per bar); magnitudes differ (mark vs close, interval); spot shorts without a borrow cost | settlements match within 2% (booked on the bar that ends at the settlement or, a bar late, on the one stamped at it), or every held settlement's rate is zero and none is booked |
| 6 | Liquidation | the bar's low (long) or high (short) crosses the liquidation price, or equity is used up; traded extremes unless `--mark-high-col/--mark-low-col` give the mark's | no `--capital`; inverse contracts | no crossing; reports max leverage and closest approach |
| 7 | Capacity | (never) | fills that are not whole lots; fills below the minimum notional; a fill above `--max-participation` of the previous bar's notional volume; no volume column | none of these |
| 8 | Accounting | (never) | total return differs from the recomputation by more than 1%; the gap is split into timing, costs and funding | totals reconcile |
| 9 | Metrics | `--user-sharpe` implies 252, 365, 360, 52 or 12 periods a year, or 252 or 360 days of intraday bars (252 x 288 on 5m), when the bars imply something else | it implies some other number | it implies the bars' periods per year (or nothing to compare) |
| 10 | Selection | (never) | trial count unknown, or more than one | `--trials 1` |
| 11 | Out of sample | (never) | no `--oos-start`; out-of-sample Sharpe below half the in-sample Sharpe, or of the other sign | out of sample holds up |
| 12 | Data | OHLC inconsistent (low above open or close, high below them, non-positive prices) | gaps in the bar series | clean |

Fill conventions the recomputation knows:

- `next-open` (default): the target decided at the end of bar t fills at the open of bar t+1.
- `same-close` (`--same-bar`): fills at the close of bar t, the instant the signal is known.
- `signal-open`: fills at the open of bar t, before the signal existed. This is the look-ahead
  bug; the audit computes it only to recognise a backtest that did it.

Funding: the position held in the bar whose end is the settlement time pays quantity x mark x
rate (positive rate: longs pay). A fill at that same instant happens after the settlement. A
settlement time inside a gap in the bars is an error, not a silent skip.
