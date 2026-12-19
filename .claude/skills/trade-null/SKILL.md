---
name: trade-null
description: >-
  Test whether a trading rule's entry timing beats random entries of the exact
  same trade shape (side, stop, target, holding limit, cost, and calendar
  window) using overfit_audit.nulls.random_trade_null. Use when the user asks
  to test a trade list against random entries, control for market drift in a
  long-only strategy, or run a same-shape random-trade null or entry
  randomisation test.
---

# Test a Trade List Against a Same-Shape Random-Trade Null

## 1. Install check

Import `overfit_audit.nulls`. If the import fails, install the package first by running `pip install overfit-audit`.

## 2. Inputs to ask for

Ask the user for:

- **Trade list (`trades`)**: a pandas DataFrame with one row per trade and columns:
  - `entry`: 0-based bar position, or a timestamp present in the price index when prices are pandas Series with a `DatetimeIndex`.
  - `side`: `1` / `"long"` or `-1` / `"short"`.
  - `stop`: stop distance as a positive fraction of the entry price (for example, `0.02` for 2%).
  - `target`: profit-target distance as a positive fraction of the entry price, or `NaN` for no target.
  - `max_bars`: positive integer holding limit (time exit after this many bars).
- **Price series (`high`, `low`, `close`)**: equal-length 1-D arrays or pandas Series sharing the same chronological index. Supply pandas Series with a `DatetimeIndex` when using `window="month"`.
- **Optional**: `window` (`"month"` for same calendar year-month, an integer `w` for fixed `w`-bar blocks, or `"all"`), `statistic` (`"mean_r"`, `"total_r"`, or `"sharpe_r"`), `n_sims` (default `1000`), `cost` (round-trip cost as a fraction of entry price, default `0.0`), and `seed`.

## 3. Load and run

Load the price series and trades without silently dropping or filling invalid rows. Prices must be finite, positive, and satisfy `low <= close <= high`; every trade must leave `max_bars` bars after entry and have at least one valid candidate bar in its window (report any `ValueError` to the user rather than patching data silently).

Call:

`overfit_audit.nulls.random_trade_null(trades, high, low, close, window="month", statistic="mean_r", n_sims=1000, cost=0.0, seed=None)`

Use `simulate_trades(trades, high, low, close, cost=0.0)` if you also need per-trade net R multiples, or `draw_entries(trades, index, window="month", n_sims=1000, seed=None)` to inspect simulated bar positions. Read the returned `TradeNull` fields directly or serialize them with `result.to_dict()` (which omits the raw `null_values` array).

## 4. How to read every number in plain words

- **`observed`**: the chosen statistic (`mean_r`, `total_r`, or `sharpe_r`) computed on the real trades through `simulate_trades` (`R_net = R - cost / stop`), ensuring the real trades and random histories use the exact same bar engine.
- **`null_mean` and `null_std`**: average and standard deviation of the statistic across `n_sims` random-entry histories of the exact same trade shapes in the same windows.
- **`null_q05`, `null_q50`, `null_q95`**: the 5th, 50th (median), and 95th percentiles of the null distribution. They show the range of outcomes produced purely by market drift, calendar timing, and trade geometry without entry skill.
- **`p_value`**: `(1 + #{null >= observed}) / (n_sims + 1)`, the one-sided randomisation p-value for matching or beating the observed result by chance. Small values (for example, `< 0.05`) mean few random-entry histories did as well as the real entries.
- **`share_better`**: `#{null > observed} / n_sims`, the exact fraction of simulated random-entry histories that strictly beat the real entries.
- **`n_trades` and `n_sims`**: always report both so the trade sample size and Monte Carlo precision are clear.

## 5. What never to claim

- Never claim a low `p_value` proves a real edge when the user tried multiple rules, indicators, or parameter settings: `random_trade_null` is still one hypothesis test for a single trade list, so it does not correct for multiple testing and must be combined with `audit-search` using the full `n_trials`.
- Never claim entry skill or an edge over market drift when `p_value` is not small or `observed` sits within the bulk of the null distribution (for example, near `null_q50` or below `null_q95`).
- Always state the bar-engine limits: exits fill at the exact stop or target level with no gap slippage (put slippage in `cost`), a bar touching both stop and target exits at the stop (`R = -1`, pessimistic), and independent random draws ignore overlapping positions and portfolio position limits.
- Passing `random_trade_null` does not rule out look-ahead bias in the entry signal; recommend running `check-lookahead` on the signal function.

## Example

```python
import numpy as np
import pandas as pd
from overfit_audit.nulls import random_trade_null

rng = np.random.default_rng(0)
dates = pd.date_range("2023-01-02", periods=260, freq="B")
log_returns = rng.normal(0.0005, 0.01, size=len(dates))
close = pd.Series(100.0 * np.exp(np.cumsum(log_returns)), index=dates)
spread = rng.uniform(0.002, 0.015, size=len(dates))
high = close * (1.0 + spread)
low = close * (1.0 - spread)

entry_positions = np.arange(5, 240, 10)
trades = pd.DataFrame(
    {
        "entry": dates[entry_positions],
        "side": ["long"] * len(entry_positions),
        "stop": 0.02,
        "target": 0.04,
        "max_bars": 5,
    }
)

result = random_trade_null(
    trades,
    high=high,
    low=low,
    close=close,
    window="month",
    statistic="mean_r",
    n_sims=500,
    cost=0.001,
    seed=0,
)
print(
    f"observed={result.observed:.3f}, "
    f"null_q05={result.null_q05:.3f}, "
    f"null_q50={result.null_q50:.3f}, "
    f"null_q95={result.null_q95:.3f}, "
    f"p_value={result.p_value:.3f}, "
    f"share_better={result.share_better:.3f}"
)
```
