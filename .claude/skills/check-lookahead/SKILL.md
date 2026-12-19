---
name: check-lookahead
description: >-
  Audit a trading signal function for look-ahead bias and warm-up sensitivity
  using overfit-audit. Use when the user asks to check for look-ahead leakage,
  future peeking, data leakage in indicators, or warm-up stability of a signal
  function.
---

# Check a Signal Function for Look-Ahead Bias

## 1. Install check

Import `overfit_audit.lookahead`. If the import fails, install the package first:

```bash
pip install overfit-audit
```

## 2. Inputs to ask for

Ask the user for:

- **Signal function `fn(data)`**: a deterministic callable that takes a chronologically ordered pandas DataFrame (oldest row first) and returns a Series or DataFrame with the same index, where row `i` is what the strategy knows after row `i`. All fitting, scaling, and preprocessing must happen inside `fn`.
- **Sample input data**: a chronological pandas DataFrame representative of the real inputs (or build a synthetic DataFrame with the same columns and dtypes if the user only provides code).
- **Optional**: explicit `cuts` or `n_cuts`, `starts` and `last` for warm-up, and tolerances `rtol` / `atol`.

## 3. Load and run

Run all three checks from `overfit_audit.lookahead`:

- `check_truncation(fn, data, cuts=None, n_cuts=40, seed=0, rtol=1e-9, atol=1e-12)`
- `check_future_perturbation(fn, data, cuts=None, n_cuts=20, seed=0, rtol=1e-9, atol=1e-12)`
- `check_warmup(fn, data, starts, last=1, rtol=1e-6, atol=1e-12)`

Each returns a `LookaheadReport` with `ok`, `n_compared`, `failures` (up to the first 100 `Failure(check, cut, row_label, column, full_value, other_value)` items), `raise_if_failed()`, and `to_dict()`.

## 4. How to read every number in plain words

- **`ok`**: `True` if every compared output value matched within `atol + rtol * abs(full)` (with NaN matching NaN); `False` if any mismatch occurred.
- **`n_compared`**: total number of individual signal values checked across all cuts/starts and columns.
- **`failures`**: first 100 mismatches showing which `check` failed, at which `cut` (or start), `row_label`, `column`, and the `full_value` vs `other_value`.
- **Truncation failure**: running on `data.iloc[:c]` changed outputs before row `c`—strong evidence of look-ahead leakage (e.g., `shift(-1)`, centred rolling windows, or full-sample scaling).
- **Future perturbation failure**: permuting and rescaling rows `>= c` changed outputs before row `c`—confirms the signal uses future rows.
- **Warm-up failure**: starting later (`data.iloc[s:]`) changed the last `last` outputs. This can happen in a causal recursive indicator (such as an EMA) and shows how much history is needed for stable values.

## 5. What never to claim

- Never claim a signal is guaranteed leak-free in all cases; these checks only cover the supplied data, sampled cuts/starts, and logic inside `fn`.
- Never treat a warm-up failure as automatic proof of look-ahead without checking whether the indicator is simply recursive and needs more history.

## Example

```python
import numpy as np
import pandas as pd
from overfit_audit.lookahead import (
    check_future_perturbation,
    check_truncation,
    check_warmup,
)

rng = np.random.default_rng(0)
prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, size=200))
data = pd.DataFrame({"close": prices})


def trailing_ma_signal(frame: pd.DataFrame) -> pd.Series:
    return frame["close"].rolling(10).mean()


trunc = check_truncation(trailing_ma_signal, data, n_cuts=20, seed=0)
pert = check_future_perturbation(trailing_ma_signal, data, n_cuts=10, seed=0)
warm = check_warmup(trailing_ma_signal, data, starts=[20, 50], last=5)

for name, res in [("truncation", trunc), ("perturbation", pert), ("warmup", warm)]:
    print(f"{name}: ok={res.ok}, n_compared={res.n_compared}, failures={len(res.failures)}")
```
