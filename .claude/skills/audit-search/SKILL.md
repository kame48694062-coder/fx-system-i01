---
name: audit-search
description: >-
  Audit a trading strategy parameter search or multiple-testing backtest for
  overfitting using overfit-audit. Use when the user asks to audit a backtest
  search, check whether a winning strategy is overfit, compute DSR, PBO,
  White's Reality Check, Hansen's SPA, or Romano-Wolf StepM on trial returns.
---

# Audit a Strategy Parameter Search

## 1. Install check

Import `overfit_audit`. If the import fails, install the package first:

```bash
pip install overfit-audit
```

## 2. Inputs to ask for

Ask the user for:

- **Trial returns**: a `T x N` table (CSV, Parquet, NumPy array, or pandas DataFrame) of per-period returns in chronological order (oldest first), with one column per strategy variant.
- **Total trials tried (`n_trials`)**: the true number of variants evaluated during the search, including any discarded variants whose return series were not saved. Always state this number explicitly in the report.
- **Optional**: the chosen column (`selected`, defaults to highest per-period Sharpe), a `benchmark` (scalar or length-`T` series, default `0.0`), `n_boot` (default `2000`), and `pbo_blocks` (even integer `>= 4`, default `16`).

## 3. Load and run

Load the returns into a chronological `T x N` pandas DataFrame or NumPy array with no NaN, infinite, or constant columns (do not silently drop or fill bad data; report validation errors to the user). Call:

`overfit_audit.audit(returns, selected=None, benchmark=0.0, n_trials=None, n_boot=2000, pbo_blocks=16, seed=0)`

Inspect `report.to_markdown()` (and `report.to_dict()` if you need structured values).

## 4. How to read every number in plain words

- **Per-period Sharpe**: mean divided by sample standard deviation (`ddof=1`) per period, never annualised.
- **PSR(0)**: probability that the selected trial's true Sharpe is above zero *if it had been the only trial tested*. High PSR(0) is common on pure noise after a search.
- **DSR (raw `n_trials`)**: **main figure**. Probability that the selected Sharpe beats the expected maximum of `n_trials` no-skill trials, accounting for skewness and Pearson kurtosis. Below `0.95` means the result is not distinguishable from selection luck at the 95% level.
- **DSR (effective `N`)**: secondary diagnostic only. The eigenvalue count is corrected for small-sample bias but is still noisy when `N` is not much smaller than `T`; never use it as the primary pass/fail gate.
- **PBO (CSCV)**: fraction of combinatorially symmetric splits where the in-sample winner ranks at or below the out-of-sample median. Values near or above `0.50` indicate in-sample selection did no better than chance out of sample. Also report `prob_oos_loss` when PBO is computed.
- **Reality Check & SPA p-values**: stationary-bootstrap tests of whether the best trial beats the benchmark after multiple testing and serial correlation. Hansen's `p_consistent` is bounded by `p_lower` and `p_upper` and is typically more powerful than White's Reality Check when poor variants are included.
- **StepM survivors**: trials that remain significant at familywise error rate `alpha = 0.05` under Romano-Wolf stepwise testing.

## 5. What never to claim

- Never call a strategy profitable, statistically significant, or "having an edge" when raw-`n_trials` DSR `< 0.95`, PBO is high (near or above `0.50`), or Reality Check / SPA do not reject.
- Never omit discarded trials from `n_trials` or present effective-`N` DSR as the main result.
- Passing these tests does not rule out look-ahead bias; suggest running `check-lookahead` on the signal code.

## Example

```python
import numpy as np
import pandas as pd
from overfit_audit import audit

rng = np.random.default_rng(0)
returns = pd.DataFrame(
    rng.normal(0.0, 0.01, size=(320, 20)),
    columns=[f"variant_{i}" for i in range(20)],
)

report = audit(returns, n_trials=50, n_boot=500, pbo_blocks=8, seed=0)
print(report.to_markdown())
```
