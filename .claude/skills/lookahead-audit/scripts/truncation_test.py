#!/usr/bin/env python3
"""Truncation test: a feature computed on data cut at t must equal its full-sample value at t.

Runs your feature function on the full data, then on the data truncated at random cut points, and
compares every value at or before each cut. Any difference means the value at t used data from
after t. It names each leaking column, the first timestamp where it leaked, and the shape of the
leak (whole history changed: a full-sample statistic; only the last rows before the cut: a centred
window, a negative shift, a backward fill).

    python3 truncation_test.py --feature my_features.py:make_features --input bars.parquet
    python3 truncation_test.py --feature pkg.features:build --source aperiodic --sample btc-5m --dataset flow

The function takes the input DataFrame (sorted by time) and returns a DataFrame or Series with one
row per input row (same index). Every column is compared: numbers within --tol, anything else
(categories from pd.qcut, string signals, timestamps) by equality. A panel (several rows per time,
one per asset: pass --key asset) is cut only between timestamps, so a cross-sectional rank or
demeaning at one time is not mistaken for a leak. --polars hands the function a polars DataFrame.
Exit code 1 when any column leaks. Label functions leak by design; test features, not targets.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import qsio


def load_function(spec: str):
    """'path/to/file.py:func' or 'package.module:func'."""
    if ":" not in spec:
        raise SystemExit("--feature must look like my_features.py:make_features or pkg.mod:func")
    mod_name, func = spec.rsplit(":", 1)
    if mod_name.endswith(".py") or Path(mod_name).exists():
        path = Path(mod_name).resolve()
        if not path.exists():
            raise SystemExit(f"{path} does not exist")
        sys.path.insert(0, str(path.parent))
        s = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_name)
    if not hasattr(mod, func):
        raise SystemExit(f"{mod_name} has no function '{func}'")
    return getattr(mod, func)


def _as_frame(out, index, times=None) -> pd.DataFrame:
    if not isinstance(out, (pd.DataFrame, pd.Series)) and hasattr(out, "to_pandas"):  # polars
        out = (out.to_frame() if hasattr(out, "to_frame") and not hasattr(out, "columns") else out).to_pandas()
        if len(out) == len(index):
            out.index = index  # polars has no index: rows come back in input order
    if isinstance(out, pd.Series):
        out = out.to_frame(out.name if out.name is not None else "feature")
    if not isinstance(out, pd.DataFrame):
        raise SystemExit("the feature function must return a pandas DataFrame or Series")
    if times is not None and len(out) == len(index) and not out.index.equals(index) \
            and out.index.equals(pd.Index(times)):
        out = out.set_axis(index)  # the function did set_index("time"): same rows, same order
    if len(out) != len(index) or not out.index.equals(index):
        raise SystemExit(f"the feature function returned {len(out)} rows for {len(index)} input rows; "
                         "return one row per input row with the input's index (do not dropna inside)")
    num = out.select_dtypes(include=[np.number, "bool"]).columns
    # numbers as floats; categories, strings and timestamps as objects compared by equality
    # (they used to be dropped, so a leaking pd.qcut label passed as "no look-ahead found")
    return pd.DataFrame({c: (out[c].astype(float) if c in num else out[c].astype(object))
                         for c in out.columns}, index=out.index)


def _mismatch(a: np.ndarray, b: np.ndarray, tol: float) -> np.ndarray:
    if a.dtype == object or b.dtype == object:
        na, nb = pd.isna(a), pd.isna(b)
        with np.errstate(invalid="ignore"):
            ne = np.array([x != y for x, y in zip(a, b)], dtype=bool) if len(a) else np.zeros(0, bool)
        return ~(na & nb) & ((na ^ nb) | (~na & ~nb & ne))
    return ~np.isclose(a, b, rtol=tol, atol=tol, equal_nan=True)


def _wrap_polars(func):
    """Hand the function a polars DataFrame built from the (pandas) input."""
    try:
        import polars as pl
    except ImportError:
        raise SystemExit("--polars needs the polars package (pip install polars)") from None
    return lambda df: func(pl.from_pandas(df.reset_index(drop=True)))


def truncation_test(func, df: pd.DataFrame, *, time_col: str = "time", cuts: int = 20,
                    min_history: int | None = None, tol: float = 1e-12, seed: int = 0,
                    polars: bool = False) -> dict:
    if polars:
        func = _wrap_polars(func)
    df = df.reset_index(drop=True)
    n = len(df)
    times = df[time_col] if time_col in df.columns else None
    if times is not None and not pd.Index(times).is_monotonic_increasing:
        raise SystemExit(f"'{time_col}' is not sorted ascending: sort the data by time first, or a cut at "
                         "row k is not a cut at a time")
    full = _as_frame(func(df.copy()), df.index, times)
    again = _as_frame(func(df.copy()), df.index, times)
    if not all((~_mismatch(full[c].to_numpy(), again[c].to_numpy(), tol)).all() for c in full.columns):
        raise SystemExit("the feature function is not deterministic (two runs on the same data differ); "
                         "fix its seed first")
    lo = min_history if min_history is not None else max(10, n // 5)
    if n - 2 <= lo:
        raise SystemExit(f"need more than {lo + 2} rows (have {n}); lower --min-history")
    # cut only after the last row of a timestamp: in a panel (one row per asset and time) a cut
    # inside a timestamp changes every cross-sectional feature of that time, which is not a leak
    cand = np.arange(lo, n - 1)
    if times is not None:
        tv = pd.Index(times)
        cand = cand[np.asarray(tv[cand] != tv[cand + 1])]
    if not len(cand):
        raise SystemExit(f"no cut point after row {lo}: need more timestamps; lower --min-history")
    rng = np.random.default_rng(seed)
    ks = np.unique(np.r_[rng.choice(cand, size=min(cuts, len(cand)), replace=False), cand[-1]])
    res = {c: {"cuts_failed": 0, "first_leak_row": None, "max_abs_diff": 0.0, "rows_back": [],
              "share_back": [], "missing_in_part": False} for c in full.columns}
    for k in ks:
        part = _as_frame(func(df.iloc[: k + 1].copy()), df.index[: k + 1],
                         None if times is None else times.iloc[: k + 1])
        for c in full.columns:
            if c not in part.columns:
                r = res[c]
                r["cuts_failed"] += 1
                r["first_leak_row"] = 0
                r["max_abs_diff"] = float("nan")
                r["rows_back"].append(int(k))
                r["share_back"].append(1.0)
                r["missing_in_part"] = True
                continue
            a, b = part[c].to_numpy(), full[c].to_numpy()[: k + 1]
            bad = np.flatnonzero(_mismatch(a, b, tol))
            if len(bad):
                r = res[c]
                r["cuts_failed"] += 1
                r["first_leak_row"] = int(bad[0]) if r["first_leak_row"] is None else min(r["first_leak_row"], int(bad[0]))
                if a.dtype == object or b.dtype == object:
                    r["max_abs_diff"] = float("nan")  # not a number: changed values, no size
                else:
                    d = np.abs(np.nan_to_num(a[bad], nan=0.0) - np.nan_to_num(b[bad], nan=0.0))
                    r["max_abs_diff"] = max(r["max_abs_diff"], float(d.max()))
                r["rows_back"].append(int(k - bad[0]))
                r["share_back"].append((k - bad[0]) / max(k, 1))
    times = df[time_col] if time_col in df.columns else pd.Series(df.index)
    out = {"rows": n, "cuts": [int(k) for k in ks], "columns": {}}
    for c, r in res.items():
        leak = r["cuts_failed"] > 0
        if not leak:
            shape = "clean"
        elif r["missing_in_part"]:
            shape = "column disappears when future rows are cut (e.g. get_dummies or pivot on future categories)"
        elif np.median(r["share_back"]) > 0.5:
            shape = "the whole history changes: a full-sample statistic (mean/std, scaler, quantile bins, max)"
        else:
            m = max(r["rows_back"]) + 1
            shape = (f"only the last {'row' if m == 1 else f'{m} rows'} before the cut changes: a centred "
                     "window or filter, a negative shift, a backward fill or an interpolation")
        out["columns"][c] = {"leaks": leak, "cuts_failed": r["cuts_failed"], "of_cuts": len(ks),
                             "first_leak_time": None if not leak else str(times.iloc[r["first_leak_row"]]),
                             "max_abs_diff": None if r["max_abs_diff"] != r["max_abs_diff"] else r["max_abs_diff"],
                             "shape": shape}
    return out


def report(res: dict) -> str:
    lines = ["| column | result | cuts failed | first leaking time | max abs diff | what it looks like |",
             "|---|---|---|---|---|---|"]
    for c, r in res["columns"].items():
        diff = "not numeric" if r["max_abs_diff"] is None else f"{r['max_abs_diff']:.3g}"
        lines.append(f"| {c} | {'LEAK' if r['leaks'] else 'ok'} | {r['cuts_failed']}/{r['of_cuts']} | "
                     f"{r['first_leak_time'] or '-'} | {diff} | {r['shape']} |")
    leaks = [c for c, r in res["columns"].items() if r["leaks"]]
    lines.append("")
    lines.append(f"{len(leaks)} of {len(res['columns'])} columns leak: {leaks}" if leaks else
                 f"No column changed when the data was cut at {len(res['cuts'])} points: no look-ahead found "
                 "by truncation (a pass does not clear joins or execution timing; see SKILL.md).")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Truncation test for look-ahead in feature functions.")
    qsio.add_source_args(p)
    p.add_argument("--feature", required=True, help="file.py:function or package.module:function")
    p.add_argument("--cuts", type=int, default=20, help="random cut points (default 20)")
    p.add_argument("--min-history", type=int, help="earliest cut row (default: a fifth of the rows)")
    p.add_argument("--tol", type=float, default=1e-12, help="relative tolerance (default 1e-12)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--key", action="append", default=[],
                   help="for a panel: the column that with time names a row, e.g. --key asset "
                        "(repeat for several); the file may then hold one row per time and key")
    p.add_argument("--polars", action="store_true", help="pass the function a polars DataFrame")
    p.add_argument("--json", help="write the result as JSON here")
    a = p.parse_args(argv)
    if a.key and a.source == "file" and a.input:
        try:
            df = qsio.load_table(a.input, time_col=a.time_col, keys=tuple(a.key))
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"error: {exc}") from None
        if a.time_col in df.columns:  # time-major, each key's rows in their own order
            df = df.sort_values(a.time_col, kind="stable").reset_index(drop=True)
        prov = f"your file {a.input} (panel by {', '.join(a.key)})"
    else:
        try:
            df, prov = qsio.load_from_args(a)
        except SystemExit as exc:
            if "duplicated" in str(exc) and not a.key:
                raise SystemExit(f"{exc}\nA panel (one row per time and asset)? Pass --key asset.") from None
            raise
    func = load_function(a.feature)
    res = truncation_test(func, df, time_col=a.time_col, cuts=a.cuts, min_history=a.min_history,
                          tol=a.tol, seed=a.seed, polars=a.polars)
    print(f"## Truncation test: {a.feature} on {prov}\n\n{report(res)}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2))
    return 1 if any(r["leaks"] for r in res["columns"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())
