#!/usr/bin/env python3
"""Resample left-labelled bars to a coarser interval, the way the venue would have built them.

open = first, high = max, low = min, close = last; volume, notional and counts are summed; VWAP is
sum(notional) / sum(volume); snapshot columns (mark, index, funding, open interest) take the last
value. Output stays left-labelled (time = bucket open; known at time + new interval). Buckets
missing any source bar (or holding a bar with no price) are dropped and counted, never filled.
Weeks start Monday 00:00 UTC; `--to 1mo` is calendar months (UTC).

    python3 resample_bars.py --input bars_5m.parquet --from 5m --to 1h --out bars_1h.parquet
    python3 resample_bars.py --input dp_5m.parquet --from 5m --to 1h --last mark_price index_price --out dp_1h.parquet
    python3 resample_bars.py --source aperiodic --sample btc-5m --dataset ohlcv --from 5m --to 1h --out btc_1h.parquet
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

import qsio

SUM = {"volume", "notional", "volume_notional", "n_trades", "taker_buy_volume", "taker_sell_volume",
       "taker_buy_count", "taker_sell_count", "volume_delta", "volume_delta_notional"}
FIRST, MAX, MIN, LAST = {"open"}, {"high"}, {"low"}, {"close"}
SKIP = {"vwap", "known_at", "interval"}  # rebuilt, not aggregated
KEYS = {"venue", "symbol", "clock"}


def resample_bars(df: pd.DataFrame, src: str, dst: str, *, time_col: str = "time",
                  last: tuple[str, ...] = (), sums: tuple[str, ...] = (), means: tuple[str, ...] = (),
                  keep_partial: bool = False) -> tuple[pd.DataFrame, int]:
    """Return (resampled bars, number of incomplete buckets dropped)."""
    s = int(qsio.interval_timedelta(src).total_seconds())  # ValueError naming the valid intervals
    d = int(qsio.interval_timedelta(dst).total_seconds())
    if dst == "1mo":
        if 86400 % s:
            raise ValueError(f"--to 1mo needs a source interval that divides a day, not {src}")
    elif d <= s or d % s:
        raise ValueError(f"--to {dst} must be a whole multiple of --from {src}")
    if time_col not in df.columns:
        raise ValueError(f"no time column '{time_col}' (columns: {list(df.columns)[:12]}); pass --time-col")
    rules = {}
    for c in df.columns:
        if c == time_col or c in SKIP:
            continue
        if c in last or c in LAST:
            rules[c] = "last"
        elif c in sums or c in SUM:
            rules[c] = "sum"
        elif c in means:
            rules[c] = "mean"
        elif c in FIRST | MAX | MIN | KEYS:
            rules[c] = "first" if c in FIRST | KEYS else "max" if c in MAX else "min"
        else:
            raise ValueError(f"no rule for column '{c}': say how to aggregate it with --last (snapshots: "
                             f"mark, index, funding, open interest), --sum (flows, counts) or --mean")
    t = qsio.to_utc(df[time_col], time_col)  # epochs by magnitude; an empty time is an error
    dup = int(t.duplicated().sum())
    if dup:
        raise ValueError(f"{dup} duplicated '{time_col}' values: de-duplicate deliberately first "
                         "(check_data.py), or the bucket counts are wrong")
    if not t.is_monotonic_increasing:
        raise ValueError(f"'{time_col}' is not sorted ascending: sort the bars by time first, or "
                         "open/close within each bucket will be wrong")
    off = int((t != t.dt.floor(qsio.interval_timedelta(src))).sum())
    if off:
        raise ValueError(f"{off} timestamps are not on the {src} grid: check --from, or whether the "
                         "source is stamped at the close or with a clock offset")
    if dst == "1w":
        bucket = (t - pd.to_timedelta(t.dt.day_of_week, unit="D")).dt.floor("D")  # Monday 00:00 UTC
        expected = pd.Series(d // s, index=pd.DatetimeIndex(bucket.unique()))
    elif dst == "1mo":
        bucket = t.dt.tz_localize(None).dt.to_period("M").dt.start_time.dt.tz_localize("UTC")
        b = pd.DatetimeIndex(bucket.unique())
        expected = pd.Series(b.days_in_month * (86400 // s), index=b)
    else:
        bucket = t.dt.floor(qsio.interval_timedelta(dst))
        expected = pd.Series(d // s, index=pd.DatetimeIndex(bucket.unique()))
    g = df.assign(**{time_col: bucket}).groupby(time_col, sort=True)
    sum_cols = [c for c, r in rules.items() if r == "sum"]
    other = {c: r for c, r in rules.items() if r != "sum"}
    # sums use min_count=1: a bucket with no values sums to NaN, not to a fake 0
    parts = ([g.agg(other)] if other else []) + ([g[sum_cols].sum(min_count=1)] if sum_cols else [])
    out = pd.concat(parts, axis=1)[list(rules)] if parts else g.size().to_frame("n_rows").iloc[:, :0]
    # a source row counts only if it holds a price (a NaN placeholder row is a missing bar)
    px = [c for c in ("open", "high", "low", "close") if c in df.columns]
    present = df[px].notna().any(axis=1) if px else pd.Series(True, index=df.index)
    n = present.groupby(bucket).sum().reindex(out.index)
    full = n.to_numpy() == expected.reindex(out.index).to_numpy()
    dropped = int((~full).sum())
    if not keep_partial:
        out = out[full]
    if {"notional", "volume"} <= set(out.columns):
        out["vwap"] = out["notional"] / out["volume"]
    elif {"volume_notional", "volume"} <= set(out.columns):
        out["vwap"] = out["volume_notional"] / out["volume"]
    elif "vwap" in df.columns and "volume" in out.columns:  # no notional: volume-weight the vwaps
        out["vwap"] = (df["vwap"] * df["volume"]).groupby(bucket).sum(min_count=1).reindex(out.index) \
            / out["volume"]
    return out.reset_index(), dropped


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Resample left-labelled bars.")
    qsio.add_source_args(p, default_dataset="ohlcv")
    p.add_argument("--from", dest="src", required=True, help="source interval, e.g. 5m")
    p.add_argument("--to", dest="dst", required=True, help="target interval, e.g. 1h")
    p.add_argument("--last", nargs="*", default=[], help="snapshot columns: take the last value")
    p.add_argument("--sum", nargs="*", default=[], help="extra columns to sum")
    p.add_argument("--mean", nargs="*", default=[], help="columns to average")
    p.add_argument("--keep-partial", action="store_true", help="keep buckets missing source bars")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    df, prov = qsio.load_from_args(a)
    try:
        out, dropped = resample_bars(df, a.src, a.dst, time_col=a.time_col, last=tuple(a.last),
                                     sums=tuple(a.sum), means=tuple(a.mean), keep_partial=a.keep_partial)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    (out.to_parquet if a.out.endswith(".parquet") else out.to_csv)(a.out, index=False)
    print(f"Resampled {prov}: {len(df)} {a.src} bars to {len(out)} {a.dst} bars, left-labelled "
          f"(known at time + {a.dst}). {dropped} incomplete buckets "
          f"{'kept' if a.keep_partial else 'dropped'}. Wrote {a.out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
