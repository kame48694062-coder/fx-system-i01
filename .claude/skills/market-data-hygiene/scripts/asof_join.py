#!/usr/bin/env python3
"""Point-in-time as-of join: attach to each left row the latest right row that was KNOWN by then.

Backward only. Each side is joined on the moment its values became known:
- a bar table (pass its --*-interval) is known at time + interval (bars are stamped by their open);
- an event table (trades, quotes, funding updates) is known at its receipt time if it has one
  (ts_recv / local_timestamp), else at its event time.

    python3 asof_join.py --left bars_5m.parquet --left-interval 5m \
        --right funding_1h.parquet --right-interval 1h --out bars_with_funding.parquet
    python3 asof_join.py --left bars_5m.parquet --left-interval 5m \
        --right funding_updates.parquet --latency 250ms --tolerance 8h --out joined.parquet

Library use: `from asof_join import asof_join, known_at`.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

import qsio

EVENT_TIME = ["ts_recv", "local_timestamp", "ts_event", "exchange_timestamp", "time", "ts"]


def known_at(df: pd.DataFrame, interval: str | None = None, time_col: str | None = None) -> pd.Series:
    """When each row became known. Bars: time + interval. Events: receipt time if present.

    A `time` column with no interval is refused unless named explicitly: in this repository `time`
    is a bar OPEN, and reading it as the moment the bar was known is the leak this module prevents.
    """
    if interval:
        c = time_col or ("time" if "time" in df.columns else "ts")
        if c not in df.columns:
            raise ValueError(f"no time column '{c}' (columns: {list(df.columns)[:12]}); pass time_col")
        return qsio.bar_close(qsio.to_utc(df[c], name=c), interval)  # 1mo: the next month's start
    c = time_col or next((x for x in EVENT_TIME if x in df.columns), None)
    if c is None:
        raise ValueError(f"no time column among {EVENT_TIME}; pass time_col")
    if c == "time" and time_col is None:
        raise ValueError("this table's time column is `time`, which is a bar OPEN: pass its interval "
                         "(known at time + interval), or time_col='time' (--*-time time) if it really "
                         "is the moment each row became known")
    return qsio.to_utc(df[c], name=c)  # numeric epochs by magnitude, not as nanoseconds


def _utc_index(s) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(qsio.to_utc(pd.Series(s).reset_index(drop=True))).as_unit("ns")


def asof_join(left: pd.DataFrame, right: pd.DataFrame, *, left_known: pd.Series, right_known: pd.Series,
              by: str | None = None, latency: str = "0s", tolerance: str | None = None,
              allow_exact_matches: bool = True, suffix: str = "_r") -> pd.DataFrame:
    """For each left row, the latest right row with right_known <= left_known - latency.

    Adds `right_known_at` and `asof_age` (left_known - right_known). Left row order is kept. Never
    looks forward, never 'nearest'. Rows with nothing known yet (or older than tolerance) get NaN.
    """
    lat = pd.Timedelta(latency)
    if by and (by not in left.columns or by not in right.columns):
        raise ValueError(f"--by '{by}' must be a column of both tables")
    for side, k in (("left", left_known), ("right", right_known)):
        if len(k) != len(left if side == "left" else right):
            raise ValueError(f"{side}_known has {len(k)} values for {len(left if side == 'left' else right)} rows")
        if pd.isna(pd.Series(k)).any():
            raise ValueError(f"{int(pd.isna(pd.Series(k)).sum())} {side} rows have no time; drop or fix "
                             "them before joining")
    L = left.drop(columns=["right_known_at", "asof_age"], errors="ignore").copy()
    L["_key"] = _utc_index(left_known) - lat  # an Index assigns by position, not by label
    L["_order"] = range(len(L))
    R = right.copy()
    R["right_known_at"] = _utc_index(right_known)
    R = R.rename(columns={c: f"{c}{suffix}" for c in R.columns
                          if c in L.columns and c not in (by, "right_known_at")})
    R["_key"] = R["right_known_at"]
    out = pd.merge_asof(L.sort_values("_key", kind="stable"), R.sort_values("_key", kind="stable"),
                        on="_key", by=by, direction="backward", allow_exact_matches=allow_exact_matches,
                        tolerance=pd.Timedelta(tolerance) if tolerance else None)
    out = out.sort_values("_order").drop(columns=["_order"])
    out["asof_age"] = out["_key"] + lat - out["right_known_at"]
    ok = out["right_known_at"].isna() | (out["right_known_at"] <= out["_key"])
    if not ok.all():  # cannot happen with direction="backward"; kept as a guard
        raise AssertionError("a right row known after its left row was attached")
    return out.drop(columns=["_key"]).reset_index(drop=True)


def _read(path: str) -> pd.DataFrame:
    try:
        return qsio.read_raw(path)  # times are parsed by known_at, per the side's own clock
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None


def main(argv=None) -> int:
    a = argparse.ArgumentParser(description="Point-in-time as-of join (backward only).")
    a.add_argument("--left", required=True, help="the table you make decisions on (e.g. 5m bars)")
    a.add_argument("--right", required=True, help="the table to attach (funding, OI, quotes, ...)")
    a.add_argument("--left-interval", help="left is bars of this interval (known at time + interval)")
    a.add_argument("--right-interval", help="right is bars of this interval")
    a.add_argument("--left-time", help="left time column (default: time for bars, else receipt/event time)")
    a.add_argument("--right-time", help="right time column (default: time for bars, else ts_recv, then ts_event)")
    a.add_argument("--by", help="join within groups, e.g. symbol")
    a.add_argument("--latency", default="0s", help="your delay between knowing and acting, e.g. 250ms")
    a.add_argument("--tolerance", help="drop matches older than this, e.g. 8h")
    a.add_argument("--no-exact", action="store_true", help="a right row known exactly at the left time does not count")
    a.add_argument("--out", required=True)
    x = a.parse_args(argv)
    left, right = _read(x.left), _read(x.right)
    try:
        lk = known_at(left, x.left_interval, x.left_time)
        rk = known_at(right, x.right_interval, x.right_time)
        out = asof_join(left, right, left_known=lk, right_known=rk, by=x.by, latency=x.latency,
                        tolerance=x.tolerance, allow_exact_matches=not x.no_exact)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    (out.to_parquet if x.out.endswith(".parquet") else out.to_csv)(x.out, index=False)
    matched = out["right_known_at"].notna()
    age = out.loc[matched, "asof_age"]
    print(f"Joined {len(out)} left rows: {int(matched.sum())} matched, {int((~matched).sum())} with nothing "
          f"known yet{' or older than ' + x.tolerance if x.tolerance else ''}.\n"
          f"Left known at {'time + ' + x.left_interval if x.left_interval else 'its event time'}; right known at "
          f"{'time + ' + x.right_interval if x.right_interval else 'its receipt/event time'}; latency {x.latency}.\n"
          f"Age of the attached value: median {age.median()}, max {age.max()}. No right row known after its "
          f"left row's decision time was attached (checked). Wrote {x.out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
