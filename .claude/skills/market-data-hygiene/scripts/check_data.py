#!/usr/bin/env python3
"""Check a market-data file before any analysis. Prints a pass / warn / fail table; flags, never fixes.

    python3 check_data.py --input bars.parquet --kind bars --interval 5m
    python3 check_data.py --input funding.parquet --kind funding --interval 1h
    python3 check_data.py --input trades.parquet --kind trades --venue okx-perps
    python3 check_data.py --source aperiodic --sample nvda-1h --dataset funding --kind funding --interval 1h

Kinds: bars (time = bar open), funding (a rate per bar or per update), trades, quotes.
Exit code 1 when any check fails, so it can gate a pipeline. --json writes the full result.

The file is read as it is (qsio.read_raw), not through qsio.load_table, because load_table refuses
an unsorted or duplicated time column, and reporting those is this script's job.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import qsio

TIME_CANDIDATES = {"bars": ["time", "ts"], "funding": ["time", "ts_event", "exchange_timestamp", "ts"],
                   "trades": ["ts_event", "exchange_timestamp", "time"],
                   "quotes": ["ts_event", "exchange_timestamp", "time"]}
RECV_CANDIDATES = ["ts_recv", "local_timestamp"]
ALIASES = {"size": ["size", "amount"], "trade_id": ["trade_id", "id"], "bid_px": ["bid_px", "bid_price"],
           "ask_px": ["ask_px", "ask_price"], "bid_sz": ["bid_sz", "bid_amount"], "ask_sz": ["ask_sz", "ask_amount"]}
REQUIRED = {"bars": [], "funding": ["funding_rate"], "trades": ["price", "size", "side"],
            "quotes": ["bid_px", "ask_px", "bid_sz", "ask_sz"]}


class Report:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, check, status, count, detail):
        self.rows.append({"check": check, "status": status, "count": int(count), "detail": detail})

    def markdown(self) -> str:
        out = ["| check | status | count | detail |", "|---|---|---|---|"]
        out += [f"| {r['check']} | {r['status'].upper()} | {r['count']} | {r['detail']} |" for r in self.rows]
        return "\n".join(out)

    @property
    def failed(self) -> bool:
        return any(r["status"] == "fail" for r in self.rows)


def col(df, name):
    for c in ALIASES.get(name, [name]):
        if c in df.columns:
            return c
    return None


def detect_kind(df) -> str:
    if col(df, "bid_px") and col(df, "ask_px"):
        return "quotes"
    if "funding_rate" in df.columns and "open" not in df.columns:
        return "funding"
    if col(df, "size") and "side" in df.columns and "price" in df.columns:
        return "trades"
    return "bars"


def parse_time(s: pd.Series):
    """Return (UTC series, status, detail)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        tz = s.dt.tz
        if tz is None:
            return s.dt.tz_localize("UTC"), "warn", "timezone-naive; read as UTC. Store timestamps tz-aware"
        if str(tz) != "UTC":
            return s.dt.tz_convert("UTC"), "warn", f"timezone {tz}; converted to UTC"
        return s, "pass", "tz-aware UTC"
    first = str(s.dropna().iloc[0]) if s.notna().any() else ""
    if (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)) or \
            re.fullmatch(r"\s*-?\d+(\.\d*)?\s*", first):
        # epochs (pd.to_datetime alone reads every number as ns: 2025 lands in 1970) or YYYYMMDD
        # integers; mixed units, zero placeholders and numbers too small to be times are refused
        try:
            t = qsio.to_utc(s, str(s.name))
        except ValueError as exc:
            return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, UTC]"), "fail", str(exc)
        how = t.attrs.get("parsed_as", "?")
        what = "calendar integers" if how.startswith("%") else "epoch numbers"
        return t, "warn", f"{what}, read as {how}; check the unit"
    t = pd.to_datetime(s, utc=True, errors="coerce", format="mixed")
    bad = int(t.isna().sum() - s.isna().sum())
    if bad:
        eg = str(s[t.isna() & s.notna()].iloc[0])
        return t, "fail", f"{bad} values do not parse as times (e.g. {eg!r})"
    if not re.search(r"(Z|[+-]\d\d:?\d\d)$", first):
        return t, "warn", f"strings without a UTC offset (e.g. {first!r}); read as UTC"
    return t, "pass", "UTC strings"


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True."""
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(int))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(starts, ends - starts))


def spikes(price: pd.Series, z: float = 8.0, window: int = 101) -> np.ndarray:
    """Bad prints: a jump that reverts on the next print, both far outside the local scale (QA only:
    a centred window is fine here because nothing is predicted from it)."""
    p = price.astype(float)
    r = np.log(p.where(p > 0)).diff()
    med = r.rolling(window, center=True, min_periods=20).median()
    mad = (r - med).abs().rolling(window, center=True, min_periods=20).median() * 1.4826
    zz = ((r - med) / mad.replace(0, np.nan)).to_numpy()
    nxt = np.roll(zz, -1)
    nxt[-1] = np.nan
    return np.flatnonzero((np.abs(zz) > z) & (np.abs(nxt) > z) & (np.sign(zz) != np.sign(nxt)))


def check(df: pd.DataFrame, *, kind: str = "auto", interval: str | None = None,
          time_col: str | None = None, venue: str | None = None, contract_value: float | None = None,
          updates_col: str | None = None, stale_bars: int = 12, reference: pd.DataFrame | None = None) -> Report:
    rep = Report()
    kind = detect_kind(df) if kind == "auto" else kind
    tcol = time_col if time_col in df.columns else next((c for c in TIME_CANDIDATES[kind] if c in df.columns), None)
    missing = [n for n in REQUIRED[kind] if col(df, n) is None]
    if kind == "bars" and tcol:
        missing += [c for c in ("open", "high", "low", "close") if c not in df.columns and "close" in df.columns]
    if len(df) == 0:
        rep.add("schema", "fail", 1, f"{kind}: the file has no rows")
        return rep
    if tcol is None or missing:
        rep.add("schema", "fail", len(missing) + (tcol is None),
                f"{kind}: missing {(['a time column'] if tcol is None else []) + missing}; rename to the "
                "canonical names (see SKILL.md) or pass --time-col")
        return rep
    else:
        rep.add("schema", "pass", 0, f"{kind}: time column '{tcol}', {len(df)} rows, {df.shape[1]} columns")

    t, st, detail = parse_time(df[tcol])
    rep.add("timezone", st, int(st != "pass"), detail)
    f32 = [c for c in df.columns if str(df[c].dtype) in ("float32", "Float32")]
    rep.add("float64", "warn" if f32 else "pass", len(f32),
            f"float32 columns {f32}: cast to float64 before sums and differences" if f32 else "all floats float64")

    if t.isna().all() and len(t):
        rep.add("sorted", "fail", len(t), f"cannot check sort order: '{tcol}' did not parse as times")
    else:
        back = int((t.diff() < pd.Timedelta(0)).sum())
        rep.add("sorted", "fail" if back else "pass", back,
                f"time goes backwards {back} times (first at row {int(np.argmax((t.diff() < pd.Timedelta(0)).to_numpy()))}); "
                "sort deliberately and find out why" if back else f"non-decreasing '{tcol}'")

    # duplicates: bars by time; trades by trade id, never by timestamp
    keys = [k for k in ("venue", "symbol") if k in df.columns]
    if kind == "bars" or (kind == "funding" and interval):
        d = int(pd.concat([df[keys], t.rename("_t")], axis=1).duplicated().sum())
        per = f" per {'/'.join(keys)}" if keys else ""
        rep.add("duplicates", "fail" if d else "pass", d,
                f"{d} repeated bar times{per}; decide which copy is right, do not keep the first blindly"
                if d else f"unique bar times{per}")
    elif kind == "trades":
        idc = col(df, "trade_id")
        if idc:
            d = int(df[keys + [idc]].duplicated().sum())  # ids are unique per venue and symbol
            same_ts = int(t.duplicated().sum())
            rep.add("duplicates", "fail" if d else "pass", d,
                    f"{d} repeated {idc}; {same_ts} trades share a timestamp with another (normal: "
                    "never dedupe on timestamp)")
        else:
            d = int(df.duplicated().sum())
            rep.add("duplicates", "warn", d, f"no trade id; {d} rows identical in every column (may be real)")
    else:
        d = int(df.duplicated().sum())
        rep.add("duplicates", "warn" if d else "pass", d, f"{d} rows identical in every column")

    if interval and kind in ("bars", "funding"):
        step = qsio.interval_timedelta(interval)
        tu = t.dropna().drop_duplicates().sort_values()
    if interval and kind in ("bars", "funding") and len(tu):  # no parseable time: nothing to grid
        off = int(((tu - tu.dt.floor("D")) % step != pd.Timedelta(0)).sum())
        expected = int((tu.iloc[-1] - tu.iloc[0]) / step) + 1
        if keys and df[keys].drop_duplicates().shape[0] > 1:
            rep.add("symbols", "warn", int(df[keys].drop_duplicates().shape[0]),
                    f"several {'/'.join(keys)} in one file: gaps and labels below are on the union of "
                    "their times; run the check on each one separately")
        # a step of 1.5 intervals or more is a gap (an off-grid stamp is the grid check's job, and
        # calendar months vary from 28 to 31 days around the 30.4-day '1mo')
        gaps = tu.diff()[tu.diff() >= 1.5 * step]
        miss = int(sum(round(g / step) - 1 for g in gaps))
        ex = ", ".join(f"{tu.loc[i] - g + step:%Y-%m-%d %H:%M} ({round(g / step) - 1} bars)"
                       for i, g in list(gaps.items())[:3])
        rep.add("gaps", "warn" if miss else "pass", miss,
                f"{miss} missing bars in {len(gaps)} gaps of {expected} expected on a 24/7 calendar"
                + (f"; first: {ex}" if miss else "") + ("; never forward-fill volume across them" if miss else ""))
        if off:
            rep.add("grid", "warn", off, f"{off} timestamps are not on the {interval} grid")
        # label: left-labelled days run 00:00 .. 24h - interval; right-labelled run interval .. 24:00
        first_off = tu.iloc[0] - tu.iloc[0].floor("D")
        last_off = tu.iloc[-1] - tu.iloc[-1].floor("D")
        if reference is not None:
            rep.add(*label_from_reference(df.assign(_t=t), reference, step))
        elif first_off == step and last_off == pd.Timedelta(0):
            rep.add("bar_label", "warn", 1, f"first bar at {tu.iloc[0]:%H:%M}, last at 00:00: looks RIGHT-labelled "
                    "(stamped at the close). Convert: time = time - interval")
        else:
            rep.add("bar_label", "pass", 0, f"consistent with left labels (time = bar open; known at time + {interval}). "
                    "Confirm on one bar against the venue (--reference)")

    nan_cols = {c: int(n) for c, n in df.isna().sum().items() if n and c != tcol}
    rep.add("missing_values", "warn" if nan_cols else "pass", sum(nan_cols.values()),
            f"NaN by column: {nan_cols}" if nan_cols else "no NaN")

    if kind == "bars" and "volume" in df.columns:
        z = (df["volume"] == 0).to_numpy()
        rr = runs(z)
        rep.add("zero_volume", "warn" if z.any() else "pass", int(z.sum()),
                f"{int(z.sum())} bars with volume 0 in {len(rr)} runs (longest {max((n for _, n in rr), default=0)}): "
                "no trades, or a capture gap? Check against the venue" if z.any() else "no zero-volume bars")
    if kind == "funding":
        fr = df["funding_rate"]
        upd = updates_col or next((c for c in df.columns if "update_frequency" in c or c in ("n_updates", "update_count")), None)
        zero = fr == 0
        if upd:
            none = (df[upd].fillna(0) == 0)
            n_unchanged = int((zero & none).sum())
            rep.add("zero_vs_missing", "warn" if n_unchanged else "pass", n_unchanged,
                    f"funding_rate is 0 in {zero.mean():.0%} of rows and '{upd}' shows no update in {none.mean():.0%}; "
                    f"{n_unchanged} rows are 0 with no update: the rate did not change in those bars, which is "
                    "not missing data. Confirm the zeros against the venue's settled history before computing "
                    "carry; never drop them or fill them")
        else:
            rep.add("zero_vs_missing", "warn" if zero.any() else "pass", int(zero.sum()),
                    f"funding_rate is 0 in {zero.mean():.0%} of rows and there is no update-count column: "
                    "zero and missing cannot be told apart; say so")

    if kind == "bars" and {"open", "high", "low", "close"} <= set(df.columns):
        o, h, l, c = (df[k] for k in ("open", "high", "low", "close"))
        bad = int(((l > np.minimum(o, c)) | (h < np.maximum(o, c)) | (l > h)
                   | (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)).sum())
        rep.add("ohlc", "fail" if bad else "pass", bad,
                f"{bad} bars with non-positive prices or inconsistent OHLC (low > min(o,c) or high < max(o,c))"
                if bad else "OHLC consistent")

    px = df["close"] if "close" in df.columns else df["price"] if "price" in df.columns else \
        (df[col(df, "bid_px")] + df[col(df, "ask_px")]) / 2 if kind == "quotes" else None
    if px is not None and len(px) > 50:
        if kind == "bars":
            rr = [r for r in runs((px.diff() == 0).to_numpy()) if r[1] + 1 >= stale_bars]
            n = sum(r[1] + 1 for r in rr)
            rep.add("stale", "warn" if rr else "pass", n,
                    f"{len(rr)} runs of {stale_bars}+ identical closes ({n} bars): frozen feed or a closed market?"
                    if rr else f"no runs of {stale_bars}+ identical closes")
        sp = spikes(px)
        rep.add("bad_prints", "warn" if len(sp) else "pass", len(sp),
                f"{len(sp)} prints that jump and revert next print (rows {list(sp[:5])})" if len(sp) else "no spike-and-revert prints")

    if kind == "quotes":
        bpx, apx = df[col(df, "bid_px")], df[col(df, "ask_px")]
        bad_px = int(((bpx <= 0) | (apx <= 0)).sum())
        if bad_px:
            rep.add("quote_prices", "fail", bad_px, f"{bad_px} quotes with bid_px <= 0 or ask_px <= 0")
        crossed = int((bpx >= apx).sum())
        rep.add("crossed", "warn" if crossed else "pass", crossed, f"{crossed} quotes with bid >= ask")

    if kind in ("trades", "quotes"):
        v = venue or (df["venue"].iloc[0] if "venue" in df.columns else None)
        sz = col(df, "size") if kind == "trades" else col(df, "bid_sz")
        converted = any(c.endswith("_contracts") for c in df.columns)
        if v and "okx" in str(v).lower() and not converted:
            hint = f" (x{contract_value} given)" if contract_value else " (BTC-USDT-SWAP: 0.01 BTC)"
            rep.add("units", "warn", 1, f"OKX sizes in '{sz}' are contracts: multiply by the contract value{hint} "
                    "before comparing with other venues")
        else:
            rep.add("units", "pass" if v else "warn", int(not v),
                    f"venue {v}: sizes taken as base units" if v else "venue unknown: pass --venue so units can be checked")
        if kind == "quotes":
            asz = col(df, "ask_sz")
            neg = int(((df[sz] <= 0) | (df[asz] <= 0)).sum()) if asz else int((df[sz] <= 0).sum())
        else:
            neg = int((df[sz] <= 0).sum())
        if neg:
            rep.add("sizes", "fail", neg, f"{neg} rows with size <= 0")

    if kind == "trades":
        side = df["side"].astype(str).str.lower()
        unknown, invalid = int((side == "unknown").sum()), int((~side.isin(["buy", "sell", "unknown"])).sum())
        rep.add("side", "fail" if invalid else "warn" if unknown else "pass", invalid or unknown,
                f"{invalid} side values not in buy/sell/unknown" if invalid else
                f"{unknown} trades with side 'unknown': keep them in volume, leave them out of buy/sell imbalance, say how many"
                if unknown else "taker side buy/sell on every trade")

    rc = next((c for c in RECV_CANDIDATES if c in df.columns), None)
    if kind in ("trades", "quotes"):
        if rc and rc != tcol:
            rt, rst, rdet = parse_time(df[rc])
            lat = (rt - t).dt.total_seconds() * 1000
            if rst == "fail" or lat.isna().all():
                rep.add("clocks", "fail", 1, f"receipt time '{rc}' did not parse cleanly ({rdet})")
            else:
                neg = int((lat < 0).sum())
                rep.add("clocks", "warn" if neg else "pass", neg,
                        f"receipt minus exchange time: median {lat.median():.1f} ms, p99 {lat.quantile(.99):.1f} ms; "
                        f"{neg} rows received before they happened (clock skew)")
        else:
            rep.add("clocks", "warn", 1, f"one clock only ('{tcol}'): say whether it is exchange or receipt time; "
                    "no latency-sensitive conclusions")
    return rep


def label_from_reference(df, ref, step):
    """Compare closes with a reference whose `time` is known to be the bar OPEN (e.g. Binance kline open_time)."""
    if not {"time", "close"} <= set(ref.columns) or "close" not in df.columns:
        return "bar_label", "warn", 1, "the reference needs `time` (bar OPEN) and `close`, and the file a `close`"
    r = ref.copy()
    r["time"] = parse_time(r["time"])[0]
    a = df[["_t", "close"]].rename(columns={"_t": "time"})
    same = a.merge(r[["time", "close"]], on="time", suffixes=("", "_ref"))
    shifted = a.assign(time=a["time"] - step).merge(r[["time", "close"]], on="time", suffixes=("", "_ref"))
    # equal up to float32 rounding (a float32 close of 96000.1 reads back as 96000.1015625)
    eq = lambda m: np.isclose(m.close.astype(float), m.close_ref.astype(float), rtol=2e-7, atol=0)  # noqa: E731
    s1 = eq(same).mean() if len(same) else 0.0
    s2 = eq(shifted).mean() if len(shifted) else 0.0
    if s1 > 0.95:
        return "bar_label", "pass", 0, f"LEFT-labelled: closes match the reference at the same time on {s1:.0%} of {len(same)} bars"
    if s2 > 0.95:
        return "bar_label", "fail", 1, (f"RIGHT-labelled: closes match the reference one interval earlier on {s2:.0%}; "
                                        "set time = time - interval before joining")
    return "bar_label", "warn", 1, f"no label fits the reference (same {s1:.0%}, shifted {s2:.0%})"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Check a market-data file before analysis.")
    qsio.add_source_args(p)
    p.add_argument("--kind", default="auto", choices=["auto", "bars", "funding", "trades", "quotes"])
    p.add_argument("--interval", help="bar interval (bars, funding bars), e.g. 5m; enables gap and label checks")
    p.add_argument("--venue", help="e.g. okx-perps (for the units check)")
    p.add_argument("--contract-value", type=float, help="base units per contract, if known")
    p.add_argument("--updates-col", help="column counting updates per bar (zero vs missing)")
    p.add_argument("--stale-bars", type=int, default=12)
    p.add_argument("--reference", help="CSV/Parquet with time (bar OPEN) and close for a few bars from the venue")
    p.add_argument("--json", help="write the result as JSON here")
    a = p.parse_args(argv)
    if a.source == "aperiodic":
        df, prov = qsio.load_from_args(a)
        interval = a.interval or qsio.FREE_SAMPLES[a.sample]["interval"]
    else:
        if not a.input:
            raise SystemExit("pass --input your_file.parquet (or --source aperiodic --sample ...)")
        path = Path(a.input)
        try:
            df = qsio.read_raw(path)  # as it is: unsorted or duplicated rows are reported, not refused
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"error: {exc}") from None
        prov, interval = f"your file {path}", a.interval
    ref = None
    if a.reference:
        try:
            ref = qsio.read_raw(a.reference)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"error: {exc}") from None
    rep = check(df, kind=a.kind, interval=interval, time_col=a.time_col, venue=a.venue,
                contract_value=a.contract_value, updates_col=a.updates_col, stale_bars=a.stale_bars,
                reference=ref)
    n = {s: sum(r["status"] == s for r in rep.rows) for s in ("pass", "warn", "fail")}
    print(f"## Data check: {prov}\n\n{rep.markdown()}\n\n{n['pass']} pass, {n['warn']} warn, {n['fail']} fail."
          + (" Fix the FAIL rows before any analysis." if rep.failed else ""))
    if a.json:
        Path(a.json).write_text(json.dumps({"source": prov, "checks": rep.rows}, indent=2, default=str))
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
