#!/usr/bin/env python3
"""Recompute a backtest's PnL from its target positions, independently of the code that made it.

    positions -> fills -> fees, half spread, slippage -> funding at each settlement -> PnL

Conventions (say them in the report):
- Bars are left-labelled: `time` is the bar's open; the bar is known at time + interval.
- `position[t]` is the TARGET decided with data up to the end of bar t (before any shift).
- Default execution `next-open`: the target decided at the end of bar t fills at the open of
  bar t+1. `--same-bar` fills it at the close of bar t (zero latency; only on request).
  `signal-open` (fills at the open of bar t, before the signal existed) is the look-ahead bug;
  it exists only so the audit can recognise a backtest that did it.
- Costs are charged on traded notional at each fill: fee + half spread + slippage, in bp.
  A per-bar spread column is read from the last completed bar before the fill.
- Funding (perps): at each settlement time s the position held in the bar that ends at s pays
  qty * mark(s) * rate(s); positive rate means longs pay shorts. Fills at the same instant
  come after the settlement. A bar holding several settlements pays each at its own mark.
- Compound sizing on an account whose equity is used up opens nothing.
- Linear contracts: PnL in quote currency. `--inverse`: qty in contracts of `--contract-value`
  quote units, PnL, fees and funding in the base coin.

Example:
    python recompute_pnl.py --input bars.parquet --positions pos.csv --pos-col target \
        --interval 5m --sizing fixed-notional --capital 100000 --fee-bps 5 \
        --spread-col spread_bps --funding settled.csv --json out.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import qsio

EXECUTIONS = ("next-open", "same-close", "signal-open")
SIZINGS = ("units", "fixed-notional", "compound")


# ----------------------------------------------------------------------------- funding helpers
def settlements_from_bars(funding_bars: pd.DataFrame, interval: str, every_hours: int = 8,
                          rate_col: str = "funding_rate", time_col: str = "time",
                          mark: pd.Series | None = None) -> pd.DataFrame:
    """Settled funding rebuilt from a bar series of running estimates.

    The settled rate is the value in the bar that ENDS at the settlement time (bar labelled
    settle - interval), not the bar labelled at it. Settlements every `every_hours` from 00:00 UTC.
    `mark`, if given, is a series aligned with `funding_bars` (end-of-bar snapshot).
    """
    t = pd.to_datetime(funding_bars[time_col], utc=True)
    end = qsio.bar_close(t, interval)  # a 1mo bar ends at the next month's start
    on = (end.dt.minute == 0) & (end.dt.second == 0) & (end.dt.hour % every_hours == 0)
    out = pd.DataFrame({"settle_ts": end[on].reset_index(drop=True),
                        "rate": funding_bars.loc[on, rate_col].astype(float).to_numpy()})
    if mark is not None:
        out["mark"] = np.asarray(mark, float)[on.to_numpy()]
    out["settle_ts"] = pd.to_datetime(out["settle_ts"], utc=True)
    return out.reset_index(drop=True)


def _match_settlements(known_at: pd.Series, funding: pd.DataFrame, interval: str):
    """Index of the bar that holds the position at each settlement: time < s <= known_at.

    Found by search, not by rounding to the bar grid, so weekly bars (whose grid is not the
    epoch's) and bars with several settlements each are matched too; -1 marks a gap.
    """
    s = pd.to_datetime(funding["settle_ts"], utc=True).dt.round("1s")
    ka = pd.to_datetime(known_at, utc=True)
    # each bar's open; a month is not a fixed step
    opens = (ka - pd.DateOffset(months=1) if interval == "1mo"
             else ka - pd.Timedelta(qsio.interval_timedelta(interval)))
    first, last = opens.iloc[0], ka.iloc[-1]
    inside = (s > first) & (s <= last)
    ka_ns = ka.to_numpy(dtype="datetime64[ns]")
    s_ns = s[inside].to_numpy(dtype="datetime64[ns]")
    pos = np.searchsorted(ka_ns, s_ns, side="left")           # first bar ending at or after s
    pos = np.minimum(pos, len(ka_ns) - 1)
    starts = opens.to_numpy(dtype="datetime64[ns]")[pos]
    pos = np.where(starts < s_ns, pos, -1)                    # s must fall inside that bar
    return inside, pos


# ----------------------------------------------------------------------------- the ledger
def ledger(bars: pd.DataFrame, target, *, interval: str, execution: str = "next-open",
           sizing: str = "units", capital: float | None = None, fee_bps: float = 0.0,
           half_spread_bps=0.0, slippage_bps: float = 0.0, funding: pd.DataFrame | None = None,
           inverse: bool = False, contract_value: float = 1.0, time_col: str = "time",
           positions_are: str = "targets") -> pd.DataFrame:
    """One row per bar: position held in the bar, the fill at its start, costs, funding, PnL.

    target: array-like aligned with `bars`, the position decided at the end of each bar
    (units or contracts for sizing="units"; a weight of capital otherwise). NaN means flat.
    positions_are: "targets" (decided at bar end, shifted into the next bar) or "held" (already
    the position held inside each bar, including bar 0).
    half_spread_bps: a number, or an array aligned with bars (read from the bar before a fill).
    """
    if execution not in EXECUTIONS:
        raise ValueError(f"execution must be one of {EXECUTIONS}")
    if sizing not in SIZINGS:
        raise ValueError(f"sizing must be one of {SIZINGS}")
    if positions_are not in ("targets", "held"):
        raise ValueError("positions_are must be 'targets' or 'held'")
    if sizing != "units" and not capital:
        raise ValueError(f"sizing '{sizing}' needs --capital (the account size the weights refer to)")
    for col in ("open", "high", "low", "close"):
        if col not in bars.columns:
            raise ValueError(f"bars need a '{col}' column (have {list(bars.columns)})")
    n = len(bars)
    if n == 0:
        raise ValueError("no bars to recompute (empty input after filtering)")
    o = bars["open"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    bad = ~np.isfinite(o) | ~np.isfinite(c) | (o <= 0) | (c <= 0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} bar(s) have missing or non-positive open/close (first at row "
                         f"{int(np.argmax(bad))}); fix the data before recomputing")
    tgt = np.nan_to_num(np.asarray(target, float), nan=0.0)
    if len(tgt) != n:
        raise ValueError(f"target has {len(tgt)} rows, bars have {n}; align them on time first")
    hs = np.broadcast_to(np.asarray(half_spread_bps, float), (n,)).copy()
    hs = np.nan_to_num(hs, nan=0.0)
    hs_prev = np.concatenate([[hs[0]], hs[:-1]])  # spread of the last completed bar before a fill

    # effective target at the START of each bar, and the price it fills at
    eff = np.zeros(n)
    fill_px = o.copy()
    if positions_are == "held" or execution == "signal-open":
        eff[:] = tgt
        if positions_are == "held" and execution == "same-close":
            fill_px[1:] = c[:-1]
    else:
        eff[1:] = tgt[:-1]
        if execution == "same-close":
            fill_px[1:] = c[:-1]

    t = pd.to_datetime(bars[time_col], utc=True).reset_index(drop=True)
    known_at = qsio.bar_close(t, interval)
    fund_rate = np.zeros(n)
    fund_lin = np.zeros(n)   # sum of mark x rate over the bar's settlements (linear)
    fund_inv = np.zeros(n)   # sum of rate / mark (inverse)
    is_settle = np.zeros(n, bool)
    n_settle = 0
    if funding is not None and len(funding):
        inside, pos = _match_settlements(known_at, funding, interval)
        if (pos < 0).any():
            missing = int((pos < 0).sum())
            raise ValueError(f"{missing} funding settlement(s) fall in a gap in the bars; fill the gap "
                             "or drop those settlements deliberately")
        rates = funding.loc[inside, "rate"].to_numpy(float)
        if not np.isfinite(rates).all():
            raise ValueError(f"{int((~np.isfinite(rates)).sum())} funding settlement(s) have no rate; "
                             "a settled rate is never missing, so find it or drop the row deliberately")
        mark = c[pos].copy()                                  # the close of that bar is the price at s
        if "mark" in funding.columns:
            m = funding.loc[inside, "mark"].to_numpy(float)
            mark = np.where(np.isfinite(m) & (m > 0), m, mark)
        np.add.at(fund_rate, pos, rates)
        np.add.at(fund_lin, pos, mark * rates)
        np.add.at(fund_inv, pos, rates / mark)
        is_settle[pos] = True
        n_settle = int(inside.sum())

    cv = float(contract_value)

    def value_change(q, p0, p1):
        return q * cv * (1.0 / p0 - 1.0 / p1) if inverse else q * (p1 - p0)

    def notional(q, p):
        return abs(q) * cv / p if inverse else abs(q) * p

    rows = np.zeros((n, 9))
    q_prev, w_prev, equity = 0.0, 0.0, float(capital or 0.0)
    for k in range(n):
        F = fill_px[k]
        gap = value_change(q_prev, c[k - 1], F) if k > 0 else 0.0
        if sizing == "units":
            q = eff[k]
        elif sizing == "compound" and equity + gap <= 0.0:
            q = 0.0  # account exhausted: close out rather than keep holding on negative equity
        elif eff[k] != w_prev or (k == 0 and eff[k] != 0):
            # compounding on an account that is gone opens nothing (not a reversed position)
            base = capital if sizing == "fixed-notional" else max(equity + gap, 0.0)
            q = eff[k] * base * F / cv if inverse else eff[k] * base / F
        else:
            q = q_prev
        traded = notional(q - q_prev, F) if q != q_prev else 0.0
        fee = traded * fee_bps / 1e4
        spr = traded * hs_prev[k] / 1e4
        slip = traded * slippage_bps / 1e4
        gross = gap + value_change(q, F, c[k])
        fund = 0.0
        if is_settle[k] and q != 0.0:
            fund = -(q * cv * fund_inv[k] if inverse else q * fund_lin[k])
        net = gross - fee - spr - slip + fund
        equity += net
        rows[k] = (q, q - q_prev, F, traded, gross, fee, spr, slip, fund)
        q_prev, w_prev = q, eff[k]
    out = pd.DataFrame(rows, columns=["position", "fill_qty", "fill_price", "traded_notional",
                                      "gross_pnl", "fee", "spread_cost", "slippage_cost", "funding"])
    out.insert(0, "time", t)
    out["net_pnl"] = out["gross_pnl"] - out["fee"] - out["spread_cost"] - out["slippage_cost"] + out["funding"]
    out["settlement"] = is_settle
    out["funding_rate"] = fund_rate
    out.attrs.update(dict(execution=execution, sizing=sizing, capital=capital, interval=interval,
                          inverse=inverse, contract_value=cv, n_settlements=n_settle, fee_bps=fee_bps,
                          slippage_bps=slippage_bps))
    return out


def returns(led: pd.DataFrame, col: str = "net_pnl", capital: float | None = None) -> pd.Series:
    """Per-bar returns: PnL over capital (units, fixed notional) or over equity (compound).

    Under compounding every column is divided by the NET equity before the bar, the capital that
    sized the position. Dividing gross PnL by a gross-only equity path shrinks the late returns
    as costs eat the account and moves the gross Sharpe (demo: -1.97 instead of -2.63).
    Bars after the account is gone (equity <= 0) have no return (NaN)."""
    cap = capital or led.attrs.get("capital") or _peak_notional(led)
    if led.attrs.get("sizing") == "compound":
        eq = cap + led["net_pnl"].cumsum()
        prev = eq.shift(1).fillna(cap)
        return led[col] / prev.where(prev > 0)
    return led[col] / cap


def _peak_notional(led: pd.DataFrame) -> float:
    q, px = led["position"].abs(), led["fill_price"]
    cv = led.attrs.get("contract_value", 1.0)
    pk = float((q * cv / px).max() if led.attrs.get("inverse") else (q * px).max())
    return pk if pk > 0 else 1.0


def sharpe(r: pd.Series, interval: str) -> float:
    r = r.dropna()
    sd = float(r.std(ddof=1)) if len(r) > 1 else float("nan")
    return float(r.mean() / sd * math.sqrt(qsio.periods_per_year(interval))) if sd > 0 else float("nan")


def summarize(led: pd.DataFrame, capital: float | None = None) -> dict:
    iv = led.attrs["interval"]
    cap = capital or led.attrs.get("capital") or _peak_notional(led)
    tot = {k: float(led[k].sum()) for k in ("gross_pnl", "fee", "spread_cost", "slippage_cost",
                                            "funding", "net_pnl", "traded_notional")}
    r_net, r_gross = returns(led, "net_pnl", cap), returns(led, "gross_pnl", cap)
    eq = cap + led["net_pnl"].cumsum()
    peak = np.maximum.accumulate(np.concatenate([[cap], eq.to_numpy(float)]))[1:]  # from the start
    dd = float((eq.to_numpy(float) / peak - 1).min()) if len(eq) else 0.0
    turnover = tot["traded_notional"]
    # exact for units and fixed notional; under compounding only a first estimate, and from a
    # ledger with costs it is not one at all: main() and the audit take c* from cost_sensitivity
    be = (tot["gross_pnl"] + tot["funding"]) / turnover * 1e4 if turnover > 0 else float("nan")
    be_gross = tot["gross_pnl"] / turnover * 1e4 if turnover > 0 else float("nan")
    return dict(
        bars=int(len(led)), fills=int((led["fill_qty"] != 0).sum()),
        settlements=int(led.attrs.get("n_settlements", 0)),
        settlements_held=int((led["settlement"] & (led["position"] != 0)).sum()),
        capital=cap, capital_assumed=not (capital or led.attrs.get("capital")),
        execution=led.attrs["execution"], sizing=led.attrs["sizing"],
        periods_per_year=qsio.periods_per_year(iv),
        **{f"total_{k}": v for k, v in tot.items()},
        total_return_net=float(eq.iloc[-1] / cap - 1) if len(eq) else 0.0,
        sharpe_gross=sharpe(r_gross, iv), sharpe_net=sharpe(r_net, iv),
        max_drawdown_net=dd,
        breakeven_cost_bps_per_side=be, breakeven_cost_bps_per_side_before_funding=be_gross,
    )


# ----------------------------------------------------------------------------- shared CLI
def add_backtest_args(p: argparse.ArgumentParser) -> None:
    qsio.add_source_args(p, default_dataset="ohlcv")
    g = p.add_argument_group("backtest")
    g.add_argument("--interval", required=False, help="bar interval, e.g. 5m, 1h (needed)")
    g.add_argument("--positions", help="file with time + target position column "
                                       "(default: the column is in --input)")
    g.add_argument("--pos-col", default="position",
                   help="target position decided at the END of each bar (default: position)")
    g.add_argument("--positions-are", choices=["targets", "held"], default="targets",
                   help="'targets' (default): decided at the end of bar t. 'held': already the "
                        "position held during bar t (then timing cannot be checked from data)")
    g.add_argument("--sizing", choices=SIZINGS, default="units",
                   help="units (qty or contracts), fixed-notional (weight x capital), compound "
                        "(weight x current equity); weights are re-sized when the weight changes")
    g.add_argument("--capital", type=float, help="account size in quote currency (coin if --inverse)")
    g.add_argument("--fee-bps", type=float, default=0.0, help="fee per fill on traded notional, bp")
    g.add_argument("--half-spread-bps", type=float, default=0.0, help="constant half spread, bp")
    g.add_argument("--spread-col", help="per-bar FULL spread in bp (half is charged per fill)")
    g.add_argument("--slippage-bps", type=float, default=0.0, help="slippage per fill, bp")
    g.add_argument("--funding", help="settled funding file: settle_ts, rate [, mark]")
    g.add_argument("--funding-bars", help="bar file of running funding estimates (time, "
                                          "funding_rate); settled = the bar ending at settlement")
    g.add_argument("--settle-every", type=int, default=8,
                   help="hours between settlements for --funding-bars (default 8; check the venue)")
    g.add_argument("--same-bar", action="store_true",
                   help="fill at the signal bar's close (zero latency). Only if asked for")
    g.add_argument("--symbol", help="instrument to recompute when the files hold several symbols")
    g.add_argument("--symbol-col", default="symbol", help="symbol column (default: symbol)")
    g.add_argument("--inverse", action="store_true", help="inverse (coin-margined) contract")
    g.add_argument("--contract-value", type=float, default=1.0, help="quote units per contract")


def _read_any(path: str) -> pd.DataFrame:
    if not Path(path).exists():
        raise SystemExit(f"{path} does not exist")
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def to_utc(x: pd.Series, what: str, name: str = "time") -> pd.Series:
    """qsio.to_utc (epoch s/ms/us/ns by magnitude, not all as ns), failing with the file's name."""
    try:
        return qsio.to_utc(x, name)
    except ValueError as exc:
        raise SystemExit(f"{what}: {exc}") from None


def _need(df: pd.DataFrame, cols, what: str, hint: str = "") -> None:
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise SystemExit(f"{what} has no column(s) {miss} (has {list(df.columns)}); "
                         + (hint or "rename them or pass the flag that names them"))


def _one_symbol(df: pd.DataFrame, args, what: str) -> pd.DataFrame:
    col = args.symbol_col
    if col not in df.columns or df[col].nunique() <= 1:
        return df
    if not args.symbol:
        raise SystemExit(f"{what} holds {df[col].nunique()} symbols; pass --symbol to recompute one "
                         "(the PnL recomputation is per instrument)")
    return df[df[col] == args.symbol].reset_index(drop=True)


def traded_symbols(args, held: bool = True) -> list[str]:
    """Symbols the backtest ever holds (for the survivorship check), from the raw positions file.
    held=False: every symbol the file has a row for, held or not (the universe it considered)."""
    if args.positions:
        pf = _read_any(args.positions)
        if args.symbol_col in pf.columns:
            rows = pf[args.pos_col].fillna(0) != 0 if held else slice(None)
            return sorted(pf.loc[rows, args.symbol_col].astype(str).unique())
    return [args.symbol] if args.symbol else []


def load_inputs(args) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame | None, np.ndarray, str]:
    """bars, target array, settled funding (or None), half-spread array, provenance."""
    if not args.interval:
        if args.source == "aperiodic":
            args.interval = qsio.FREE_SAMPLES[args.sample]["interval"]
        else:
            raise SystemExit("pass --interval (e.g. 5m); annualisation and funding depend on it")
    tc = args.time_col
    if args.source == "file" and args.input:
        raw = _one_symbol(_read_any(args.input), args, args.input)
        _need(raw, [tc, "open", "high", "low", "close"], args.input, "pass --time-col, or rename to "
              "time, open, high, low, close")
        bars = qsio._to_float64(raw.assign(**{tc: to_utc(raw[tc], args.input, tc)}))
        if not bars[tc].is_monotonic_increasing or bars[tc].duplicated().any():
            raise SystemExit(f"{args.input}: '{tc}' must be sorted and unique per symbol")
        prov = f"your file {args.input}" + (f", {args.symbol}" if args.symbol else "")
    else:
        bars, prov = qsio.load_from_args(args)
    bars = bars.rename(columns={tc: "time"}) if tc != "time" else bars
    px = bars[["open", "high", "low", "close"]].to_numpy(float)
    if (~np.isfinite(px)).any():
        bad = ~np.isfinite(px).all(axis=1)
        raise SystemExit(f"{int(bad.sum())} bar(s) have a missing open/high/low/close (first at "
                         f"{bars['time'].iloc[int(np.argmax(bad))]}); fill or drop them deliberately "
                         "(market-data-hygiene)")
    if args.positions:
        pos = _one_symbol(_read_any(args.positions), args, args.positions)
        _need(pos, [tc], args.positions, "pass --time-col")
        if args.pos_col not in pos.columns:
            raise SystemExit(f"{args.positions} has no column '{args.pos_col}'; pass --pos-col")
        pos[tc] = to_utc(pos[tc], args.positions, tc)
        pos = pos.rename(columns={tc: "time"}) if tc != "time" else pos
        if pos["time"].duplicated().any():
            raise SystemExit(f"{args.positions}: {int(pos['time'].duplicated().sum())} duplicated times; "
                             "one target per bar (pass --symbol if the file holds several)")
        unmatched = int((~pos["time"].isin(bars["time"])).sum())
        if unmatched == len(pos):
            raise SystemExit(f"{args.positions}: no time matches a bar's time; both must be the bar's "
                             "open in UTC (check --time-col, time zone and epoch units)")
        if unmatched:
            print(f"note: {unmatched} of {len(pos)} rows of {args.positions} match no bar and are "
                  "ignored; bars without a target are flat", file=sys.stderr)
        no_row = int((~bars["time"].isin(pos["time"])).sum())
        if no_row:  # a file of changes only would otherwise be read as flat between them
            print(f"note: {no_row} of {len(bars)} bars have no row in {args.positions} and are flat; "
                  "if the file lists only the bars where the target changes, forward-fill it onto "
                  "every bar first", file=sys.stderr)
        bars = bars.drop(columns=[args.pos_col], errors="ignore").merge(
            pos[["time", args.pos_col]], on="time", how="left")
    if args.pos_col not in bars.columns:
        raise SystemExit(f"no position column '{args.pos_col}'; pass --positions FILE or --pos-col")
    target = bars[args.pos_col].to_numpy(float)
    if args.spread_col:
        _need(bars, [args.spread_col], "the bars", "pass --spread-col with the bars' spread column (bp)")
        hs = bars[args.spread_col].to_numpy(float) / 2
        if np.isnan(hs).any():
            print(f"note: {int(np.isnan(hs).sum())} bars have no '{args.spread_col}'; no spread is "
                  "charged on fills after them", file=sys.stderr)
    else:
        hs = args.half_spread_bps
    funding = None
    if args.funding:
        funding = _one_symbol(_read_any(args.funding), args, args.funding)
        _need(funding, ["settle_ts", "rate"], args.funding,
              "the settled funding file needs settle_ts (UTC), rate [, mark]; rename its columns")
        funding["settle_ts"] = to_utc(funding["settle_ts"], args.funding, "settle_ts")
    elif args.funding_bars:
        fb = _one_symbol(_read_any(args.funding_bars), args, args.funding_bars)
        _need(fb, [tc, "funding_rate"], args.funding_bars,
              "the funding bars need the time column and funding_rate (the running estimate)")
        fb[tc] = to_utc(fb[tc], args.funding_bars, tc)
        fb = fb.rename(columns={tc: "time"}) if tc != "time" else fb
        funding = settlements_from_bars(fb, args.interval, args.settle_every)
    return bars.reset_index(drop=True), target, funding, hs, prov


def ledger_from_args(args, bars, target, funding, hs, execution=None) -> pd.DataFrame:
    ex = execution or ("same-close" if args.same_bar else "next-open")
    try:
        return ledger(bars, target, interval=args.interval, execution=ex, sizing=args.sizing,
                      capital=args.capital, fee_bps=args.fee_bps, half_spread_bps=hs,
                      slippage_bps=args.slippage_bps, funding=funding, inverse=args.inverse,
                      contract_value=args.contract_value,
                      positions_are=getattr(args, "positions_are", "targets"))
    except ValueError as exc:  # a message that says what to fix, not a traceback
        raise SystemExit(str(exc)) from None


def fmt(x, nd=2) -> str:
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "n/a"
    return f"{x:,.{nd}f}" if isinstance(x, float) else str(x)


def markdown(s: dict, prov: str) -> str:
    ccy = "coin" if s.get("inverse") else "quote"
    lines = [
        f"# PnL recomputation ({s['execution']} fills, {s['sizing']} sizing)", "",
        f"Data: {prov}. Bars left-labelled; targets decided at bar end.", "",
        f"| gross | fees | spread | slippage | funding | net ({ccy}) |", "|---|---|---|---|---|---|",
        f"| {fmt(s['total_gross_pnl'])} | {fmt(-s['total_fee'])} | {fmt(-s['total_spread_cost'])} | "
        f"{fmt(-s['total_slippage_cost'])} | {fmt(s['total_funding'])} | {fmt(s['total_net_pnl'])} |", "",
        f"- Fills: {s['fills']}; traded notional {fmt(s['total_traded_notional'])}; "
        f"settlements held: {s['settlements_held']} of {s['settlements']} in range",
        f"- Sharpe gross {fmt(s['sharpe_gross'])}, net {fmt(s['sharpe_net'])} "
        f"(annualised with {s['periods_per_year']:,.0f} bars a year, 365-day year)",
        f"- Break-even cost: {fmt(s['breakeven_cost_bps_per_side'])} bp per side of traded notional "
        + ("(where the compounded total return is zero)" if s["sizing"] == "compound" else
           "(gross PnL plus funding over turnover)")
        + f"; {fmt(2 * s['breakeven_cost_bps_per_side'])} bp a round trip",
        f"- Capital {fmt(s['capital'])}" + (" (assumed: peak notional; pass --capital)" if s["capital_assumed"] else ""),
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_backtest_args(p)
    p.add_argument("--json", help="write the summary as JSON here")
    p.add_argument("--ledger", help="write the per-bar ledger (CSV) here")
    args = p.parse_args(argv)
    bars, target, funding, hs, prov = load_inputs(args)
    led = ledger_from_args(args, bars, target, funding, hs)
    s = summarize(led, args.capital)
    s["inverse"] = args.inverse
    if args.sizing == "compound":  # sizes follow the equity: c* needs the ledger re-run at each cost
        import cost_sensitivity as cs
        _, info = cs.cost_curve(bars, target, interval=args.interval, costs_bps=[],
                                sizing=args.sizing, capital=args.capital, funding=funding,
                                execution=s["execution"], inverse=args.inverse,
                                contract_value=args.contract_value, positions_are=args.positions_are)
        for k in ("breakeven_cost_bps_per_side", "breakeven_cost_bps_per_side_before_funding"):
            s[k] = info[k]
    print(markdown(s, prov))
    if args.json:
        Path(args.json).write_text(json.dumps(s, indent=2, default=str))
    if args.ledger:
        led.to_csv(args.ledger, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
