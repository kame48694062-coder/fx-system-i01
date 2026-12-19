#!/usr/bin/env python3
"""Net PnL and Sharpe as a function of the all-in cost per side, and the break-even cost.

All-in cost = fee + half spread + slippage, in bp of traded notional, charged at every fill.
Break-even cost per side c* solves net(c*) = 0. For units and fixed-notional sizing net is
linear in c, so

    c* = (gross PnL + funding) / traded notional * 1e4   (bp per side; a round trip costs 2 c*)

exactly. Under compound sizing positions shrink as costs eat the equity, so the formula is only
a first estimate: the script re-runs the ledger at each cost of the curve, and finds c* as the
cost at which the compounded total return is zero (a secant search from the first estimate).

Example:
    python cost_sensitivity.py --input bars.parquet --pos-col target --interval 5m \
        --sizing fixed-notional --capital 1 --funding settled.csv --costs 0,1,2,5,10
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import recompute_pnl as rp


def _root(f, c0: float) -> float:
    """Root of f, which falls as the cost rises, starting from the first estimate c0 (bp)."""
    cache = {}

    def g(c):
        c = float(c)
        if c not in cache:
            cache[c] = float(f(c))
        return cache[c]
    x0, x1 = c0, c0 + max(0.01, 0.05 * abs(c0))
    for _ in range(20):                                       # secant: f is nearly linear in c
        f0, f1 = g(x0), g(x1)
        if f1 == 0.0:
            return x1
        if f1 == f0 or not (np.isfinite(f0) and np.isfinite(f1)):
            break
        x0, x1 = x1, x1 - f1 * (x1 - x0) / (f1 - f0)
        if abs(x1 - x0) < 1e-10 * max(1.0, abs(x1)):
            return x1
    a, b, d = c0, c0, max(0.1, abs(c0))                       # fall back: bracket, then bisect
    for _ in range(60):
        if g(a) > 0 > g(b):
            return brentq(g, a, b, xtol=1e-10)
        if g(a) <= 0:
            a -= d
        if g(b) >= 0:
            b += d
        d *= 2
    return float("nan")


def cost_curve(bars: pd.DataFrame, target, *, interval: str, costs_bps, sizing: str = "units",
               capital: float | None = None, funding: pd.DataFrame | None = None,
               execution: str = "next-open", inverse: bool = False,
               contract_value: float = 1.0, positions_are: str = "targets") -> tuple[pd.DataFrame, dict]:
    """One row per all-in cost per side: net PnL, net Sharpe, net total return; and c*."""
    common = dict(interval=interval, execution=execution, sizing=sizing, capital=capital,
                  inverse=inverse, contract_value=contract_value, positions_are=positions_are)
    base = rp.ledger(bars, target, funding=funding, **common)
    cap = capital or rp._peak_notional(base)
    gross, fund = float(base["gross_pnl"].sum()), float(base["funding"].sum())
    turnover = float(base["traded_notional"].sum())
    rows = []
    for c in costs_bps:
        if sizing == "compound":
            led = rp.ledger(bars, target, fee_bps=c, funding=funding, **common)
        else:
            led = base.copy()
            led["fee"] = led["traded_notional"] * c / 1e4
            led["net_pnl"] = led["gross_pnl"] - led["fee"] + led["funding"]
        r = rp.returns(led, "net_pnl", cap)
        rows.append(dict(cost_bps_per_side=float(c), net_pnl=float(led["net_pnl"].sum()),
                         total_return=float(led["net_pnl"].sum() / cap),
                         sharpe_net=rp.sharpe(r, interval)))
    be = (gross + fund) / turnover * 1e4 if turnover > 0 else float("nan")
    be_gross = gross / turnover * 1e4 if turnover > 0 else float("nan")
    method = "linear: (gross PnL + funding) / traded notional"
    if sizing == "compound" and turnover > 0:
        def total(c, f):
            return float(rp.ledger(bars, target, fee_bps=c, funding=f, **common)["net_pnl"].sum() / cap)
        be = _root(lambda c: total(c, funding), be)
        be_gross = _root(lambda c: total(c, None), be_gross) if funding is not None else be
        method = "compounded total return is zero at this cost (re-run ledger)"
    info = dict(gross_pnl=gross, funding=fund, traded_notional=turnover, capital=cap,
                breakeven_cost_bps_per_side=be, breakeven_cost_bps_per_side_before_funding=be_gross,
                breakeven_cost_bps_round_trip=2 * be if not math.isnan(be) else be,
                breakeven_method=method)
    return pd.DataFrame(rows), info


def markdown(curve: pd.DataFrame, info: dict) -> str:
    how = " Under compound sizing c* is where the compounded total return is zero." \
        if info.get("breakeven_method", "").startswith("compounded") else ""
    out = ["# Cost sensitivity", "",
           f"Break-even all-in cost: **{rp.fmt(info['breakeven_cost_bps_per_side'])} bp per side** "
           f"({rp.fmt(info['breakeven_cost_bps_round_trip'])} bp a round trip; "
           f"{rp.fmt(info['breakeven_cost_bps_per_side_before_funding'])} bp before funding). "
           "Any venue fee plus half spread plus slippage above this loses money." + how, "",
           "| cost bp/side | net PnL | total return | Sharpe (net) |", "|---|---|---|---|"]
    for _, r in curve.iterrows():
        out.append(f"| {r.cost_bps_per_side:g} | {rp.fmt(r.net_pnl)} | {r.total_return:.2%} | "
                   f"{rp.fmt(r.sharpe_net)} |")
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    rp.add_backtest_args(p)
    p.add_argument("--costs", default="0,0.5,1,2,3,5,7.5,10",
                   help="comma-separated all-in costs per side in bp")
    p.add_argument("--json", help="write the curve and break-even as JSON here")
    args = p.parse_args(argv)
    bars, target, funding, _, prov = rp.load_inputs(args)
    costs = [float(x) for x in args.costs.split(",")]
    try:
        curve, info = cost_curve(bars, target, interval=args.interval, costs_bps=costs,
                                 sizing=args.sizing, capital=args.capital, funding=funding,
                                 execution="same-close" if args.same_bar else "next-open",
                                 inverse=args.inverse, contract_value=args.contract_value,
                                 positions_are=args.positions_are)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(f"Data: {prov}\n")
    print(markdown(curve, info))
    if args.json:
        Path(args.json).write_text(json.dumps(dict(info=info, curve=curve.to_dict("records")),
                                              indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
