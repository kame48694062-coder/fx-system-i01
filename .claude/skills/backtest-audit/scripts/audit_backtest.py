#!/usr/bin/env python3
"""Audit a backtest: a 12-point checklist (pass / warn / fail, each with evidence), an independent
PnL recomputation, the cost-sensitivity curve with the break-even cost, and a verdict.

Inputs: the bars, the TARGET positions the strategy decided at the end of each bar, the cost and
funding assumptions, and (strongly recommended) the backtest's own per-bar output with --results,
so the audit can say where it differs. Verdict: "invalid" if any check fails, "valid with
caveats" if any warns, else "valid as stated". It never recommends a trade.

    python audit_backtest.py --input bars.parquet --positions pos.csv --pos-col target \
        --interval 5m --sizing fixed-notional --capital 100000 --fee-bps 5 --spread-col spread_bps \
        --funding settled.csv --results backtest_out.csv --trials 1 --json audit.json

    python audit_backtest.py --demo      # Aperiodic's free BTC 5m sample, no key
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import cost_sensitivity as cs
import liquidation_check as lc
import qsio
import recompute_pnl as rp

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
NAMES = ["Timing", "Look-ahead", "Universe and survivorship", "Costs", "Funding",
         "Leverage and liquidation", "Lots, minimum notional, capacity", "PnL accounting",
         "Metrics", "Selection", "Out of sample and regimes", "Data"]
HANDOFF = {2: "lookahead-audit", 9: "performance-metrics", 10: "overfitting-control",
           12: "market-data-hygiene"}


def _rms(x) -> float:
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0


def _rel(u, v) -> float:
    return _rms(np.asarray(u) - np.asarray(v)) / max(_rms(v), _rms(u), 1e-300)


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


# ----------------------------------------------------------------------------- inputs
def load_results(args, times: pd.Series) -> pd.DataFrame | None:
    """The backtest's own per-bar output, aligned to the bars. Costs positive, funding signed."""
    if not args.results:
        return None
    res = rp._one_symbol(rp._read_any(args.results), args, args.results)
    rp._need(res, [args.time_col], args.results, "pass --time-col")
    if args.pnl_col not in res.columns:
        raise SystemExit(f"{args.results} has no '{args.pnl_col}' column; pass --pnl-col")
    res[args.time_col] = rp.to_utc(res[args.time_col], args.results, args.time_col)
    res = res.rename(columns={args.time_col: "time"}) if args.time_col != "time" else res
    if res["time"].duplicated().any():
        raise SystemExit(f"{args.results}: duplicated times; one row per bar")
    keep = {"time": "time", args.pnl_col: "net"}
    for flag, name in ((args.gross_col, "gross"), (args.fee_col, "fee"), (args.funding_col, "funding")):
        if flag in res.columns:
            keep[flag] = name
    res = res[list(keep)].rename(columns=keep)
    out = pd.DataFrame({"time": times}).merge(res, on="time", how="left")
    if out["net"].isna().all():
        raise SystemExit(f"{args.results}: no rows share a time with the bars; check --time-col and UTC")
    out = out.fillna(0.0)
    if "fee" in out:
        out["fee"] = out["fee"].abs()
    if "gross" not in out:
        out["gross"] = out["net"] + out.get("fee", 0.0) - out.get("funding", 0.0)
        out.attrs["gross_derived"] = True
    return out


def _divisor(net, cap: float, sizing: str) -> np.ndarray:
    """What each bar's PnL is a fraction of: equity before the bar (compound) or the capital."""
    net = np.asarray(net, float)
    if sizing == "compound":
        prev = cap + np.concatenate([[0.0], np.cumsum(net)[:-1]])
        return np.where(prev > 0, prev, np.nan)
    return np.full(len(net), float(cap))


def ours(led: pd.DataFrame, col: str, args, cap: float) -> np.ndarray:
    """A recomputed per-bar column as a fraction of capital (or of equity, if compounding)."""
    return led[col].to_numpy(float) / _divisor(led["net_pnl"], cap, args.sizing)


def normalise_user(user: pd.DataFrame | None, args, cap: float) -> pd.DataFrame | None:
    """The backtest's own columns on the same footing as `ours`."""
    if user is None or args.results_are == "returns":
        return user
    d = _divisor(user["net"], cap, args.sizing)
    out = user.copy()
    for col in ("net", "gross", "fee", "funding"):
        if col in out:
            out[col] = out[col].to_numpy(float) / d
    return out


# ----------------------------------------------------------------------------- checks
def c1_timing(V, user, args, delayed_sharpe, cap):
    s_now = V["next-open"]["summary"]["sharpe_gross"]
    ev = f"one extra bar of delay moves gross Sharpe {rp.fmt(s_now)} -> {rp.fmt(delayed_sharpe)}"
    if args.positions_are == "held":
        return WARN, "positions given as held, so the decision time is not in the data: " \
                     "check the code with lookahead-audit; " + ev, None
    if user is None:
        return WARN, "no backtest output given (--results), so its timing was not compared; " \
                     "recomputed with next-bar-open fills; " + ev, None
    d = {k: _rel(user["gross"], ours(V[k]["ledger"], "gross_pnl", args, cap)) for k in V}
    best = min(d, key=d.get)
    ev = (f"backtest's gross PnL vs recomputed: next-open {d['next-open']:.3f}, same-close "
          f"{d['same-close']:.3f}, signal-bar {d['signal-open']:.3f} (relative RMS difference); " + ev)
    if best == "signal-open" and d["signal-open"] < 0.05 and d["signal-open"] < 0.5 * d["next-open"]:
        return FAIL, "same-bar execution: each position earns the return of the bar that produced " \
                     "its signal. " + ev, best
    if best == "same-close" and d["same-close"] < 0.05 and d["same-close"] < 0.5 * d["next-open"]:
        return WARN, "fills at the signal bar's close (zero latency); recomputed at the next open. " + ev, best
    if d["next-open"] < 0.05 or (d["next-open"] <= min(d.values()) + 1e-12):
        status = PASS if d["next-open"] < 0.05 else WARN
        return status, ("matches next-bar execution. " if status == PASS else
                        "could not reproduce the user's PnL with any timing; closest is next-open. ") + ev, "next-open"
    return WARN, f"could not reproduce the user's PnL; closest timing is {best}. " + ev, best


def c2_lookahead(args):
    if args.lookahead_audited:
        return PASS, "the feature and label code was audited (lookahead-audit) per the user"
    return WARN, "not run: the positions may already contain look-ahead (full-sample scalers, " \
                 "centred windows, shift(-k)); run lookahead-audit on the signal code"


def c3_universe(args, pos_symbols, start, end, considered=None):
    if not args.universe:
        if len(pos_symbols) <= 1:
            return WARN, "one instrument, chosen by the researcher: say why; survivorship cannot " \
                         "be tested without a universe file (--universe)"
        return WARN, f"{len(pos_symbols)} symbols but no universe file: survivorship not tested"
    u = pd.read_csv(args.universe) if args.universe.endswith(".csv") else pd.read_parquet(args.universe)
    need = {"symbol", "listed"}
    if not need <= set(u.columns):
        raise SystemExit(f"{args.universe} needs columns symbol, listed [, delisted]")
    u["listed"] = pd.to_datetime(u["listed"], utc=True)
    u["delisted"] = pd.to_datetime(u.get("delisted"), utc=True) if "delisted" in u else pd.NaT
    eligible = u[(u["listed"] <= start) & (u["delisted"].isna() | (u["delisted"] > start))]
    died = eligible[eligible["delisted"].notna() & (eligible["delisted"] <= end)]
    traded_dead = set(died["symbol"]) & set(pos_symbols)
    seen_dead = set(died["symbol"]) & set(considered or pos_symbols)  # in the file, held or not
    unknown = set(pos_symbols) - set(u["symbol"])
    if len(died) and not seen_dead:
        return FAIL, (f"survivorship: {len(died)} of {len(eligible)} symbols eligible at the start "
                      f"were delisted before the end ({', '.join(sorted(died['symbol'])[:5])}) and the "
                      "backtest never holds any of them" + (", nor has a row for them" if considered else ""))
    if unknown:
        return WARN, f"symbols traded but not in the universe file: {sorted(unknown)[:5]}"
    return PASS, f"{len(eligible)} symbols eligible at the start, {len(died)} delisted during the " \
                 f"test, {len(seen_dead)} of those in the positions, {len(traded_dead)} held"


def c4_costs(args, led, user, be, cap):
    traded = ours(led, "traded_notional", args, cap)
    fills = int((traded > 0).sum())
    assumed = (f"recomputed with fee {args.fee_bps:g} bp, half spread "
               f"{'per bar (' + args.spread_col + '/2)' if args.spread_col else f'{args.half_spread_bps:g} bp'}, "
               f"slippage {args.slippage_bps:g} bp per fill")
    if user is not None and fills:
        if "fee" in user:
            uf = user["fee"].to_numpy(float)
            if uf.sum() == 0:
                return FAIL, f"the backtest charges no fees on {fills} fills; " + assumed
            c_pnl, c_not = _corr(uf, np.abs(user["gross"])), _corr(uf, traded)
            on_flat = float((uf[traded == 0] > 0).mean()) if (traded == 0).any() else 0.0
            if c_pnl > 0.9 and (math.isnan(c_not) or c_pnl > c_not):
                return FAIL, (f"fees are charged on PnL, not on traded notional: corr(fee, |PnL|) "
                              f"{c_pnl:.2f} vs corr(fee, traded notional) {rp.fmt(c_not)}; "
                              f"{on_flat:.0%} of bars without a fill are charged a fee; " + assumed)
            if args.fee_bps > 0:
                ratio = uf.sum() / max(ours(led, "fee", args, cap).sum(), 1e-300)
                status = PASS if 0.8 <= ratio <= 1.25 else WARN
                return status, f"backtest fees are {ratio:.2f}x the recomputed fees; " + assumed
        elif _rel(user["net"], ours(led, "gross_pnl", args, cap)) < 1e-6:
            return FAIL, "the backtest's PnL equals the recomputed GROSS PnL: no fees, spread or " \
                         "slippage; " + assumed
    if args.fee_bps <= 0 and args.half_spread_bps <= 0 and not args.spread_col and args.slippage_bps <= 0:
        return WARN, ("no cost schedule given: the recomputation is gross; read the break-even "
                      f"cost instead ({rp.fmt(be)} bp per side)")
    return PASS, assumed + "; impact for size is in check 7"


def c5_funding(args, led, user, funding, cap):
    if args.instrument != "perp":
        shorts = bool((led["position"] < 0).any())
        if args.instrument == "spot" and shorts:
            return WARN, "spot shorts need a borrow; borrow cost is not modelled"
        return PASS, f"{args.instrument}: no perpetual funding"
    held = (led["settlement"] & (led["position"] != 0)).to_numpy()
    n_held = int(held.sum())
    if funding is None:
        if user is not None and "funding" in user and user["funding"].abs().sum() > 0:
            return WARN, "the backtest books funding but no settled series was given to verify it"
        end = qsio.bar_close(led["time"], args.interval)
        at8 = (end.dt.hour % 8 == 0) & (end.dt.minute == 0) & (end.dt.second == 0) & (led["position"] != 0)
        if not at8.any():
            return WARN, "no funding series given; no position is held at 00, 08 or 16 UTC"
        return FAIL, (f"perp held across {int(at8.sum())} standard settlement times (00, 08, 16 UTC) "
                      "but no funding series was given (--funding or --funding-bars): funding is "
                      "missing from the PnL")
    o_all = ours(led, "funding", args, cap)
    tot = float(led["funding"].sum())
    ev = f"{n_held} settlements held, recomputed funding {tot:.6g} (on the backtest's own fill timing)"
    if user is not None and "funding" in user:
        # Where does the backtest book funding? On the bar that ends at a held settlement (as
        # here), on the bar after it (stamped AT the settlement: one bar late, same money), or on a
        # bar where no position is held through any settlement: money that was never paid.
        u_all = user["funding"].to_numpy(float)
        booked = np.abs(u_all) > 1e-9 * max(np.abs(u_all).max(), np.abs(o_all).max(), 1e-300)
        late = np.zeros(len(held), bool)
        late[1:] = held[:-1] & ~held[1:]
        phantom = booked & ~held & ~late
        settle = led["settlement"].to_numpy()
        near = settle.copy()
        near[1:] |= settle[:-1]                                # the bar ending or starting at one
        total_booked = float(np.abs(u_all[booked]).sum())
        ph_near = float(np.abs(u_all[phantom & near]).sum())
        ph_far = float(np.abs(u_all[phantom & ~near]).sum())
        if ph_near > 0.2 * total_booked:
            return FAIL, (f"the backtest books funding ({float(u_all[phantom & near].sum()):+.4%} of capital) "
                          f"at {int((phantom & near).sum())} settlements no position was held through: "
                          "a position opened at the settlement instant (at the close of the bar that "
                          "ends there, on left-labelled bars) does not receive it, and one closed "
                          "before it does not pay it. " + ev)
        if ph_far > 0.2 * total_booked:
            return WARN, (f"the backtest books funding on {int((phantom & ~near).sum())} bars between "
                          "settlements (accrued per bar?); funding is paid only by the position held "
                          "at each settlement. " + ev)
    if n_held == 0:
        return PASS, "no position is held at any settlement" + \
            ("" if user is None or "funding" not in user else ", and the backtest books none")
    o = o_all[held]
    if user is None:
        return PASS, ev + " (backtest output not given, so not compared)"
    if "funding" not in user:
        un = user["net"].to_numpy(float)
        with_f = ours(led, "net_pnl", args, cap)
        no_f = with_f - o_all
        if abs(tot) > 0 and _rms(un - no_f) < 0.5 * _rms(un - with_f):
            return FAIL, "the backtest's PnL matches the recomputation WITHOUT funding: funding " \
                         "is missing. " + ev
        return WARN, "no funding column in the backtest output; totals compared only. " + ev
    # each held settlement's booking: on its own bar, else on the bar after it (one bar late)
    nxt = np.concatenate([u_all[1:], [0.0]])
    use_late = held & ~booked & np.concatenate([late[1:], [False]]) & (np.abs(nxt) > 0)
    u = np.where(use_late, nxt, u_all)[held]
    n_late = int(use_late.sum())
    if n_late:
        ev += f"; {n_late} booked one bar late, on the bar stamped at the settlement"
    if np.abs(o).sum() == 0:
        return (PASS if np.abs(u).sum() == 0 else WARN), \
            ev + "; every held settlement had a zero rate" + ("" if np.abs(u).sum() == 0 else
                                                              ", yet the backtest books funding there")
    if np.abs(u).sum() == 0:
        return FAIL, f"the backtest books no funding although positions are held at {n_held} " \
                     "settlements. " + ev
    q = led["position"].to_numpy(float)[held]
    big = np.abs(o) > 1e-12 * max(np.abs(o).max(), 1e-300)
    tol = 0.02 * np.abs(o) + 1e-15

    def frac(m, sel):
        sel = sel & big
        return float(m[sel].mean()) if sel.any() else float("nan")
    same, neg = np.abs(u - o) <= tol, np.abs(u + o) <= tol
    s_long, s_short = frac(same, q > 0), frac(same, q < 0)
    n_long, n_short = frac(neg, q > 0), frac(neg, q < 0)
    ev += f"; settlements matching ours: longs {rp.fmt(s_long)}, shorts {rp.fmt(s_short)}; " \
          f"sign-flipped: longs {rp.fmt(n_long)}, shorts {rp.fmt(n_short)}"
    if not math.isnan(n_short) and n_short > 0.8 and (math.isnan(s_long) or s_long > 0.8):
        return FAIL, "wrong funding sign for shorts: shorts pay when the rate is positive (they " \
                     "should receive). " + ev
    if not math.isnan(n_long) and n_long > 0.8 and (math.isnan(s_short) or s_short > 0.8):
        return FAIL, "wrong funding sign for longs: longs receive when the rate is positive (they " \
                     "should pay). " + ev
    if np.nanmin([n_long, n_short]) > 0.8:
        return FAIL, "funding sign flipped on every settlement (positive rate means longs pay). " + ev
    if np.nanmin([s_long, s_short]) > 0.8:
        return PASS, ev
    return WARN, "funding differs from the recomputation (mark vs close, interval, or timing). " + ev


def c6_liquidation(args, bars, led):
    cap = args.capital
    if not cap:
        return WARN, "no --capital: leverage and liquidation not checked", None
    if args.inverse:
        return WARN, "inverse contract: liquidation check covers linear contracts only", None
    hi, lo = args.mark_high_col or "high", args.mark_low_col or "low"
    r = lc.check(bars, led, cap, args.mmr, hi, lo)
    if r["liquidated"] and r["equity_exhausted"]:
        return FAIL, (f"the account's equity is used up by {r['first_bar']} (losses and costs), yet the "
                      f"backtest keeps trading: {rp.fmt(r['pnl_after_reported'])} of PnL after it"), r
    if r["liquidated"]:
        how = "the close also crossed" if r["close_crossed"] else \
            "the close never crossed it, the bar's " + ("low" if r["position"] > 0 else "high") + " did"
        mark = "" if r["extremes"] == "mark" else \
            "; tested on traded prices: venues liquidate on the mark, so check the mark's extreme too"
        return FAIL, (f"liquidated at {r['first_bar']}: liquidation price {rp.fmt(r['liquidation_price'])}, "
                      f"bar extreme {rp.fmt(r['extreme'])}, close {rp.fmt(r['close'])} ({how}); "
                      f"{rp.fmt(r['pnl_after_reported'])} of PnL accrues after it (mmr {args.mmr:g}){mark}"), r
    note = "" if args.mmr > 0 else "; mmr 0 finds only wipe-outs: pass --mmr for your tier"
    what = "mark high/low" if r["extremes"] == "mark" else "traded high/low"
    return PASS, (f"max leverage {rp.fmt(r['max_leverage'])}x, closest approach to the liquidation "
                  f"price {r['min_distance_to_liquidation']:.2%} ({what}){note}"), r


def c7_capacity(args, bars, led):
    fills = led[led["fill_qty"] != 0]
    if fills.empty:
        return PASS, "no fills"
    notes, status = [], PASS
    if args.lot:
        off = np.abs(fills["fill_qty"] / args.lot - np.round(fills["fill_qty"] / args.lot)) > 1e-9
        if off.any():
            status = WARN
            notes.append(f"{int(off.sum())} of {len(fills)} fills are not whole lots of {args.lot:g}")
    if args.min_notional:
        small = fills["traded_notional"] < args.min_notional
        if small.any():
            status = WARN
            notes.append(f"{int(small.sum())} fills below the minimum notional {args.min_notional:g}")
    vol = None
    if "volume_notional" in bars:
        vol = bars["volume_notional"]
    elif "volume" in bars:
        vol = bars["volume"] * bars["close"]
    if vol is not None:
        part = (led["traded_notional"] / vol.shift(1).replace(0, np.nan)).loc[fills.index].dropna()
        if part.empty:
            status = WARN if status == PASS else status
            notes.append("no previous-bar volume available for fills: capacity not checked")
        else:
            mx, med = float(part.max()), float(part.median())
            notes.append(f"participation (fill notional / previous bar's notional volume): median "
                         f"{med:.4%}, max {mx:.4%}")
            if mx > args.max_participation:
                status = WARN
                notes.append(f"above {args.max_participation:.2%}: price impact for size is not in the "
                             "costs; estimate it (execution-tca)")
    else:
        status = WARN if status == PASS else status
        notes.append("no volume column: capacity not checked")
    if not args.lot and not args.min_notional:
        notes.append("lot size and minimum notional not given")
    return status, "; ".join(notes)


def c8_accounting(args, V, user, matched, cap):
    main_ex = "same-close" if args.same_bar else "next-open"
    led = V[main_ex]["ledger"]
    desc = (f"{args.sizing} sizing" + (" (weights of a fixed capital)" if args.sizing == "fixed-notional" else "")
            + (", inverse contract: PnL in coin" if args.inverse else ", linear: PnL in quote currency"))
    if user is None:
        return PASS, desc + "; no backtest output to reconcile"
    m = V[matched]["ledger"]
    if args.sizing == "compound":
        def total(r):
            a = np.asarray(r, float)
            a = a[np.isfinite(a)]
            return float(np.prod(1 + a) - 1) if len(a) else 0.0
    else:
        def total(r):
            return float(np.nansum(r))
    un, ou = total(user["net"]), total(ours(led, "net_pnl", args, cap))
    parts = dict(timing=float(np.nansum(ours(m, "gross_pnl", args, cap)) - np.nansum(ours(led, "gross_pnl", args, cap))))
    if "fee" in user:
        cost = sum(float(np.nansum(ours(m, k, args, cap))) for k in ("fee", "spread_cost", "slippage_cost"))
        parts["costs"] = float(cost - np.nansum(user["fee"]))
    if "funding" in user:
        parts["funding"] = float(np.nansum(user["funding"]) - np.nansum(ours(m, "funding", args, cap)))
    ev = (f"{desc}; backtest total return {un:.2%} vs recomputed {ou:.2%}; per-bar sums of the gap by "
          "source: " + ", ".join(f"{k} {v:+.2%}" for k, v in parts.items()))
    return (PASS if abs(un - ou) <= 0.01 * max(abs(ou), 1e-4) else WARN), ev


def c9_metrics(args, s, user, led, cap):
    ppy = s["periods_per_year"]
    ev = (f"net Sharpe {rp.fmt(s['sharpe_net'])} with {ppy:,.0f} bars a year ({args.interval}, 365-day "
          "year); confidence intervals and drawdowns: performance-metrics")
    if args.user_sharpe is None:
        return PASS, ev
    r = pd.Series(user["net"]) if user is not None else pd.Series(ours(led, "net_pnl", args, cap))
    sr_bar = float(r.mean() / r.std(ddof=1)) if r.std(ddof=1) > 0 else float("nan")
    implied = (args.user_sharpe / sr_bar) ** 2 if sr_bar and not math.isnan(sr_bar) else float("nan")
    ev = f"reported Sharpe {args.user_sharpe:g} implies {rp.fmt(implied, 0)} periods a year; " + ev
    if not math.isnan(implied) and abs(implied / ppy - 1) < 0.05:
        return PASS, ev
    per_day = 86400 / pd.Timedelta(qsio.interval_timedelta(args.interval)).total_seconds()
    wrongs = [(252, "252"), (365, "365"), (360, "360"), (52, "52"), (12, "12")]
    if per_day > 1:  # a trading-day year of intraday bars: sqrt(252 * 288) on 5m crypto bars
        wrongs += [(252 * per_day, f"252 x {per_day:g}"), (360 * per_day, f"360 x {per_day:g}"),
                   (252 * per_day * 6.5 / 24, f"252 x {per_day * 6.5 / 24:g} (6.5-hour days)")]
    for wrong, name in wrongs:
        if not math.isnan(implied) and abs(implied / wrong - 1) < 0.05 and abs(ppy / wrong - 1) > 0.05:
            return FAIL, (f"the reported Sharpe was annualised with {name} = {wrong:,.0f} periods a year, "
                          f"not {ppy:,.0f}; ") + ev
    return WARN, ev


def c10_selection(args):
    if args.trials is None:
        return WARN, "number of configurations tried is unknown: ask, then deflate with overfitting-control"
    if args.trials > 1:
        return WARN, f"selected from {args.trials} trials: report the deflated Sharpe and PBO (overfitting-control)"
    return PASS, "one configuration, fixed before the test (per the user)"


def c11_oos(args, led):
    r = rp.returns(led, "net_pnl", args.capital)
    iv = args.interval
    if args.oos_start:
        cut = pd.Timestamp(args.oos_start)
        cut = cut.tz_localize("UTC") if cut.tzinfo is None else cut.tz_convert("UTC")
        ins, oos = r[led["time"] < cut], r[led["time"] >= cut]
        a, b = rp.sharpe(ins, iv), rp.sharpe(oos, iv)
        ev = f"net Sharpe in sample {rp.fmt(a)}, out of sample {rp.fmt(b)} (from {args.oos_start})"
        bad = math.isnan(a) or math.isnan(b) or a <= 0 or b <= 0 or b < 0.5 * a
        return (WARN if bad else PASS), ev
    half = len(r) // 2
    a, b = rp.sharpe(r.iloc[:half], iv), rp.sharpe(r.iloc[half:], iv)
    return WARN, f"no out-of-sample period declared (--oos-start); net Sharpe first half {rp.fmt(a)}, " \
                 f"second half {rp.fmt(b)}"


def c12_data(args, bars):
    t = pd.to_datetime(bars["time"], utc=True)
    if args.interval == "1mo":  # months differ in length: count calendar months between bars
        d = (t.dt.year * 12 + t.dt.month).diff().dropna()
        gaps = int((d > 1).sum())
        missing = int((d[d > 1] - 1).sum())
    else:
        step = pd.Timedelta(qsio.interval_timedelta(args.interval))
        d = t.diff().dropna()
        gaps = int((d > step).sum())
        missing = int(((d[d > step] / step) - 1).sum()) if gaps else 0
    o, h, l, c = (bars[k] for k in ("open", "high", "low", "close"))
    nan = bars[["open", "high", "low", "close"]].isna().any(axis=1)
    bad = int(((l > o) | (l > c) | (h < o) | (h < c) | (l <= 0) | nan).sum())
    ev = f"{len(bars)} bars, {gaps} gaps ({missing} missing bars), {bad} bars with inconsistent OHLC"
    if bad:
        return FAIL, ev + "; fix the data first (market-data-hygiene)"
    if gaps:
        return WARN, ev + "; PnL across a gap is booked in one bar (market-data-hygiene)"
    return PASS, ev + "; bars assumed left-labelled (time = open)"


# ----------------------------------------------------------------------------- the audit
def audit(args, bars, target, funding, hs, prov, user=None) -> dict:
    pos_are = getattr(args, "positions_are", "targets")
    V = {}
    for ex in rp.EXECUTIONS:
        led = rp.ledger(bars, target, interval=args.interval, execution=ex, sizing=args.sizing,
                        capital=args.capital, fee_bps=args.fee_bps, half_spread_bps=hs,
                        slippage_bps=args.slippage_bps, funding=funding, inverse=args.inverse,
                        contract_value=args.contract_value, positions_are=pos_are)
        V[ex] = dict(ledger=led, summary=rp.summarize(led, args.capital))
    main_ex = "same-close" if args.same_bar else "next-open"
    led, s = V[main_ex]["ledger"], V[main_ex]["summary"]
    delayed = rp.ledger(bars, np.concatenate([[0.0], np.nan_to_num(target)[:-1]]), interval=args.interval,
                        sizing=args.sizing, capital=args.capital, funding=funding,
                        inverse=args.inverse, contract_value=args.contract_value, positions_are=pos_are)
    delayed_sharpe = rp.summarize(delayed, args.capital)["sharpe_gross"]
    pos_symbols = rp.traded_symbols(args)
    considered = rp.traded_symbols(args, held=False) if args.positions else None
    t = pd.to_datetime(bars["time"], utc=True)
    cap = args.capital or rp._peak_notional(V["next-open"]["ledger"])
    U = normalise_user(user, args, cap)
    c1 = c1_timing(V, U, args, delayed_sharpe, cap)
    matched = c1[2] or "next-open"
    mled = V[matched]["ledger"]
    c6 = c6_liquidation(args, bars, led)
    curve, info = cs.cost_curve(bars, target, interval=args.interval, costs_bps=args.costs,
                                sizing=args.sizing, capital=args.capital, funding=funding,
                                execution=main_ex, inverse=args.inverse,
                                contract_value=args.contract_value, positions_are=pos_are)
    checks = [c1[:2], c2_lookahead(args), c3_universe(args, pos_symbols, t.iloc[0], t.iloc[-1], considered),
              c4_costs(args, mled, U, info["breakeven_cost_bps_per_side"], cap), c5_funding(args, mled, U, funding, cap), c6[:2],
              c7_capacity(args, bars, led), c8_accounting(args, V, U, matched, cap),
              c9_metrics(args, s, U, led, cap), c10_selection(args), c11_oos(args, led),
              c12_data(args, bars)]
    rows = [dict(n=i + 1, check=NAMES[i], status=st, evidence=ev, handoff=HANDOFF.get(i + 1))
            for i, (st, ev) in enumerate(checks)]
    n_fail = sum(r["status"] == FAIL for r in rows)
    n_warn = sum(r["status"] == WARN for r in rows)
    verdict = "invalid" if n_fail else ("valid with caveats" if n_warn else "valid as stated")
    naive = V["signal-open"]["summary"]
    return dict(data=prov, verdict=verdict, fails=n_fail, warns=n_warn, checks=rows,
                recomputed=s, cost_curve=curve.to_dict("records"), breakeven=info,
                timing_variants={k: dict(sharpe_gross=v["summary"]["sharpe_gross"],
                                         total_gross_pnl=v["summary"]["total_gross_pnl"])
                                 for k, v in V.items()},
                delayed_one_bar_sharpe_gross=delayed_sharpe, naive_signal_bar_sharpe=naive["sharpe_gross"],
                liquidation=c6[2])


def markdown(a: dict) -> str:
    s = a["recomputed"]
    out = ["# Backtest audit", "", f"Data: {a['data']}", "",
           f"**Verdict: {a['verdict']}** ({a['fails']} fail, {a['warns']} warn)", "",
           "The verdict says whether the backtest's numbers can be believed, not whether the strategy "
           f"pays. Recomputed: net total return {s['total_return_net']:.2%}, net Sharpe "
           f"{rp.fmt(s['sharpe_net'])}, break-even {rp.fmt(a['breakeven']['breakeven_cost_bps_per_side'])} "
           "bp per side.", "",
           "| # | Check | Status | Evidence |", "|---|---|---|---|"]
    for r in a["checks"]:
        ev = r["evidence"] + (f" -> {r['handoff']}" if r["handoff"] and r["status"] != PASS else "")
        out.append(f"| {r['n']} | {r['check']} | {r['status']} | {ev} |")
    tv = a["timing_variants"]
    body = [ln for ln in rp.markdown(s, a["data"]).split("\n")[4:] if "Break-even" not in ln]
    out += ["", f"## Independent recomputation ({s['execution']} fills, {s['sizing']} sizing)", "",
            "\n".join(body), f"- Net total return {s['total_return_net']:.2%}", "",
            f"- Gross Sharpe by fill timing: next open {rp.fmt(tv['next-open']['sharpe_gross'])}, signal "
            f"bar's close {rp.fmt(tv['same-close']['sharpe_gross'])}, signal bar's own return (look-ahead) "
            f"{rp.fmt(tv['signal-open']['sharpe_gross'])}; one more bar of delay "
            f"{rp.fmt(a['delayed_one_bar_sharpe_gross'])}", "",
            cs.markdown(pd.DataFrame(a["cost_curve"]), a["breakeven"]).replace("# Cost", "## Cost")]
    return "\n".join(out)


# ----------------------------------------------------------------------------- demo
def demo_inputs():
    """Aperiodic free sample (BTC-USDT perp, Binance, 5m, May 2025; no key): long 1x of equity for
    one bar after a bar whose taker volume delta was positive, flat otherwise. Returns bars, target, settled
    funding (bar ending at each 8h settlement, mark price from derivative_price), user results of
    the naive backtest (position earns the signal bar's own return; no costs, no funding)."""
    f = lambda ds: qsio.fetch_aperiodic(ds, sample="btc-5m")
    bars = f("ohlcv")
    bars = bars.merge(f("flow")[["time", "volume_delta"]], on="time", how="left")
    bars = bars.merge(f("l1_liquidity")[["time", "spread_bps_avg"]], on="time", how="left")
    dp = f("derivative_price")[["time", "mark_price"]]
    fund = f("funding").merge(dp, on="time", how="left")
    settled = rp.settlements_from_bars(fund, "5m", 8, mark=fund["mark_price"])
    target = (bars["volume_delta"] > 0).astype(float).to_numpy()
    naive = rp.ledger(bars, target, interval="5m", execution="signal-open", sizing="compound",
                      capital=100_000.0)
    user = pd.DataFrame({"time": bars["time"], "net": naive["gross_pnl"], "gross": naive["gross_pnl"],
                         "fee": 0.0, "funding": 0.0})
    prov = ("Aperiodic ohlcv, flow, l1_liquidity, funding, derivative_price; perpetual-BTC-USDT:USDT on "
            "binance-futures, 5m, 2025-05-01 to 2025-05-31 (free sample)")
    return bars, target, settled, user, prov


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    rp.add_backtest_args(p)
    g = p.add_argument_group("audit")
    g.add_argument("--results", help="the backtest's own per-bar output: time, pnl [, gross, fee, funding]")
    g.add_argument("--results-are", choices=["pnl", "returns"], default="pnl",
                   help="pnl in currency (default) or returns as a fraction of capital")
    g.add_argument("--pnl-col", default="pnl")
    g.add_argument("--gross-col", default="gross")
    g.add_argument("--fee-col", default="fee")
    g.add_argument("--funding-col", default="funding", help="signed: + received, - paid")
    g.add_argument("--instrument", choices=["perp", "spot", "dated"], default="perp")
    g.add_argument("--mmr", type=float, default=0.0, help="maintenance margin rate (decimal)")
    g.add_argument("--mark-high-col", help="bars' column with the MARK price high (venues liquidate "
                                           "on the mark; default: the traded high, conservative)")
    g.add_argument("--mark-low-col", help="bars' column with the MARK price low (default: traded low)")
    g.add_argument("--lot", type=float, help="lot size (qty step)")
    g.add_argument("--min-notional", type=float, help="venue minimum order notional")
    g.add_argument("--max-participation", type=float, default=0.01,
                   help="warn when a fill exceeds this share of a bar's notional volume")
    g.add_argument("--universe", help="CSV/Parquet: symbol, listed, delisted (survivorship)")
    g.add_argument("--trials", type=int, help="how many configurations were tried in total")
    g.add_argument("--lookahead-audited", action="store_true",
                   help="the signal code passed lookahead-audit")
    g.add_argument("--oos-start", help="first date of the out-of-sample period (YYYY-MM-DD)")
    g.add_argument("--user-sharpe", type=float, help="the Sharpe the backtest reported")
    g.add_argument("--costs", default="0,0.5,1,2,3,5,7.5,10",
                   help="all-in costs per side in bp for the sensitivity curve")
    g.add_argument("--demo", action="store_true", help="run on Aperiodic's free BTC 5m sample")
    g.add_argument("--json", help="write the full audit as JSON here")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.costs = [float(x) for x in args.costs.split(",")] if isinstance(args.costs, str) else args.costs
    if args.demo:
        bars, target, funding, user, prov = demo_inputs()
        args.interval, args.sizing, args.capital, args.fee_bps = "5m", "compound", 100_000.0, 5.0
        args.spread_col, args.mmr, args.symbol = "spread_bps_avg", 0.0, "BTCUSDT"
        hs = bars["spread_bps_avg"].to_numpy(float) / 2
    else:
        bars, target, funding, hs, prov = rp.load_inputs(args)
        user = load_results(args, bars["time"])
    try:
        a = audit(args, bars, target, funding, hs, prov, user)
    except ValueError as exc:  # e.g. a settlement inside a gap: say what to fix, no traceback
        raise SystemExit(str(exc)) from None
    print(markdown(a))
    if args.json:
        Path(args.json).write_text(json.dumps(a, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
