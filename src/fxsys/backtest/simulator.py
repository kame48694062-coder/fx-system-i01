"""約定シミュレータ（T4）。決まりは docs/spec_backtest.md。

- シグナルは足 t の確定後に出たものとして扱い、次の足 t+1 の始値で約定する
- 損切り・利確は、約定した足を含めて各足の高値・安値で判定する
- 同じ足で損切りと利確が両方届いたら損切りを先とみなす
- 足が窓を開けて損切りを越えて始まったら、その始値（損切りより不利）で決済する。
  利確を越えて始まった場合は利確の値で決済する（有利な側には寄せない）
- コストは CostModel で損益から引く。ロットと金額はここでは扱わない（リスク管理で計算する）
- 1つのルール・1つのペアにつき、同時に持つポジションは1つ
- signals に max_bars 列があれば、約定した足を1本目として max_bars 本目の確定で時間切れとし、次の足の始値で決済する
- entry_on_exit_bar=False なら、損切り・利確で決済した足と、決済を決めた足のエントリーシグナルは使わない（元の検証と同じ）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fxsys.backtest.costs import CostModel

BAR_COLUMNS = ["time", "server_time", "open", "high", "low", "close"]
TRADE_COLUMNS = [
    "side",
    "signal_time",
    "entry_time",
    "entry_price",
    "sl_price",
    "tp_price",
    "exit_time",
    "exit_price",
    "exit_reason",
    "bars_held",
    "nights",
    "sl_pips",
    "gross_pips",
    "cost_pips",
    "swap_pips",
    "pnl_pips",
    "r_multiple",
    "mfe_pips",
    "mae_pips",
]
EXIT_SL = "sl"
EXIT_TP = "tp"
EXIT_SIGNAL = "signal"
EXIT_TIME = "time"
EXIT_END = "end_of_data"


def make_signals(index: pd.Index) -> pd.DataFrame:
    """何もしないシグナル表を作る。戦略はこれに値を入れて返す。

    entry: +1 で買い、−1 で売り、0 で何もしない。sl_dist・tp_dist は約定値からの値幅（価格の単位）。
    tp_dist が NaN なら利確なし。exit_long・exit_short は、その足の確定で決済を決めたとき True。
    """
    return pd.DataFrame(
        {"entry": 0, "sl_dist": np.nan, "tp_dist": np.nan, "exit_long": False, "exit_short": False},
        index=index,
    )


def simulate(
    bars: pd.DataFrame, signals: pd.DataFrame, pip_size: float, cost: CostModel, entry_on_exit_bar: bool = True
) -> pd.DataFrame:
    """シグナルを約定させて取引一覧を返す。

    entry_on_exit_bar=True なら、決済と同じ足のエントリーシグナルも使う（反対方向なら同じ始値で持ち替える）。
    False なら、ポジションを閉じた足・決済を決めた足のシグナルは捨てる。

    bars と signals は同じ行数・同じ並び。signals の行 t は、足 t が確定した時点の判断。
    データの終わりまで残ったポジションは最後の足の終値で閉じ、exit_reason を end_of_data にする。
    """
    missing = [c for c in BAR_COLUMNS if c not in bars.columns]
    if missing:
        raise ValueError(f"simulate: bars に列がない {missing}")
    if len(bars) != len(signals):
        raise ValueError("simulate: bars と signals の行数が違う")
    if pip_size <= 0:
        raise ValueError("simulate: pip_size は正の数")

    time = bars["time"].to_numpy()
    server_day = bars["server_time"].dt.normalize().to_numpy()
    o = bars["open"].to_numpy(dtype=float)
    h = bars["high"].to_numpy(dtype=float)
    lo = bars["low"].to_numpy(dtype=float)
    c = bars["close"].to_numpy(dtype=float)
    entry = signals["entry"].to_numpy(dtype=float)
    sl_dist = signals["sl_dist"].to_numpy(dtype=float)
    tp_dist = signals["tp_dist"].to_numpy(dtype=float)
    exit_long = signals["exit_long"].to_numpy(dtype=bool)
    exit_short = signals["exit_short"].to_numpy(dtype=bool)
    if "max_bars" in signals.columns:
        max_bars = signals["max_bars"].to_numpy(dtype=float)
    else:
        max_bars = np.full(len(o), np.nan)
    if not np.isin(entry, (-1.0, 0.0, 1.0)).all():
        raise ValueError("simulate: entry は +1・0・−1 のどれか")
    wants = entry != 0
    if (wants & ~(sl_dist > 0)).any():
        raise ValueError("simulate: エントリーには正の sl_dist が要る")
    if (wants & ~np.isnan(tp_dist) & ~(tp_dist > 0)).any():
        raise ValueError("simulate: tp_dist は正の数か NaN")
    if (wants & ~np.isnan(max_bars) & ~(max_bars >= 1)).any():
        raise ValueError("simulate: max_bars は1以上か NaN")

    trades: list[dict] = []
    pos: dict | None = None
    pending_entry: int | None = None  # シグナルが出た足の番号
    pending_exit = False
    pending_reason = EXIT_SIGNAL

    def close(i: int, price: float, reason: str) -> None:
        nonlocal pos
        side = pos["side"]
        nights = int((server_day[i] - server_day[pos["i"]]) / np.timedelta64(1, "D"))
        best = max(pos["best"], side * price)
        worst = min(pos["worst"], side * price)
        gross = side * (price - pos["price"]) / pip_size
        cost_pips = cost.trade_cost_pips()
        swap = cost.swap_pips(side, nights)
        pnl = gross - cost_pips + swap
        sl_pips = pos["sl_dist"] / pip_size
        trades.append(
            {
                "side": side,
                "signal_time": time[pos["signal_i"]],
                "entry_time": time[pos["i"]],
                "entry_price": pos["price"],
                "sl_price": pos["sl"],
                "tp_price": pos["tp"],
                "exit_time": time[i],
                "exit_price": price,
                "exit_reason": reason,
                "bars_held": i - pos["i"],
                "nights": nights,
                "sl_pips": sl_pips,
                "gross_pips": gross,
                "cost_pips": cost_pips,
                "swap_pips": swap,
                "pnl_pips": pnl,
                "r_multiple": pnl / sl_pips,
                "mfe_pips": (best - side * pos["price"]) / pip_size,
                "mae_pips": (side * pos["price"] - worst) / pip_size,
            }
        )
        pos = None

    for i in range(len(o)):
        # 1. 前の足で決めた決済を、この足の始値で行う
        if pos is not None and pending_exit:
            close(i, o[i], pending_reason)
        pending_exit = False

        # 2. 前の足で出たエントリーを、この足の始値で約定させる
        if pending_entry is not None and pos is None:
            s = pending_entry
            side = int(entry[s])
            price = o[i]
            pos = {
                "side": side,
                "signal_i": s,
                "i": i,
                "price": price,
                "sl_dist": sl_dist[s],
                "max_bars": max_bars[s],
                "sl": price - side * sl_dist[s],
                "tp": price + side * tp_dist[s],  # tp_dist が NaN なら NaN（利確なし）
                "best": side * price,
                "worst": side * price,
            }
        pending_entry = None

        # 3. この足の中での損切り・利確。損切りを先に見る
        had_position = pos is not None
        if pos is not None:
            side = pos["side"]
            adverse = lo[i] if side > 0 else h[i]
            favorable = h[i] if side > 0 else lo[i]
            if side * (adverse - pos["sl"]) <= 0:
                # 窓を開けて損切りを越えて始まったら始値で決済（損切りより不利）
                gapped = side * (o[i] - pos["sl"]) < 0
                close(i, o[i] if gapped else pos["sl"], EXIT_SL)
            elif not np.isnan(pos["tp"]) and side * (favorable - pos["tp"]) >= 0:
                close(i, pos["tp"], EXIT_TP)
            else:
                pos["best"] = max(pos["best"], side * favorable)
                pos["worst"] = min(pos["worst"], side * adverse)

        # 4. この足の確定で出たシグナルを、次の足に持ち越す
        if pos is not None:
            pending_exit = bool(exit_long[i] if pos["side"] > 0 else exit_short[i])
            pending_reason = EXIT_SIGNAL
            if not pending_exit and i - pos["i"] + 1 >= pos["max_bars"]:  # max_bars が NaN なら常に False
                pending_exit, pending_reason = True, EXIT_TIME
        closing_here = pending_exit or (had_position and pos is None)
        if entry[i] != 0 and (pos is None or pending_exit) and (entry_on_exit_bar or not closing_here):
            pending_entry = i

    if pos is not None:
        close(len(o) - 1, c[-1], EXIT_END)

    out = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    for col in ("signal_time", "entry_time", "exit_time"):
        out[col] = pd.to_datetime(out[col], utc=True)
    return out
