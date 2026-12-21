"""S02 MACD＋ADX（1時間足）。

- エントリー: ADXが adx_min 以上で、MACDがシグナル線を上抜け、終値がトレンドEMAより上なら買い（売りは逆）
- 決済: 反対向きのMACDクロス、または損切り ATR × sl_k
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.features.indicators import adx, ema, macd
from fxsys.strategies.base import build_signals, cross_down, cross_up, entry_gate, rule_atr


def signals(bars: pd.DataFrame, params: dict[str, Any], common: dict[str, Any], ctx: dict[str, Any]) -> pd.DataFrame:
    close = bars["close"]
    w = common["indicator_warmup"]
    m = macd(close, params["macd_fast"], params["macd_slow"], params["macd_signal"], w)
    up, down = cross_up(m["macd"], m["signal"]), cross_down(m["macd"], m["signal"])
    strong = adx(bars["high"], bars["low"], close, params["adx_period"], common["adx_method"])["adx"] >= params["adx_min"]
    trend = ema(close, params["trend"], w)
    return build_signals(
        bars,
        long=up & strong & (close > trend),
        short=down & strong & (close < trend),
        sl_dist=params["sl_k"] * rule_atr(bars, common),
        exit_long=down,
        exit_short=up,
        gate=entry_gate(bars, params.get("sessions"), common),
    )
