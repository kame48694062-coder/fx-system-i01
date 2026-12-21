"""S01 EMAクロス（1時間足）。

- エントリー: 短期EMAが長期EMAを上抜け、かつ終値がトレンドEMAより上なら買い（売りは逆）
- 決済: 損切り ATR × sl_k、利確 ATR × tp_k
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.features.indicators import ema
from fxsys.strategies.base import build_signals, cross_down, cross_up, entry_gate, rule_atr


def signals(bars: pd.DataFrame, params: dict[str, Any], common: dict[str, Any], ctx: dict[str, Any]) -> pd.DataFrame:
    close = bars["close"]
    w = common["indicator_warmup"]
    fast, slow, trend = ema(close, params["fast"], w), ema(close, params["slow"], w), ema(close, params["trend"], w)
    a = rule_atr(bars, common)
    return build_signals(
        bars,
        long=cross_up(fast, slow) & (close > trend),
        short=cross_down(fast, slow) & (close < trend),
        sl_dist=params["sl_k"] * a,
        tp_dist=params["tp_k"] * a,
        gate=entry_gate(bars, params.get("sessions"), common),
    )
