"""S12 状態切替（1時間足、比較用）。

- トレンド時（ADX が adx_trend 以上）: トレンドEMAの方向への包み足で入る。利確 ATR × tp_k
- レンジ時（ADX が adx_range 未満）: ボリンジャーバンドの外に届いたピンバーで逆張り。利確はミドルバンド
- 損切りはどちらも ATR × sl_k

元の検証のコードが手元に無く、押し目の条件・時間帯・利確の扱いは仮の定義（docs/spec_rules.md）。
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.features.indicators import adx, bollinger, ema
from fxsys.strategies.base import build_signals, engulfing, entry_gate, pin_bar, rule_atr


def signals(bars: pd.DataFrame, params: dict[str, Any], common: dict[str, Any], ctx: dict[str, Any]) -> pd.DataFrame:
    close = bars["close"]
    a = rule_atr(bars, common)
    strength = adx(bars["high"], bars["low"], close, params["adx_period"])["adx"]
    trending, ranging = strength >= params["adx_trend"], strength < params["adx_range"]
    trend = ema(close, params["trend"])
    bb = bollinger(close, params["bb_n"], params["bb_k"], params["bb_ddof"])
    bull, bear = engulfing(bars, a, common["candles"])
    pin_bull, pin_bear = pin_bar(bars, a, common["candles"])

    gate_trend = entry_gate(bars, params.get("sessions"), common)
    gate_range = entry_gate(bars, params.get("sessions_range"), common)
    trend_long = trending & bull & (close > trend) & gate_trend
    trend_short = trending & bear & (close < trend) & gate_trend
    range_long = ranging & pin_bull & (bars["low"] <= bb["lower"]) & gate_range
    range_short = ranging & pin_bear & (bars["high"] >= bb["upper"]) & gate_range

    tp = pd.Series(params["tp_k"] * a, index=bars.index)
    to_mid = (bb["mid"] - close).abs()
    tp = tp.where(~(range_long | range_short), to_mid)
    return build_signals(
        bars,
        long=trend_long | range_long,
        short=trend_short | range_short,
        sl_dist=params["sl_k"] * a,
        tp_dist=tp,
    )
