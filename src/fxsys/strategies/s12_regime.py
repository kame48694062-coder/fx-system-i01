"""S12 状態切替（1時間足、比較用）。元の検証コード（strategies.py の s12）と同じ定義。

- トレンド時（ADX が adx_trend 以上）: 終値がトレンドEMAより上で、足が押し目EMA ± ATR×pullback_atr に触れ、
  陽の包み足なら買い（売りは逆）。利確 ATR × tp_k
- レンジ時（ADX が adx_range 未満）: 安値が下のバンド以下の買いのピンバーで買い（売りは逆）。固定の利確はなし
- 決済: 損切り ATR × sl_k。保有中、レンジ時に終値がミドルバンド以上なら買いを閉じる（売りは以下）。
  これはトレンド時に入ったポジションにもかかる。max_bars 本で時間切れ
- 時間帯: sessions（欧州・NY）。レンジ時は sessions_range（東京）でも入る
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.features.indicators import adx, bollinger, ema
from fxsys.strategies.base import build_signals, engulfing, entry_gate, in_sessions, pin_bar, rule_atr


def signals(bars: pd.DataFrame, params: dict[str, Any], common: dict[str, Any], ctx: dict[str, Any]) -> pd.DataFrame:
    close = bars["close"]
    a = rule_atr(bars, common)
    strength = adx(bars["high"], bars["low"], close, params["adx_period"], common["adx_method"])["adx"]
    trending, ranging = strength >= params["adx_trend"], strength < params["adx_range"]
    trend = ema(close, params["trend"], common["indicator_warmup"])
    pull = ema(close, params["pullback_ema"], common["indicator_warmup"])
    reach = params["pullback_atr"] * a
    near = (bars["low"] <= pull + reach) & (bars["high"] >= pull - reach)
    bb = bollinger(close, params["bb_n"], params["bb_k"], params["bb_ddof"])
    bull, bear = engulfing(bars, a, common["candles"])
    pin_bull, pin_bear = pin_bar(bars, a, common["candles"])

    gate = entry_gate(bars, params.get("sessions"), common)
    gate |= entry_gate(bars, None, common) & ranging & in_sessions(bars["time"], params["sessions_range"], common["sessions"])
    return build_signals(
        bars,
        long=(trending & (close > trend) & near & bull) | (ranging & (bars["low"] <= bb["lower"]) & pin_bull),
        short=(trending & (close < trend) & near & bear) | (ranging & (bars["high"] >= bb["upper"]) & pin_bear),
        sl_dist=params["sl_k"] * a,
        tp_dist=(params["tp_k"] * a).where(trending),
        exit_long=ranging & (close >= bb["mid"]),
        exit_short=ranging & (close <= bb["mid"]),
        gate=gate,
        max_bars=params["max_bars"],
    )
