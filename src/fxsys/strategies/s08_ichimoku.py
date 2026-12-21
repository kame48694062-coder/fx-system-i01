"""S08 一目均衡表（4時間足）。

- エントリー: 転換線が基準線を上抜け、かつ終値が雲の上なら買い（売りは逆）
- 決済: 終値が基準線を割ったら買いを閉じる（売りは逆）。損切りは ATR × sl_k
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.features.indicators import ichimoku
from fxsys.strategies.base import build_signals, cross_down, cross_up, entry_gate, rule_atr


def signals(bars: pd.DataFrame, params: dict[str, Any], common: dict[str, Any], ctx: dict[str, Any]) -> pd.DataFrame:
    close = bars["close"]
    ich = ichimoku(bars["high"], bars["low"], params["tenkan"], params["kijun"], params["senkou_b"], params["kijun"])
    cloud = ich[["span_a", "span_b"]]
    known = cloud.notna().all(axis=1)
    return build_signals(
        bars,
        long=cross_up(ich["tenkan"], ich["kijun"]) & (close > cloud.max(axis=1)) & known,
        short=cross_down(ich["tenkan"], ich["kijun"]) & (close < cloud.min(axis=1)) & known,
        sl_dist=params["sl_k"] * rule_atr(bars, common),
        exit_long=close < ich["kijun"],
        exit_short=close > ich["kijun"],
        gate=entry_gate(bars, params.get("sessions"), common),
    )
