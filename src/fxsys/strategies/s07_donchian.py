"""S07 ドンチャン・ブレイク（4時間足）。

- エントリー: 終値が直前 n_in 本の高値を上回れば買い、安値を下回れば売り
- 決済: 終値が直前 n_out 本の安値を下回れば買いを閉じる（売りは逆）。損切りは ATR × sl_k
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.features.indicators import donchian
from fxsys.strategies.base import build_signals, entry_gate, rule_atr


def signals(bars: pd.DataFrame, params: dict[str, Any], common: dict[str, Any], ctx: dict[str, Any]) -> pd.DataFrame:
    close = bars["close"]
    ch_in = donchian(bars["high"], bars["low"], params["n_in"])
    ch_out = donchian(bars["high"], bars["low"], params["n_out"])
    return build_signals(
        bars,
        long=close > ch_in["upper"],
        short=close < ch_in["lower"],
        sl_dist=params["sl_k"] * rule_atr(bars, common),
        exit_long=close < ch_out["lower"],
        exit_short=close > ch_out["upper"],
        gate=entry_gate(bars, params.get("sessions"), common),
    )
