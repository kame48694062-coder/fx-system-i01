"""S18 通貨強弱＋包み足（1時間足）。元の検証コード（strategies.py の s18・strength_table）と同じ定義。

- 通貨の強さ: 4ペアの n 本前からの対数変化率（×100）から USD・EUR・JPY・GBP の強さを出す
- ペアの強弱差 = 基軸通貨の強さ − 決済通貨の強さ。4ペアのうち、差の絶対値が最大のペアだけを取引する
- エントリー: 差が正で陽の包み足なら買い、差が負で陰の包み足なら売り
- 決済: 損切り ATR × sl_k、利確 ATR × tp_k
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fxsys.strategies.base import build_signals, engulfing, entry_gate, rule_atr

# 通貨の強さ = そのペアの変化率に符号を掛けたものの平均（基軸通貨は +1、決済通貨は −1）
PAIR_LEGS = {"USDJPY": ("USD", "JPY"), "EURUSD": ("EUR", "USD"), "GBPUSD": ("GBP", "USD"), "EURJPY": ("EUR", "JPY")}
PERCENT = 100


def currency_strength(closes: pd.DataFrame, n: int) -> pd.DataFrame:
    """通貨ごとの強さ。closes は列がペア名、行が時刻（H1の終値）。

    4ペアがそろった時刻だけを使い、その並びで n 本前と比べる（1ペアでも欠けた時刻は飛ばす）。
    """
    c = closes[list(PAIR_LEGS)].dropna()
    change = np.log(c / c.shift(n)) * PERCENT
    parts: dict[str, list[pd.Series]] = {}
    for pair, (base, quote) in PAIR_LEGS.items():
        parts.setdefault(base, []).append(change[pair])
        parts.setdefault(quote, []).append(-change[pair])
    return pd.DataFrame({cur: sum(xs) / len(xs) for cur, xs in parts.items()})


def pair_spread(closes: pd.DataFrame, n: int) -> pd.DataFrame:
    """ペアごとの強弱差（基軸通貨の強さ − 決済通貨の強さ）。値が出ていない時刻は含めない。"""
    strength = currency_strength(closes, n)
    return pd.DataFrame({pair: strength[base] - strength[quote] for pair, (base, quote) in PAIR_LEGS.items()}).dropna()


def signals(bars: pd.DataFrame, params: dict[str, Any], common: dict[str, Any], ctx: dict[str, Any]) -> pd.DataFrame:
    spread = pair_spread(ctx["closes"], params["n"])
    widest = spread.abs().idxmax(axis=1)
    diff = pd.Series(spread[params["pair"]].reindex(bars["time"]).to_numpy(), index=bars.index)
    selected = pd.Series((widest.reindex(bars["time"]) == params["pair"]).to_numpy(), index=bars.index)
    a = rule_atr(bars, common)
    bull, bear = engulfing(bars, a, common["candles"])
    return build_signals(
        bars,
        long=bull & (diff > 0),
        short=bear & (diff < 0),
        sl_dist=params["sl_k"] * a,
        tp_dist=params["tp_k"] * a,
        gate=entry_gate(bars, params.get("sessions"), common) & selected,
    )
