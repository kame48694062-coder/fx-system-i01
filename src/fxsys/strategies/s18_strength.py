"""S18 通貨強弱＋包み足（1時間足）。

- 通貨の強さ: 4ペアの n 本前からの変化率から、USD・EUR・JPY・GBP の強さを出す（docs/spec_rules.md）
- エントリー: このペアの基軸通貨が最強、決済通貨が最弱のときに陽の包み足で買い。逆なら陰の包み足で売り
- 決済: 損切り ATR × sl_k、利確 ATR × tp_k

元の検証のコードが手元に無く、強さの式と「押し目」の条件は仮の定義（docs/spec_rules.md）。
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.strategies.base import build_signals, engulfing, entry_gate, rule_atr

# 通貨の強さ = そのペアの変化率に符号を掛けたものの平均（基軸通貨は +1、決済通貨は −1）
PAIR_LEGS = {"USDJPY": ("USD", "JPY"), "EURUSD": ("EUR", "USD"), "GBPUSD": ("GBP", "USD"), "EURJPY": ("EUR", "JPY")}


def currency_strength(closes: pd.DataFrame, n: int) -> pd.DataFrame:
    """通貨ごとの強さ。closes は列がペア名、行が時刻（H1の終値）。1つでも欠けた時刻は NaN。"""
    change = closes / closes.shift(n) - 1
    parts: dict[str, list[pd.Series]] = {}
    for pair, (base, quote) in PAIR_LEGS.items():
        parts.setdefault(base, []).append(change[pair])
        parts.setdefault(quote, []).append(-change[pair])
    out = pd.DataFrame({cur: sum(xs) / len(xs) for cur, xs in parts.items()})
    return out.where(change[list(PAIR_LEGS)].notna().all(axis=1))


def signals(bars: pd.DataFrame, params: dict[str, Any], common: dict[str, Any], ctx: dict[str, Any]) -> pd.DataFrame:
    base, quote = PAIR_LEGS[params["pair"]]
    strength = currency_strength(ctx["closes"], params["n"])
    strength = strength.dropna()   # 強さが出ていない時刻はシグナルなし
    strongest = strength.idxmax(axis=1).reindex(bars["time"]).to_numpy()
    weakest = strength.idxmin(axis=1).reindex(bars["time"]).to_numpy()
    a = rule_atr(bars, common)
    bull, bear = engulfing(bars, a, common["candles"])
    return build_signals(
        bars,
        long=bull & (strongest == base) & (weakest == quote),
        short=bear & (strongest == quote) & (weakest == base),
        sl_dist=params["sl_k"] * a,
        tp_dist=params["tp_k"] * a,
        gate=entry_gate(bars, params.get("sessions"), common),
    )
