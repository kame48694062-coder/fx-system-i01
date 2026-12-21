"""指標の計算（T3）。

どの関数も、足 t の値は t 以前の足だけで決まる（先読みしない）。
足りない本数のあいだは NaN を返し、欠けた足は補完しない。
期間などの数値は呼び出し側（config/*.yaml）から渡す。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(x: pd.Series, n: int) -> pd.Series:
    """単純移動平均。"""
    return x.rolling(n, min_periods=n).mean()


def ema(x: pd.Series, n: int, warmup: bool = True) -> pd.Series:
    """指数移動平均。係数は 2/(n+1)、最初の値を初期値にする。最初の n-1 本は NaN。

    warmup=False なら最初の足から値を返す（元の検証コード engine.py と同じ）。
    """
    return x.ewm(span=n, adjust=False, min_periods=n if warmup else 0).mean()


def wilder(x: pd.Series, n: int) -> pd.Series:
    """ワイルダーの平滑化。最初の n 本の平均を初期値にし、以後は (前回×(n-1)+今回)/n。

    先頭の NaN は飛ばす。途中に NaN がある系列は想定しない。
    """
    values = x.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    valid = np.flatnonzero(~np.isnan(values))
    if len(valid) < n:
        return pd.Series(out, index=x.index)
    start = valid[0]
    seed_at = start + n - 1
    if np.isnan(values[start : seed_at + 1]).any():
        raise ValueError("wilder: 系列の途中に NaN がある")
    out[seed_at] = values[start : seed_at + 1].mean()
    for i in range(seed_at + 1, len(values)):
        out[i] = (out[i - 1] * (n - 1) + values[i]) / n
    return pd.Series(out, index=x.index)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """トゥルーレンジ。最初の足は高値−安値。"""
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int, method: str = "wilder") -> pd.Series:
    """ATR。method は次のどれか。

    - "ewm": 係数 1/n の指数平均で、最初のTRが初期値（元の検証コード engine.py と同じ。最初の足から値が出る）
    - "wilder": 最初の n 本の平均を初期値にするワイルダー平滑（最初の n-1 本は NaN）
    - "sma": 単純平均（MT5の iATR と同じ）
    """
    tr = true_range(high, low, close)
    if method == "ewm":
        return tr.ewm(alpha=1 / n, adjust=False).mean()
    if method == "wilder":
        return wilder(tr, n)
    if method == "sma":
        return sma(tr, n)
    raise ValueError(f"atr: method が不明 {method!r}")


def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int, method: str = "wilder") -> pd.DataFrame:
    """ADX と +DI・−DI。列は plus_di, minus_di, adx。

    method="wilder" は最初の n 本の平均を初期値にするワイルダー平滑。
    method="ewm" は係数 1/n の指数平均を最初の足から使う（元の検証コード engine.py と同じ）。
    """
    if method == "ewm":
        return _adx_ewm(high, low, close, n)
    if method != "wilder":
        raise ValueError(f"adx: method が不明 {method!r}")
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    plus_dm.iloc[0] = np.nan
    minus_dm.iloc[0] = np.nan
    atr_n = atr(high, low, close, n, "wilder")
    plus_di = 100 * wilder(plus_dm, n) / atr_n
    minus_di = 100 * wilder(minus_dm, n) / atr_n
    total = plus_di + minus_di
    dx = (100 * (plus_di - minus_di).abs() / total).where(total != 0, 0.0)
    dx = dx.where(total.notna())
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": wilder(dx, n)})


def _adx_ewm(high: pd.Series, low: pd.Series, close: pd.Series, n: int) -> pd.DataFrame:
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    # TRは元のコードと同じく、最初の足で前の終値が無いとき 高値−安値 になる
    atr_n = atr(high, low, close, n, "ewm")
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr_n
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr_n
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": dx.ewm(alpha=1 / n, adjust=False).mean()})


def macd(close: pd.Series, fast: int, slow: int, signal: int, warmup: bool = True) -> pd.DataFrame:
    """MACD。列は macd（短期EMA−長期EMA）, signal（macd のEMA）, hist。warmup は ema と同じ。"""
    line = ema(close, fast, warmup) - ema(close, slow, warmup)
    sig = ema(line, signal, warmup)
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def donchian(high: pd.Series, low: pd.Series, n: int) -> pd.DataFrame:
    """ドンチャン。今の足を含めない直前 n 本の高値・安値（列は upper, lower）。

    終値が upper を上回ればブレイクと判定できるよう、今の足は含めない。
    """
    return pd.DataFrame(
        {
            "upper": high.rolling(n, min_periods=n).max().shift(1),
            "lower": low.rolling(n, min_periods=n).min().shift(1),
        }
    )


def _mid(high: pd.Series, low: pd.Series, n: int) -> pd.Series:
    return (high.rolling(n, min_periods=n).max() + low.rolling(n, min_periods=n).min()) / 2


def ichimoku(
    high: pd.Series, low: pd.Series, tenkan: int = 9, kijun: int = 26, senkou_b: int = 52, shift: int = 26
) -> pd.DataFrame:
    """一目均衡表。列は tenkan, kijun, span_a, span_b。

    span_a・span_b は「今の足の位置にある雲」で、shift 本前に計算された値（過去だけを使う）。
    遅行線は未来の足の位置に描くものなので、ここでは作らない。
    """
    t = _mid(high, low, tenkan)
    k = _mid(high, low, kijun)
    return pd.DataFrame(
        {
            "tenkan": t,
            "kijun": k,
            "span_a": ((t + k) / 2).shift(shift),
            "span_b": _mid(high, low, senkou_b).shift(shift),
        }
    )


def bollinger(close: pd.Series, n: int, k: float, ddof: int = 0) -> pd.DataFrame:
    """ボリンジャーバンド。列は mid, upper, lower。

    標準偏差は ddof=0 で母標準偏差（MT5と同じ）、ddof=1 で標本標準偏差（元の検証コード engine.py と同じ）。
    """
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=ddof)
    return pd.DataFrame({"mid": mid, "upper": mid + k * sd, "lower": mid - k * sd})
