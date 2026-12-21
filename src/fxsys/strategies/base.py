"""ルール共通の部品（T5）。決まりは docs/spec_rules.md。

- シグナルは足 t の確定で決まり、t 以前の足だけを使う（約定は simulator が次の足の始値で行う）
- 数値はすべて config/*.yaml（rules と strategy_common）から渡す
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fxsys.backtest.simulator import make_signals
from fxsys.features.indicators import atr

BAR_COLUMNS = ["time", "server_time", "open", "high", "low", "close"]


def resample_utc(h1: pd.DataFrame, hours: int) -> pd.DataFrame:
    """H1をUTCの時刻で hours 時間ごとに区切った足（元の検証と同じ区切り。UTC 0・4・8…時）。

    time は区切りの始まり。server_time は最初のH1のもの。H1が1本も無い区切りは足を作らない。
    """
    start = h1["time"].dt.floor(f"{hours}h").rename("time")
    return (
        h1.groupby(start, sort=True)
        .agg(
            server_time=("server_time", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
        )
        .reset_index()
    )


def rule_atr(bars: pd.DataFrame, common: dict[str, Any]) -> pd.Series:
    """損切り・利確の幅に使うATR。"""
    a = common["atr"]
    return atr(bars["high"], bars["low"], bars["close"], a["period"], a["method"])


def cross_up(a: pd.Series, b: pd.Series) -> pd.Series:
    """a が b を下から上へ抜けた足。"""
    return (a > b) & (a.shift(1) <= b.shift(1))


def cross_down(a: pd.Series, b: pd.Series) -> pd.Series:
    """a が b を上から下へ抜けた足。"""
    return (a < b) & (a.shift(1) >= b.shift(1))


def _local_hour(times_utc: pd.Series, tz: str) -> np.ndarray:
    loc = pd.DatetimeIndex(times_utc).tz_convert(tz)
    return np.asarray(loc.hour + loc.minute / 60.0)


def in_sessions(times_utc: pd.Series, names: list[str], sessions: dict[str, Any]) -> pd.Series:
    """足の始まりの時刻が、names のどれかの時間帯（現地時間、start を含み end を含まない）に入るか。"""
    hit = np.zeros(len(times_utc), dtype=bool)
    for name in names:
        s = sessions[name]
        hour = _local_hour(times_utc, s["tz"])
        hit |= (hour >= s["start"]) & (hour < s["end"])
    return pd.Series(hit, index=times_utc.index)


def news_approx_block(times_utc: pd.Series, news: dict[str, Any]) -> pd.Series:
    """元の検証が使っていた近似の指標停止。毎日決まった現地時刻の前後を止める。

    各時刻 at について、足の始まりが [at − before_h, at + after_h) に入れば True。
    実際の経済カレンダーによる停止はフィルター（T6）で扱う。
    """
    hit = np.zeros(len(times_utc), dtype=bool)
    for w in news["windows"]:
        hour = _local_hour(times_utc, w["tz"])
        hit |= (hour >= w["at"] - news["before_h"]) & (hour < w["at"] + news["after_h"])
    return pd.Series(hit, index=times_utc.index)


def entry_gate(bars: pd.DataFrame, session_names: list[str] | None, common: dict[str, Any]) -> pd.Series:
    """シグナルを出してよい足。判定は、シグナルが出た足の始まりの時刻で行う（元の検証と同じ）。

    session_names が None なら全時間帯。近似の指標停止は common["news_approx"]["enabled"] のときだけ使う。
    """
    ok = pd.Series(True, index=bars.index)
    if session_names is not None:
        ok &= in_sessions(bars["time"], session_names, common["sessions"])
    if common["news_approx"]["enabled"]:
        ok &= ~news_approx_block(bars["time"], common["news_approx"])
    return ok


def engulfing(bars: pd.DataFrame, atr_now: pd.Series, candles: dict[str, Any]) -> tuple[pd.Series, pd.Series]:
    """包み足（陽の包み足, 陰の包み足）。

    前の足が逆向きで、今の実体が前の実体を包み、今の実体のほうが大きく、
    前の実体が ATR × engulf_min_prev_body_atr 以上。
    """
    o, c = bars["open"], bars["close"]
    po, pc = o.shift(1), c.shift(1)
    body, prev_body = (c - o).abs(), (pc - po).abs()
    big = (body > prev_body) & (prev_body >= candles["engulf_min_prev_body_atr"] * atr_now)
    bull = (c > o) & (pc < po) & (c >= po) & (o <= pc) & big
    bear = (c < o) & (pc > po) & (c <= po) & (o >= pc) & big
    return bull.fillna(False), bear.fillna(False)


def pin_bar(bars: pd.DataFrame, atr_now: pd.Series, candles: dict[str, Any]) -> tuple[pd.Series, pd.Series]:
    """ピンバー（下ヒゲの長い買いのピンバー, 上ヒゲの長い売りのピンバー）。

    長いほうのヒゲが実体の pin_wick_body 倍以上、反対のヒゲが値幅の pin_other_wick 以下、
    値幅が ATR × pin_min_range_atr 以上。
    """
    o, h, lo, c = bars["open"], bars["high"], bars["low"], bars["close"]
    body = (c - o).abs()
    rng = (h - lo).replace(0, np.nan)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - lo
    wide = rng >= candles["pin_min_range_atr"] * atr_now
    bull = (lower >= candles["pin_wick_body"] * body) & (upper <= candles["pin_other_wick"] * rng) & wide
    bear = (upper >= candles["pin_wick_body"] * body) & (lower <= candles["pin_other_wick"] * rng) & wide
    return bull.fillna(False), bear.fillna(False)


def build_signals(
    bars: pd.DataFrame,
    long: pd.Series,
    short: pd.Series,
    sl_dist: pd.Series,
    tp_dist: pd.Series | None = None,
    exit_long: pd.Series | None = None,
    exit_short: pd.Series | None = None,
    gate: pd.Series | None = None,
    max_bars: int | None = None,
) -> pd.DataFrame:
    """simulator に渡すシグナル表を作る。

    買いと売りが同じ足で出たら買いを取る（元の検証と同じ）。損切り幅が出ていない足、
    gate が False の足はエントリーしない。決済シグナルは gate に関係なく出す。
    max_bars を渡すと、その本数で時間切れにする（約定した足が1本目）。
    """
    sig = make_signals(bars.index)
    long = long.fillna(False).astype(bool)
    short = short.fillna(False).astype(bool)
    ok = sl_dist > 0
    if gate is not None:
        ok &= gate
    entry = np.where(long & ok, 1, np.where(short & ok, -1, 0))
    sig["entry"] = entry
    sig["sl_dist"] = sl_dist.where(entry != 0)
    if tp_dist is not None:
        sig["tp_dist"] = tp_dist.where((entry != 0) & (tp_dist > 0))
    if max_bars is not None:
        sig["max_bars"] = np.where(entry != 0, float(max_bars), np.nan)
    if exit_long is not None:
        sig["exit_long"] = exit_long.fillna(False).astype(bool)
    if exit_short is not None:
        sig["exit_short"] = exit_short.fillna(False).astype(bool)
    return sig
