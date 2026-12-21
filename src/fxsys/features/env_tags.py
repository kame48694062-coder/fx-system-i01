"""環境タグの計算（T3）。定義は docs/spec_env_tags.md。

タグは「H1の足 t が確定した時点で分かっていること」だけで作る。
4時間足と日足は、元の環境分析と同じくH1をUTC区切りでまとめて作り（bars_utc）、
その足が閉じてからH1に渡す（join_higher）。
ここではタグを付けるだけで、売買の可否は決めない（フィルターはT6）。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fxsys.features.indicators import atr

SESSION_OTHER = "other"


def ma_alignment(close: pd.Series, periods: list[int], warmup: bool = True) -> pd.Series:
    """移動平均（EMA）の並び。短い順に上から並べば +1、下から並べば −1、それ以外は 0。

    warmup=True なら、いちばん長いEMAの本数がたまるまで NaN。
    False なら最初の足から値を出す（元の環境分析と同じ。データの先頭付近は当てにならない）。
    """
    longest = max(periods)
    emas = [close.ewm(span=n, adjust=False).mean() for n in sorted(periods)]
    up = pd.Series(True, index=close.index)
    down = pd.Series(True, index=close.index)
    for shorter, longer in zip(emas[:-1], emas[1:]):
        up &= shorter > longer
        down &= shorter < longer
    out = pd.Series(np.where(up, 1.0, np.where(down, -1.0, 0.0)), index=close.index)
    if warmup:
        out.iloc[: longest - 1] = np.nan
    return out


def vol_ratio(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    atr_period: int,
    median_window: int,
    median_min_periods: int,
    atr_method: str = "wilder",
) -> pd.Series:
    """ATR ÷ 直近 median_window 本のATRの中央値（今の足を含む過去だけ）。"""
    a = atr(high, low, close, atr_period, atr_method)
    return a / a.rolling(median_window, min_periods=median_min_periods).median()


def bars_utc(h1: pd.DataFrame, hours: int, cut_hour: int = 0) -> pd.DataFrame:
    """環境タグ用の上位足。H1をUTCの時刻で hours 時間ごとに区切ってまとめる（元の環境分析と同じ）。

    cut_hour は区切りの基準（24時間足なら 22 でUTC22時区切り、4時間足なら 0 でUTC 0・4・8…時）。
    time は区切りの始まり（UTC）。夏時間には合わせない。H1が1本も無い区切りは足を作らない。
    最後の足が途中でもそのまま返す（join_higher が、閉じた足だけを下位足に渡す）。
    T2の H4・D1（サーバー時間区切り、MT5と同じ足）とは別物。
    """
    cut = pd.Timedelta(hours=cut_hour)
    start = (h1["time"] - cut).dt.floor(f"{hours}h") + cut
    return (
        h1.groupby(start.rename("time"), sort=True)
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
        .reset_index()
    )


def swing_levels(
    high: pd.Series, low: pd.Series, close: pd.Series, lookback: int, swing: int, skip: int
) -> pd.DataFrame:
    """前回値幅と、今回の進みの基準になる高安値（日足で使う）。

    - prev_up / prev_down: swing 本間の終値の上昇幅・下落幅について、直近 skip 本を除いた
      その前の lookback 本での最大
    - high_n / low_n: 直近 lookback 本の高値・安値
    - close: その足の終値（今回の進みを日足の終値で測るときに使う）
    """
    move = close - close.shift(swing)
    return pd.DataFrame(
        {
            "prev_up": move.clip(lower=0).shift(skip).rolling(lookback, min_periods=lookback).max(),
            "prev_down": (-move).clip(lower=0).shift(skip).rolling(lookback, min_periods=lookback).max(),
            "high_n": high.rolling(lookback, min_periods=lookback).max(),
            "low_n": low.rolling(lookback, min_periods=lookback).min(),
            "close": close,
        }
    )


def session_tag(times_utc: pd.Series | pd.DatetimeIndex, sessions: dict[str, Any]) -> pd.Series:
    """時刻（UTC）の時間帯タグ。各市場の現地時間で判定するので夏時間は自動で切り替わる。

    sessions に書いた順に判定し、最初に当てはまった名前を付ける。どれでもなければ other。
    also があるものは、その時間帯にも入っているときだけ当てはまる（欧米重複）。
    """
    idx = pd.DatetimeIndex(times_utc)

    def inside(name: str) -> np.ndarray:
        s = sessions[name]
        hour = idx.tz_convert(s["tz"]).hour
        hit = np.asarray((hour >= s["start"]) & (hour < s["end"]))
        return hit & inside(s["also"]) if "also" in s else hit

    names = list(sessions)
    tag = np.select([inside(n) for n in names], names, default=SESSION_OTHER)
    index = times_utc.index if isinstance(times_utc, pd.Series) else None
    return pd.Series(tag, index=index, dtype="object")


def join_higher(
    lower: pd.DataFrame, higher: pd.DataFrame, lower_hours: int, higher_hours: int, on: str = "server_time"
) -> pd.DataFrame:
    """上位足の値を下位足に渡す。上位足が閉じた後の下位足にだけ渡る。

    両方とも on 列（足の始まりの時刻）を持つこと。higher の on 以外の列を、
    lower の各行（足の終わり）以前に閉じた最後の上位足から取る。返り値は lower と同じ行順。
    """
    left = pd.DataFrame({"_end": lower[on].to_numpy() + pd.Timedelta(hours=lower_hours), "_row": np.arange(len(lower))})
    right = higher.drop(columns=[on]).copy()
    right["_end"] = higher[on].to_numpy() + pd.Timedelta(hours=higher_hours)
    if not left["_end"].is_monotonic_increasing or not right["_end"].is_monotonic_increasing:
        raise ValueError(f"join_higher: {on} が昇順でない")
    out = pd.merge_asof(left, right, on="_end", direction="backward")
    return out.sort_values("_row").drop(columns=["_end", "_row"]).set_index(lower.index)


def _flag(cond: pd.Series, known: pd.Series) -> pd.Series:
    """値が分からない行を NA にした真偽値。"""
    return cond.astype("boolean").where(known)


def build_env_tags(h1: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """H1の各足が確定した時点の環境タグ。1行がH1の1本に対応する。

    列:
    - ma_align_h4: 4時間足のMAの並び（+1 上昇整列、−1 下降整列、0 整列なし）
    - vol_ratio / vol_low: 日足ATR÷1年中央値と、それが閾値未満か
    - prev_up / prev_down: 前回の同方向値幅（買い用・売り用）
    - progress_long / progress_short: 今回の進み÷前回値幅（買い用・売り用）。今回の進みは、確定した日足の終値と20日高安値の差
    - early_long / early_short: 上の比が閾値未満（序盤）か
    - session_next: 次の足が始まる時刻（＝通常の約定時刻）の時間帯
    4時間足と日足はH1からUTC区切りで作る（bars_utc）。分からない値は NaN / NA のまま返す。
    """
    f = cfg["features"]
    filt = cfg["filters"]
    h1_hours = cfg["data"]["timeframes"]["H1"]

    m = f["ma_align"]
    h4 = bars_utc(h1, m["hours"], m["cut_hour_utc"])
    ma = pd.DataFrame({"time": h4["time"], "ma_align_h4": ma_alignment(h4["close"], m["periods"], m["warmup"])})
    v, s = f["vol"], f["swing"]
    d1 = bars_utc(h1, 24, f["daily_cut_hour_utc"])
    daily = swing_levels(d1["high"], d1["low"], d1["close"], s["lookback_days"], s["swing_days"], s["skip_days"])
    daily["vol_ratio"] = vol_ratio(
        d1["high"], d1["low"], d1["close"], v["atr_period"], v["median_window"], v["median_min_periods"], v["atr_method"]
    )
    daily["time"] = d1["time"]

    out = h1[["time", "server_time"]].copy()
    out["ma_align_h4"] = join_higher(h1[["time"]], ma, h1_hours, m["hours"], on="time")["ma_align_h4"]
    dj = join_higher(h1[["time"]], daily, h1_hours, 24, on="time")
    out["vol_ratio"] = dj["vol_ratio"]
    out["vol_low"] = _flag(dj["vol_ratio"] < filt["low_vol_ratio"], dj["vol_ratio"].notna())
    out["prev_up"] = dj["prev_up"]
    out["prev_down"] = dj["prev_down"]
    # 今回の進みを測る「今の終値」。daily_close は確定した最後の日足の終値（元の round3.py と同じ）、h1_close は判定するH1の終値
    price_by = s.get("progress_price", "daily_close")
    if price_by not in ("daily_close", "h1_close"):
        raise ValueError(f"progress_price が不明 {price_by!r}")
    now = dj["close"] if price_by == "daily_close" else h1["close"]
    long_move = (now - dj["low_n"]).clip(lower=0)
    short_move = (dj["high_n"] - now).clip(lower=0)
    out["progress_long"] = long_move / dj["prev_up"].where(dj["prev_up"] > 0)
    out["progress_short"] = short_move / dj["prev_down"].where(dj["prev_down"] > 0)
    for side in ("long", "short"):
        ratio = out[f"progress_{side}"]
        out[f"early_{side}"] = _flag(ratio < filt["early_move_ratio"], ratio.notna())
    out["session_next"] = session_tag(h1["time"] + pd.Timedelta(hours=h1_hours), f["sessions"])
    return out


def load_env_tags(symbol: str, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """data/processed の足から環境タグを作る。"""
    from fxsys.config import load_config
    from fxsys.data.ingest import load_bars

    cfg = cfg or load_config()
    return build_env_tags(load_bars(symbol, "H1"), cfg)
