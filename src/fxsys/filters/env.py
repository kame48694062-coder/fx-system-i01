"""環境フィルター（T6）。定義は docs/spec_filters.md。

環境タグ（features.env_tags）を見て、新規エントリーを止めるかどうかを決める。
判定は、シグナルが出た足が確定した時点で分かっていることだけで行う。保有中のポジションには触らない。
条件の組（時間帯なし3条件、堅牢4＋序盤除外など）は config の filters.sets に書く。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fxsys.features.env_tags import session_tag

CONDITIONS = ("ma_against", "vol_low", "early", "session_ny", "session_overlap")
TAG_COLUMNS = ["ma_align_h4", "vol_ratio", "vol_low", "progress_long", "progress_short", "early_long", "early_short"]


def filter_conditions(name: str, cfg: dict[str, Any]) -> list[str]:
    """条件の組の名前（no_session_3 など）から条件の一覧を返す。"""
    sets = cfg["filters"]["sets"]
    if name not in sets:
        raise ValueError(f"フィルターの組が不明 {name!r}（{sorted(sets)}）")
    unknown = [c for c in sets[name] if c not in CONDITIONS]
    if unknown:
        raise ValueError(f"条件が不明 {unknown}")
    return list(sets[name])


def bar_tags(bars: pd.DataFrame, bar_hours: int, env_tags: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """ルールの足（H1 か4時間足）の1本ごとに、その足が確定した時点の環境タグを付ける。

    env_tags はH1の1本ごとのタグ（build_env_tags）。足が閉じる時刻以前に確定した最後のH1のタグを取る。
    entry_time は約定する時刻で、次の足の始まりの時刻（最後の足は、足が閉じる時刻）。週末や休場をまたぐと
    足が閉じる時刻より後になる。session と指標カレンダーの停止は entry_time で判定する（元の検証と同じ）。
    次の足の「時刻」だけを使い、値は使わない。返り値は bars と同じ行順・同じ索引。
    """
    h1_hours = cfg["data"]["timeframes"]["H1"]
    close_time = bars["time"] + pd.Timedelta(hours=bar_hours)
    entry_time = bars["time"].shift(-1).fillna(close_time)
    left = pd.DataFrame({"_end": close_time.to_numpy(), "_row": np.arange(len(bars))})
    right = env_tags[TAG_COLUMNS].copy()
    right["_end"] = (env_tags["time"] + pd.Timedelta(hours=h1_hours)).to_numpy()
    out = pd.merge_asof(left, right, on="_end", direction="backward").sort_values("_row")
    out = out.drop(columns=["_end", "_row"]).set_index(bars.index)
    out.insert(0, "entry_time", entry_time)
    out["session"] = session_tag(entry_time, cfg["features"]["sessions"])
    return out


def condition_hit(tags: pd.DataFrame, side: pd.Series, condition: str, cfg: dict[str, Any]) -> pd.Series:
    """条件に当てはまる（＝エントリーしない）足。side は +1（買い）・−1（売り）・0（シグナルなし）。

    タグが分からない足（NaN・NA）は当てはまらないとする（元の検証と同じ。データの先頭付近だけ）。
    """
    if condition == "ma_against":   # 4時間足のMAの並びが取引の方向と逆
        hit = (tags["ma_align_h4"] != 0) & (tags["ma_align_h4"] == -side) & (side != 0)
    elif condition == "vol_low":
        hit = tags["vol_low"]
    elif condition == "early":
        hit = pd.Series(
            np.where(side > 0, tags["early_long"].fillna(False), np.where(side < 0, tags["early_short"].fillna(False), False)),
            index=tags.index,
        )
    elif condition in cfg["filters"]["session_conditions"]:
        hit = tags["session"] == cfg["filters"]["session_conditions"][condition]
    else:
        raise ValueError(f"条件が不明 {condition!r}")
    return hit.fillna(False).astype(bool)


def entry_blocked(tags: pd.DataFrame, side: pd.Series, conditions: list[str], cfg: dict[str, Any]) -> pd.Series:
    """conditions のどれか1つでも当てはまる足。"""
    hit = pd.Series(False, index=tags.index)
    for c in conditions:
        hit |= condition_hit(tags, side, c, cfg)
    return hit


def block_entries(signals: pd.DataFrame, blocked: pd.Series) -> pd.DataFrame:
    """blocked の足のエントリーシグナルを消したシグナル表（決済シグナルはそのまま）。"""
    out = signals.copy()
    stop = blocked.to_numpy(dtype=bool) & (out["entry"].to_numpy() != 0)
    out.loc[stop, "entry"] = 0
    for col in ("sl_dist", "tp_dist", "max_bars"):
        if col in out.columns:
            out.loc[stop, col] = np.nan
    return out
