"""指標カレンダーによる停止（T6）。重要指標の発表の前後は新規エントリーしない。定義は docs/spec_filters.md。

発表の予定時刻は事前に分かるので、先読みにはならない。保有中のポジションには触らない。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def pair_events(calendar: pd.DataFrame, pair: str, cfg: dict[str, Any]) -> pd.DatetimeIndex:
    """そのペアで止める対象の発表時刻（UTC、昇順）。ペアを構成する通貨の、重要度が対象の指標。"""
    f = cfg["filters"]
    rows = calendar[calendar["currency"].isin(f["news_currencies"][pair]) & calendar["importance"].isin(f["news_importance"])]
    return pd.DatetimeIndex(rows["time"].sort_values().unique())


def news_blocked(entry_times: pd.Series, events: pd.DatetimeIndex, block_minutes: list[int]) -> pd.Series:
    """約定する時刻が、どれかの発表の [発表 + before 分, 発表 + after 分] に入る足（両端を含む）。

    block_minutes は [before, after]（[-30, 60] なら30分前から60分後まで）。
    """
    before, after = (pd.Timedelta(minutes=m).as_unit("ns").value for m in block_minutes)
    ev = pd.DatetimeIndex(events).as_unit("ns").asi8
    t = pd.DatetimeIndex(entry_times).as_unit("ns").asi8
    if len(ev) == 0:
        return pd.Series(False, index=entry_times.index)
    # 約定時刻 t が止まる ⇔ t − after ≤ 発表 ≤ t − before となる発表がある
    first = np.searchsorted(ev, t - after, side="left")
    hit = (first < len(ev)) & (ev[np.minimum(first, len(ev) - 1)] <= t - before)
    return pd.Series(hit, index=entry_times.index)
