"""足データの取り込み（T2）。

fx-strategy-data の mt5/{SYMBOL}_H1.csv を読み、点検してから H1・H4・D1 を作る。
- time は足の始まり（UTC）。server_time は同じ足のXMサーバー時間
- H4・D1 はサーバー時間で区切る（MT5と同じ足にする）
- 欠けた足は補完しない。欠落は find_gaps で一覧にする
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

RAW_COLUMNS = [
    "time",
    "server_time",
    "server_utc_offset_h",
    "open",
    "high",
    "low",
    "close",
    "tick_volume",
    "spread",
    "real_volume",
]
BAR_COLUMNS = ["time", "server_time", "open", "high", "low", "close", "tick_volume", "spread", "n_h1"]
GAP_COLUMNS = ["symbol", "start_utc", "end_utc", "start_server", "missing_h1", "kind"]
HOUR = pd.Timedelta(hours=1)

GAP_HOLIDAY = "休場（年末年始・クリスマス）"
GAP_UNKNOWN = "要確認"


class DataError(ValueError):
    """元データが想定と違うとき。黙って直さずに止める。"""


def read_h1_csv(path: str | Path) -> pd.DataFrame:
    """mt5/{SYMBOL}_H1.csv を読む。time はUTC（tz付き）、server_time はtzなし。"""
    df = pd.read_csv(path)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"{path}: 列がない {missing}")
    df = df[RAW_COLUMNS].copy()
    df["time"] = pd.to_datetime(df["time"], utc=True).astype("datetime64[ns, UTC]")
    df["server_time"] = pd.to_datetime(df["server_time"]).astype("datetime64[ns]")
    return df


def validate_h1(df: pd.DataFrame, name: str = "") -> None:
    """H1の点検。問題があれば DataError。"""
    problems: list[str] = []
    if df.empty:
        raise DataError(f"{name}: データが空")
    if df[RAW_COLUMNS].isna().any().any():
        problems.append("欠損値がある")
    if not df["time"].is_monotonic_increasing:
        problems.append("time が昇順でない")
    n_dup = int(df["time"].duplicated().sum())
    if n_dup:
        problems.append(f"time の重複 {n_dup} 件")
    if (df["time"] != df["time"].dt.floor("h")).any():
        problems.append("time が正時でない足がある")
    offset = (df["server_time"] - df["time"].dt.tz_localize(None)) / HOUR
    if (offset != df["server_utc_offset_h"]).any():
        problems.append("server_time - time が server_utc_offset_h と合わない")
    hi = df[["open", "close", "low"]].max(axis=1)
    lo = df[["open", "close", "high"]].min(axis=1)
    n_bad = int(((df["high"] < hi) | (df["low"] > lo)).sum())
    if n_bad:
        problems.append(f"高値・安値が始値・終値と矛盾する足 {n_bad} 件")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        problems.append("0以下の価格がある")
    if problems:
        raise DataError(f"{name}: " + " / ".join(problems))


def prepare_h1(df: pd.DataFrame, start: str, known_until: pd.Timestamp | None = None) -> pd.DataFrame:
    """start 以降に絞り、未確定の足（終わりが known_until より後）を落とす。"""
    out = df[df["time"] >= pd.Timestamp(start, tz="UTC")]
    if known_until is not None:
        out = out[out["time"] + HOUR <= known_until]
    out = out.assign(n_h1=1)
    return out[BAR_COLUMNS].reset_index(drop=True)


def resample_server(h1: pd.DataFrame, hours: int) -> pd.DataFrame:
    """H1からサーバー時間区切りの上位足を作る（hours=4でH4、24でD1）。

    time は区切りの始まり（UTC）、server_time は同じ時刻のサーバー時間。n_h1 は含まれるH1の本数で、
    休場や週明けで本数が少ない足もMT5と同じくそのまま残す。
    最後の足は、区切りの終わりまでH1が届いていなければ未確定として落とす。
    """
    if hours == 1:
        return h1[BAR_COLUMNS].reset_index(drop=True)
    bucket = h1["server_time"].dt.floor(f"{hours}h")
    out = (
        h1.groupby(bucket, sort=True)
        .agg(
            first_time=("time", "first"),
            first_server=("server_time", "first"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            tick_volume=("tick_volume", "sum"),
            spread=("spread", "mean"),
            n_h1=("n_h1", "sum"),
        )
        .rename_axis("server_time")
        .reset_index()
    )
    # 区切りの最初のH1が欠けていても、足の時刻は区切りの始まりにそろえる
    out["time"] = out["first_time"] - (out["first_server"] - out["server_time"])
    last_end = h1["server_time"].iloc[-1] + HOUR
    if out["server_time"].iloc[-1] + pd.Timedelta(hours=hours) > last_end:
        out = out.iloc[:-1]
    return out[BAR_COLUMNS].reset_index(drop=True)


def expected_h1_times(start: pd.Timestamp, end: pd.Timestamp, session: dict[str, Any]) -> pd.DatetimeIndex:
    """start〜end（UTC、両端含む）で、週の取引時間内にあるH1の時刻。"""
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    local = idx.tz_convert(session["tz"])
    week_hour = local.dayofweek * 24 + local.hour
    o = session["open"]["weekday"] * 24 + session["open"]["hour"]
    c = session["close"]["weekday"] * 24 + session["close"]["hour"]
    if o < c:
        inside = (week_hour >= o) & (week_hour < c)
    else:  # 週をまたぐ（日曜夕方に開いて金曜夕方に閉じる）
        inside = (week_hour >= o) | (week_hour < c)
    return idx[inside]


def find_gaps(
    h1: pd.DataFrame,
    symbol: str,
    session: dict[str, Any],
    holidays: list[str],
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """取引時間内なのにH1が無い時刻を、連続する区間ごとにまとめる。

    end を渡すと、そこまでを期待範囲にする（他ペアより末尾が短いときに欠落として出すため）。
    """
    first = h1["time"].iloc[0]
    last = h1["time"].iloc[-1] if end is None else max(end, h1["time"].iloc[-1])
    missing = expected_h1_times(first, last, session).difference(pd.DatetimeIndex(h1["time"]))
    if len(missing) == 0:
        return pd.DataFrame(columns=GAP_COLUMNS)
    m = pd.Series(missing)
    run = (m.diff() != HOUR).cumsum()
    # サーバー時間は直前の足のずれ（UTC+2/+3）を使って求める
    offsets = (h1["server_time"] - h1["time"].dt.tz_localize(None)).set_axis(pd.DatetimeIndex(h1["time"]))
    rows = []
    for _, g in m.groupby(run):
        s, e = g.iloc[0], g.iloc[-1]
        off = offsets.asof(s)
        if pd.isna(off):
            off = offsets.iloc[0]
        days = pd.date_range((s + off).normalize(), (e + off).normalize(), freq="D")
        is_holiday = any(d.strftime("%m-%d") in holidays for d in days)
        rows.append(
            {
                "symbol": symbol,
                "start_utc": s,
                "end_utc": e,
                "start_server": (s + off).tz_localize(None),
                "missing_h1": len(g),
                "kind": GAP_HOLIDAY if is_holiday else GAP_UNKNOWN,
            }
        )
    return pd.DataFrame(rows, columns=GAP_COLUMNS)
