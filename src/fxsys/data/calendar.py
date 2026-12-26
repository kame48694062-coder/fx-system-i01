"""経済指標カレンダーの取り込み（T6）。fx-strategy-data の mt5/calendar.csv（MT5の経済カレンダー）を読む。

使い方: python -m fxsys.data.calendar --src ../fx-strategy-data/mt5
calendar.csv は UTF-16。time 列は「書き出した時点のサーバー時間のずれ」を全期間に当てた時刻で、
今のファイルは年間を通して UTC+2（夏も+3にならない。足データの server_time とは違う）。
ずれは config の data.calendar.utc_offset_hours に書き、発表時刻が決まっている指標（米雇用統計）で点検する。
tools/mt5/I01_ExportCalendar.mq5 で書き出したファイルには utc_offset_h 列（書き出した時点のずれ）があり、あればそれを使う。
ライブでは先の予定が要るので、calendar_coverage で「最後の予定が何日先まであるか」を見る（T10、docs/spec_mt5_reader.md）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from fxsys.config import ROOT, load_config
from fxsys.data.bars import DataError

RAW_COLUMNS = ["time", "country", "currency", "event", "importance"]
COLUMNS = ["time", "source_time", "currency", "importance", "event"]
OFFSET_COLUMN = "utc_offset_h"
FILE = "calendar.parquet"
MANIFEST = "calendar_manifest.json"


def read_calendar_csv(path: str | Path, utc_offset_hours: float, encoding: str = "utf-16") -> pd.DataFrame:
    """calendar.csv を読む。time は発表時刻（UTC、tz付き）、source_time は元の time 列（tzなし）。

    時刻の順（同じ時刻は元の並び順）に並べて返す。予想値や結果の列は使わないので落とす。
    """
    df = pd.read_csv(path, encoding=encoding)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"{path}: 列がない {missing}")
    source = pd.to_datetime(df["time"], format="%Y.%m.%d %H:%M")
    if OFFSET_COLUMN in df.columns:   # 書き出しスクリプトが入れた、書き出した時点のずれ（全行同じ値）
        offsets = df[OFFSET_COLUMN].dropna().unique()
        if len(offsets) != 1:
            raise DataError(f"{path}: {OFFSET_COLUMN} 列の値が1つに決まらない {sorted(offsets)[:5]}")
        utc_offset_hours = float(offsets[0])
    out = pd.DataFrame(
        {
            "time": (source - pd.Timedelta(hours=utc_offset_hours)).dt.tz_localize("UTC").astype("datetime64[ns, UTC]"),
            "source_time": source.astype("datetime64[ns]"),
            "currency": df["currency"].astype(str),
            "importance": df["importance"].astype(str),
            "event": df["event"].astype(str),
        }
    )
    if df[RAW_COLUMNS].isna().any().any():
        raise DataError(f"{path}: 欠損値がある")
    return out.sort_values("time", kind="stable").reset_index(drop=True)


def check_times(cal: pd.DataFrame, check: dict[str, Any]) -> float:
    """発表時刻が決まっている指標が、その現地時刻になっている割合。min_ratio 未満なら DataError。

    書き出し直したファイルで time 列のずれが変わっていたら（夏に書き出すと UTC+3 になりうる）、ここで止まる。
    """
    rows = cal[(cal["event"] == check["event"]) & (cal["currency"] == check["currency"])]
    if rows.empty:
        raise DataError(f"カレンダーに点検用の指標が無い {check['event']!r}")
    local = pd.DatetimeIndex(rows["time"]).tz_convert(check["tz"]).strftime("%H:%M")
    ratio = float((local == check["local_time"]).mean())
    if ratio < check["min_ratio"]:
        raise DataError(
            f"カレンダーの時刻がずれている: {check['event']} が {check['tz']} の {check['local_time']} になるのは {ratio:.0%}。"
            " data.calendar.utc_offset_hours を確認する"
        )
    return ratio


def run(src: str | Path, out_dir: str | Path, cfg: dict[str, Any]) -> dict[str, Any]:
    from fxsys.data.ingest import _source_commit

    c = cfg["data"]["calendar"]
    cal = read_calendar_csv(Path(src) / c["file"], c["utc_offset_hours"])
    ratio = check_times(cal, c["check"])
    cal = cal[cal["time"] >= pd.Timestamp(cfg["data"]["start"], tz="UTC")].reset_index(drop=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal.to_parquet(out_dir / FILE, index=False)
    manifest = {
        "source_repo": cfg["data_source"]["repo"],
        "source_file": f"{cfg['data_source']['dir']}/{c['file']}",
        "source_commit": _source_commit(Path(src)),
        "utc_offset_hours": c["utc_offset_hours"],
        "time_check_ratio": round(ratio, 4),
        "rows": len(cal),
        "first": cal["time"].iloc[0].isoformat(),
        "last": cal["time"].iloc[-1].isoformat(),
        "by_importance": {k: int(v) for k, v in cal["importance"].value_counts().sort_index().items()},
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def calendar_coverage(cal: pd.DataFrame, now_utc: pd.Timestamp, max_age_days: int,
                      importance: list[str] | None = None) -> dict[str, Any]:
    """カレンダーが今から何日先まであるか。days_ahead が max_age_days 未満なら stale（予定が切れている）。

    importance を渡すと、その重要度の予定だけで数える（新規を止めるのは重要度が高の指標なので）。
    """
    rows = cal if importance is None else cal[cal["importance"].isin(importance)]
    if rows.empty:
        return {"last": None, "days_ahead": None, "stale": True}
    last = rows["time"].max()
    days_ahead = (last - pd.Timestamp(now_utc)) / pd.Timedelta(days=1)
    return {"last": last, "days_ahead": float(days_ahead), "stale": bool(days_ahead < max_age_days)}


def load_live_calendar(path: str | Path, cfg: dict[str, Any]) -> pd.DataFrame:
    """MT5が書き出した calendar.csv をそのまま読む（ライブ用。T14）。data/processed の形と同じものを返す。

    時刻のずれは utc_offset_h 列（無ければ config の値）で直し、米雇用統計の時刻の点検（check_times）も行う。
    ファイルが無い、列が足りない、時刻がずれているときは DataError。
    """
    path = Path(path)
    if not path.is_file():
        raise DataError(f"経済カレンダーのファイルが無い: {path}")
    c = cfg["data"]["calendar"]
    cal = read_calendar_csv(path, c["utc_offset_hours"])
    check_times(cal, c["check"])
    return cal[cal["time"] >= pd.Timestamp(cfg["data"]["start"], tz="UTC")].reset_index(drop=True)[COLUMNS]


def load_calendar(processed_dir: str | Path | None = None) -> pd.DataFrame:
    """data/processed の経済指標カレンダー（time の昇順）。"""
    base = Path(processed_dir) if processed_dir is not None else ROOT / load_config()["data"]["processed_dir"]
    return pd.read_parquet(base / FILE)


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", required=True, help="fx-strategy-data の mt5/ へのパス")
    p.add_argument("--out", default=str(ROOT / cfg["data"]["processed_dir"]))
    args = p.parse_args()
    print(json.dumps(run(args.src, args.out, cfg), ensure_ascii=False))


if __name__ == "__main__":
    main()
