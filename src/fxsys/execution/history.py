"""ライブの履歴（data/live/）にMT5の確定足を足す（T10）。docs/spec_mt5_reader.md。

- 履歴は data/processed の H1 と同じ形。最初は data/processed から写して作る
- 足すのは、履歴の最後より新しい確定足だけ。履歴にある足は書き換えない
- 履歴の最後の数日はMT5から取り直し、値が同じことを確かめる。違えば止まる（黙って直さない）
- 取引時間内なのに足が無い時刻は、欠落として返す（補完しない）
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fxsys.config import ROOT
from fxsys.data.bars import BAR_COLUMNS, GAP_COLUMNS, GAP_UNKNOWN, HOUR, DataError, find_gaps
from fxsys.execution.mt5_reader import MT5Reader, rates_to_bars
from fxsys.execution.settings import LiveSettings

OVERLAP = pd.Timedelta(days=2)      # 履歴の最後からこの分だけ戻って取り直す（sync_mt5.py と同じ）
FETCH_AHEAD = pd.Timedelta(days=1)  # サーバー時間のずれより十分先まで頼む
PRICE_COLUMNS = ["open", "high", "low", "close"]
PRICE_TOL = 1e-9


class HistoryError(DataError):
    """履歴とMT5の足が合わない。黙って直さずに止める。"""


class CatchupLimitError(HistoryError):
    """一度に足す足が上限（live.run.max_catchup_bars）を超えた。止めて通知する。"""


@dataclass(frozen=True)
class AppendResult:
    symbol: str
    added: int                              # 足した確定足の本数
    last: pd.Timestamp                      # 足したあとの最後の足（UTC）
    overlap_checked: int                    # 取り直して値を確かめた足の本数
    gaps: pd.DataFrame = field(repr=False)  # 足した範囲〜今までの欠落（列は GAP_COLUMNS）

    @property
    def missing_h1(self) -> int:
        return int(self.gaps["missing_h1"].sum())

    @property
    def unknown_gaps(self) -> int:
        """休場に当たらない欠落の区間数。0でなければ、足がまだ届いていないか、元データの欠け。"""
        return int((self.gaps["kind"] == GAP_UNKNOWN).sum())


def history_path(history_dir: str | Path, symbol: str) -> Path:
    return Path(history_dir) / f"{symbol}_H1.parquet"


def init_history(history_dir: str | Path, processed_dir: str | Path, symbols: tuple[str, ...] | list[str]) -> list[str]:
    """履歴がまだ無いペアについて、data/processed の H1 を写して作る。作ったペアを返す。"""
    history_dir = Path(history_dir)
    history_dir.mkdir(parents=True, exist_ok=True)
    created = []
    for s in symbols:
        dst = history_path(history_dir, s)
        if not dst.exists():
            src = Path(processed_dir) / f"{s}_H1.parquet"
            if not src.is_file():
                raise HistoryError(f"{s}: 元になる足が無い {src}")
            shutil.copyfile(src, dst)
            created.append(s)
    return created


def load_history(history_dir: str | Path, symbol: str) -> pd.DataFrame:
    return pd.read_parquet(history_path(history_dir, symbol))[BAR_COLUMNS]


def _write_atomic(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)   # 書いている途中で止まっても、元のファイルは壊れない


def _validate_new(bars: pd.DataFrame, symbol: str) -> None:
    problems = []
    if bars[BAR_COLUMNS].isna().any().any():
        problems.append("欠損値がある")
    if (bars["time"] != bars["time"].dt.floor("h")).any():
        problems.append("time が正時でない足がある")
    hi = bars[["open", "close", "low"]].max(axis=1)
    lo = bars[["open", "close", "high"]].min(axis=1)
    if ((bars["high"] < hi) | (bars["low"] > lo)).any():
        problems.append("高値・安値が始値・終値と矛盾する足がある")
    if (bars[PRICE_COLUMNS] <= 0).any().any():
        problems.append("0以下の価格がある")
    if problems:
        raise HistoryError(f"{symbol}: MT5の足が想定と違う: " + " / ".join(problems))


def append_bars(
    hist: pd.DataFrame,
    fetched: pd.DataFrame,
    symbol: str,
    session: Mapping[str, Any],
    holidays: list[str],
    max_catchup_bars: int | None,
    expected_until: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, AppendResult]:
    """履歴 hist に、MT5から取った確定足 fetched（rates_to_bars の結果）の新しい分を足す。

    expected_until は、欠落を数える範囲の終わり（その時刻に始まる足まで）。渡さなければ足した最後の足まで。
    """
    last = hist["time"].iloc[-1]
    _validate_new(fetched, symbol)

    old = fetched[fetched["time"] <= last]
    known = hist.set_index("time")[PRICE_COLUMNS]
    extra = old[~old["time"].isin(known.index)]
    if len(extra):
        raise HistoryError(
            f"{symbol}: 履歴に無い過去の足がMT5に {len(extra)} 本ある（最初 {extra['time'].iloc[0]}）。"
            " data/processed を作り直してから履歴を作り直す"
        )
    if len(old):
        diff = ~np.isclose(
            old[PRICE_COLUMNS].to_numpy(), known.loc[old["time"]].to_numpy(), rtol=0.0, atol=PRICE_TOL
        ).all(axis=1)
        if diff.any():
            raise HistoryError(
                f"{symbol}: 履歴とMT5で値が違う足が {int(diff.sum())} 本ある（最初 {old['time'][diff].iloc[0]}）"
            )

    new = fetched[fetched["time"] > last]
    if max_catchup_bars is not None and len(new) > max_catchup_bars:
        raise CatchupLimitError(
            f"{symbol}: 足す足が {len(new)} 本で、上限 {max_catchup_bars} 本を超えた（履歴の最後 {last}）"
        )
    merged = pd.concat([hist[BAR_COLUMNS], new[BAR_COLUMNS]], ignore_index=True) if len(new) else hist[BAR_COLUMNS]
    if not merged["time"].is_monotonic_increasing or merged["time"].duplicated().any():
        raise HistoryError(f"{symbol}: 足したあとの time が昇順でない、または重複がある")

    # 欠落は「履歴の最後の足」から後ろだけを見る（それより前は docs/data_gaps.md にある）
    tail = merged[merged["time"] >= last]
    gaps = find_gaps(tail, symbol, dict(session), holidays, end=expected_until)
    result = AppendResult(symbol=symbol, added=len(new), last=merged["time"].iloc[-1],
                          overlap_checked=len(old), gaps=gaps[GAP_COLUMNS])
    return merged.reset_index(drop=True), result


def last_closed_bar_time(now_utc: pd.Timestamp) -> pd.Timestamp:
    """now_utc の時点で確定している最後のH1の、始まりの時刻。"""
    return pd.Timestamp(now_utc).floor("h") - HOUR


def update_history(
    reader: MT5Reader,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    now_utc: pd.Timestamp,
    history_dir: str | Path | None = None,
    max_catchup_bars: int | None | str = "settings",
) -> dict[str, AppendResult]:
    """全ペアの履歴にMT5の確定足を足して保存する。どれか1ペアでも止まる条件に当たれば、何も保存しない。

    max_catchup_bars に None を渡すと上限なし（最初に履歴を作るときなど、人が確かめて使う）。
    """
    now_utc = pd.Timestamp(now_utc)
    if now_utc.tzinfo is None:
        raise ValueError("now_utc はタイムゾーン付き（UTC）で渡す")
    history_dir = Path(history_dir) if history_dir is not None else ROOT / settings.history_dir
    limit = settings.max_catchup_bars if max_catchup_bars == "settings" else max_catchup_bars
    data_cfg = cfg["data"]
    expected_until = last_closed_bar_time(now_utc)

    merged: dict[str, pd.DataFrame] = {}
    results: dict[str, AppendResult] = {}
    for symbol in settings.symbols:
        hist = load_history(history_dir, symbol)
        start = hist["time"].iloc[-1] - OVERLAP
        rates = reader.rates_h1(symbol, start, now_utc + FETCH_AHEAD)
        bars = rates_to_bars(rates, now_utc)
        bars = bars[bars["time"] >= start]
        merged[symbol], results[symbol] = append_bars(
            hist, bars, symbol, data_cfg["session"], data_cfg["holidays"], limit, expected_until
        )
    for symbol, df in merged.items():
        if results[symbol].added:
            _write_atomic(df, history_path(history_dir, symbol))
    return results
