"""ライブの履歴（data/live/）にMT5の確定足を足す（T10）。docs/spec_mt5_reader.md。

- 履歴は data/processed の H1 と同じ形。最初は data/processed から写して作る
- 足すのは、履歴の最後より新しい確定足だけ。履歴にある足は書き換えない
- 履歴の最後の数日はMT5から取り直し、値が同じことを確かめる。違えば止まる（黙って直さない）
- 取引時間内なのに足が無い時刻は、欠落として返す（補完しない）
- 作りかけの足への備え（2026-12-28。docs/spec_mt5_reader.md 3.1）:
  - 足す前に少し待ってもう一度取り、値が同じ足だけを足す。値が動いている足は「まだ届いていない」として扱う
  - 閉じたばかりの足（live.run.revise_window_hours 以内）で、MT5のティック数が増えた食い違いだけは、
    MT5の値に置き直して続ける。置き直しは revised_bars.jsonl に前の値と一緒に残し、通知する
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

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
SETTLE_COLUMNS = PRICE_COLUMNS + ["tick_volume"]   # 2回の読み取りで、これが同じなら「値が落ち着いた」とみなす
REVISED_LOG = "revised_bars.jsonl"                 # 置き直した足の、前の値と新しい値（history_dir の中）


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
    revised: tuple[dict[str, Any], ...] = ()   # MT5の値に置き直した、閉じたばかりの足（前の値と新しい値）
    unsettled: int = 0                      # 2回の読み取りで値が違った足の本数（足さず、置き直さず、次の回に回す）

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


def _differs(a: pd.DataFrame, b: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """同じ並びの2つの表で、columns のどれかが違う行。"""
    return ~np.isclose(a[columns].to_numpy(dtype="float64"), b[columns].to_numpy(dtype="float64"),
                       rtol=0.0, atol=PRICE_TOL).all(axis=1)


def mismatched_times(hist: pd.DataFrame, fetched: pd.DataFrame) -> pd.DatetimeIndex:
    """履歴にある足のうち、MT5の値（始値・高値・安値・終値）が履歴と違う足の時刻。"""
    old = fetched[fetched["time"].isin(hist["time"])]
    if old.empty:
        return pd.DatetimeIndex([], tz="UTC")
    known = hist.set_index("time").loc[old["time"]].reset_index()
    return pd.DatetimeIndex(old["time"][_differs(old, known, PRICE_COLUMNS)])


def needs_confirm(hist: pd.DataFrame, fetched: pd.DataFrame) -> bool:
    """足す足か、履歴と値が違う足があるか（あれば、少し待ってもう一度取って確かめる）。"""
    return bool((fetched["time"] > hist["time"].iloc[-1]).any()) or len(mismatched_times(hist, fetched)) > 0


def _unsettled_times(fetched: pd.DataFrame, confirm: pd.DataFrame | None, times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """times のうち、2回目の読み取り confirm に無いか、値・ティック数が1回目と違う足。"""
    if confirm is None or len(times) == 0:
        return pd.DatetimeIndex([], tz="UTC")
    a = fetched.set_index("time").loc[times, SETTLE_COLUMNS]
    b = confirm.drop_duplicates("time").set_index("time")[SETTLE_COLUMNS].reindex(times)
    gone = b.isna().any(axis=1).to_numpy()
    moved = np.zeros(len(times), dtype=bool)
    moved[~gone] = _differs(a[~gone], b[~gone], SETTLE_COLUMNS)
    return times[gone | moved]


def append_bars(
    hist: pd.DataFrame,
    fetched: pd.DataFrame,
    symbol: str,
    session: Mapping[str, Any],
    holidays: list[str],
    max_catchup_bars: int | None,
    expected_until: pd.Timestamp | None = None,
    confirm: pd.DataFrame | None = None,
    revise_from: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, AppendResult]:
    """履歴 hist に、MT5から取った確定足 fetched（rates_to_bars の結果）の新しい分を足す。

    expected_until は、欠落を数える範囲の終わり（その時刻に始まる足まで）。渡さなければ足した最後の足まで。
    confirm は、少し待ってからもう一度取った確定足。渡すと、1回目と値・ティック数が違う足（作りかけ）は
    足さず、それより後ろの足も足さない（次の回に回す。欠落として出るので、毎時の判定は進まない）。
    revise_from を渡すと、その時刻以降に閉じた足に限り、MT5のティック数が履歴より増えた食い違いを
    MT5の値に置き直す（作りかけで保存された足が、あとで確定した場合）。それ以外の食い違いは今までどおり止まる
    （ただし confirm と値が違う足は、MT5が同期の途中なので止まらずに次の回に回す。履歴は変えない）。
    """
    last = hist["time"].iloc[-1]
    _validate_new(fetched, symbol)

    old = fetched[fetched["time"] <= last]
    known = hist.set_index("time")
    extra = old[~old["time"].isin(known.index)]
    if len(extra):
        raise HistoryError(
            f"{symbol}: 履歴に無い過去の足がMT5に {len(extra)} 本ある（最初 {extra['time'].iloc[0]}）。"
            " data/processed を作り直してから履歴を作り直す"
        )
    bad = mismatched_times(hist, old)
    revisable = pd.DatetimeIndex([], tz="UTC")
    if len(bad) and revise_from is not None:
        got = old.set_index("time").loc[bad]
        more_ticks = got["tick_volume"].to_numpy() > known.loc[bad, "tick_volume"].to_numpy()
        recent = (bad + HOUR) >= pd.Timestamp(revise_from)
        revisable = bad[more_ticks & recent]
    new = fetched[fetched["time"] > last]
    # 少し待って取り直すと値が違う足（MT5がまだ受け取り終えていない）は、足さず、置き直さず、次の回に回す
    moving = _unsettled_times(fetched, confirm, bad.union(pd.DatetimeIndex(new["time"])))
    fatal = bad.difference(revisable).difference(moving)
    if len(fatal):
        raise HistoryError(f"{symbol}: 履歴とMT5で値が違う足が {len(fatal)} 本ある（最初 {fatal[0]}）")
    if len(moving):
        revisable = revisable.difference(moving)
        new = new[new["time"] < moving[moving > last].min()] if (moving > last).any() else new
    if max_catchup_bars is not None and len(new) > max_catchup_bars:
        raise CatchupLimitError(
            f"{symbol}: 足す足が {len(new)} 本で、上限 {max_catchup_bars} 本を超えた（履歴の最後 {last}）"
        )

    base = hist[BAR_COLUMNS]
    revised: list[dict[str, Any]] = []
    if len(revisable):
        base = base.copy()
        got = old.set_index("time")
        for t in revisable:
            row = base["time"] == t
            before = base.loc[row, SETTLE_COLUMNS].iloc[0]
            revised.append({"symbol": symbol, "time": t.isoformat(),
                            "old": {c: float(before[c]) for c in SETTLE_COLUMNS},
                            "new": {c: float(got.at[t, c]) for c in SETTLE_COLUMNS}})
            for c in BAR_COLUMNS:
                if c != "time":
                    base.loc[row, c] = got.at[t, c]
    merged = pd.concat([base, new[BAR_COLUMNS]], ignore_index=True) if len(new) else base
    if not merged["time"].is_monotonic_increasing or merged["time"].duplicated().any():
        raise HistoryError(f"{symbol}: 足したあとの time が昇順でない、または重複がある")

    # 欠落は「履歴の最後の足」から後ろだけを見る（それより前は docs/data_gaps.md にある）
    tail = merged[merged["time"] >= last]
    gaps = find_gaps(tail, symbol, dict(session), holidays, end=expected_until)
    result = AppendResult(symbol=symbol, added=len(new), last=merged["time"].iloc[-1],
                          overlap_checked=len(old), gaps=gaps[GAP_COLUMNS], revised=tuple(revised),
                          unsettled=len(moving))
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
    sleep: Callable[[float], None] | None = None,
) -> dict[str, AppendResult]:
    """全ペアの履歴にMT5の確定足を足して保存する。どれか1ペアでも止まる条件に当たれば、何も保存しない。

    max_catchup_bars に None を渡すと上限なし（最初に履歴を作るときなど、人が確かめて使う）。
    sleep を渡すと、足す足か値の違う足があるときに live.run.settle_wait_sec だけ待ってもう一度取り、
    値が動いている足（作りかけ）を足さない。渡さなければ1回の読み取りで足す（過去の足を与える確認用）。
    """
    now_utc = pd.Timestamp(now_utc)
    if now_utc.tzinfo is None:
        raise ValueError("now_utc はタイムゾーン付き（UTC）で渡す")
    history_dir = Path(history_dir) if history_dir is not None else ROOT / settings.history_dir
    limit = settings.max_catchup_bars if max_catchup_bars == "settings" else max_catchup_bars
    data_cfg = cfg["data"]
    expected_until = last_closed_bar_time(now_utc)
    revise_from = (now_utc - pd.Timedelta(hours=settings.revise_window_hours)
                   if settings.revise_window_hours > 0 else None)

    def fetch(symbol: str, start: pd.Timestamp) -> pd.DataFrame:
        bars = rates_to_bars(reader.rates_h1(symbol, start, now_utc + FETCH_AHEAD), now_utc)
        return bars[bars["time"] >= start]

    hists = {s: load_history(history_dir, s) for s in settings.symbols}
    starts = {s: h["time"].iloc[-1] - OVERLAP for s, h in hists.items()}
    first = {s: fetch(s, starts[s]) for s in settings.symbols}
    second: dict[str, pd.DataFrame] = {}
    if sleep is not None and settings.settle_wait_sec > 0:
        todo = [s for s in settings.symbols if needs_confirm(hists[s], first[s])]
        if todo:
            sleep(settings.settle_wait_sec)
            second = {s: fetch(s, starts[s]) for s in todo}   # 確定足の範囲は1回目と同じ now_utc で切る

    merged: dict[str, pd.DataFrame] = {}
    results: dict[str, AppendResult] = {}
    for symbol in settings.symbols:
        merged[symbol], results[symbol] = append_bars(
            hists[symbol], first[symbol], symbol, data_cfg["session"], data_cfg["holidays"], limit, expected_until,
            confirm=second.get(symbol), revise_from=revise_from,
        )
    revised = [dict(r, saved_at=now_utc.isoformat()) for res in results.values() for r in res.revised]
    if revised:   # 前の値を先に残してから、履歴を書き換える
        with (history_dir / REVISED_LOG).open("a", encoding="utf-8") as f:
            for r in revised:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for symbol, df in merged.items():
        if results[symbol].added or results[symbol].revised:
            _write_atomic(df, history_path(history_dir, symbol))
    return results
