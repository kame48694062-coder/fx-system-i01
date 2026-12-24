"""口座全体のリスク管理（T7）。決まりは docs/spec_walkforward.md、数値は config の risk と backtest.risk_day_boundary。

各ルールの取引一覧（約定シミュレータの出力）を時刻順に並べ、口座として取るかどうかを決める。
- 1取引のリスクは、エントリー時点の残高 × risk_per_trade。損益(金額) = リスク額 × r_multiple
- 同時ポジションの上限（口座全体、同じペアの同じ方向）
- 日次・月次の損失で、その日・その月の新規を止める。最大ドローダウンで以後の新規をすべて止める
判定に使うのは、エントリーの時刻までに決済が済んだ取引の損益だけ（含み損益は見ない。先読みなし）。
見送った取引は一覧から外すだけで、ルール側の動きは変えない（環境フィルターの shadow と同じ。
見送った取引が続くあいだ、そのルールは次のシグナルで入らない）。保有中のポジションは止めても閉じない。
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

SKIP_TOTAL = "max_total"
SKIP_SAME = "max_same_pair_dir"
SKIP_DAILY = "daily_stop"
SKIP_MONTHLY = "monthly_stop"
SKIP_HALT = "dd_halt"
SKIP_REASONS = (SKIP_TOTAL, SKIP_SAME, SKIP_DAILY, SKIP_MONTHLY, SKIP_HALT)
PORTFOLIO_COLUMNS = ["taken", "skip_reason", "balance_at_entry", "pnl_money", "risk_day"]
START_BALANCE = 1.0   # 残高は開始時を1とした比で持つ（成績は割合だけで決まる）


@dataclass(frozen=True)
class RiskLimits:
    risk_per_trade: float
    max_total: int
    max_same_pair_dir: int
    daily_loss_stop: float
    monthly_loss_stop: float
    max_drawdown_halt: float
    day_tz: str
    day_hour: int

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "RiskLimits":
        """設定全体から作る。上限と停止は risk（docs/decisions.md の値）、日の区切りは backtest.risk_day_boundary。"""
        risk_cfg, day = cfg["risk"], cfg["backtest"]["risk_day_boundary"]
        return cls(
            risk_per_trade=float(risk_cfg["risk_per_trade"]),
            max_total=int(risk_cfg["max_positions_total"]),
            max_same_pair_dir=int(risk_cfg["max_positions_same_pair_same_dir"]),
            daily_loss_stop=float(risk_cfg["daily_loss_stop"]),
            monthly_loss_stop=float(risk_cfg["monthly_loss_stop"]),
            max_drawdown_halt=float(risk_cfg["max_drawdown_halt"]),
            day_tz=str(day["tz"]),
            day_hour=int(day["hour"]),
        )


def risk_day(times: pd.Series, limits: RiskLimits) -> pd.Series:
    """時刻が属する取引日（日付）。day_tz の day_hour 時に日付が変わる（NY17時以降は翌日）。"""
    local = pd.DatetimeIndex(times).tz_convert(limits.day_tz).tz_localize(None)
    shifted = local + pd.Timedelta(hours=24 - limits.day_hour)
    return pd.Series(shifted.normalize(), index=times.index)


EXIT_KNOWN = ("bar_close", "bar_start")
INTRABAR_REASONS = ("sl", "tp")   # 足の途中で約定する決済（simulator の EXIT_SL・EXIT_TP）


def exit_known_time(trades: pd.DataFrame, tf_hours: pd.Series, mode: str = "bar_close") -> pd.Series:
    """決済が分かった時刻（口座の計算に渡す決済時刻）。

    約定シミュレータの exit_time は、損切り・利確でも「届いた足の始まり」。そのまま使うと、その足の途中に
    入る別の取引から見て、まだ起きていない決済が済んだものとして数えられる。bar_close は、損切り・利確を
    届いた足が閉じた時刻（exit_time ＋ 足の長さ）にする。決済シグナル・時間切れは次の足の始まりで約定する
    ので、そのまま。bar_start は 2026-12-24 までの数え方（exit_time のまま。比較用）。
    """
    if mode not in EXIT_KNOWN:
        raise ValueError(f"backtest.portfolio_exit_known が不明 {mode!r}")
    out = trades["exit_time"].copy()
    if mode == "bar_close":
        intrabar = trades["exit_reason"].isin(INTRABAR_REASONS)
        out[intrabar] = trades.loc[intrabar, "exit_time"] + pd.to_timedelta(tf_hours[intrabar], unit="h")
    return out


def run_portfolio(trades: pd.DataFrame, limits: RiskLimits, enforce: bool = True, halt: bool = True) -> pd.DataFrame:
    """取引一覧に、口座として取ったか（taken）と金額の損益を付けて返す（entry_time の順）。

    enforce=False なら上限と停止をかけず、全部取る（ロットの計算だけ行う）。
    halt=False なら、最大ドローダウンに届いても止めずに続ける（上限と日次・月次の停止はかける）。
    どの場合も、最大ドローダウンに最初に届いた決済の時刻を 返り値の attrs["halt_time"] に入れる（届かなければ NaT）。
    列: taken、skip_reason（取ったら空）、balance_at_entry、pnl_money（開始残高を1とした金額。
    見送りは0）、risk_day（決済が属する取引日）。同じ時刻の決済とエントリーは、決済を先に処理する。
    """
    need = ["pair", "side", "entry_time", "exit_time", "r_multiple"]
    missing = [c for c in need if c not in trades.columns]
    if missing:
        raise ValueError(f"run_portfolio: 列がない {missing}")
    t = trades.sort_values("entry_time", kind="stable").reset_index(drop=True)
    n = len(t)
    entry_ns = pd.DatetimeIndex(t["entry_time"]).as_unit("ns").asi8
    exit_ns = pd.DatetimeIndex(t["exit_time"]).as_unit("ns").asi8
    entry_day = risk_day(t["entry_time"], limits).to_numpy()
    exit_day = risk_day(t["exit_time"], limits).to_numpy()
    pair = t["pair"].to_numpy()
    side = t["side"].to_numpy()
    r = t["r_multiple"].to_numpy(dtype=float)

    taken = np.zeros(n, dtype=bool)
    reason = np.full(n, "", dtype=object)
    bal_at = np.full(n, np.nan)
    money = np.zeros(n)

    balance = peak = START_BALANCE
    halted = False
    halt_ns: int | None = None
    cur_day = cur_month = None
    day_start = month_start = balance
    open_heap: list[tuple[int, int]] = []   # (決済時刻, 行)

    def roll(day: np.datetime64) -> None:
        nonlocal cur_day, cur_month, day_start, month_start
        month = day.astype("datetime64[M]")
        if cur_day is None or day != cur_day:
            cur_day, day_start = day, balance
        if cur_month is None or month != cur_month:
            cur_month, month_start = month, balance

    def realize(until_ns: int | None) -> None:
        nonlocal balance, peak, halted, halt_ns
        while open_heap and (until_ns is None or open_heap[0][0] <= until_ns):
            when, j = heapq.heappop(open_heap)
            roll(exit_day[j])
            balance += money[j]
            peak = max(peak, balance)
            if 1 - balance / peak >= limits.max_drawdown_halt:
                halt_ns = when if halt_ns is None else halt_ns
                halted = enforce and halt

    for i in range(n):
        realize(entry_ns[i])
        roll(entry_day[i])
        why = ""
        if enforce:
            open_rows = [j for _, j in open_heap]
            if halted:
                why = SKIP_HALT
            elif balance / month_start - 1 <= -limits.monthly_loss_stop:
                why = SKIP_MONTHLY
            elif balance / day_start - 1 <= -limits.daily_loss_stop:
                why = SKIP_DAILY
            elif len(open_rows) >= limits.max_total:
                why = SKIP_TOTAL
            elif sum(1 for j in open_rows if pair[j] == pair[i] and side[j] == side[i]) >= limits.max_same_pair_dir:
                why = SKIP_SAME
        bal_at[i] = balance
        if why:
            reason[i] = why
            continue
        taken[i] = True
        money[i] = balance * limits.risk_per_trade * r[i]
        heapq.heappush(open_heap, (int(exit_ns[i]), i))
    realize(None)

    t["taken"] = taken
    t["skip_reason"] = reason
    t["balance_at_entry"] = bal_at
    t["pnl_money"] = money
    t["risk_day"] = exit_day
    t.attrs["halt_time"] = pd.NaT if halt_ns is None else pd.Timestamp(halt_ns, tz="UTC")
    return t
