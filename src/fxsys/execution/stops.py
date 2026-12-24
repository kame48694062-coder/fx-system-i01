"""有効証拠金での停止（T12）。決まりは docs/spec_live.md 5章と docs/spec_lot_stops.md。発注はしない。

毎時、MT5の有効証拠金（含み損益込み）を見て、次を判定する。値は config の risk（docs/decisions.md）。
- 日次: その取引日の最初の値から daily_loss_stop 以上減ったら、その日の新規を止める
- 月次: その月の最初の値から monthly_loss_stop 以上減ったら、その月の新規を止める
- 最大DD: これまでの最高値から max_drawdown_halt 以上減ったら、全停止。ユーザーが見直すまで再開しない
日と月の区切りはバックテストと同じ（backtest.risk_day_boundary、NY17時）。
状態（その日・その月の最初の値、最高値、停止の印）は data/live/risk_state.json に残し、PCが止まっても引き継ぐ。
止めるのは新規だけ。持っているポジションは閉じない（バックテストの口座のリスク管理と同じ）。
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from fxsys.execution.mt5_reader import AccountInfo
from fxsys.risk.portfolio import RiskLimits, risk_day

STATE_NAME = "risk_state.json"
STOP_DAILY = "live_daily_stop"
STOP_MONTHLY = "live_monthly_stop"
STOP_HALT = "live_dd_halt"
STATE_VERSION = 1


class StopStateError(RuntimeError):
    """停止の状態が読めない、または前提が崩れている。状態を勝手に作り直さずに止まる（全停止の印を消さないため）。"""


@dataclass
class StopState:
    currency: str
    basis: str                 # equity / balance
    day: str                   # 取引日（NY17時区切り）
    day_start: float           # その取引日に最初に見た値
    month: str                 # 取引日の属する月
    month_start: float         # その月に最初に見た値
    peak: float                # これまでに見た最高値
    peak_time: str
    daily_stop: bool = False   # 一度かかったら、その取引日のあいだは戻さない
    monthly_stop: bool = False
    halted: bool = False       # 最大DDの全停止。自動では戻さない
    halt_time: str | None = None
    last_value: float = 0.0
    last_time: str | None = None
    version: int = STATE_VERSION


@dataclass(frozen=True)
class StopStatus:
    """1回の判定の結果。"""
    value: float               # 判定に使った金額
    basis: str
    day: str
    day_change: float          # その取引日の最初からの変化（割合）
    month_change: float
    drawdown: float            # 最高値からの下落（割合、正の値）
    daily_stop: bool
    monthly_stop: bool
    halted: bool

    @property
    def block_reason(self) -> str:
        """新規を止める理由（止めなければ空）。重いものを先に返す。"""
        if self.halted:
            return STOP_HALT
        if self.monthly_stop:
            return STOP_MONTHLY
        if self.daily_stop:
            return STOP_DAILY
        return ""

    def to_record(self) -> dict[str, Any]:
        return {**asdict(self), "block": self.block_reason}


def state_path(history_dir: str | Path) -> Path:
    return Path(history_dir) / STATE_NAME


def load_state(path: Path) -> StopState | None:
    """状態を読む。ファイルが無ければ None（初回）。壊れていれば止まる。"""
    if not Path(path).is_file():
        return None
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("version") != STATE_VERSION:
            raise ValueError(f"version が {raw.get('version')!r}")
        return StopState(**raw)
    except (ValueError, TypeError) as e:
        raise StopStateError(f"停止の状態 {path} が読めない: {e}") from e


def save_state(path: Path, state: StopState) -> None:
    """書きかけのファイルを残さないよう、別名で書いてから置き換える。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(state), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def basis_value(account: AccountInfo, basis: str) -> float:
    if basis not in ("equity", "balance"):
        raise StopStateError(f"live.stops.basis が不明 {basis!r}")
    v = float(account.equity if basis == "equity" else account.balance)
    if not (math.isfinite(v) and v > 0):
        raise StopStateError(f"口座の金額が正でない ({basis}={v})")
    return v


def evaluate(state: StopState | None, account: AccountInfo, now_utc: pd.Timestamp, limits: RiskLimits,
             basis: str) -> tuple[StopState, StopStatus]:
    """今の口座の金額で状態を進め、停止を判定する（ファイルには触らない）。"""
    now_utc = pd.Timestamp(now_utc)
    value = basis_value(account, basis)
    day_ts = risk_day(pd.Series([now_utc]), limits).iloc[0]
    day, month, now_s = f"{day_ts:%Y-%m-%d}", f"{day_ts:%Y-%m}", now_utc.isoformat()
    if state is None:
        state = StopState(currency=account.currency, basis=basis, day=day, day_start=value, month=month,
                          month_start=value, peak=value, peak_time=now_s)
    else:
        state = StopState(**asdict(state))
        if state.currency != account.currency or state.basis != basis:
            raise StopStateError(
                f"停止の状態は {state.currency}・{state.basis} で作られているが、今は {account.currency}・{basis}"
                "（口座か設定が変わった。状態のファイルを見直す）")
        if day < state.day:   # 同じ取引日の中の小さな戻り（時計合わせ、取り直し）は許す
            raise StopStateError(f"取引日が戻っている（前回 {state.day}、今回 {day}。PCの時計を確かめる）")
        if day != state.day:
            state.day, state.day_start, state.daily_stop = day, value, False
        if month != state.month:
            state.month, state.month_start, state.monthly_stop = month, value, False
    if value > state.peak:
        state.peak, state.peak_time = value, now_s
    day_change = value / state.day_start - 1
    month_change = value / state.month_start - 1
    drawdown = 1 - value / state.peak
    # バックテスト（run_portfolio）と同じ向きの比較。ちょうど基準の値でも止める
    state.daily_stop = state.daily_stop or day_change <= -limits.daily_loss_stop
    state.monthly_stop = state.monthly_stop or month_change <= -limits.monthly_loss_stop
    if not state.halted and drawdown >= limits.max_drawdown_halt:
        state.halted, state.halt_time = True, now_s
    state.last_value, state.last_time = value, now_s
    status = StopStatus(value=value, basis=basis, day=day, day_change=day_change, month_change=month_change,
                        drawdown=drawdown, daily_stop=state.daily_stop, monthly_stop=state.monthly_stop,
                        halted=state.halted)
    return state, status


def update_stops(history_dir: str | Path, account: AccountInfo, now_utc: pd.Timestamp, limits: RiskLimits,
                 basis: str) -> StopStatus:
    """状態を読み、判定して、書き戻す。毎時の判定（run_hourly）から呼ぶ。"""
    path = state_path(history_dir)
    state, status = evaluate(load_state(path), account, now_utc, limits, basis)
    save_state(path, state)
    return status


def clear_halt(history_dir: str | Path, account: AccountInfo, now_utc: pd.Timestamp, basis: str) -> StopState:
    """最大DDの全停止を解く。ユーザーが見直して再開を決めたときにだけ、手で呼ぶ（自動では呼ばない）。

    最高値は今の値に置き直す（そのままだと、次の判定ですぐにまた全停止になるため）。日次・月次の印は変えない。
    """
    path = state_path(history_dir)
    state = load_state(path)
    if state is None or not state.halted:
        raise StopStateError("全停止の状態ではない")
    value = basis_value(account, basis)
    state.halted, state.halt_time = False, None
    state.peak, state.peak_time = value, pd.Timestamp(now_utc).isoformat()
    save_state(path, state)
    return state
