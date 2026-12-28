"""毎時の判定（T11。空運転の中身）。決まりは docs/spec_hourly.md。発注はしない。

1回の流れ: 口座がデモか確かめる → MT5の確定足を履歴に足す → 足がそろっているか確かめる →
全履歴を計算し直して台帳を作る → この時刻にすること（新規・決済・見送り）とあるべきポジションを出す →
新規にロットを付け、有効証拠金での停止・最小ロット未満の新規を外す（T12。docs/spec_lot_stops.md）→ ログに書く。
足がまだ届いていないときは判定を進めず、status=retry を返す（run_hourly_with_retry が待って取り直す）。
"""
from __future__ import annotations

import json
import time as _time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from fxsys.config import ROOT
from fxsys.data.calendar import calendar_coverage, load_calendar
from fxsys.execution.history import AppendResult, load_history, update_history
from fxsys.execution.ledger import (
    EVENT_ENTER,
    EVENT_EXIT,
    EVENT_STOPPED,
    STATUS_OPEN,
    Forming,
    build_ledger,
)
from fxsys.execution.mt5_reader import AccountInfo, MT5Reader, ensure_demo, server_to_utc
from fxsys.execution.settings import LiveSettings
from fxsys.execution.sizing import account_basis, calc_lot
from fxsys.execution.stops import StopStatus, update_stops
from fxsys.risk.portfolio import RiskLimits

STATUS_OK = "ok"
STATUS_RETRY = "retry"
BLOCK_CALENDAR = "calendar_stale"
LOG_NAME = "hourly_{month}.jsonl"
ACTION_COLUMNS = ["event", "rule", "pair", "side", "signal_time", "entry_time", "entry_price", "sl_pips",
                  "sl_price", "tp_price", "exit_reason", "exit_price", "pnl_pips", "taken", "skip_reason", "blocked"]
LOT_COLUMNS = ["lot", "risk_money"]   # size_and_block が actions に足す列（T12）
POSITION_COLUMNS = ["rule", "pair", "side", "signal_time", "entry_time", "entry_price", "sl_price", "tp_price",
                    "sl_pips", "taken", "skip_reason"]


@dataclass
class HourlyResult:
    asof: pd.Timestamp                    # 今動いているH1の始まり（UTC）。これより前の足だけで判定した
    now_utc: pd.Timestamp
    status: str                           # ok / retry
    reason: str = ""                      # retry の理由
    mode: str = "dry_run"
    market_open: bool = False             # MT5に、今動いている足があるか
    appended: dict[str, AppendResult] = field(default_factory=dict, repr=False)
    calendar: dict[str, Any] = field(default_factory=dict)
    ledger: pd.DataFrame | None = field(default=None, repr=False)
    actions: pd.DataFrame | None = field(default=None, repr=False)     # この時刻にすること・分かったこと
    positions: pd.DataFrame | None = field(default=None, repr=False)   # あるべきポジション（見送った仮想の取引を含む）
    attempts: int = 1
    account: dict[str, Any] = field(default_factory=dict)   # 通貨、残高、有効証拠金、設計の前提の残高を下回るか
    stops: dict[str, Any] = field(default_factory=dict)     # 有効証拠金での停止の判定（T12）
    spread_pips: dict[str, float] = field(default_factory=dict)   # 売買するペアの、実行した時点のスプレッド（T13。記録用）

    def to_record(self) -> dict[str, Any]:
        """ログの1行（JSON）にする中身。"""
        rec: dict[str, Any] = {
            "asof": _iso(self.asof), "now_utc": _iso(self.now_utc), "status": self.status, "reason": self.reason,
            "mode": self.mode, "market_open": self.market_open, "attempts": self.attempts,
            "bars": {s: {"added": r.added, "last": _iso(r.last), "missing_h1": r.missing_h1,
                         "unknown_gaps": r.unknown_gaps, "unsettled": r.unsettled,
                         "revised": list(r.revised)} for s, r in self.appended.items()},
            "calendar": {k: (_iso(v) if isinstance(v, pd.Timestamp) else v) for k, v in self.calendar.items()},
            "account": self.account, "stops": self.stops, "spread_pips": self.spread_pips,
        }
        if self.status == STATUS_OK:
            rec["actions"] = _rows(self.actions)
            rec["positions"] = _rows(self.positions)
        return rec


def _iso(t: Any) -> str | None:
    return None if t is None or pd.isna(t) else pd.Timestamp(t).isoformat()


def _rows(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso", force_ascii=False))


def forming_bars(reader: MT5Reader, symbols: tuple[str, ...], asof: pd.Timestamp) -> dict[str, Forming | None]:
    """ペアごとの、今動いているH1（asof に始まる足）。MT5にまだ無ければ None。使うのは時刻と始値だけ。"""
    out: dict[str, Forming | None] = {}
    for s in symbols:
        rates = reader.rates_h1(s, asof - pd.Timedelta(hours=2), asof + pd.Timedelta(days=1))
        out[s] = None
        for ts, price in zip(rates["time"].astype("int64"), rates["open"].astype("float64")):
            if server_to_utc(int(ts)) == asof:
                out[s] = Forming(time=asof, server_time=pd.Timestamp(int(ts), unit="s"), open=float(price))
    return out


def current_spreads(reader: MT5Reader, symbols: tuple[str, ...], cfg: Mapping[str, Any]) -> dict[str, float]:
    """売買するペアの今のスプレッド（pips）。記録するだけで、判定には使わない（判定のコストは config の cost）。"""
    out: dict[str, float] = {}
    for s in symbols:
        info = reader.symbol(s)
        out[s] = round(info.spread_points * info.point / float(cfg["pip_size"][s]), 2)
    return out


def not_ready(appended: Mapping[str, AppendResult], forming: Mapping[str, Forming | None]) -> str:
    """判定を進めてはいけない理由（進めてよければ空）。

    - 取引時間内なのに届いていない確定足がある（休場に当たらない欠落）
    - 今動いている足が、一部のペアにしか無い（残りのペアはまだ最新まで届いていない）
    - 少し待って取り直すと値が違う足がある（MT5がまだ受け取り終えていない。docs/spec_mt5_reader.md 3.1）
    """
    moving = [s for s, r in appended.items() if r.unsettled > 0]
    if moving:
        return "MT5の値がまだ動いている確定足がある: " + ", ".join(f"{s}（{appended[s].unsettled}本）" for s in moving)
    late = [s for s, r in appended.items() if r.unknown_gaps > 0]
    if late:
        return "確定足がまだ届いていない: " + ", ".join(
            f"{s}（{appended[s].missing_h1}本、最後 {appended[s].last:%m-%d %H:%M}）" for s in late)
    have = [s for s, f in forming.items() if f is not None]
    if have and len(have) < len(forming):
        return "今の足がまだ届いていないペアがある: " + ", ".join(s for s, f in forming.items() if f is None)
    return ""


def split_actions(ledger: pd.DataFrame, block_new: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    """台帳から、この時刻にすること・分かったこと（actions）と、あるべきポジション（positions）を取り出す。

    block_new が空でなければ、この時刻の新規（enter）に blocked としてその理由を付け、あるべきポジションから外す。
    """
    actions = ledger[ledger["event"].isin([EVENT_ENTER, EVENT_EXIT, EVENT_STOPPED])].copy()
    actions["blocked"] = ""
    if block_new:
        actions.loc[(actions["event"] == EVENT_ENTER) & actions["taken"], "blocked"] = block_new
    enter = actions["event"] == EVENT_ENTER
    for col in ("exit_reason", "exit_price", "pnl_pips"):   # 入ったばかりの取引に、決済の値は無い
        actions[col] = actions[col].astype(object).where(~enter, None)
    positions = ledger[ledger["status"] == STATUS_OPEN].copy()
    if block_new:
        blocked_keys = set(map(tuple, actions.loc[actions["blocked"] != "", ["rule", "signal_time"]].to_numpy()))
        keep = pd.Series([(r, t) not in blocked_keys for r, t in zip(positions["rule"], positions["signal_time"])],
                         index=positions.index, dtype=bool)   # 空のときも「行の選び方」として渡す
        positions = positions.loc[keep]
    return actions[ACTION_COLUMNS].reset_index(drop=True), positions[POSITION_COLUMNS].reset_index(drop=True)


def size_and_block(
    actions: pd.DataFrame,
    positions: pd.DataFrame,
    reader: MT5Reader,
    account: AccountInfo,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    stop_reason: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """この時刻の新規（口座で取るもの）にロットを付け、ライブだけの理由で入らないものに blocked を付ける（T12）。

    - lot・risk_money: MT5の残高と銘柄の情報から出したロットと、損切りに届いたときの損失（口座の通貨）
    - blocked: すでに理由があればそのまま。無ければ、有効証拠金での停止（stop_reason）、最小ロット未満の順に付ける
    blocked が付いた取引は、あるべきポジションから外す（台帳には残り、仮想の取引として決済まで追われる）。
    """
    actions = actions.copy()
    actions["lot"] = float("nan")
    actions["risk_money"] = float("nan")
    basis = account_basis(account, settings.lot)
    risk = float(settings.risk["risk_per_trade"])
    newly_blocked = set()
    for i in actions.index[(actions["event"] == EVENT_ENTER) & actions["taken"]]:
        pair = actions.at[i, "pair"]
        res = calc_lot(basis, risk, float(actions.at[i, "sl_pips"]), reader.symbol(pair),
                       float(cfg["pip_size"][pair]), settings.lot)
        actions.at[i, "lot"], actions.at[i, "risk_money"] = res.lot, res.risk_money
        if actions.at[i, "blocked"] == "":
            actions.at[i, "blocked"] = stop_reason or res.skip_reason
            if actions.at[i, "blocked"]:
                newly_blocked.add((actions.at[i, "rule"], actions.at[i, "signal_time"]))
    if newly_blocked:
        keep = pd.Series([(r, t) not in newly_blocked for r, t in zip(positions["rule"], positions["signal_time"])],
                         index=positions.index, dtype=bool)
        positions = positions.loc[keep].reset_index(drop=True)
    return actions, positions


def run_hourly(
    reader: MT5Reader,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    now_utc: pd.Timestamp,
    history_dir: str | Path | None = None,
    calendar: pd.DataFrame | None = None,
    log_dir: str | Path | None = None,
    write_log: bool = True,
    sleep: Callable[[float], None] | None = None,
) -> HourlyResult:
    """毎時の判定を1回行う。発注はしない（発注と照合はT15）。

    sleep を渡すと、足を足す前に少し待って取り直し、値が動いている足を入れない（update_history）。

    履歴とMT5の値が合わない、足す足が上限を超えた、口座がデモでない、のときは例外で止まる（通知はT13）。
    """
    now_utc = pd.Timestamp(now_utc)
    if now_utc.tzinfo is None:
        raise ValueError("now_utc はタイムゾーン付き（UTC）で渡す")
    account = reader.account()
    ensure_demo(account, settings.allowed_trade_modes)
    history_dir = Path(history_dir) if history_dir is not None else ROOT / settings.history_dir
    asof = now_utc.floor("h")
    if calendar is None and cfg["filters"]["news_calendar"]:
        calendar = load_calendar()

    appended = update_history(reader, settings, cfg, now_utc, history_dir=history_dir, sleep=sleep)
    forming = forming_bars(reader, settings.symbols, asof)
    result = HourlyResult(asof=asof, now_utc=now_utc, status=STATUS_OK, mode=settings.mode, appended=appended,
                          market_open=any(f is not None for f in forming.values()))
    if calendar is not None:
        result.calendar = calendar_coverage(calendar, now_utc, settings.calendar_max_age_days,
                                            list(cfg["filters"]["news_importance"]))
    result.account = {"currency": account.currency, "balance": account.balance, "equity": account.equity,
                      "below_design": bool(account.balance < settings.min_balance_design)}
    result.spread_pips = current_spreads(reader, settings.trade_symbols, cfg)
    stops: StopStatus = update_stops(history_dir, account, now_utc, RiskLimits.from_config(dict(cfg)),
                                     settings.stop_basis)
    result.stops = stops.to_record()
    result.reason = not_ready(appended, forming)
    if result.reason:
        result.status = STATUS_RETRY
    else:
        h1 = {s: load_history(history_dir, s) for s in settings.symbols}
        result.ledger = build_ledger(h1, cfg, calendar, asof, forming)
        stale = bool(result.calendar.get("stale", False)) and settings.calendar_on_stale == "block_new"
        actions, positions = split_actions(result.ledger, BLOCK_CALENDAR if stale else "")
        result.actions, result.positions = size_and_block(actions, positions, reader, account, settings, cfg,
                                                          stops.block_reason)
    if write_log:
        append_log(result, Path(log_dir) if log_dir is not None else ROOT / settings.log_dir)
    return result


def run_hourly_with_retry(
    reader: MT5Reader,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    clock: Callable[[], pd.Timestamp] = lambda: pd.Timestamp.now(tz="UTC"),
    sleep: Callable[[float], None] = _time.sleep,
    **kwargs: Any,
) -> HourlyResult:
    """足がそろうまで、待って取り直す（live.run.data_retries 回まで）。そろわなければ status=retry のまま返す。

    取り直しているあいだに次の足の時刻になったら、そこでやめる（次の毎時の実行に任せる）。
    """
    first = clock()
    kwargs.setdefault("sleep", sleep)   # 足す前の取り直しにも同じ待ち方を使う
    result = run_hourly(reader, settings, cfg, first, **kwargs)
    while result.status == STATUS_RETRY and result.attempts <= settings.data_retries:
        sleep(settings.data_retry_wait_sec)
        now = clock()
        if now.floor("h") != first.floor("h"):
            break
        attempts = result.attempts + 1
        result = run_hourly(reader, settings, cfg, now, **kwargs)
        result.attempts = attempts
    return result


def append_log(result: HourlyResult, log_dir: Path) -> Path:
    """毎時の結果を、月ごとのファイルに1行のJSONで足す。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / LOG_NAME.format(month=f"{result.asof:%Y%m}")
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result.to_record(), ensure_ascii=False) + "\n")
    return path


def describe(result: HourlyResult) -> list[str]:
    """人が読む形の要約（通知の文面はT13で作る）。"""
    lines = [f"{result.asof:%Y-%m-%d %H:%M} UTC  {result.status}  市場={'開' if result.market_open else '閉'}"]
    if result.stops.get("block"):
        lines.append(f"  有効証拠金での停止: {result.stops['block']}（日 {result.stops['day_change']:+.2%}、"
                     f"月 {result.stops['month_change']:+.2%}、最高値から −{result.stops['drawdown']:.2%}）")
    if result.status != STATUS_OK:
        return lines + [f"  判定を進めない: {result.reason}"]
    label = {EVENT_ENTER: "新規", EVENT_EXIT: "決済", EVENT_STOPPED: "損切り・利確"}
    for a in result.actions.itertuples():
        side = "買い" if a.side > 0 else "売り"
        if a.event == EVENT_ENTER:
            what = f"入る {a.lot:.2f}ロット" if a.taken and not a.blocked else f"見送り（{a.blocked or a.skip_reason}）"
            lines.append(f"  {label[a.event]} {a.rule} {a.pair} {side} 損切り幅 {a.sl_pips:.1f}pips → {what}")
        else:
            kind = "口座" if a.taken else "仮想"
            lines.append(f"  {label[a.event]} {a.rule} {a.pair} {side}（{kind}） {a.exit_reason} {a.pnl_pips:+.1f}pips")
    held = result.positions
    lines.append(f"  あるべきポジション: 口座 {int(held['taken'].sum())}、仮想 {int((~held['taken']).sum())}")
    return lines
