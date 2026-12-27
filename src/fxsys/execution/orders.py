"""発注と照合（T15。デモ口座のみ）。決まりは docs/spec_orders.md。

毎時の判定（hourly.run_hourly）の結果と、MT5の実際のポジションを比べて動く。MT5に注文を送るのは
mt5_trader の入口だけで、ここは「何を送るか」を決めて、結果を覚える。

- 新規は、その足で入ると決まった取引だけ（遅れては入らない）。発注の直前に、最新の残高でロットを出し直す
- 損切り・利確は注文に付け、約定したら実際の約定価格から同じ幅に置き直す
- 台帳で終わった取引のポジションが残っていれば、成行で閉じる
- MT5側で先に閉じたポジション（損切り・利確・手動）は、閉じたものとして覚え、入り直さない
- 入らなかった取引（予定切れ・停止・発注の失敗・停止スイッチ・遅れ）も覚えておき、あとから入らない
- 目印（magic）の無いポジションには触らない

覚える場所は data/live/orders_state.json、記録は logs/live/orders_YYYYMM.jsonl。
"""
from __future__ import annotations

import json
import os
import time as _time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from fxsys.backtest.simulator import EXIT_SIGNAL, EXIT_SL, EXIT_TIME, EXIT_TP
from fxsys.execution.hourly import STATUS_OK, HourlyResult
from fxsys.execution.ledger import EVENT_ENTER
from fxsys.execution.mt5_reader import MT5Error, NotDemoAccountError, Position, ensure_demo
from fxsys.execution.mt5_trader import DEMO_ONLY, MT5Trader, TradeError, TradeResult
from fxsys.execution.notify import EV_ERROR, EV_ORDER, Message, reason_text
from fxsys.execution.settings import LiveSettings
from fxsys.execution.sizing import account_basis, calc_lot

STATE_VERSION = 1
LOG_NAME = "orders_{month}.jsonl"
ST_OPEN, ST_CLOSED, ST_MISSED = "open", "closed", "missed"
# 入らなかった理由（ST_MISSED の reason）。hourly の blocked の理由（calendar_stale など）もそのまま入る
MISS_FAILED = "order_failed"
MISS_KILL = "kill_switch"
MISS_LATE = "late"
MISS_DISABLED = "trade_disabled"
# 閉じた理由（ST_CLOSED の reason）
CLOSE_LEDGER = {EXIT_SIGNAL: "signal", EXIT_TIME: "time", EXIT_SL: "ledger_sl", EXIT_TP: "ledger_tp"}
CLOSE_GONE = "not_in_ledger"
CLOSE_BROKER = "broker_"   # ＋ sl / tp / other
CLOSE_SURPLUS = "surplus"
KEEP_DAYS = 60             # 終わった取引の覚えを残す日数

MISS_TEXT = {
    MISS_FAILED: "発注に失敗", MISS_KILL: "停止スイッチ（STOP ファイル）", MISS_LATE: "入る足を過ぎていた",
    MISS_DISABLED: "MT5の自動売買が許可されていない",
}
CLOSE_TEXT = {
    "signal": "決済シグナル", "time": "時間切れ", "ledger_sl": "台帳では損切りに届いた", "ledger_tp": "台帳では利確に届いた",
    CLOSE_GONE: "台帳に無い取引", CLOSE_BROKER + "sl": "損切り（MT5側）", CLOSE_BROKER + "tp": "利確（MT5側）",
    CLOSE_BROKER + "other": "MT5側で決済（手動など）", CLOSE_SURPLUS: "対応する取引が無い",
}


def miss_text(reason: str) -> str:
    return MISS_TEXT.get(reason) or reason_text(reason)


class OrdersDisabled(RuntimeError):
    """発注してはいけない状態で呼ばれた（空運転、判定が進んでいない など）。"""


@dataclass
class TradeState:
    rule: str
    pair: str
    side: int
    signal_time: str
    entry_time: str
    status: str                      # open / closed / missed
    reason: str = ""                 # missed・closed の理由
    ticket: int | None = None
    lot: float = 0.0
    fill_price: float | None = None
    fill_time: str | None = None
    sl: float | None = None
    tp: float | None = None
    bt_entry_price: float | None = None   # バックテスト側のエントリー価格（次の足の始値）
    entry_diff_pips: float | None = None  # 約定価格 − バックテスト側の価格（不利な向きが正。スプレッドを含む）
    spread_pips: float | None = None      # 発注した時点のスプレッド
    close_price: float | None = None
    close_time: str | None = None
    profit: float | None = None           # 決済の損益（口座の通貨。MT5から読めたとき）


@dataclass
class ExecReport:
    asof: pd.Timestamp
    events: list[dict[str, Any]] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    held: int = 0   # この回のあとに、このシステムが持っているポジションの数

    def kinds(self) -> list[str]:
        return [e["kind"] for e in self.events]


def trade_key(rule: str, signal_time: Any) -> str:
    return f"{rule}|{pd.Timestamp(signal_time).isoformat()}"


def order_comment(settings: LiveSettings, rule: str, signal_time: Any) -> str:
    """注文に付ける目印の文。取引ごとに違う（再起動したあと、ポジションと取引を結び直すのに使う）。"""
    return f"{settings.order.comment_prefix} {rule} {pd.Timestamp(signal_time):%m%d%H}"[:31]


# --- 覚え ---
def state_path(history_dir: str | Path, settings: LiveSettings) -> Path:
    return Path(history_dir) / settings.order.state_file


def load_state(path: Path) -> dict[str, TradeState]:
    if not Path(path).is_file():
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if raw.get("version") != STATE_VERSION:
        raise OrdersDisabled(f"{Path(path).name} の版が違う（{raw.get('version')}）")
    return {k: TradeState(**v) for k, v in raw["trades"].items()}


def save_state(path: Path, state: Mapping[str, TradeState]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": STATE_VERSION, "trades": {k: asdict(v) for k, v in state.items()}},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def kill_switch_on(path: Path | None) -> bool:
    return path is not None and Path(path).exists()


# --- 1回の照合と発注 ---
class _Run:
    """execute の1回ぶんの道具。"""

    def __init__(self, result: HourlyResult, trader: MT5Trader, settings: LiveSettings, cfg: Mapping[str, Any],
                 path: Path, state: dict[str, TradeState], clock: Callable[[], pd.Timestamp],
                 sleep: Callable[[float], None]) -> None:
        self.result, self.trader, self.settings, self.cfg = result, trader, settings, cfg
        self.path, self.state, self.clock, self.sleep = path, state, clock, sleep
        self.report = ExecReport(asof=result.asof)
        self.magic = settings.order.magic

    # 記録
    def event(self, kind: str, ts: TradeState | None = None, **more: Any) -> None:
        rec: dict[str, Any] = {"time": self.clock().isoformat(), "asof": self.result.asof.isoformat(), "kind": kind}
        if ts is not None:
            rec.update(asdict(ts))
        rec.update(more)
        self.report.events.append(rec)

    def say(self, event: str, text: str) -> None:
        self.report.messages.append(Message(event, text))

    def save(self) -> None:
        save_state(self.path, self.state)

    def known_tickets(self) -> set[int]:
        return {t.ticket for t in self.state.values() if t.ticket is not None}

    def positions(self) -> dict[int, Position]:
        return {p.ticket: p for p in self.trader.positions(self.magic)}

    def head(self, ts: TradeState) -> str:
        return f"{ts.rule} {ts.pair} {'買い' if ts.side > 0 else '売り'}"

    # 注文（やり直しつき）
    def attempts(self) -> range:
        return range(1 + self.settings.order.retries)

    def close(self, ts: TradeState, pos: Position, reason: str) -> bool:
        """ポジションを成行で閉じる。閉じられたら覚えを closed にする。"""
        res: TradeResult | None = None
        for i in self.attempts():
            if i:
                self.sleep(self.settings.order.retry_wait_sec)
                if pos.ticket not in self.positions():   # 待っているあいだにMT5側で閉じた
                    self.gone(ts)
                    return True
            try:
                res = self.trader.close_market(pos, self.settings.order.deviation_points,
                                               order_comment(self.settings, ts.rule, ts.signal_time))
            except NotDemoAccountError:
                raise
            except MT5Error as e:
                res = TradeResult(False, -1, str(e))
            if res.ok:
                break
        if res is None or not res.ok:
            self.event("close_failed", ts, close_reason=reason, retcode=res.retcode, message=res.message)
            self.say(EV_ERROR, f"⚠ 決済の注文に失敗 {self.head(ts)}（{CLOSE_TEXT.get(reason, reason)}）: "
                               f"{res.message}。次の回にもう一度閉じます")
            return False
        deal = self.trader.closing_deal(pos.ticket)
        ts.status, ts.reason = ST_CLOSED, reason
        ts.close_price = res.price or (deal.price if deal else None)
        ts.close_time = self.clock().isoformat()
        ts.profit = deal.profit if deal else None
        self.save()
        self.event("closed", ts)
        self.say(EV_ORDER, f"🔵 決済（デモ） {self.head(ts)} {CLOSE_TEXT.get(reason, reason)} "
                           f"{_px(ts.close_price)}{_money(ts.profit, self.result)}")
        return True

    def gone(self, ts: TradeState) -> None:
        """MT5にポジションが無い: MT5側で閉じた（損切り・利確・手動）。入り直さない。"""
        deal = self.trader.closing_deal(ts.ticket) if ts.ticket is not None else None
        ts.status, ts.reason = ST_CLOSED, CLOSE_BROKER + (deal.reason if deal else "other")
        if deal is not None:
            ts.close_price, ts.close_time, ts.profit = deal.price, deal.time.isoformat(), deal.profit
        self.save()
        self.event("closed", ts)
        self.say(EV_ORDER, f"🔵 決済（デモ） {self.head(ts)} {CLOSE_TEXT.get(ts.reason, ts.reason)} "
                           f"{_px(ts.close_price)}{_money(ts.profit, self.result)}")

    def miss(self, ts: TradeState, reason: str, tell: bool = True, **more: Any) -> None:
        ts.status, ts.reason = ST_MISSED, reason
        self.state[trade_key(ts.rule, ts.signal_time)] = ts
        self.save()
        self.event("missed", ts, **more)
        if tell:
            self.say(EV_ERROR, f"⚠ 入らず {self.head(ts)}: {miss_text(reason)}"
                               + (f"（{more['message']}）" if more.get("message") else ""))

    def find_by_comment(self, comment: str) -> Position | None:
        known = self.known_tickets()
        for p in self.positions().values():
            if p.comment == comment and p.ticket not in known:
                return p
        return None

    def open(self, ts: TradeState, row: Mapping[str, Any]) -> None:
        """新規の発注。最新の残高でロットを出し直し、損切り・利確を付けて成行で建てる。"""
        st, pair, side = self.settings, ts.pair, ts.side
        pip = float(self.cfg["pip_size"][pair])
        info = self.trader.symbol(pair)
        account = self.trader.account()
        ensure_demo(account, DEMO_ONLY)
        lot = calc_lot(account_basis(account, st.lot), float(st.risk["risk_per_trade"]), float(row["sl_pips"]),
                       info, pip, st.lot)
        if lot.skip_reason:
            self.miss(ts, lot.skip_reason)
            return
        sl_dist = float(row["sl_pips"]) * pip
        tp_dist = None if pd.isna(row["tp_price"]) else abs(float(row["tp_price"]) - float(row["entry_price"]))
        comment = order_comment(st, ts.rule, ts.signal_time)

        def levels(price: float) -> tuple[float, float]:
            sl = round(price - side * sl_dist, info.digits)
            tp = 0.0 if tp_dist is None else round(price + side * tp_dist, info.digits)
            return sl, tp

        pos: Position | None = None
        res = TradeResult(False, -1, "")
        sent_price = 0.0
        for i in self.attempts():
            if i:
                self.sleep(st.order.retry_wait_sec)
            pos = self.find_by_comment(comment)   # 返事は失敗でも、実は約定していた（二重に建てない）
            if pos is not None:
                break
            q = self.trader.quote(pair)
            sent_price = q.ask if side > 0 else q.bid
            ts.spread_pips = round((q.ask - q.bid) / pip, 2)
            sl, tp = levels(sent_price)
            try:
                res = self.trader.open_market(pair, side, lot.lot, sl, tp, st.order.deviation_points, self.magic, comment)
            except NotDemoAccountError:
                raise
            except TradeError as e:   # 送る前の点検で止まった。やり直しても同じ
                res = TradeResult(False, -1, str(e))
                break
            except MT5Error as e:
                res = TradeResult(False, -1, str(e))
            if res.ok:
                pos = (self.positions().get(res.ticket) if res.ticket else None) or self.find_by_comment(comment)
                break
        if pos is None and not res.ok:
            pos = self.find_by_comment(comment)
        if pos is None and not res.ok:
            self.miss(ts, MISS_FAILED, retcode=res.retcode, message=res.message)
            return

        fill = pos.price_open if pos is not None else res.price
        ts.status, ts.reason = ST_OPEN, ""
        ts.ticket = pos.ticket if pos is not None else res.ticket
        ts.lot = pos.volume if pos is not None else res.volume
        ts.fill_price, ts.fill_time = fill, self.clock().isoformat()
        ts.sl, ts.tp = (pos.sl, pos.tp) if pos is not None else levels(sent_price)
        ts.entry_diff_pips = round((fill - float(row["entry_price"])) * side / pip, 2)
        self.state[trade_key(ts.rule, ts.signal_time)] = ts
        self.save()   # ここで覚える。この先で落ちても、次の回にポジションと結び付く

        notes = []
        if st.order.sl_tp_from == "fill_price" and pos is not None:
            sl, tp = levels(fill)
            if abs(sl - pos.sl) > info.point / 2 or abs(tp - pos.tp) > info.point / 2:
                try:
                    moved = self.trader.set_sl_tp(pos, sl, tp)
                except NotDemoAccountError:
                    raise
                except MT5Error as e:
                    moved = TradeResult(False, -1, str(e))
                if moved.ok:
                    ts.sl, ts.tp = sl, tp
                else:   # 損切りは、発注のときに付けた位置で効いている
                    notes.append(f"損切り・利確の置き直しに失敗（{moved.message}）。発注時の位置のまま")
        if ts.lot + 1e-9 < lot.lot:
            notes.append(f"一部だけ約定（{lot.lot:.2f} のうち {ts.lot:.2f}）")
        self.save()
        self.event("opened", ts, requested_lot=lot.lot, sent_price=sent_price, risk_money=lot.risk_money, notes=notes)
        self.say(EV_ORDER, (
            f"🟢 約定（デモ） {self.head(ts)} {ts.lot:.2f}ロット @ {_px(fill)}\n"
            f"　損切り {_px(ts.sl)}（{float(row['sl_pips']):.1f}pips）、利確 {_px(ts.tp) if ts.tp else '—'}、"
            f"バックテストの始値との差 {ts.entry_diff_pips:+.1f}pips（スプレッド {ts.spread_pips or 0:.1f}）"))
        for n in notes:
            self.say(EV_ERROR, f"⚠ {self.head(ts)}: {n}")


def _px(x: Any) -> str:
    return "—" if x is None or pd.isna(x) else f"{float(x):.3f}"


def _money(x: Any, result: HourlyResult) -> str:
    return "" if x is None else f"、損益 {float(x):+,.0f} {result.account.get('currency', '')}"


def _new_state(row: Mapping[str, Any]) -> TradeState:
    return TradeState(rule=str(row["rule"]), pair=str(row["pair"]), side=int(row["side"]),
                      signal_time=pd.Timestamp(row["signal_time"]).isoformat(),
                      entry_time=pd.Timestamp(row["entry_time"]).isoformat(), status=ST_MISSED,
                      bt_entry_price=float(row["entry_price"]))


def execute(
    result: HourlyResult,
    trader: MT5Trader,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    history_dir: str | Path,
    log_dir: str | Path,
    kill_switch: Path | None,
    clock: Callable[[], pd.Timestamp] = lambda: pd.Timestamp.now(tz="UTC"),
    sleep: Callable[[float], None] = _time.sleep,
) -> ExecReport:
    """毎時の判定の結果とMT5のポジションを照合し、要る注文を送る。デモ口座で、モードが demo のときだけ動く。"""
    if not settings.orders_enabled:
        raise OrdersDisabled("live.mode が demo でない（空運転では発注しない）")
    if result.status != STATUS_OK or result.actions is None or result.positions is None or result.ledger is None:
        raise OrdersDisabled("毎時の判定が進んでいない回には発注しない")
    ensure_demo(trader.account(), DEMO_ONLY)

    path = state_path(history_dir, settings)
    state = load_state(path)
    run = _Run(result, trader, settings, cfg, path, state, clock, sleep)
    asof = result.asof
    ledger = result.ledger[result.ledger["taken"]]
    by_key = {trade_key(r["rule"], r["signal_time"]): r for r in ledger.to_dict("records")}
    should_hold = {trade_key(r["rule"], r["signal_time"]): r
                   for r in result.positions[result.positions["taken"]].to_dict("records")}
    by_comment = {order_comment(settings, r["rule"], r["signal_time"]): k for k, r in by_key.items()}

    # 1. 覚えの無いポジション（目印つき）: 注文のあとで落ちた回のものなら結び直す。対応する取引が無ければ閉じる
    known = run.known_tickets()
    for pos in run.positions().values():
        if pos.ticket in known:
            continue
        key = by_comment.get(pos.comment)
        prev = state.get(key) if key else None
        if key and key in should_hold and (prev is None or prev.status == ST_MISSED):
            ts = _new_state(by_key[key])
            ts.status, ts.ticket, ts.lot = ST_OPEN, pos.ticket, pos.volume
            ts.fill_price, ts.fill_time, ts.sl, ts.tp = pos.price_open, pos.time.isoformat(), pos.sl, pos.tp
            ts.entry_diff_pips = round((pos.price_open - ts.bt_entry_price) * ts.side / float(cfg["pip_size"][ts.pair]), 2)
            state[key] = ts
            run.save()
            run.event("adopted", ts)
            run.say(EV_ORDER, f"🟢 ポジションを結び直した（デモ） {run.head(ts)} {ts.lot:.2f}ロット @ {_px(ts.fill_price)}")
        elif pos.comment.startswith(settings.order.comment_prefix + " "):
            ts = TradeState(rule=pos.comment, pair=pos.symbol, side=pos.side, signal_time=pos.time.isoformat(),
                            entry_time=pos.time.isoformat(), status=ST_OPEN, ticket=pos.ticket, lot=pos.volume,
                            fill_price=pos.price_open)
            if run.close(ts, pos, CLOSE_SURPLUS):
                state[f"surplus|{pos.ticket}"] = ts
                run.save()
        else:
            run.event("unknown_position", None, ticket=pos.ticket, symbol=pos.symbol, comment=pos.comment)
            run.say(EV_ERROR, f"⚠ 目印（magic {settings.order.magic}）は付いているが、このシステムの注文ではないポジションが"
                              f"あります（{pos.symbol} {pos.volume:.2f}ロット、番号 {pos.ticket}）。触りません")

    # 2. 持っている取引: MT5側で閉じていれば覚える。台帳で終わっていれば閉じる
    live = run.positions()
    for key, ts in list(state.items()):
        if ts.status != ST_OPEN:
            continue
        pos = live.get(ts.ticket)
        if pos is None:
            run.gone(ts)
        elif key not in should_hold:
            row = by_key.get(key)
            run.close(ts, pos, CLOSE_LEDGER.get(row["exit_reason"], CLOSE_GONE) if row is not None else CLOSE_GONE)
        elif not pos.sl > 0:
            run.event("no_stop_loss", ts)
            run.say(EV_ERROR, f"⚠ {run.head(ts)} のポジション（番号 {ts.ticket}）に損切りが付いていません。MT5で確認してください")

    # 3. この足で入る取引
    stop_file = kill_switch_on(kill_switch)
    enters = result.actions[(result.actions["event"] == EVENT_ENTER) & result.actions["taken"]]
    late_limit = pd.Timedelta(minutes=settings.order.max_entry_delay_min)
    for row in enters.to_dict("records"):
        key = trade_key(row["rule"], row["signal_time"])
        if key in state:   # 同じ時刻にもう一度動かした
            continue
        ts = _new_state(row)
        if row["blocked"]:
            run.miss(ts, str(row["blocked"]), tell=False)   # 見送りの通知は毎時の通知が出している
        elif stop_file:
            run.miss(ts, MISS_KILL)
        elif pd.Timestamp(row["entry_time"]) != asof or not result.market_open or clock() - asof > late_limit:
            run.miss(ts, MISS_LATE)
        elif not trader.trade_allowed():
            run.miss(ts, MISS_DISABLED)
        else:
            run.open(ts, row)

    # 4. 台帳では持っているが、入っていない取引（PCが止まっていた、発注を始める前からの取引）。あとからは入らない
    late = []
    for key, row in should_hold.items():
        if key not in state:
            ts = _new_state(row)
            run.miss(ts, MISS_LATE, tell=False)
            late.append(run.head(ts))
    if late:
        run.say(EV_ORDER, "⚪ 台帳では持っているが、入る足を過ぎているので入らない取引: " + "、".join(late))

    # 終わった取引の覚えを、しばらくしたら消す
    cutoff = asof - pd.Timedelta(days=KEEP_DAYS)
    for key in [k for k, t in state.items() if t.status != ST_OPEN and k not in should_hold
                and pd.Timestamp(t.entry_time) < cutoff]:
        del state[key]
    run.save()
    run.report.held = sum(1 for t in state.values() if t.status == ST_OPEN)
    append_log(run.report, Path(log_dir))
    return run.report


def append_log(report: ExecReport, log_dir: Path) -> None:
    if not report.events:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / LOG_NAME.format(month=f"{report.asof:%Y%m}")).open("a", encoding="utf-8") as f:
        for e in report.events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


# --- 日次のまとめ用 ---
def read_events(log_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for month in sorted({f"{start:%Y%m}", f"{end:%Y%m}"}):
        path = Path(log_dir) / LOG_NAME.format(month=month)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if start <= pd.Timestamp(e["asof"]) < end:
                out.append(e)
    return out


def fills_summary(log_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any] | None:
    """取引日の発注のまとめ（約定の数、失敗、バックテストの始値との差）。発注の記録が無ければ None。"""
    events = read_events(log_dir, start, end)
    if not events:
        return None
    opened = [e for e in events if e["kind"] in ("opened", "adopted")]
    diffs = [float(e["entry_diff_pips"]) for e in opened if e.get("entry_diff_pips") is not None]
    missed = [e for e in events if e["kind"] == "missed"]
    reasons: dict[str, int] = {}
    for e in missed:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    closed = [e for e in events if e["kind"] == "closed"]
    return {
        "opened": len(opened), "missed": reasons, "closed": len(closed),
        "close_failed": sum(1 for e in events if e["kind"] == "close_failed"),
        "closed_profit": round(sum(float(e["profit"]) for e in closed if e.get("profit") is not None), 0),
        "entry_diff_pips": None if not diffs else {"mean": round(sum(diffs) / len(diffs), 2),
                                                   "max": round(max(diffs), 2), "n": len(diffs)},
    }


def format_fills(f: Mapping[str, Any]) -> str:
    parts = [f"約定 {f['opened']}"]
    parts += [f"入らず {n}（{miss_text(k)}）" for k, n in f["missed"].items()]
    parts.append(f"決済 {f['closed']}（損益 {f['closed_profit']:+,.0f}）")
    if f["close_failed"]:
        parts.append(f"**決済の失敗 {f['close_failed']}**")
    d = f["entry_diff_pips"]
    if d:
        parts.append(f"バックテストの始値との差 平均 {d['mean']:+.1f}・最大 {d['max']:+.1f}pips")
    return "、".join(parts)

