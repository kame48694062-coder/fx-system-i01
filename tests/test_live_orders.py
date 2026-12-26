"""T15: 発注と照合（デモ口座のみ）。偽のMT5（FakeTrader）で、発注・一部失敗・再起動後の追いつき・デモ以外の拒否を確かめる。"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from fxsys.config import ROOT, load_config
from fxsys.data.calendar import load_calendar
from fxsys.data.ingest import load_bars
from fxsys.execution import orders as od
from fxsys.execution import run_live as rl
from fxsys.execution.check_order import run_check_order
from fxsys.execution.daily import format_summary
from fxsys.execution.fake_mt5 import FakeMT5
from fxsys.execution.fake_trader import FakeTrader
from fxsys.execution.history import history_path
from fxsys.execution.hourly import ACTION_COLUMNS, LOT_COLUMNS, POSITION_COLUMNS, HourlyResult
from fxsys.execution.mt5_reader import MT5Error, NotDemoAccountError, Position, RealMT5
from fxsys.execution.mt5_trader import RealMT5Trader, TradeError, check_open_request
from fxsys.execution.notify import MemorySink, action_messages
from fxsys.execution.settings import LiveConfigError, LiveSettings, Secrets

CFG = load_config()
DRY = LiveSettings.from_config(CFG)
DEMO_CFG = copy.deepcopy(CFG)
DEMO_CFG["live"]["mode"] = "demo"
DEMO = LiveSettings.from_config(DEMO_CFG)
HOUR = pd.Timedelta(hours=1)
T0 = pd.Timestamp("2026-11-24 10:00", tz="UTC")
MAGIC = DEMO.order.magic


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


# --- 偽の毎時の結果 ---
def trade(rule="S01", pair="USDJPY", side=1, signal=T0 - HOUR, entry=None, price=160.000, sl_pips=30.0, tp_pips=45.0,
          exit_reason="end_of_data"):
    entry = entry if entry is not None else signal + HOUR
    return {"rule": rule, "pair": pair, "side": side, "signal_time": signal, "entry_time": entry, "entry_price": price,
            "sl_pips": sl_pips, "sl_price": price - side * sl_pips * 0.01,
            "tp_price": float("nan") if tp_pips is None else price + side * tp_pips * 0.01,
            "exit_reason": exit_reason, "exit_price": None, "pnl_pips": None, "taken": True, "skip_reason": "",
            "blocked": "", "lot": 0.5, "risk_money": 15000.0}


def result(asof, ledger, enter=(), hold=None, blocked=None, market_open=True) -> HourlyResult:
    """ledger=台帳の取引、enter=この足で入る取引、hold=あるべきポジション（既定は enter のうち blocked でないもの）。"""
    blocked = blocked or {}
    acts = []
    for t in enter:
        acts.append({**t, "event": "enter", "blocked": blocked.get(t["rule"], "")})
    hold = [t for t in enter if t["rule"] not in blocked] if hold is None else hold
    actions = pd.DataFrame(acts, columns=ACTION_COLUMNS + LOT_COLUMNS)
    actions["taken"] = actions["taken"].astype(bool)
    positions = pd.DataFrame(list(hold), columns=POSITION_COLUMNS)
    positions["taken"] = positions["taken"].astype(bool)
    led = pd.DataFrame(list(ledger), columns=list(trade()))
    led["taken"] = led["taken"].astype(bool)
    return HourlyResult(asof=asof, now_utc=asof + pd.Timedelta(seconds=25), status="ok", mode="demo",
                        market_open=market_open, ledger=led, actions=actions, positions=positions,
                        account={"currency": "JPY", "balance": 5_000_000.0, "equity": 5_000_000.0})


def tiny_bars(price: float) -> pd.DataFrame:
    t = pd.date_range("2026-11-23", periods=48, freq="h", tz="UTC")
    return pd.DataFrame({"time": t, "server_time": t.tz_localize(None) + pd.Timedelta(hours=2), "open": price,
                         "high": price, "low": price, "close": price, "tick_volume": 10, "spread": 20, "n_h1": 1})


class Box:
    """発注の1回ぶんに要るもの一式（偽のMT5、時計、覚えの置き場）。"""

    def __init__(self, tmp: Path, now: pd.Timestamp = T0) -> None:
        self.tmp, self.now, self.slept = tmp, now + pd.Timedelta(seconds=25), []
        self.fake = FakeTrader({"USDJPY": tiny_bars(160.0), "EURJPY": tiny_bars(177.0)}, self.now)
        self.fake.set_price("USDJPY", 160.000)
        self.fake.set_price("EURJPY", 177.000)
        self.stop_file = tmp / "STOP"

    def clock(self) -> pd.Timestamp:
        return self.now

    def sleep(self, sec: float) -> None:
        self.slept.append(sec)
        self.now += pd.Timedelta(seconds=sec)

    def at(self, asof: pd.Timestamp) -> None:
        self.now = asof + pd.Timedelta(seconds=25)
        self.fake.advance(self.now)

    def run(self, res: HourlyResult, settings: LiveSettings = DEMO) -> od.ExecReport:
        return od.execute(res, self.fake, settings, DEMO_CFG, self.tmp / "live", self.tmp / "logs", self.stop_file,
                          self.clock, self.sleep)

    def state(self) -> dict[str, od.TradeState]:
        return od.load_state(od.state_path(self.tmp / "live", DEMO))

    def one(self, rule: str) -> od.TradeState:
        return next(t for t in self.state().values() if t.rule == rule)


# --- 発注 ---
def test_open_attaches_stops_then_moves_them_to_fill_price(tmp_path):
    b = Box(tmp_path)
    b.fake.slip_points = 5   # 0.5pips 滑る
    t = trade()
    rep = b.run(result(T0, [t], enter=[t]))
    assert rep.kinds() == ["opened"] and rep.held == 1
    opened, moved = b.fake.sent("open")[0], b.fake.sent("sltp")[0]
    # 残高500万円 × 0.3% ÷（30pips × 1,000円）= 0.5ロット。買いは買値（160.010）で送り、損切り・利確を付ける
    assert opened["volume"] == 0.5 and opened["magic"] == MAGIC and opened["comment"] == "I01 S01 112409"
    assert opened["sl"] == pytest.approx(159.710) and opened["tp"] == pytest.approx(160.460)
    # 約定は 160.015。損切り・利確を、約定価格から同じ幅に置き直す
    assert moved["sl"] == pytest.approx(159.715) and moved["tp"] == pytest.approx(160.465)
    s = b.one("S01")
    assert s.status == "open" and s.lot == 0.5 and s.fill_price == pytest.approx(160.015)
    assert (s.sl, s.tp) == (pytest.approx(159.715), pytest.approx(160.465))
    assert s.entry_diff_pips == pytest.approx(1.5) and s.spread_pips == pytest.approx(2.0)   # スプレッドの半分＋滑り
    assert "🟢 約定（デモ） S01 USDJPY 買い 0.50ロット" in rep.messages[0].text
    log = (tmp_path / "logs" / "orders_202611.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(log[0])["kind"] == "opened"


def test_sell_without_take_profit_and_lot_from_latest_balance(tmp_path):
    b = Box(tmp_path)
    b.fake.balance = 3_000_000.0   # 毎時の判定のあとで残高が変わっていても、発注の直前の残高で出し直す
    t = trade(rule="S02", side=-1, tp_pips=None)
    b.run(result(T0, [t], enter=[t]))
    opened = b.fake.sent("open")[0]
    assert opened["side"] == -1 and opened["volume"] == 0.3 and opened["tp"] == 0.0
    assert opened["sl"] == pytest.approx(159.990 + 0.30)   # 売りは売値から上に
    assert b.fake.sent("sltp") == []                       # 滑っていなければ置き直さない


def test_below_min_lot_is_not_sent(tmp_path):
    b = Box(tmp_path)
    b.fake.balance = 8_000.0
    t = trade()
    rep = b.run(result(T0, [t], enter=[t]))
    assert b.fake.requests == [] and b.one("S01").reason == "below_min_lot" and rep.held == 0


# --- 一部失敗 ---
def test_partial_failure_one_order_fails_the_other_fills_and_no_late_reentry(tmp_path):
    b = Box(tmp_path)
    b.fake.fail_next = ["reject"] * 4   # 最初の取引は、最初の1回＋やり直し3回とも失敗
    a, c = trade(rule="S01"), trade(rule="S18_EURJPY", pair="EURJPY", price=177.000)
    rep = b.run(result(T0, [a, c], enter=[a, c]))
    assert rep.kinds() == ["missed", "opened"] and rep.held == 1
    assert b.slept == [5.0, 5.0, 5.0]                         # 5秒あけて3回やり直した
    assert len(b.fake.sent("open")) == 5 and len(b.fake.positions(MAGIC)) == 1
    assert b.one("S01").status == "missed" and b.one("S01").reason == "order_failed"
    assert any("⚠ 入らず S01 USDJPY 買い: 発注に失敗" in m.text for m in rep.messages)
    # 次の時刻。台帳では2つとも持っているが、入らなかった取引にはあとから入らない
    b.at(T0 + HOUR)
    n = len(b.fake.requests)
    rep = b.run(result(T0 + HOUR, [a, c], hold=[a, c]))
    assert rep.events == [] and len(b.fake.requests) == n and rep.held == 1


def test_retry_succeeds_without_duplicate(tmp_path):
    b = Box(tmp_path)
    b.fake.fail_next = ["reject", "error"]
    t = trade()
    rep = b.run(result(T0, [t], enter=[t]))
    assert rep.kinds() == ["opened"] and len(b.fake.sent("open")) == 3 and len(b.fake.positions(MAGIC)) == 1


def test_fill_reported_as_failure_is_found_and_not_sent_twice(tmp_path):
    b = Box(tmp_path)
    b.fake.fail_next = ["ghost"]   # 返事は失敗だが、MT5では約定していた
    t = trade()
    rep = b.run(result(T0, [t], enter=[t]))
    assert rep.kinds() == ["opened"] and len(b.fake.sent("open")) == 1 and len(b.fake.positions(MAGIC)) == 1
    assert b.one("S01").ticket == b.fake.positions(MAGIC)[0].ticket


def test_partial_fill_and_failed_stop_move_are_reported(tmp_path):
    b = Box(tmp_path)
    b.fake.fill_ratio, b.fake.slip_points = 0.5, 10
    b.fake.fail_next = ["ok", "reject"]   # 建てる注文は通り、置き直しは通らない
    t = trade()
    rep = b.run(result(T0, [t], enter=[t]))
    s = b.one("S01")
    assert s.lot == 0.25 and s.sl == pytest.approx(159.710)   # 損切りは、発注のときに付けた位置のまま効いている
    text = "\n".join(m.text for m in rep.messages)
    assert "一部だけ約定（0.50 のうち 0.25）" in text and "置き直しに失敗" in text


# --- 決済 ---
def test_exit_signal_closes_position(tmp_path):
    b = Box(tmp_path)
    t = trade(rule="S02", tp_pips=None)
    b.run(result(T0, [t], enter=[t]))
    b.at(T0 + 3 * HOUR)
    b.fake.set_price("USDJPY", 160.300)
    rep = b.run(result(T0 + 3 * HOUR, [{**t, "exit_reason": "signal"}], hold=[]))
    assert rep.kinds() == ["closed"] and b.fake.positions(MAGIC) == [] and rep.held == 0
    s = b.one("S02")
    assert s.status == "closed" and s.reason == "signal" and s.close_price == pytest.approx(160.290)
    assert s.profit == pytest.approx((160.290 - 160.010) / 0.001 * 100 * 0.5)
    assert "🔵 決済（デモ） S02 USDJPY 買い 決済シグナル" in rep.messages[0].text


def test_ledger_stop_closes_position_still_open_in_mt5(tmp_path):
    """台帳では損切りに届いたが、MT5の損切り（約定価格から）には届いていない。台帳に合わせて閉じる。"""
    b = Box(tmp_path)
    t = trade()
    b.run(result(T0, [t], enter=[t]))
    b.at(T0 + 2 * HOUR)
    rep = b.run(result(T0 + 2 * HOUR, [{**t, "exit_reason": "sl"}], hold=[]))
    assert rep.kinds() == ["closed"] and b.one("S01").reason == "ledger_sl" and b.fake.positions(MAGIC) == []


def test_close_failure_is_retried_next_hour(tmp_path):
    b = Box(tmp_path)
    t = trade(rule="S02", tp_pips=None)
    b.run(result(T0, [t], enter=[t]))
    b.at(T0 + HOUR)
    b.fake.fail_next = ["reject", "error", "reject", "reject"]
    ended = result(T0 + HOUR, [{**t, "exit_reason": "signal"}], hold=[])
    rep = b.run(ended)
    assert rep.kinds() == ["close_failed"] and b.one("S02").status == "open" and len(b.fake.positions(MAGIC)) == 1
    assert "次の回にもう一度閉じます" in rep.messages[0].text
    b.at(T0 + 2 * HOUR)
    rep = b.run(result(T0 + 2 * HOUR, [{**t, "exit_reason": "signal"}], hold=[]))
    assert rep.kinds() == ["closed"] and b.fake.positions(MAGIC) == []


def test_stop_hit_in_mt5_is_remembered_and_not_reentered(tmp_path):
    """MT5側で損切りに届いた。台帳ではまだ持っている（4時間足のルールなど）あいだも、入り直さない。"""
    b = Box(tmp_path)
    t = trade(rule="S07", tp_pips=None, sl_pips=100.0)
    b.run(result(T0, [t], enter=[t]))
    ticket = b.one("S07").ticket
    b.fake.hit_stop(ticket, "sl")
    b.at(T0 + HOUR)
    rep = b.run(result(T0 + HOUR, [t], hold=[t]))
    s = b.one("S07")
    assert rep.kinds() == ["closed"] and s.reason == "broker_sl" and s.close_price == pytest.approx(159.010)
    assert s.profit < 0 and "損切り（MT5側）" in rep.messages[0].text
    b.at(T0 + 2 * HOUR)
    n = len(b.fake.requests)
    assert b.run(result(T0 + 2 * HOUR, [t], hold=[t])).events == [] and len(b.fake.requests) == n


# --- 再起動後の追いつき ---
def test_restart_after_crash_between_order_and_save_adopts_position(tmp_path):
    b = Box(tmp_path)
    t = trade()
    b.run(result(T0, [t], enter=[t]))
    od.state_path(tmp_path / "live", DEMO).unlink()   # 注文は通ったが、覚える前に落ちた
    b.at(T0 + HOUR)
    rep = b.run(result(T0 + HOUR, [t], hold=[t]))
    assert rep.kinds() == ["adopted"] and len(b.fake.sent("open")) == 1   # 建て直さない
    s = b.one("S01")
    assert s.status == "open" and s.ticket == b.fake.positions(MAGIC)[0].ticket and rep.held == 1


def test_restart_after_downtime_catches_up(tmp_path):
    """PCが止まっているあいだに: Aは台帳で決済シグナル、BはMT5側で利確、Cは入る足を過ぎた。"""
    b = Box(tmp_path)
    a = trade(rule="S02", tp_pips=None)
    c = trade(rule="S18_EURJPY", pair="EURJPY", price=177.000)
    b.run(result(T0, [a, c], enter=[a, c]))
    b.fake.hit_stop(b.one("S18_EURJPY").ticket, "tp")
    later = T0 + 30 * HOUR
    b.at(later)
    late = trade(rule="S01", signal=T0 + 9 * HOUR)
    n_open = len(b.fake.sent("open"))
    rep = b.run(result(later, [{**a, "exit_reason": "signal"}, {**c, "exit_reason": "tp"}, late], hold=[late]))
    assert sorted(rep.kinds()) == ["closed", "closed", "missed"]
    assert b.one("S02").reason == "signal" and b.one("S18_EURJPY").reason == "broker_tp"
    assert b.one("S01").status == "missed" and b.one("S01").reason == "late"
    assert len(b.fake.sent("open")) == n_open and b.fake.positions(MAGIC) == [] and rep.held == 0
    assert any("入る足を過ぎているので入らない取引: S01 USDJPY 買い" in m.text for m in rep.messages)
    # 次の回には、同じことをくり返さない
    b.at(later + HOUR)
    assert b.run(result(later + HOUR, [late], hold=[late])).events == []


def test_first_run_in_demo_mode_does_not_enter_trades_already_running(tmp_path):
    b = Box(tmp_path)
    old = trade(rule="S07", signal=T0 - 50 * HOUR, tp_pips=None)
    rep = b.run(result(T0, [old], hold=[old]))
    assert rep.kinds() == ["missed"] and b.fake.requests == [] and b.one("S07").reason == "late"


# --- デモ以外の拒否 ---
def test_not_demo_account_sends_nothing(tmp_path):
    b = Box(tmp_path)
    b.fake.trade_mode = "real"
    t = trade()
    with pytest.raises(NotDemoAccountError):
        b.run(result(T0, [t], enter=[t]))
    assert b.fake.requests == [] and not od.state_path(tmp_path / "live", DEMO).exists()
    # 入口そのものも、どの注文も送らない（照合を通らずに呼ばれても同じ）
    pos = Position(1, "USDJPY", 1, 0.01, 160.0, 159.0, 161.0, T0, MAGIC, "I01 X", 0.0, 0.0)
    for call in (lambda: b.fake.open_market("USDJPY", 1, 0.01, 159.0, 161.0, 30, MAGIC, "I01 X"),
                 lambda: b.fake.set_sl_tp(pos, 159.0, 161.0), lambda: b.fake.close_market(pos, 30, "I01 X")):
        with pytest.raises(NotDemoAccountError):
            call()
    assert b.fake.requests == []


def test_account_turning_non_demo_mid_run_stops_before_the_order(tmp_path):
    b = Box(tmp_path)
    t = trade()
    calls = {"n": 0}
    real_account = b.fake.account

    def account():
        calls["n"] += 1
        if calls["n"] >= 2:   # 最初の点検のあとで、口座が切り替わった
            b.fake.trade_mode = "real"
        return real_account()

    b.fake.account = account
    with pytest.raises(NotDemoAccountError):
        b.run(result(T0, [t], enter=[t]))
    assert b.fake.requests == []


def test_dry_run_and_unjudged_hours_never_order(tmp_path):
    b = Box(tmp_path)
    t = trade()
    with pytest.raises(od.OrdersDisabled):
        b.run(result(T0, [t], enter=[t]), settings=DRY)
    res = result(T0, [t], enter=[t])
    res.status = "retry"
    with pytest.raises(od.OrdersDisabled):
        b.run(res)
    assert b.fake.requests == []


# --- 停止スイッチと、入らない理由 ---
def test_kill_switch_blocks_new_orders_but_still_closes(tmp_path):
    b = Box(tmp_path)
    a = trade(rule="S02", tp_pips=None)
    b.run(result(T0, [a], enter=[a]))
    b.stop_file.write_text("", encoding="utf-8")
    b.at(T0 + HOUR)
    new = trade(rule="S01", signal=T0)
    rep = b.run(result(T0 + HOUR, [{**a, "exit_reason": "signal"}, new], enter=[new]))
    assert rep.kinds() == ["closed", "missed"] and len(b.fake.sent("open")) == 1
    assert b.one("S01").reason == "kill_switch" and "停止スイッチ" in rep.messages[-1].text
    # スイッチを外しても、過ぎた取引には入らない。次の新規からは入る
    b.stop_file.unlink()
    b.at(T0 + 2 * HOUR)
    nxt = trade(rule="S18_USDJPY", signal=T0 + HOUR)
    rep = b.run(result(T0 + 2 * HOUR, [new, nxt], enter=[nxt], hold=[new, nxt]))
    assert rep.kinds() == ["opened"] and b.one("S18_USDJPY").status == "open"


def test_blocked_late_closed_market_and_disabled_trading_are_not_sent(tmp_path):
    b = Box(tmp_path)
    blocked = trade(rule="S01")
    rep = b.run(result(T0, [blocked], enter=[blocked], blocked={"S01": "calendar_stale"}))
    assert b.one("S01").reason == "calendar_stale" and rep.messages == []   # 見送りの通知は毎時の通知が出す
    b.at(T0 + HOUR)
    late = trade(rule="S02", signal=T0)
    b.now = T0 + HOUR + pd.Timedelta(minutes=11)   # 足の始まりから10分を過ぎて動いた
    b.run(result(T0 + HOUR, [blocked, late], enter=[late], hold=[blocked, late]))
    assert b.one("S02").reason == "late"
    b.at(T0 + 2 * HOUR)
    closed = trade(rule="S18_USDJPY", signal=T0 + HOUR)
    b.run(result(T0 + 2 * HOUR, [closed], enter=[closed], market_open=False))
    assert b.one("S18_USDJPY").reason == "late"
    b.at(T0 + 3 * HOUR)
    b.fake.allowed = False
    off = trade(rule="S08", signal=T0 + 2 * HOUR)
    rep = b.run(result(T0 + 3 * HOUR, [off], enter=[off]))
    assert b.one("S08").reason == "trade_disabled" and "自動売買が許可されていない" in rep.messages[0].text
    assert b.fake.requests == []


def test_same_hour_rerun_does_not_order_twice(tmp_path):
    b = Box(tmp_path)
    t = trade()
    res = result(T0, [t], enter=[t])
    b.run(res)
    assert b.run(res).events == [] and len(b.fake.sent("open")) == 1


# --- 目印 ---
def test_positions_of_others_are_never_touched(tmp_path):
    b = Box(tmp_path)
    manual = Position(7, "USDJPY", 1, 1.0, 160.0, 0.0, 0.0, T0, 0, "", 0.0, 0.0)             # 目印なし（手動）
    other = Position(8, "USDJPY", 1, 1.0, 160.0, 159.0, 0.0, T0, MAGIC, "someone else", 0.0, 0.0)   # 目印はあるが別の注文
    stray = Position(9, "USDJPY", -1, 0.1, 160.0, 161.0, 0.0, T0, MAGIC, "I01 S01 010100", 0.0, 0.0)  # このシステムの、対応する取引が無い注文
    b.fake.set_positions([manual, other, stray])
    rep = b.run(result(T0, [], enter=[]))
    assert [r["ticket"] for r in b.fake.sent("close")] == [9]
    assert sorted(p.ticket for p in b.fake.positions()) == [7, 8]
    text = "\n".join(m.text for m in rep.messages)
    assert "対応する取引が無い" in text and "番号 8）。触りません" in text and "番号 7" not in text


def test_position_without_stop_loss_is_reported(tmp_path):
    b = Box(tmp_path)
    t = trade()
    b.run(result(T0, [t], enter=[t]))
    p = b.fake.positions(MAGIC)[0]
    b.fake.set_positions([Position(p.ticket, p.symbol, p.side, p.volume, p.price_open, 0.0, p.tp, p.time, p.magic,
                                   p.comment, 0.0, 0.0)])
    b.at(T0 + HOUR)
    rep = b.run(result(T0 + HOUR, [t], hold=[t]))
    assert rep.kinds() == ["no_stop_loss"] and "損切りが付いていません" in rep.messages[0].text


def test_orders_without_stop_loss_are_refused_before_sending(tmp_path):
    for sl, tp, side in ((0.0, 161.0, 1), (160.5, 161.0, 1), (159.0, 159.5, 1), (159.0, 0.0, -1)):
        with pytest.raises(TradeError):
            check_open_request(side, 0.1, 160.0, sl, tp)
    with pytest.raises(TradeError):
        check_open_request(1, 0.0, 160.0, 159.0, 161.0)
    check_open_request(1, 0.1, 160.0, 159.0, 0.0)   # 利確なしは通る
    b = Box(tmp_path)
    with pytest.raises(TradeError):
        b.fake.open_market("USDJPY", 1, 0.1, 0.0, 0.0, 30, MAGIC, "I01 X")
    assert b.fake.requests == []


# --- 本物の入口（RealMT5Trader）を、MetaTrader5 パッケージの代わりの偽モジュールで確かめる ---
class StubTradeModule:
    TIMEFRAME_H1 = 16385
    TRADE_ACTION_DEAL, TRADE_ACTION_SLTP = 1, 6
    ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN = 0, 1, 2
    TRADE_RETCODE_DONE, TRADE_RETCODE_DONE_PARTIAL = 10009, 10010
    DEAL_ENTRY_OUT, DEAL_REASON_SL, DEAL_REASON_TP = 1, 4, 5

    def __init__(self, trade_mode=0, filling_mode=2, retcode=10009):
        self.trade_mode, self.filling_mode, self.retcode = trade_mode, filling_mode, retcode
        self.sent: list[dict] = []

    def initialize(self, **kw):
        return True

    def shutdown(self):
        pass

    def last_error(self):
        return (-1, "stub")

    def account_info(self):
        return SimpleNamespace(login=1, trade_mode=self.trade_mode, server="s", currency="JPY", balance=5e6, equity=5e6,
                               margin_free=5e6, leverage=1000, trade_allowed=True, trade_expert=True)

    def terminal_info(self):
        return SimpleNamespace(trade_allowed=True)

    def symbol_select(self, name, enable):
        return True

    def symbol_info(self, name):
        return SimpleNamespace(name=name, digits=3, point=0.001, spread=20, trade_contract_size=100000.0,
                               volume_min=0.01, volume_step=0.01, volume_max=50.0, trade_tick_value=100.0,
                               trade_tick_size=0.001, trade_stops_level=0, currency_base="USD", currency_profit="JPY",
                               filling_mode=self.filling_mode)

    def symbol_info_tick(self, name):
        return SimpleNamespace(time=1_797_000_000, bid=160.000, ask=160.020)

    def order_send(self, request):
        self.sent.append(request)
        return SimpleNamespace(retcode=self.retcode, order=555, deal=777, volume=request.get("volume", 0.0),
                               price=request.get("price", 0.0), comment="Request executed")

    def history_deals_get(self, position):
        mk = lambda entry, price, reason, profit: SimpleNamespace(  # noqa: E731
            entry=entry, price=price, time=1_797_003_600, reason=reason, profit=profit, swap=-1.0, commission=0.0)
        return (mk(0, 160.020, 0, 0.0), mk(1, 159.720, 4, -15000.0))


def test_real_trader_builds_requests():
    m = StubTradeModule()
    t = RealMT5Trader(module=m)
    assert t.trade_allowed() and t.quote("USDJPY").ask == 160.020
    res = t.open_market("USDJPY", 1, 0.5, 159.720, 160.470, 30, 10101, "I01 S01 112409")
    assert res.ok and res.ticket == 555 and res.volume == 0.5 and res.price == 160.020
    assert m.sent[0] == {"action": 1, "symbol": "USDJPY", "volume": 0.5, "type": 0, "price": 160.020, "sl": 159.720,
                         "tp": 160.470, "deviation": 30, "magic": 10101, "comment": "I01 S01 112409", "type_time": 0,
                         "type_filling": 1}
    pos = Position(555, "USDJPY", 1, 0.5, 160.020, 159.720, 160.470, T0, 10101, "I01 S01 112409", 0.0, 0.0)
    assert t.set_sl_tp(pos, 159.725, 0.0).ok
    assert m.sent[1] == {"action": 6, "symbol": "USDJPY", "position": 555, "sl": 159.725, "tp": 0.0, "magic": 10101}
    assert t.close_market(pos, 30, "I01 S01 112409").ok
    assert m.sent[2]["type"] == 1 and m.sent[2]["position"] == 555 and m.sent[2]["price"] == 160.000
    assert m.sent[2]["volume"] == 0.5 and "sl" not in m.sent[2]
    sell = t.open_market("USDJPY", -1, 0.1, 160.300, 0.0, 30, 10101, "I01 S02 112409")
    assert sell.ok and m.sent[3]["type"] == 1 and m.sent[3]["price"] == 160.000
    deal = t.closing_deal(555)
    assert deal.reason == "sl" and deal.price == 159.720 and deal.profit == pytest.approx(-15002.0)
    with pytest.raises(TradeError):
        t.set_sl_tp(pos, 0.0, 0.0)   # 損切りを外す変更はしない
    with pytest.raises(TradeError):
        t.open_market("USDJPY", 1, 0.5, 0.0, 0.0, 30, 10101, "x")
    assert len(m.sent) == 4


def test_real_trader_filling_mode_and_rejection():
    assert RealMT5Trader(module=StubTradeModule(filling_mode=1))._filling("USDJPY") == 0
    assert RealMT5Trader(module=StubTradeModule(filling_mode=0))._filling("USDJPY") == 2
    t = RealMT5Trader(module=StubTradeModule(retcode=10006))
    res = t.open_market("USDJPY", 1, 0.5, 159.720, 0.0, 30, 10101, "x")
    assert not res.ok and res.ticket is None and res.volume == 0.0 and res.retcode == 10006


def test_real_trader_refuses_non_demo_account():
    m = StubTradeModule(trade_mode=2)   # 実口座
    t = RealMT5Trader(module=m)
    pos = Position(555, "USDJPY", 1, 0.5, 160.020, 159.720, 0.0, T0, 10101, "x", 0.0, 0.0)
    for call in (lambda: t.open_market("USDJPY", 1, 0.5, 159.720, 0.0, 30, 10101, "x"),
                 lambda: t.set_sl_tp(pos, 159.7, 0.0), lambda: t.close_market(pos, 30, "x")):
        with pytest.raises(NotDemoAccountError):
            call()
    m.trade_mode = 1                    # コンテスト口座も demo ではない
    with pytest.raises(NotDemoAccountError):
        t.open_market("USDJPY", 1, 0.5, 159.720, 0.0, 30, 10101, "x")
    assert m.sent == []


def test_order_calls_live_only_in_the_trader_file():
    """MT5に注文を送る呼び出しは mt5_trader.py だけにある。読み取りの入口には発注の関数が無い。"""
    banned = ("order_send", "order_check", "TRADE_ACTION", "ORDER_TYPE", "order_calc")
    for path in sorted((Path(ROOT) / "src" / "fxsys").rglob("*.py")):
        if path.name == "mt5_trader.py":
            continue
        text = path.read_text(encoding="utf-8")
        for word in banned:
            assert word not in text, f"{path.name} に {word} がある"
    for cls in (RealMT5, FakeMT5):
        names = [n for n in dir(cls) if not n.startswith("_")]
        assert not [n for n in names if any(w in n.lower() for w in ("order", "send", "buy", "sell", "open_market",
                                                                      "close_market", "set_sl", "modify"))]
    src = (Path(ROOT) / "src" / "fxsys" / "execution" / "mt5_trader.py").read_text(encoding="utf-8")
    assert "DEMO_ONLY = (\"demo\",)" in src and src.count("self._guard()") >= 2


# --- 設定 ---
def test_order_settings():
    assert DRY.orders_enabled is False and DEMO.orders_enabled is True
    assert DEMO.order.late_entry == "skip" and DEMO.order.max_entry_delay_min == 10
    assert od.order_comment(DEMO, "S18_USDJPY", ts("2026-12-27 09:00")) == "I01 S18_USDJPY 122709"
    assert all(len(od.order_comment(DEMO, r, T0)) <= 31 for r in CFG["rules"])
    for key, bad in (("late_entry", "enter"), ("max_entry_delay_min", 60), ("state_file", " ")):
        cfg = copy.deepcopy(CFG)
        cfg["live"]["order"][key] = bad
        with pytest.raises(LiveConfigError):
            LiveSettings.from_config(cfg)


# --- 通知と日次のまとめ ---
def test_hourly_messages_leave_fills_to_the_order_side(tmp_path):
    t, skipped = trade(), trade(rule="S02")
    res = result(T0, [t, skipped], enter=[t, skipped], blocked={"S02": "calendar_stale"})
    dry = [m.text for m in action_messages(res, DEMO)]
    live = [m.text for m in action_messages(res, DEMO, orders_live=True)]
    assert any("🟢 新規" in x for x in dry) and not any("🟢 新規" in x for x in live)
    assert [x for x in live if "⚪ 見送り S02" in x]


def test_fills_summary_for_daily(tmp_path):
    b = Box(tmp_path)
    b.fake.slip_points = 5
    b.fake.fail_next = ["reject"] * 4
    a, c = trade(rule="S01"), trade(rule="S02", tp_pips=None)
    b.run(result(T0, [a, c], enter=[a, c]))
    b.at(T0 + HOUR)
    b.run(result(T0 + HOUR, [a, {**c, "exit_reason": "signal"}], hold=[a]))
    f = od.fills_summary(tmp_path / "logs", T0 - HOUR, T0 + 5 * HOUR)
    assert f["opened"] == 1 and f["missed"] == {"order_failed": 1} and f["closed"] == 1 and f["close_failed"] == 0
    assert f["entry_diff_pips"] == {"mean": 1.5, "max": 1.5, "n": 1}
    assert od.fills_summary(tmp_path / "logs", T0 + 5 * HOUR, T0 + 9 * HOUR) is None
    text = od.format_fills(f)
    assert "約定 1" in text and "入らず 1（発注に失敗）" in text and "バックテストの始値との差 平均 +1.5" in text
    summary = {"day": "2026-11-24", "start": T0.isoformat(), "end": (T0 + 24 * HOUR).isoformat(), "mode": "demo",
               "runs": {"open_hours": 24, "ok": 24, "not_ok": 0, "logged": 24, "missing": []},
               "live": {"entered": 2, "blocked": {}, "skipped": {}, "compare_only": 0, "exits_account": 1,
                        "exits_account_pips": 0.0, "exits_virtual": 0},
               "backtest": {"enters": 2, "exits": 1, "enters_same": 2, "exits_same": 1, "diffs": []},
               "spread_pips": {}, "spread_judge_pips": 3.0, "fills": f, "account": {}, "stops": {},
               "positions": {"account": 1, "virtual": 0}, "calendar_days_ahead": None}
    assert "発注（デモ）: 約定 1" in format_summary(summary, DEMO)
    assert "発注を始めてから記録します" in format_summary({**summary, "fills": None}, DEMO)


# --- PCでの発注の確認（最小ロットで1回） ---
def test_check_order_shows_plan_then_opens_and_closes(tmp_path):
    b = Box(tmp_path)
    lines: list[str] = []
    assert run_check_order(b.fake, DRY, CFG, "USDJPY", send=False, out=lines.append) is True
    assert b.fake.requests == [] and "何も送っていません" in lines[-1]
    b.fake.slip_points = 3
    lines.clear()
    assert run_check_order(b.fake, DRY, CFG, "USDJPY", send=True, out=lines.append) is True
    assert [r["kind"] for r in b.fake.requests] == ["open", "sltp", "close"]
    assert b.fake.requests[0]["volume"] == 0.01 and b.fake.positions() == [] and lines[-1].startswith("結果: OK")
    b.fake.trade_mode = "real"
    n = len(b.fake.requests)
    with pytest.raises(NotDemoAccountError):
        run_check_order(b.fake, DRY, CFG, "USDJPY", send=True, out=lines.append)
    assert len(b.fake.requests) == n


# --- 毎時の入口を通した確認（本物の足。台帳どおりに建てて、閉じる） ---
FIRST = ts("2026-03-02 00:00")
END = ts("2026-12-15 12:00")
SECRETS = Secrets(mt5_login=12345678, mt5_password="pw-SECRET", mt5_server="Fake-MT5",
                  discord_webhook_url="https://discord.com/api/webhooks/123456/SECRET-token_abc")


@pytest.fixture(scope="module")
def bars():
    out = {}
    for s in DEMO.symbols:
        b = load_bars(s, "H1")
        out[s] = b[(b["time"] >= FIRST) & (b["time"] <= END)].reset_index(drop=True)
    return out


@pytest.fixture(scope="module")
def calendar_csv(tmp_path_factory):
    cal = load_calendar()
    raw = pd.DataFrame({
        "time": cal["source_time"].dt.strftime("%Y.%m.%d %H:%M"), "country": "XX", "currency": cal["currency"],
        "event": cal["event"], "importance": cal["importance"], "actual": "", "forecast": "", "previous": "",
        "impact": "CALENDAR_IMPACT_NA", "utc_offset_h": 2,
    })
    path = tmp_path_factory.mktemp("mt5files") / "calendar.csv"
    raw.to_csv(path, index=False, encoding="utf-16")
    return path


class Live:
    def __init__(self, tmp: Path, bars, csv: Path, start: pd.Timestamp, settings: LiveSettings) -> None:
        self.settings, self.csv = settings, csv
        self.paths = rl.Paths(history_dir=tmp / "live", log_dir=tmp / "logs", processed_dir=ROOT / "data" / "processed",
                              calendar_csv=csv, kill_switch=tmp / "STOP")
        self.paths.history_dir.mkdir()
        for s, b in bars.items():
            b[b["time"] < start].to_parquet(history_path(self.paths.history_dir, s), index=False)
        self.now = start
        self.fake = FakeTrader({s: b.copy() for s, b in bars.items()}, start)
        self.sink, self.lines = MemorySink(), []

    def clock(self) -> pd.Timestamp:
        return self.now

    def sleep(self, sec: float) -> None:
        self.now += pd.Timedelta(seconds=sec)

    def connect(self):
        self.fake.advance(self.now)
        return self.fake

    def run(self, at: str) -> int:
        self.now = ts(at)
        os.utime(self.csv, (self.now.timestamp() - 3600, self.now.timestamp() - 3600))
        cfg = DEMO_CFG if self.settings.orders_enabled else CFG
        return rl.run_once(self.connect, self.settings, cfg, SECRETS, self.sink, self.paths, self.clock, self.sleep,
                           self.lines.append)


def test_run_once_in_demo_mode_follows_the_ledger(tmp_path, bars, calendar_csv):
    """台帳: S02 売り（11/23 21:00 に入り、11/24 06:00 に決済シグナル）、S01 買い（11/24 10:00 に入り、11:00 の足で損切り）。"""
    e = Live(tmp_path, bars, calendar_csv, ts("2026-11-23 20:00"), DEMO)
    assert e.run("2026-11-23 21:00") == rl.EXIT_OK
    opened = e.fake.sent("open")
    assert len(opened) == 1 and opened[0]["symbol"] == "USDJPY" and opened[0]["side"] == -1
    assert opened[0]["comment"] == "I01 S02 112320" and opened[0]["magic"] == MAGIC
    # 損切り幅 35.95pips → 500万円 × 0.3% ÷（35.95 × 1,000円）= 0.41 ロット
    assert opened[0]["volume"] == 0.41 and opened[0]["tp"] == 0.0
    pos = e.fake.positions(MAGIC)[0]
    assert pos.sl - pos.price_open == pytest.approx(0.3595, abs=0.001)
    text = "\n".join(e.sink.texts)
    assert "🟢 約定（デモ） S02 USDJPY 売り 0.41ロット" in text and "🟢 新規" not in text and "動いています（デモ）" in text

    assert e.run("2026-11-24 06:00") == rl.EXIT_OK      # PCが止まっていたあと。決済シグナルで閉じる
    assert [r["kind"] for r in e.fake.requests] == ["open", "close"] and e.fake.positions(MAGIC) == []
    assert "🔵 決済（デモ） S02 USDJPY 売り 決済シグナル" in "\n".join(e.sink.texts)

    assert e.run("2026-11-24 10:00") == rl.EXIT_OK      # S01 買い（利確つき）
    opened = e.fake.sent("open")[1]
    assert opened["comment"] == "I01 S01 112409" and opened["side"] == 1 and opened["tp"] > opened["sl"] > 0
    assert e.run("2026-11-24 12:00") == rl.EXIT_OK      # 台帳では 11:00 の足で損切り。MT5に残っていれば閉じる
    assert [r["kind"] for r in e.fake.requests] == ["open", "close", "open", "close"]
    state = od.load_state(od.state_path(e.paths.history_dir, DEMO))
    assert sorted((t.rule, t.status, t.reason) for t in state.values() if t.status == "closed") == [
        ("S01", "closed", "ledger_sl"), ("S02", "closed", "signal")]
    assert "⚠" not in "\n".join(e.sink.texts)


def test_run_once_in_dry_run_sends_nothing_even_with_a_trader(tmp_path, bars, calendar_csv):
    e = Live(tmp_path, bars, calendar_csv, ts("2026-11-23 20:00"), DRY)
    assert e.run("2026-11-23 21:00") == rl.EXIT_OK
    assert e.fake.requests == [] and not od.state_path(e.paths.history_dir, DRY).exists()
    assert "🟢 新規（空運転） S02 USDJPY 売り 0.41ロット" in "\n".join(e.sink.texts)


def test_run_once_demo_preflight_and_order_errors(tmp_path, bars, calendar_csv):
    e = Live(tmp_path, bars, calendar_csv, ts("2026-11-23 20:00"), DEMO)
    e.paths.kill_switch.write_text("", encoding="utf-8")
    e.fake.allowed = False
    assert e.run("2026-11-23 21:00") == rl.EXIT_OK
    text = "\n".join(e.sink.texts)
    assert "停止スイッチ（STOP ファイル）が入っています" in text and "自動売買が許可されていません" in text
    assert e.fake.requests == [] and "⚠ 入らず S02 USDJPY 売り: 停止スイッチ" in text
    # モードが demo なのに読み取りだけの入口につながっていたら、判定せずに止まる
    (tmp_path / "b").mkdir()
    e2 = Live(tmp_path / "b", bars, calendar_csv, ts("2026-11-23 20:00"), DEMO)
    reader = FakeMT5({s: b.copy() for s, b in bars.items()}, ts("2026-11-23 21:00"))
    e2.connect = lambda: reader
    assert e2.run("2026-11-23 21:00") == rl.EXIT_ERROR and "発注の入口につながっていない" in e2.sink.texts[0]
    # 発注の途中で止まっても（覚えのファイルが壊れている）、その回の通知は送り、終了コードはエラー
    (tmp_path / "c").mkdir()
    e3 = Live(tmp_path / "c", bars, calendar_csv, ts("2026-11-23 20:00"), DEMO)
    od.state_path(e3.paths.history_dir, DEMO).write_text('{"version": 99, "trades": {}}', encoding="utf-8")
    assert e3.run("2026-11-23 21:00") == rl.EXIT_ERROR and e3.fake.requests == []
    assert "🔴 エラーで止まりました" in "\n".join(e3.sink.texts) and "動いています（デモ）" in "\n".join(e3.sink.texts)
