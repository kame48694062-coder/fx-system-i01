"""T11: 毎時の判定（空運転の中身）。過去の足を1本ずつ与えて、バックテストと同じ取引になることを確かめる。"""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from fxsys.backtest.costs import CostModel
from fxsys.backtest.simulator import EXIT_END, EXIT_SIGNAL, EXIT_SL, make_signals, simulate
from fxsys.config import load_config
from fxsys.data.bars import HOUR
from fxsys.data.calendar import load_calendar
from fxsys.data.ingest import load_bars
from fxsys.execution.fake_mt5 import FakeMT5
from fxsys.execution.history import history_path
from fxsys.execution.hourly import (
    ACTION_COLUMNS,
    BLOCK_CALENDAR,
    POSITION_COLUMNS,
    STATUS_OK,
    STATUS_RETRY,
    describe,
    forming_bars,
    run_hourly,
    run_hourly_with_retry,
    split_actions,
)
from fxsys.execution.ledger import (
    EVENT_ENTER,
    EVENT_EXIT,
    EVENT_STOPPED,
    FAR,
    STATUS_CLOSED,
    STATUS_OPEN,
    LedgerError,
    build_ledger,
    diff_ledgers,
    effective_exit_time,
    rule_frame,
    view_at,
)
from fxsys.execution.mt5_reader import NotDemoAccountError
from fxsys.execution.replay import forming_times, replay
from fxsys.execution.settings import LiveConfigError, LiveSettings
from fxsys.strategies.runner import add_forming_bar

CFG = load_config()
SETTINGS = LiveSettings.from_config(CFG)
SYMBOLS = SETTINGS.symbols
FIRST = pd.Timestamp("2026-03-02 00:00", tz="UTC")   # テストを速くするため、足はここから（比べる相手のバックテストも同じ足で作る）
END = pd.Timestamp("2026-12-15 12:00", tz="UTC")     # 全ペアにそろっている範囲
DELAY = pd.Timedelta(seconds=SETTINGS.delay_after_close_sec)


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


@pytest.fixture(scope="module")
def bars():
    out = {}
    for s in SYMBOLS:
        b = load_bars(s, "H1")
        out[s] = b[(b["time"] >= FIRST) & (b["time"] <= END)].reset_index(drop=True)
    return out


@pytest.fixture(scope="module")
def calendar():
    return load_calendar()


def start_live(tmp_path, bars, asof, **fake_kw):
    """asof の1本前までの履歴と、全部の足を持つ偽のMT5（時計は asof の20秒後）。"""
    live = tmp_path / "live"
    live.mkdir()
    for s, b in bars.items():
        b[b["time"] < asof - HOUR].to_parquet(history_path(live, s), index=False)
    fake = FakeMT5({s: b.copy() for s, b in bars.items()}, asof + DELAY, **fake_kw)
    return fake, live


def hourly(fake, live, tmp_path, calendar, asof, **kw):
    fake.advance(asof + DELAY)
    return run_hourly(fake, SETTINGS, CFG, asof + DELAY, history_dir=live, calendar=calendar,
                      log_dir=tmp_path / "logs", **kw)


# --- 完了条件: 過去の足を1本ずつ与えると、バックテストと同じ取引になる ---
@pytest.mark.parametrize(
    "start, end, expect",
    [
        # 平日。S07（4時間足）の新規、上限での見送り、比較用S12の新規と決済、損切り
        ("2026-12-01 14:00", "2026-12-02 16:00", {(EVENT_ENTER, "S07", True), (EVENT_ENTER, "S02", False),
                                                    (EVENT_EXIT, "S12_EURJPY", False), (EVENT_STOPPED, "S02", False)}),
        # 金曜の午後〜週末〜月曜。週明けの最初の足、4時間足ルールの決済シグナル
        ("2026-12-04 12:00", "2026-12-07 14:00", {(EVENT_ENTER, "S12_EURJPY", False), (EVENT_EXIT, "S07", True),
                                                    (EVENT_EXIT, "S08", True)}),
    ],
)
def test_replay_matches_backtest(tmp_path, bars, calendar, start, end, expect):
    out = replay(bars, CFG, SETTINGS, calendar, ts(start), ts(end), tmp_path)
    assert out["retry"] == 0 and out["ok"] == out["steps"]
    assert out["diffs"] == []
    a = out["actions"]
    seen = set(zip(a["event"], a["rule"], a["taken"]))
    assert expect <= seen
    # この期間にバックテストで約定した取引は、ライブでもその時刻に1回だけ「新規」として出ている
    full = out["full"]
    inside = full[(full["entry_time"] >= ts(start)) & (full["entry_time"] <= ts(end))]
    enters = a[a["event"] == EVENT_ENTER]
    assert sorted(zip(enters["rule"], enters["signal_time"])) == sorted(zip(inside["rule"], inside["signal_time"]))
    # 新規が出た時刻は、約定する足の始まり（H1のルールはその時刻、4時間足のルールは区切りの時刻）
    assert (enters["asof"] == enters["entry_time"]).all()
    # 新規の時点で、口座として取るかどうかの判定がバックテストと同じ
    merged = enters.merge(full, on=["rule", "signal_time"], suffixes=("", "_bt"))
    assert (merged["taken"] == merged["taken_bt"]).all() and (merged["skip_reason"] == merged["skip_reason_bt"]).all()


def test_diff_detects_a_wrong_ledger(bars, calendar):
    """比べる道具そのものの確認: 違う時点の台帳を渡すと、違いが出る。"""
    asof = ts("2026-12-02 12:00")
    full = build_ledger(bars, CFG, calendar, END + HOUR, None)
    cut = {s: b[b["time"] < asof] for s, b in bars.items()}
    live = build_ledger(cut, CFG, calendar, asof, None)
    ok = view_at(full, asof, {r: None for r in CFG["rules"]})
    assert diff_ledgers(live, ok) == []
    later = view_at(full, asof + 6 * HOUR, forming_times(bars, CFG, asof + 6 * HOUR))
    assert diff_ledgers(live, later) != []
    wrong = ok.copy()
    wrong.loc[wrong.index[-1], "taken"] = not wrong["taken"].iloc[-1]
    assert any("taken" in d for d in diff_ledgers(live, wrong))


# --- 先読みをしない ---
def test_h4_rules_ignore_the_unfinished_h4_bar(bars, calendar):
    """閉じていない4時間足の中のH1は、始値のほかは4時間足ルールの判定に使わない。"""
    asof = ts("2026-12-02 03:00")   # 0時の区切りの途中。0・1・2時のH1は確定している
    cut = {s: b[b["time"] < asof].reset_index(drop=True) for s, b in bars.items()}
    base = build_ledger(cut, CFG, calendar, asof, None)
    bent = {s: b.copy() for s, b in cut.items()}
    u = bent["USDJPY"]
    inside = u["time"] >= ts("2026-12-02 00:00")
    u.loc[inside, "high"] += 5.0
    u.loc[inside, "low"] -= 5.0
    u.loc[inside, "close"] += 3.0
    other = build_ledger(bent, CFG, calendar, asof, None)
    cols = ["rule", "signal_time", "entry_time", "entry_price", "exit_time", "exit_price", "exit_reason", "status"]
    for rule in ("S07", "S08"):
        pd.testing.assert_frame_equal(base.loc[base["rule"] == rule, cols].reset_index(drop=True),
                                      other.loc[other["rule"] == rule, cols].reset_index(drop=True))


def test_rule_frame_h4(bars):
    h1 = bars["USDJPY"]
    asof = ts("2026-12-02 06:00")
    cut = h1[h1["time"] < asof]
    closed, forming, new_bar = rule_frame(cut, "H4", "utc", asof, None)
    assert closed["time"].iloc[-1] == ts("2026-12-02 00:00")       # 4時の区切りはまだ閉じていない
    first = cut[cut["time"] == ts("2026-12-02 04:00")].iloc[0]
    assert forming["time"] == ts("2026-12-02 04:00") and forming["open"] == first["open"] and new_bar is False
    # 区切りがちょうど始まる時刻: 確定足にその区切りのH1は無く、MT5の今の足の始値を使う
    asof = ts("2026-12-02 04:00")
    cut = h1[h1["time"] < asof]
    assert rule_frame(cut, "H4", "utc", asof, None) [1] is None
    from fxsys.execution.ledger import Forming
    f = Forming(time=asof, server_time=pd.Timestamp("2026-12-02 06:00"), open=155.5)
    closed, forming, new_bar = rule_frame(cut, "H4", "utc", asof, f)
    assert closed["time"].iloc[-1] == ts("2026-12-02 00:00") and forming["open"] == 155.5 and new_bar is True
    with pytest.raises(LedgerError):
        rule_frame(cut, "H4", "server", asof, None)


def test_ledger_rejects_future_bars(bars, calendar):
    asof = ts("2026-12-02 06:00")
    with pytest.raises(LedgerError, match="以降の足"):
        build_ledger({s: b[b["time"] <= asof] for s, b in bars.items()}, CFG, calendar, asof, None)
    with pytest.raises(LedgerError, match="正時"):
        build_ledger(bars, CFG, calendar, asof + pd.Timedelta(minutes=5), None)


def test_add_forming_bar_fills_at_open_only():
    """今動いている足では、前の足で決まったエントリーが始値で約定するだけ。損切り・利確は起きない。"""
    t = pd.date_range("2026-12-01 00:00", periods=3, freq="h", tz="UTC")
    bars = pd.DataFrame({"time": t, "server_time": t.tz_localize(None) + pd.Timedelta(hours=2),
                         "open": [100.0, 100.0, 100.0], "high": [100.1] * 3, "low": [99.9] * 3, "close": [100.0] * 3})
    sig = make_signals(bars.index)
    sig.loc[2, ["entry", "sl_dist", "tp_dist"]] = [1, 0.5, 1.0]
    cost = CostModel.from_config(CFG["cost"], "judge")
    assert simulate(bars, sig, 0.01, cost).empty     # 次の足が無いので、まだ約定しない
    forming = {"time": t[-1] + HOUR, "server_time": t[-1].tz_localize(None) + pd.Timedelta(hours=3), "open": 100.2}
    b2, s2 = add_forming_bar(bars, sig, forming)
    assert len(b2) == 4 and s2["entry"].iloc[-1] == 0 and not s2["exit_long"].iloc[-1]
    assert b2["time"].dtype == bars["time"].dtype
    tr = simulate(b2, s2, 0.01, cost)
    assert len(tr) == 1
    row = tr.iloc[0]
    assert row["entry_time"] == t[-1] + HOUR and row["entry_price"] == 100.2 and row["exit_reason"] == EXIT_END
    assert row["sl_price"] == pytest.approx(99.7) and row["tp_price"] == pytest.approx(101.2)
    with pytest.raises(ValueError):
        add_forming_bar(bars, sig, {**forming, "time": t[-1]})


def test_effective_exit_time():
    t0 = ts("2026-12-01 08:00")
    tr = pd.DataFrame({
        "entry_time": [t0, t0, t0, t0],
        "exit_time": [t0 + 4 * HOUR, t0 + 4 * HOUR, t0 + 4 * HOUR, t0 + 4 * HOUR],
        "exit_reason": [EXIT_SL, EXIT_SL, EXIT_SIGNAL, EXIT_END],
        "tf_hours": [1, 4, 4, 1],
    })
    eff = effective_exit_time(tr)
    assert eff[0] == t0 + 5 * HOUR      # H1の損切りは、届いた足が閉じた時刻
    assert eff[1] == t0 + 8 * HOUR      # 4時間足の損切りは、その4時間足が閉じた時刻
    assert eff[2] == t0 + 4 * HOUR      # 決済シグナルは、次の足の始まり（そのまま）
    assert eff[3] == t0 + FAR           # 持っている取引は未決済


# --- 毎時の判定 ---
def test_hourly_enter_and_positions(tmp_path, bars, calendar):
    asof = ts("2026-12-01 20:00")   # S07（4時間足、16時の足のシグナル）が約定する時刻
    fake, live = start_live(tmp_path, bars, asof)
    res = hourly(fake, live, tmp_path, calendar, asof)
    assert res.status == STATUS_OK and res.market_open and res.asof == asof
    assert all(r.added == 1 and r.unknown_gaps == 0 for r in res.appended.values())
    enter = res.actions[res.actions["event"] == EVENT_ENTER]
    assert list(enter["rule"]) == ["S07"] and bool(enter["taken"].iloc[0]) and enter["blocked"].iloc[0] == ""
    u = bars["USDJPY"]
    assert enter["entry_price"].iloc[0] == u.loc[u["time"] == asof, "open"].iloc[0]   # 今の足の始値
    assert enter["exit_reason"].iloc[0] is None
    held = res.positions
    assert {"S07", "S08"} <= set(held.loc[held["taken"], "rule"])
    assert (res.ledger.loc[res.ledger["status"] == STATUS_OPEN, "exit_reason"] == EXIT_END).all()
    assert any("新規 S07" in line and "入る" in line for line in describe(res))
    # ログは1行のJSON
    lines = (tmp_path / "logs" / "hourly_202612.jsonl").read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[-1])
    assert rec["status"] == "ok" and rec["mode"] == "dry_run" and rec["asof"].startswith("2026-12-01T20:00")
    assert [a["rule"] for a in rec["actions"] if a["event"] == EVENT_ENTER] == ["S07"]
    assert rec["bars"]["USDJPY"]["added"] == 1
    # 次の時刻: 同じ取引は「持っている」ままで、新規としては出ない
    res2 = hourly(fake, live, tmp_path, calendar, asof + HOUR)
    assert "S07" in set(res2.positions["rule"])
    assert "S07" not in set(res2.actions.loc[res2.actions["event"] == EVENT_ENTER, "rule"])


def test_hourly_skip_reason_is_recorded(tmp_path, bars, calendar):
    asof = ts("2026-12-02 10:00")   # S02 の買い。USDJPY の買いが2つ（S08・S07）あるので上限で見送り
    fake, live = start_live(tmp_path, bars, asof)
    res = hourly(fake, live, tmp_path, calendar, asof)
    row = res.actions[(res.actions["event"] == EVENT_ENTER) & (res.actions["rule"] == "S02")].iloc[0]
    assert not row["taken"] and row["skip_reason"] == "max_same_pair_dir"
    virtual = res.positions[~res.positions["taken"]]
    assert "S02" in set(virtual["rule"])                      # 見送った取引も仮想のポジションとして追う
    assert any("見送り（max_same_pair_dir）" in line for line in describe(res))


def test_hourly_waits_for_late_bar(tmp_path, bars, calendar):
    """確定足が1ペアだけ届いていないあいだは判定を進めず、届いたら進める。"""
    asof = ts("2026-12-02 10:00")
    fake, live = start_live(tmp_path, bars, asof)
    late = bars["GBPUSD"][bars["GBPUSD"]["time"] == asof - HOUR]
    fake.drop_bars("GBPUSD", [asof - HOUR])
    res = hourly(fake, live, tmp_path, calendar, asof)
    assert res.status == STATUS_RETRY and "GBPUSD" in res.reason and res.ledger is None
    assert any("判定を進めない" in line for line in describe(res))
    rec = json.loads((tmp_path / "logs" / "hourly_202612.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["status"] == "retry" and "actions" not in rec

    waits = []

    settles = []

    def sleep(sec):   # 待っているあいだに足が届く
        if sec == SETTINGS.settle_wait_sec:   # 足す前の取り直しの待ち（足す足がある回だけ）
            settles.append(sec)
            return
        waits.append(sec)
        if len(waits) == 2:
            fake._bars["GBPUSD"] = pd.concat([fake._bars["GBPUSD"], late]).sort_values("time").reset_index(drop=True)

    clock = iter([asof + DELAY + pd.Timedelta(seconds=20 * i) for i in range(10)])
    res = run_hourly_with_retry(fake, SETTINGS, CFG, clock=lambda: next(clock), sleep=sleep, history_dir=live,
                                calendar=calendar, log_dir=tmp_path / "logs")
    assert res.status == STATUS_OK and res.attempts == 3 and waits == [SETTINGS.data_retry_wait_sec] * 2
    assert len(settles) == 1   # 足す足があったのは、GBPUSD が届いた回だけ（ほかの3ペアは最初の1回で足してある）
    assert "S02" in set(res.actions["rule"])


def test_retry_gives_up(tmp_path, bars, calendar):
    asof = ts("2026-12-02 10:00")
    fake, live = start_live(tmp_path, bars, asof)
    fake.drop_bars("GBPUSD", [asof - HOUR])
    n = {"sleep": 0}
    clock = iter([asof + DELAY + pd.Timedelta(seconds=20 * i) for i in range(20)])
    res = run_hourly_with_retry(fake, SETTINGS, CFG, clock=lambda: next(clock),
                                sleep=lambda s: n.__setitem__("sleep", n["sleep"] + (s == SETTINGS.data_retry_wait_sec)),
                                history_dir=live,
                                calendar=calendar, write_log=False)
    assert res.status == STATUS_RETRY and n["sleep"] == SETTINGS.data_retries and res.attempts == SETTINGS.data_retries + 1
    # 次の足の時刻になったら、そこでやめる
    clock = iter([asof + DELAY, asof + HOUR + DELAY])
    res = run_hourly_with_retry(fake, SETTINGS, CFG, clock=lambda: next(clock), sleep=lambda s: None,
                                history_dir=live, calendar=calendar, write_log=False)
    assert res.status == STATUS_RETRY and res.attempts == 1


def test_hourly_waits_when_current_bar_missing_for_one_pair(tmp_path, bars, calendar):
    asof = ts("2026-12-02 10:00")
    fake, live = start_live(tmp_path, bars, asof)
    fake.drop_bars("EURUSD", [asof])      # 今の足が、EURUSD だけまだ無い
    assert forming_bars(fake, SYMBOLS, asof)["EURUSD"] is None
    res = hourly(fake, live, tmp_path, calendar, asof)
    assert res.status == STATUS_RETRY and "EURUSD" in res.reason


def test_hourly_weekend(tmp_path, bars, calendar):
    asof = ts("2026-12-05 10:00")   # 土曜
    fake, live = start_live(tmp_path, bars, ts("2026-12-04 20:00"))
    res = hourly(fake, live, tmp_path, calendar, asof)
    assert res.status == STATUS_OK and not res.market_open
    assert not (res.actions["event"].isin([EVENT_ENTER, EVENT_EXIT])).any()
    assert len(res.positions) > 0      # 持ち越しているポジションはそのまま
    assert all(r.unknown_gaps == 0 for r in res.appended.values())


def test_stale_calendar_blocks_new_entries(tmp_path, bars, calendar):
    asof = ts("2026-12-01 20:00")
    fake, live = start_live(tmp_path, bars, asof)
    short = calendar[calendar["time"] <= asof + pd.Timedelta(days=2)]   # 予定が2日先までしか無い
    res = hourly(fake, live, tmp_path, short, asof)
    assert res.calendar["stale"] is True
    enter = res.actions[res.actions["event"] == EVENT_ENTER]
    assert list(enter["blocked"]) == [BLOCK_CALENDAR]
    assert "S07" not in set(res.positions["rule"])
    assert any("見送り（calendar_stale）" in line for line in describe(res))


def test_stale_calendar_with_no_positions(bars, calendar):
    """予定が切れていて、持っている取引が1つも無いときも、空の表を返す（列が消えない）。"""
    asof = ts("2026-12-02 12:00")
    led = build_ledger({s: b[b["time"] < asof] for s, b in bars.items()}, CFG, calendar, asof, None)
    none_open = led[led["status"] == STATUS_CLOSED]
    actions, positions = split_actions(none_open, BLOCK_CALENDAR)
    assert positions.empty and list(positions.columns) == POSITION_COLUMNS
    assert list(actions.columns) == ACTION_COLUMNS
    actions, positions = split_actions(none_open.iloc[0:0], BLOCK_CALENDAR)
    assert actions.empty and positions.empty and list(positions.columns) == POSITION_COLUMNS


def test_hourly_stops_on_non_demo_account(tmp_path, bars, calendar):
    asof = ts("2026-12-01 20:00")
    fake, live = start_live(tmp_path, bars, asof, trade_mode="real")
    with pytest.raises(NotDemoAccountError):
        hourly(fake, live, tmp_path, calendar, asof)
    assert not (tmp_path / "logs").exists()


def test_retry_settings():
    assert SETTINGS.data_retries == 6 and SETTINGS.data_retry_wait_sec == 20
    # 取り直しの合計は、次の足の時刻より十分手前で終わる
    assert SETTINGS.delay_after_close_sec + SETTINGS.data_retries * SETTINGS.data_retry_wait_sec < 600
    bad = copy.deepcopy(CFG)
    bad["live"]["run"]["data_retries"] = -1
    with pytest.raises(LiveConfigError):
        LiveSettings.from_config(bad)


def test_closed_rows_are_final(bars, calendar):
    """決済済みとして出た取引は、あとで足が増えても中身が変わらない（台帳を毎回作り直しても、過去は動かない）。"""
    a1, a2 = ts("2026-12-02 16:00"), ts("2026-12-09 16:00")
    l1 = build_ledger({s: b[b["time"] < a1] for s, b in bars.items()}, CFG, calendar, a1, None)
    l2 = build_ledger({s: b[b["time"] < a2] for s, b in bars.items()}, CFG, calendar, a2, None)
    done = l1[l1["status"] == STATUS_CLOSED].set_index(["rule", "signal_time"])
    later = l2.set_index(["rule", "signal_time"]).loc[done.index]
    cols = ["entry_time", "entry_price", "exit_time", "exit_price", "exit_reason", "pnl_pips", "taken", "skip_reason"]
    pd.testing.assert_frame_equal(done[cols], later[cols])
    assert np.allclose(done["balance_at_entry"].dropna(), later.loc[done["balance_at_entry"].notna(), "balance_at_entry"])
