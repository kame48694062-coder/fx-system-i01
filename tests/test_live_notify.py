"""T13: Discord の通知の文面、送った印、日次のまとめ（バックテストとの差）。送信は偽の送り先で確かめる。"""
from __future__ import annotations

import copy
import io
import json
import urllib.error

import pandas as pd
import pytest

from fxsys.config import load_config
from fxsys.data.calendar import load_calendar
from fxsys.data.ingest import load_bars
from fxsys.execution import notify as nt
from fxsys.execution.daily import (
    build_summary,
    daily_path,
    day_window,
    format_summary,
    last_finished_day,
    read_hourly_log,
    summary_due,
)
from fxsys.execution.fake_mt5 import FakeMT5
from fxsys.execution.history import history_path
from fxsys.execution.hourly import ACTION_COLUMNS, LOT_COLUMNS, POSITION_COLUMNS, STATUS_OK, STATUS_RETRY, HourlyResult, run_hourly
from fxsys.execution.settings import LiveConfigError, LiveSettings, Secrets
from fxsys.risk.portfolio import RiskLimits

CFG = load_config()
SETTINGS = LiveSettings.from_config(CFG)
LIMITS = RiskLimits.from_config(dict(CFG))
URL = "https://discord.com/api/webhooks/123456/SECRET-token_abc"
FIRST = pd.Timestamp("2026-03-02 00:00", tz="UTC")
END = pd.Timestamp("2026-12-15 12:00", tz="UTC")
DELAY = pd.Timedelta(seconds=SETTINGS.delay_after_close_sec)
HOUR = pd.Timedelta(hours=1)


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def action(event="enter", rule="S07", pair="USDJPY", side=1, taken=True, skip_reason="", blocked="", **kw):
    row = {"event": event, "rule": rule, "pair": pair, "side": side, "signal_time": ts("2026-12-01 12:00"),
           "entry_time": ts("2026-12-01 16:00"), "entry_price": 156.123, "sl_pips": 107.3, "sl_price": 155.05,
           "tp_price": 158.2, "exit_reason": None, "exit_price": None, "pnl_pips": None, "taken": taken,
           "skip_reason": skip_reason, "blocked": blocked, "lot": 0.13, "risk_money": 13949.0}
    return {**row, **kw}


def make_result(actions=(), status=STATUS_OK, now="2026-12-01 16:00:20", stops=None, calendar=None, account=None,
                positions=(), **kw) -> HourlyResult:
    now_utc = ts(now)
    return HourlyResult(
        asof=now_utc.floor("h"), now_utc=now_utc, status=status, mode="dry_run", market_open=True,
        actions=pd.DataFrame(list(actions), columns=ACTION_COLUMNS + LOT_COLUMNS),
        positions=pd.DataFrame(list(positions), columns=POSITION_COLUMNS),
        account=account or {"currency": "JPY", "balance": 5_000_000.0, "equity": 4_990_000.0, "below_design": False},
        stops=stops or {"block": "", "day": "2026-12-02", "value": 4_990_000.0, "day_change": -0.002,
                        "month_change": -0.002, "drawdown": 0.002},
        calendar=calendar or {"last": ts("2027-02-19"), "days_ahead": 80.0, "stale": False}, **kw)


# --- 文面 ---
def test_messages_for_enter_skip_and_exit():
    res = make_result([
        action(),
        action(rule="S02", skip_reason="max_total", taken=False),
        action(rule="S01", skip_reason="filter:vol_low,adx_low", taken=False),
        action(rule="S08", blocked="calendar_stale"),
        action(rule="S05", blocked="below_min_lot", lot=0.0),
        action(rule="S12_EURJPY", pair="EURJPY", skip_reason="compare_only", taken=False),
        action(event="stopped", rule="S03", side=-1, exit_reason="sl", exit_price=156.5, pnl_pips=-33.0),
        action(event="exit", rule="S09", taken=False, exit_reason="signal", exit_price=156.0, pnl_pips=12.0),
    ])
    msgs = nt.action_messages(res, SETTINGS)
    assert [m.event for m in msgs] == ["signal", "skip", "skip", "skip", "skip", "signal"]
    new = msgs[0].text
    assert "新規（空運転） S07 USDJPY 買い 0.13ロット" in new
    assert "始値 156.123" in new and "損切り 155.050（107.3pips）" in new and "13,949 JPY" in new
    assert "同時ポジションの上限" in msgs[1].text
    assert "環境フィルター（vol_low,adx_low）" in msgs[2].text
    assert "経済カレンダーの予定切れ" in msgs[3].text
    assert "最小ロット未満" in msgs[4].text
    assert "決済（空運転） S03 USDJPY 売り 損切り 156.500 -33.0pips" in msgs[5].text
    # 比較用のルールと、仮想の取引の決済は毎時の通知に出さない
    assert not any("S12" in m.text or "S09" in m.text for m in msgs)


def test_no_action_messages_when_not_judged():
    res = make_result(status=STATUS_RETRY, reason="確定足がまだ届いていない: GBPUSD", attempts=7)
    assert nt.action_messages(res, SETTINGS) == []
    notices = nt.notice_messages(res, SETTINGS)
    assert len(notices) == 1 and notices[0].event == "error"
    assert "判定を進められませんでした（7回試行）" in notices[0].text and "GBPUSD" in notices[0].text


def test_notices_for_stale_calendar_and_low_balance():
    res = make_result(calendar={"last": ts("2026-12-15"), "days_ahead": -14.0, "stale": True},
                      account={"currency": "JPY", "balance": 8000.0, "equity": 8000.0, "below_design": True})
    texts = [m.text for m in nt.notice_messages(res, SETTINGS)]
    assert any("経済カレンダーの予定が切れています（最後の予定 2026-12-15）" in t and "新規は入りません" in t for t in texts)
    assert any("設計の前提（3,000,000）を下回っています: 8,000 JPY" in t for t in texts)


@pytest.mark.parametrize("block, day, expect_key, word", [
    ("live_daily_stop", "2026-12-02", "live_daily_stop:2026-12-02", "日次の停止"),
    ("live_monthly_stop", "2026-12-02", "live_monthly_stop:2026-12", "月次の停止"),
    ("live_dd_halt", "2026-12-02", "live_dd_halt", "ユーザーが見直すまで再開しません"),
])
def test_stop_message_once_per_stop(block, day, expect_key, word):
    stops = {"block": block, "day": day, "value": 4_800_000.0, "day_change": -0.031, "month_change": -0.04,
             "drawdown": 0.04}
    res = make_result(stops=stops)
    assert nt.stop_key(stops) == expect_key
    msg = nt.stop_message(res, nt.NotifyState())
    assert msg.event == "stop" and word in msg.text and "4,800,000" in msg.text and "-3.10%" in msg.text
    assert nt.stop_message(res, nt.NotifyState(stop_key=expect_key)) is None
    assert nt.stop_message(make_result(), nt.NotifyState()) is None


def test_heartbeat_text_and_interval():
    pos = [{c: None for c in POSITION_COLUMNS} | {"taken": True}, {c: None for c in POSITION_COLUMNS} | {"taken": False}]
    res = make_result(positions=pos)
    text = nt.heartbeat_message(res, SETTINGS).text
    assert "動いています（空運転）" in text and "最後の判定 12/02 01:00" in text   # 日本時間
    assert "残高 5,000,000、有効証拠金 4,990,000 JPY" in text and "口座 1、仮想 1" in text and "80日先まで" in text
    st = nt.NotifyState()
    assert nt.heartbeat_due(st, res.now_utc, SETTINGS)
    st.heartbeat_last = res.now_utc.isoformat()
    assert not nt.heartbeat_due(st, res.now_utc + pd.Timedelta(hours=SETTINGS.heartbeat_hours - 1), SETTINGS)
    assert nt.heartbeat_due(st, res.now_utc + pd.Timedelta(hours=SETTINGS.heartbeat_hours), SETTINGS)


def test_error_message_hides_secrets():
    exc = RuntimeError(f"接続に失敗 {URL} password=hunter2x")
    text = nt.error_message(exc, SETTINGS, secret_values=("hunter2x",)).text
    assert "エラーで止まりました: RuntimeError" in text
    assert "SECRET" not in text and "hunter2x" not in text and "discord.com" not in text


# --- 送信 ---
def test_chunk_splits_at_limit():
    parts = nt.chunk(["a" * 10, "b" * 10, "c" * 25, "d"], 21)
    assert parts == ["a" * 10 + "\n" + "b" * 10, "c" * 21, "c" * 4 + "\n" + "d"]
    assert all(len(p) <= 21 for p in parts)
    assert nt.chunk([], 10) == []


class FakeResponse:
    def __init__(self, status=204):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_discord_webhook_posts_json_and_hides_url():
    seen = {}

    def opener(req, timeout):
        seen.update(url=req.full_url, body=json.loads(req.data.decode("utf-8")), timeout=timeout,
                    ctype=req.get_header("Content-type"))
        return FakeResponse()

    hook = nt.DiscordWebhook(URL, SETTINGS.notify_url_prefixes, SETTINGS.notify_timeout_sec, opener=opener)
    hook.deliver("テスト")
    assert seen == {"url": URL, "body": {"content": "テスト"}, "timeout": SETTINGS.notify_timeout_sec,
                    "ctype": "application/json"}
    assert "SECRET" not in repr(hook)

    def http_error(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))

    def cut(req, timeout):
        raise OSError(f"cannot reach {req.full_url}")

    for bad, word in ((http_error, "HTTP 404"), (cut, "OSError"), (lambda r, timeout: FakeResponse(500), "HTTP 500")):
        with pytest.raises(nt.NotifyError) as e:
            nt.DiscordWebhook(URL, SETTINGS.notify_url_prefixes, 1, opener=bad).deliver("x")
        assert word in str(e.value) and "SECRET" not in str(e.value) and e.value.__cause__ is None


def test_webhook_rejects_other_urls_and_missing_url_goes_nowhere():
    with pytest.raises(nt.NotifyError) as e:
        nt.DiscordWebhook("https://example.com/hook/SECRET", SETTINGS.notify_url_prefixes, 1)
    assert "SECRET" not in str(e.value)
    assert isinstance(nt.make_sink(Secrets(), SETTINGS), nt.NullSink)
    assert isinstance(nt.make_sink(Secrets(discord_webhook_url=URL), SETTINGS), nt.DiscordWebhook)


def test_dispatch_logs_and_never_raises(tmp_path):
    now = ts("2026-12-01 16:00:20")
    msgs = [nt.Message("signal", "新規"), nt.Message("order", "発注"), nt.Message("unknown", "出さない")]
    sink = nt.MemorySink()
    assert nt.dispatch(msgs, sink, SETTINGS, now, tmp_path)
    assert sink.texts == ["新規\n発注"]
    assert not nt.dispatch(msgs, nt.MemorySink(fail=True), SETTINGS, now, tmp_path)   # 失敗しても例外にしない
    recs = [json.loads(x) for x in (tmp_path / "notify_202612.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["delivered"] for r in recs] == [True, False]
    assert recs[1]["error"].startswith("NotifyError") and len(recs[0]["messages"]) == 2
    # 設定で外した種類は送らない
    cfg = copy.deepcopy(CFG)
    cfg["live"]["notify"]["events"] = ["error"]
    quiet = nt.MemorySink()
    assert nt.dispatch(msgs, quiet, LiveSettings.from_config(cfg), now, tmp_path) and quiet.texts == []


def test_notify_settings_are_checked():
    for key, value in (("channel", "slack"), ("events", ["signal", "tweet"]), ("max_chars", 5000),
                       ("url_prefixes", ["http://discord.com/api/webhooks/"]), ("timeout_sec", 0)):
        cfg = copy.deepcopy(CFG)
        cfg["live"]["notify"][key] = value
        with pytest.raises(LiveConfigError):
            LiveSettings.from_config(cfg)


# --- 毎時の流れ（送った印） ---
def test_notify_hourly_state(tmp_path):
    hist, logs = tmp_path / "live", tmp_path / "logs"
    stops = {"block": "live_daily_stop", "day": "2026-12-02", "value": 4_800_000.0, "day_change": -0.031,
             "month_change": -0.031, "drawdown": 0.031}
    stale = {"last": ts("2026-12-15"), "days_ahead": -14.0, "stale": True}
    sink = nt.MemorySink()
    hist.mkdir()
    nt.save_state(nt.state_path(hist, SETTINGS), nt.NotifyState(summary_day="2099-01-01"))   # 日次のまとめは別のテストで見る

    def run(now, **kw):
        res = make_result(now=now, **kw)
        return [m.event for m in nt.notify_hourly(res, SETTINGS, CFG, sink, hist, logs)]

    # 1回目: 新規、停止、注意、動いている印がまとめて1通
    assert run("2026-12-01 16:00:20", actions=[action()], stops=stops, calendar=stale) == ["signal", "stop", "error", "heartbeat"]
    assert len(sink.texts) == 1 and "新規" in sink.texts[0] and "停止" in sink.texts[0] and "動いています" in sink.texts[0]
    # 2回目: 同じ停止・同じ注意はくり返さない。送るものが無ければ送らない
    assert run("2026-12-01 17:00:20", stops=stops, calendar=stale) == []
    assert len(sink.texts) == 1
    # 注意は error_repeat_hours が過ぎたらもう一度
    later = ts("2026-12-01 16:00:20") + pd.Timedelta(hours=SETTINGS.error_repeat_hours)
    assert run(str(later.tz_localize(None)), stops=stops, calendar=stale) == ["error"]
    # 停止が解けて、別の日にまたかかったら知らせる
    assert run("2026-12-02 20:00:20") == ["heartbeat"]
    assert run("2026-12-02 21:00:20", stops={**stops, "day": "2026-12-03"}) == ["stop"]
    state = nt.load_state(nt.state_path(hist, SETTINGS))
    assert state.stop_key == "live_daily_stop:2026-12-03" and state.heartbeat_last.startswith("2026-12-02T20:00:20")


def test_failed_delivery_is_retried_next_hour(tmp_path):
    hist, logs = tmp_path / "live", tmp_path / "logs"
    stops = {"block": "live_dd_halt", "day": "2026-12-02", "value": 4_200_000.0, "day_change": -0.01,
             "month_change": -0.05, "drawdown": 0.16}
    res = make_result(stops=stops)
    assert [m.event for m in nt.notify_hourly(res, SETTINGS, CFG, nt.MemorySink(fail=True), hist, logs)] == ["stop", "heartbeat"]
    sink = nt.MemorySink()
    res2 = make_result(now="2026-12-01 17:00:20", stops=stops)
    assert [m.event for m in nt.notify_hourly(res2, SETTINGS, CFG, sink, hist, logs)] == ["stop", "heartbeat"]
    assert "最大DDの全停止" in sink.texts[0]


def test_notify_error_dedupes(tmp_path):
    sink = nt.MemorySink()
    now = ts("2026-12-01 16:00:20")
    exc = RuntimeError("履歴とMT5の値が違う")
    assert len(nt.notify_error(exc, SETTINGS, sink, now, tmp_path / "live", tmp_path / "logs")) == 1
    assert nt.notify_error(exc, SETTINGS, sink, now + HOUR, tmp_path / "live", tmp_path / "logs") == []
    assert len(sink.texts) == 1 and "履歴とMT5の値が違う" in sink.texts[0]


def test_broken_state_file_starts_over(tmp_path):
    path = nt.state_path(tmp_path, SETTINGS)
    path.write_text("{こわれている", encoding="utf-8")
    assert nt.load_state(path) == nt.NotifyState()


def test_cli_check_does_not_print_url(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(SETTINGS.webhook_env, raising=False)
    env = tmp_path / ".env"
    env.write_text(f"{SETTINGS.webhook_env}={URL}\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["notify", "--check", "--env", str(env)])
    nt.main()
    out = capsys.readouterr().out
    assert out.startswith("OK") and "SECRET" not in out and "discord.com" not in out
    env.write_text(f"{SETTINGS.webhook_env}=\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        nt.main()
    assert capsys.readouterr().out.startswith("NG")


# --- 日次のまとめ ---
def test_day_window_follows_ny_17():
    assert day_window("2026-12-02", LIMITS) == (ts("2026-12-01 22:00"), ts("2026-12-02 22:00"))   # 冬時間
    assert day_window("2026-07-02", LIMITS) == (ts("2026-07-01 21:00"), ts("2026-07-02 21:00"))   # 夏時間
    assert last_finished_day(ts("2026-12-02 21:59"), LIMITS) == "2026-12-01"
    assert last_finished_day(ts("2026-12-02 22:00"), LIMITS) == "2026-12-02"


def test_summary_due_after_7_jst_once_per_day():
    st = nt.NotifyState()
    assert summary_due(st, ts("2026-12-02 21:00:20"), SETTINGS, CFG) is None            # 日本時間 6時
    assert summary_due(st, ts("2026-12-02 22:00:20"), SETTINGS, CFG) == "2026-12-02"    # 日本時間 7時
    st.summary_day = "2026-12-02"
    assert summary_due(st, ts("2026-12-03 05:00:20"), SETTINGS, CFG) is None
    assert summary_due(st, ts("2026-12-03 22:00:20"), SETTINGS, CFG) == "2026-12-03"
    # PCが止まっていて時刻を過ぎたら、次に動いた回に作る
    assert summary_due(st, ts("2026-12-04 03:00:20"), SETTINGS, CFG) == "2026-12-03"


@pytest.fixture(scope="module")
def bars():
    out = {}
    for s in SETTINGS.symbols:
        b = load_bars(s, "H1")
        out[s] = b[(b["time"] >= FIRST) & (b["time"] <= END)].reset_index(drop=True)
    return out


@pytest.fixture(scope="module")
def calendar():
    return load_calendar()


@pytest.fixture(scope="module")
def live_day(tmp_path_factory, bars, calendar):
    """2026-12-02 の取引日（12/01 22:00〜12/02 22:00 UTC）を、偽のMT5で毎時動かした記録。"""
    tmp = tmp_path_factory.mktemp("day")
    hist, logs = tmp / "live", tmp / "logs"
    hist.mkdir()
    start, end = day_window("2026-12-02", LIMITS)
    for s, b in bars.items():
        b[b["time"] < start - HOUR].to_parquet(history_path(hist, s), index=False)
    fake = FakeMT5({s: b.copy() for s, b in bars.items()}, start + DELAY)
    sink = nt.MemorySink()
    sent = []
    for asof in pd.date_range(start, end, freq="h"):
        fake.advance(asof + DELAY)
        res = run_hourly(fake, SETTINGS, CFG, asof + DELAY, history_dir=hist, calendar=calendar, log_dir=logs)
        assert res.status == STATUS_OK
        sent.append(nt.notify_hourly(res, SETTINGS, CFG, sink, hist, logs, calendar))
    return {"hist": hist, "logs": logs, "sink": sink, "sent": sent, "start": start, "end": end}


def test_hourly_log_has_spread(live_day):
    recs = read_hourly_log(live_day["logs"], live_day["start"], live_day["end"])
    assert len(recs) == 24
    assert all(set(r["spread_pips"]) == set(SETTINGS.trade_symbols) for r in recs.values())
    assert next(iter(recs.values()))["spread_pips"]["USDJPY"] == 2.0   # 偽のMT5: 20ポイント


def test_daily_summary_matches_backtest(live_day, calendar):
    """完了条件: 1日動かした記録と、同じ期間のバックテストが一致する、というまとめが出る。"""
    # 最後の回（日本時間7時）に、日次のまとめが1回だけ送られている
    events = [[m.event for m in ms] for ms in live_day["sent"]]
    assert [i for i, e in enumerate(events) if "daily_summary" in e] == [0, len(events) - 1]
    # 最初の回のまとめは、動かす前の日のもの。記録が無いとだけ出て、違いは並べない
    first = live_day["sink"].texts[0]
    assert "日次のまとめ 2026-12-01" in first and "毎時の記録がありません" in first and "違い" not in first
    saved = json.loads(daily_path(live_day["logs"], "2026-12-02").read_text(encoding="utf-8"))
    assert saved["runs"] == {"open_hours": 24, "ok": 24, "not_ok": 0, "logged": 24, "missing": []}
    bt = saved["backtest"]
    assert bt["diffs"] == [] and bt["enters"] >= 1 and bt["exits"] >= 1
    assert bt["enters_same"] == bt["enters"] and bt["exits_same"] == bt["exits"]
    live = saved["live"]
    n_new = live["entered"] + sum(live["blocked"].values()) + sum(live["skipped"].values()) + live["compare_only"]
    assert n_new == bt["enters"] and live["exits_account"] + live["exits_virtual"] == bt["exits"]
    assert saved["spread_pips"]["USDJPY"] == {"mean": 2.0, "max": 2.0, "n": 24} and saved["fills"] is None
    text = live_day["sink"].texts[-1]
    assert "日次のまとめ 2026-12-02（空運転。12/02 07:00〜12/03 07:00 日本時間）" in text
    assert "市場が開いていた 24時間のうち 24時間で記録あり" in text
    assert "バックテストとの差: 一致" in text and "判定のコストは 3.0" in text
    assert "約定価格の差: 発注を始めてから記録します" in text and "口座: 残高 5,000,000" in text


def test_daily_summary_reports_differences(live_day, calendar, tmp_path):
    """記録が欠けた時刻と、バックテストと違う記録は、違いとして出る。"""
    start, end = live_day["start"], live_day["end"]
    src = live_day["logs"] / "hourly_202612.jsonl"
    recs = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines()]
    with_new = [r for r in recs if any(a["event"] == "enter" for a in r.get("actions", []))
                and start <= pd.Timestamp(r["asof"]) < end]
    assert len(with_new) >= 2
    drop, edit = with_new[0], with_new[1]
    dropped = [a["rule"] for a in drop["actions"] if a["event"] == "enter"]
    for a in edit["actions"]:
        if a["event"] == "enter":
            a["entry_price"] += 0.05
            edited = a["rule"]
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "hourly_202612.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs if r is not drop) + "\n", encoding="utf-8")
    s = build_summary("2026-12-02", end + DELAY, SETTINGS, CFG, live_day["hist"], logs, calendar)
    assert s["runs"]["missing"] == [pd.Timestamp(drop["asof"]).isoformat()] and s["runs"]["ok"] == 23
    diffs = s["backtest"]["diffs"]
    assert any("ライブの記録に無い" in d and dropped[0] in d for d in diffs)
    assert any(edited in d and "entry_price" in d for d in diffs)
    text = format_summary(s, SETTINGS)
    assert "記録なし 1時間" in text and f"違い {len(diffs)}件" in text


def test_daily_summary_on_closed_day(live_day, calendar, tmp_path):
    """市場が休みの日（土曜の取引日）は、休みとだけ出す。"""
    s = build_summary("2026-11-28", ts("2026-11-28 22:00:20"), SETTINGS, CFG, live_day["hist"], tmp_path, calendar)
    assert s["runs"]["open_hours"] == 0 and s["backtest"]["enters"] == 0
    assert "市場は休みでした" in format_summary(s, SETTINGS)


def test_summary_failure_does_not_stop_other_notifications(tmp_path):
    """履歴が読めないなどでまとめが作れなくても、ほかの通知は送り、次の回にもう一度作る。"""
    hist, logs = tmp_path / "live", tmp_path / "logs"
    sink = nt.MemorySink()
    res = make_result(now="2026-12-02 22:00:20", actions=[action()])
    events = [m.event for m in nt.notify_hourly(res, SETTINGS, CFG, sink, hist, logs)]
    assert events == ["signal", "heartbeat", "error"]
    assert "日次のまとめ（2026-12-02）を作れませんでした" in sink.texts[0]
    assert nt.load_state(nt.state_path(hist, SETTINGS)).summary_day is None
