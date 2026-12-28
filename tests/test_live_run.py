"""T14: 毎時の入口（空運転の起動）。偽のMT5と偽の送り先で、起動時の点検・二重起動の防止・エラーの通知を確かめる。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from fxsys.config import ROOT, load_config
from fxsys.data.bars import BAR_COLUMNS, DataError
from fxsys.data.calendar import load_calendar, load_live_calendar
from fxsys.data.ingest import load_bars
from fxsys.execution import run_live as rl
from fxsys.execution.fake_mt5 import FakeMT5, default_symbol_info
from fxsys.execution.history import history_path, load_history
from fxsys.execution.mt5_reader import MT5Error, Position
from fxsys.execution.notify import MemorySink
from fxsys.execution.settings import LiveConfigError, LiveSettings, Secrets, env_value
from fxsys.execution.stops import load_state, state_path
from fxsys.risk.portfolio import RiskLimits
from fxsys.execution.stops import update_stops

CFG = load_config()
SETTINGS = LiveSettings.from_config(CFG)
FIRST = pd.Timestamp("2026-03-02 00:00", tz="UTC")
END = pd.Timestamp("2026-12-15 12:00", tz="UTC")
NOW = pd.Timestamp("2026-12-02 10:00:00", tz="UTC")   # タスクスケジューラが起こす時刻（毎時0分）
HOUR = pd.Timedelta(hours=1)
URL = "https://discord.com/api/webhooks/123456/SECRET-token_abc"
SECRETS = Secrets(mt5_login=12345678, mt5_password="pw-SECRET", mt5_server="Fake-MT5", discord_webhook_url=URL)


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


@pytest.fixture(scope="module")
def bars():
    out = {}
    for s in SETTINGS.symbols:
        b = load_bars(s, "H1")
        out[s] = b[(b["time"] >= FIRST) & (b["time"] <= END)].reset_index(drop=True)
    return out


@pytest.fixture(scope="module")
def calendar_csv(tmp_path_factory):
    """MT5が書き出す形（UTF-16、サーバー時刻、utc_offset_h 列）の calendar.csv。中身は data/processed と同じ。"""
    cal = load_calendar()
    raw = pd.DataFrame({
        "time": cal["source_time"].dt.strftime("%Y.%m.%d %H:%M"), "country": "XX", "currency": cal["currency"],
        "event": cal["event"], "importance": cal["importance"], "actual": "", "forecast": "", "previous": "",
        "impact": "CALENDAR_IMPACT_NA", "utc_offset_h": 2,
    })
    path = tmp_path_factory.mktemp("mt5files") / "calendar.csv"
    raw.to_csv(path, index=False, encoding="utf-16")
    return path


class Clock:
    """進められる時計。sleep で進む。"""

    def __init__(self, now: pd.Timestamp) -> None:
        self.now, self.slept = now, []

    def __call__(self) -> pd.Timestamp:
        return self.now

    def sleep(self, sec: float) -> None:
        self.slept.append(sec)
        self.now += pd.Timedelta(seconds=sec)


class Env:
    """1回の実行に要るもの一式。"""

    def __init__(self, tmp: Path, bars, csv: Path | None, now: pd.Timestamp = NOW, with_history: bool = True) -> None:
        self.paths = rl.Paths(history_dir=tmp / "live", log_dir=tmp / "logs", processed_dir=ROOT / "data" / "processed",
                              calendar_csv=csv)
        self.paths.history_dir.mkdir()
        if with_history:
            for s, b in bars.items():
                b[b["time"] < now.floor("h") - 3 * HOUR].to_parquet(history_path(self.paths.history_dir, s), index=False)
        self.clock = Clock(now)
        self.fake = FakeMT5({s: b.copy() for s, b in bars.items()}, now)
        self.sink = MemorySink()
        self.lines: list[str] = []
        self.connects = 0

    def connect(self):
        self.connects += 1
        self.fake.advance(self.clock.now)
        return self.fake

    def run(self, secrets: Secrets = SECRETS, settings: LiveSettings = SETTINGS) -> int:
        return rl.run_once(self.connect, settings, CFG, secrets, self.sink, self.paths, self.clock, self.clock.sleep,
                           self.lines.append)

    def hourly_log(self) -> list[dict]:
        path = self.paths.log_dir / "hourly_202612.jsonl"
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


# --- 経済カレンダー（MT5のファイルをそのまま読む） ---
def test_live_calendar_equals_processed(calendar_csv):
    live = load_live_calendar(calendar_csv, CFG)
    pd.testing.assert_frame_equal(live, load_calendar().reset_index(drop=True), check_dtype=False)


def test_live_calendar_errors(tmp_path, calendar_csv):
    with pytest.raises(DataError, match="ファイルが無い"):
        load_live_calendar(tmp_path / "nope.csv", CFG)
    # 夏に書き出して、ずれの列が無いファイル（全行が1時間ずれる）は、時刻の点検で止まる
    raw = pd.read_csv(calendar_csv, encoding="utf-16").drop(columns="utc_offset_h")
    raw["time"] = (pd.to_datetime(raw["time"], format="%Y.%m.%d %H:%M") + HOUR).dt.strftime("%Y.%m.%d %H:%M")
    bad = tmp_path / "calendar.csv"
    raw.to_csv(bad, index=False, encoding="utf-16")
    with pytest.raises(DataError, match="時刻がずれている"):
        load_live_calendar(bad, CFG)


def test_calendar_path_comes_from_env(tmp_path):
    env = tmp_path / ".env"
    env.write_text("I01_CALENDAR_CSV=C:\\Users\\x\\MQL5\\Files\\calendar.csv\n", encoding="utf-8")
    assert env_value("I01_CALENDAR_CSV", env, {}) == "C:\\Users\\x\\MQL5\\Files\\calendar.csv"
    assert env_value("I01_CALENDAR_CSV", env, {"I01_CALENDAR_CSV": "/other.csv"}) == "/other.csv"
    assert rl.Paths.from_settings(SETTINGS, CFG, tmp_path / "none.env", {}).calendar_csv is None
    assert rl.Paths.from_settings(SETTINGS, CFG, env, {}).calendar_csv is not None
    assert SETTINGS.calendar_csv_env in SETTINGS.env_keys()


# --- 毎時の1回 ---
def test_run_once_waits_judges_logs_and_notifies(tmp_path, bars, calendar_csv):
    os.utime(calendar_csv, (NOW.timestamp() - 3600, NOW.timestamp() - 3600))
    e = Env(tmp_path, bars, calendar_csv)
    assert e.run() == rl.EXIT_OK
    assert e.clock.slept[0] == SETTINGS.delay_after_close_sec          # 足が閉じて20秒たつまで待った
    recs = e.hourly_log()
    assert len(recs) == 1 and recs[0]["status"] == "ok" and recs[0]["asof"].startswith("2026-12-02T10:00")
    assert recs[0]["mode"] == "dry_run" and recs[0]["calendar"]["stale"] is False
    assert all(r["added"] == 3 for r in recs[0]["bars"].values())      # 履歴に、止まっていたあいだの確定足が足された
    assert load_history(e.paths.history_dir, "USDJPY")["time"].iloc[-1] == ts("2026-12-02 09:00")
    text = "\n".join(e.sink.texts)
    assert "動いています（空運転）" in text and "⚠" not in text      # 最初の回は動いている印が出る。注意は無い
    assert e.fake.closed and not (e.paths.history_dir / SETTINGS.lock_file).exists()
    assert any("2026-12-02 10:00 UTC  ok" in x for x in e.lines)

    # 次の時刻。20秒を過ぎてから起こされたら待たない
    e.clock.now = NOW + HOUR + pd.Timedelta(seconds=45)
    e.clock.slept.clear()
    assert e.run() == rl.EXIT_OK
    assert e.clock.slept == [SETTINGS.settle_wait_sec] and len(e.hourly_log()) == 2   # 足す前の取り直しの待ちだけ


def test_run_once_same_result_as_processed_calendar(tmp_path, bars, calendar_csv):
    """MT5のファイルから読んだカレンダーでも、毎時の記録は data/processed のカレンダーのときと同じ。"""
    os.utime(calendar_csv, (NOW.timestamp(), NOW.timestamp()))
    recs = []
    for name, csv in (("a", calendar_csv), ("b", None)):
        (tmp_path / name).mkdir()
        e = Env(tmp_path / name, bars, csv)
        assert e.run() == rl.EXIT_OK
        recs.append(e.hourly_log()[0])
    assert recs[0]["actions"] == recs[1]["actions"] and recs[0]["positions"] == recs[1]["positions"]


def test_missing_calendar_setting_and_old_file_are_reported(tmp_path, bars, calendar_csv):
    (tmp_path / "a").mkdir()
    e = Env(tmp_path / "a", bars, None)
    assert e.run() == rl.EXIT_OK
    assert "I01_CALENDAR_CSV が空" in "\n".join(e.sink.texts)
    old = NOW.timestamp() - 5 * 86400
    os.utime(calendar_csv, (old, old))
    (tmp_path / "b").mkdir()
    e = Env(tmp_path / "b", bars, calendar_csv)
    assert e.run() == rl.EXIT_OK
    assert "3 日以上更新されていません" in "\n".join(e.sink.texts)
    # 同じ注意は、次の時刻にはくり返さない
    e.clock.now = NOW + HOUR
    n = len(e.sink.texts)
    assert e.run() == rl.EXIT_OK and not any("更新されていません" in t for t in e.sink.texts[n:])


def test_unreadable_calendar_stops_and_notifies(tmp_path, bars):
    e = Env(tmp_path, bars, tmp_path / "nope.csv")
    assert e.run() == rl.EXIT_ERROR
    assert "エラーで止まりました" in e.sink.texts[0] and "経済カレンダーのファイルが無い" in e.sink.texts[0]
    assert e.hourly_log() == [] and e.fake.closed
    assert load_history(e.paths.history_dir, "USDJPY")["time"].iloc[-1] == ts("2026-12-02 06:00")   # 履歴は進めていない


def test_not_demo_account_stops_before_anything(tmp_path, bars, calendar_csv):
    e = Env(tmp_path, bars, calendar_csv)
    e.fake.trade_mode = "real"
    assert e.run() == rl.EXIT_ERROR
    assert "エラーで止まりました" in e.sink.texts[0] and "起動時の点検" in e.sink.texts[0]
    assert e.hourly_log() == [] and not state_path(e.paths.history_dir).exists()
    assert load_history(e.paths.history_dir, "USDJPY")["time"].iloc[-1] == ts("2026-12-02 06:00")


def test_missing_history_and_wrong_lot_step_are_fatal(tmp_path, bars, calendar_csv):
    (tmp_path / "a").mkdir()
    e = Env(tmp_path / "a", bars, calendar_csv, with_history=False)
    assert e.run() == rl.EXIT_ERROR and "ライブの履歴が無い" in e.sink.texts[0] and "--init" in e.sink.texts[0]
    (tmp_path / "b").mkdir()
    e = Env(tmp_path / "b", bars, calendar_csv)
    info = default_symbol_info("USDJPY")
    e.fake._symbols["USDJPY"] = type(info)(**{**info.__dict__, "volume_min": 0.1, "volume_step": 0.1})
    assert e.run() == rl.EXIT_ERROR and "最小ロット・刻み" in e.sink.texts[0]


def test_connection_failure_is_notified_without_secrets(tmp_path, bars, calendar_csv):
    e = Env(tmp_path, bars, calendar_csv)

    def broken():
        raise MT5Error(f"MT5につながらない: login 12345678 pw-SECRET {URL}")

    code = rl.run_once(broken, SETTINGS, CFG, SECRETS, e.sink, e.paths, e.clock, e.clock.sleep, e.lines.append)
    assert code == rl.EXIT_ERROR
    sent = "\n".join(e.sink.texts + e.lines)
    assert "MT5につながらない" in sent
    assert "pw-SECRET" not in sent and "12345678" not in sent and "SECRET-token" not in sent
    assert not (e.paths.history_dir / SETTINGS.lock_file).exists()


def test_retry_status_when_bars_are_late(tmp_path, bars, calendar_csv):
    e = Env(tmp_path, bars, calendar_csv)
    e.fake.drop_bars("GBPUSD", [ts("2026-12-02 09:00")])
    assert e.run() == rl.EXIT_NOT_JUDGED
    assert "判定を進められませんでした" in "\n".join(e.sink.texts)
    waits = [x for x in e.clock.slept if x != SETTINGS.settle_wait_sec]   # 足す前の取り直しの待ちは別に数える
    assert len(waits) == 1 + SETTINGS.data_retries             # 最初の待ち＋取り直しの回数


def test_partial_bar_at_week_open_recovers_without_a_person(tmp_path, bars, calendar_csv):
    """2026-12-28 の停止の再現: 作りかけの値で保存された足が次の回に確定していたら、置き直して判定を続け、知らせる。"""
    e = Env(tmp_path, bars, calendar_csv)
    t = ts("2026-12-02 09:00")
    true = bars["EURJPY"].set_index("time").loc[t]
    e.fake.revise_bar("EURJPY", t, close=(float(true["open"]) + float(true["close"])) / 2 + 0.003,
                      high=float(true["high"]) + 0.003, tick_volume=int(true["tick_volume"]) // 3)
    assert e.run() == rl.EXIT_OK                                  # 2回読んでも同じ値だったので、作りかけのまま入る
    assert load_history(e.paths.history_dir, "EURJPY").set_index("time").loc[t, "close"] != true["close"]

    e.fake.revise_bar("EURJPY", t, **{c: true[c] for c in ("open", "high", "low", "close", "tick_volume")})
    e.clock.now = NOW + HOUR
    assert e.run() == rl.EXIT_OK                                  # 前は「値が違う足が1本ある」で毎時止まっていた
    rec = e.hourly_log()[-1]
    assert rec["status"] == "ok" and rec["bars"]["EURJPY"]["revised"][0]["new"]["close"] == true["close"]
    assert sum("置き直しました" in x and "EURJPY" in x for x in e.sink.texts) == 1
    assert "エラーで止まりました" not in "\n".join(e.sink.texts)
    for s, b in bars.items():   # 履歴は、最初から正しい値で動かした場合と同じになる（次の判定は確定した値で作り直す）
        want = b[b["time"] <= ts("2026-12-02 10:00")].reset_index(drop=True)
        pd.testing.assert_frame_equal(load_history(e.paths.history_dir, s), want[BAR_COLUMNS])

    e.clock.now = NOW + 2 * HOUR                                  # その次の回は、ふつうの回
    assert e.run() == rl.EXIT_OK and e.hourly_log()[-1]["bars"]["EURJPY"]["revised"] == []


def test_moving_bar_is_retried_then_judged(tmp_path, bars, calendar_csv):
    """足す前の取り直しで値が違えば、その回は足さずに取り直し、落ち着いてから判定する。"""
    e = Env(tmp_path, bars, calendar_csv)
    t = ts("2026-12-02 09:00")
    true = bars["EURJPY"].set_index("time").loc[t]
    e.fake.revise_bar("EURJPY", t, close=float(true["close"]) + 0.002, high=float(true["high"]) + 0.002,
                      tick_volume=int(true["tick_volume"]) // 3)
    plain = e.clock.sleep

    def sleep(sec):   # 取り直しの待ちのあいだにMT5が受け取り終える
        plain(sec)
        if sec == SETTINGS.settle_wait_sec:
            e.fake.revise_bar("EURJPY", t, **{c: true[c] for c in ("open", "high", "low", "close", "tick_volume")})

    code = rl.run_once(e.connect, SETTINGS, CFG, SECRETS, e.sink, e.paths, e.clock, sleep, e.lines.append)
    recs = e.hourly_log()
    assert code == rl.EXIT_OK and [r["status"] for r in recs] == ["retry", "ok"]
    assert recs[0]["bars"]["EURJPY"]["unsettled"] == 1 and "まだ動いている" in recs[0]["reason"]
    got = load_history(e.paths.history_dir, "EURJPY").set_index("time").loc[t]
    assert got["close"] == true["close"] and got["tick_volume"] == true["tick_volume"]
    assert not (e.paths.history_dir / "revised_bars.jsonl").exists()   # 作りかけの値は一度も保存していない


def test_lock_blocks_overlap_and_takes_over_stale(tmp_path, bars, calendar_csv):
    os.utime(calendar_csv, (NOW.timestamp(), NOW.timestamp()))
    e = Env(tmp_path, bars, calendar_csv)
    lock = e.paths.history_dir / SETTINGS.lock_file
    lock.write_text(json.dumps({"pid": 1, "time": (NOW - pd.Timedelta(minutes=5)).isoformat()}), encoding="utf-8")
    assert e.run() == rl.EXIT_BUSY
    assert e.connects == 0 and e.sink.texts == [] and lock.exists()     # 前の回の印はそのまま
    lock.write_text(json.dumps({"pid": 1, "time": (NOW - pd.Timedelta(minutes=61)).isoformat()}), encoding="utf-8")
    assert e.run() == rl.EXIT_OK
    assert "前の回が途中で終わっていました" in "\n".join(e.sink.texts) and not lock.exists()
    lock.write_text("こわれた印", encoding="utf-8")
    e.clock.now = NOW + HOUR
    assert e.run() == rl.EXIT_OK and not lock.exists()


# --- 起動時の点検 ---
def test_preflight_warnings(tmp_path, bars, calendar_csv):
    e = Env(tmp_path, bars, calendar_csv)
    now = NOW + pd.Timedelta(seconds=20)
    e.fake.advance(now)
    checks = rl.preflight(e.fake, SETTINGS, CFG, SECRETS, now, e.paths)
    assert {c.level for c in checks} == {rl.OK}
    # PCの時計が1分遅れている（MT5の最後の値動きのほうが先）
    behind = rl.preflight(e.fake, SETTINGS, CFG, SECRETS, now - pd.Timedelta(minutes=1), e.paths)
    assert any(c.level == rl.WARN and "時計が遅れています" in c.text for c in behind)
    # URLなし、空運転なのに目印付きのポジション、全停止
    e.fake.set_positions([Position(ticket=1, symbol="USDJPY", side=1, volume=0.1, price_open=156.0, sl=155.0, tp=158.0,
                                   time=now, magic=SETTINGS.order.magic, comment="I01 S07", profit=0.0, swap=0.0)])
    update_stops(e.paths.history_dir, e.fake.account(), now, RiskLimits.from_config(dict(CFG)), SETTINGS.stop_basis)
    e.fake.equity = e.fake.balance * 0.8
    update_stops(e.paths.history_dir, e.fake.account(), now, RiskLimits.from_config(dict(CFG)), SETTINGS.stop_basis)
    texts = [c.text for c in rl.preflight(e.fake, SETTINGS, CFG, Secrets(), now, e.paths) if c.level == rl.WARN]
    assert any("DISCORD_WEBHOOK_URL が入っていない" in t for t in texts)
    assert any("ポジションが 1 件" in t for t in texts)
    assert any("全停止がかかったまま" in t for t in texts)


def test_check_mode_reports_and_writes_nothing(tmp_path, bars, calendar_csv):
    os.utime(calendar_csv, (NOW.timestamp(), NOW.timestamp()))
    e = Env(tmp_path, bars, calendar_csv)
    now = NOW + pd.Timedelta(seconds=20)
    e.fake.advance(now)
    before = sorted(p.name for p in e.paths.history_dir.iterdir())
    ok, lines = rl.run_check(e.fake, SETTINGS, CFG, SECRETS, now, e.paths)
    text = "\n".join(lines)
    assert ok and "結果: OK" in text and "口座: demo" in text and "発注しない" in text
    assert "USDJPY: 履歴の最後 2026-12-02 06:00 UTC" in text and "足される確定足 3 本" in text
    assert "経済カレンダー: 重要度が高の予定が" in text
    assert "pw-SECRET" not in text and "SECRET-token" not in text and "12345678" not in text
    assert sorted(p.name for p in e.paths.history_dir.iterdir()) == before and not e.paths.log_dir.exists()
    # MT5の値が履歴と違えば NG
    e.fake.revise_bar("EURJPY", ts("2026-12-02 05:00"), close=1.0, low=1.0)
    ok, lines = rl.run_check(e.fake, SETTINGS, CFG, SECRETS, now, e.paths)
    assert not ok and any(x.startswith("NG: EURJPY") for x in lines)


# --- 人が動かす操作 ---
def test_init_creates_history_and_catches_up(tmp_path, bars):
    e = Env(tmp_path, bars, None, with_history=False)
    proc = tmp_path / "processed"
    proc.mkdir()
    cut = ts("2026-10-01 00:00")    # 2か月前で止まっている元データ（足す足は240本を超える）
    for s, b in bars.items():
        b[b["time"] < cut].to_parquet(proc / f"{s}_H1.parquet", index=False)
    paths = rl.Paths(e.paths.history_dir, e.paths.log_dir, proc, None)
    now = NOW + pd.Timedelta(seconds=20)
    e.fake.advance(now)
    lines = rl.run_init(e.fake, SETTINGS, CFG, now, paths)
    assert "USDJPY, EURJPY" in lines[0] or "USDJPY" in lines[0]
    for s, b in bars.items():
        got = load_history(paths.history_dir, s)
        pd.testing.assert_frame_equal(got, b[b["time"] < NOW].reset_index(drop=True)[got.columns], check_dtype=False)
    # 2回目は作り直さない
    assert "なし（すでにある）" in rl.run_init(e.fake, SETTINGS, CFG, now, paths)[0]
    e.fake.trade_mode = "real"
    with pytest.raises(MT5Error):
        rl.run_init(e.fake, SETTINGS, CFG, now, paths)


def test_clear_halt_needs_yes(tmp_path, bars):
    e = Env(tmp_path, bars, None)
    now = NOW + pd.Timedelta(seconds=20)
    limits = RiskLimits.from_config(dict(CFG))
    assert rl.run_clear_halt(e.fake, SETTINGS, now, e.paths, True) == (False, ["全停止の状態ではない（何もしない）"])
    update_stops(e.paths.history_dir, e.fake.account(), now, limits, SETTINGS.stop_basis)
    e.fake.equity = e.fake.balance * 0.8
    assert update_stops(e.paths.history_dir, e.fake.account(), now + HOUR, limits, SETTINGS.stop_basis).halted
    done, lines = rl.run_clear_halt(e.fake, SETTINGS, now + 2 * HOUR, e.paths, False)
    assert not done and "--yes" in lines[-1] and load_state(state_path(e.paths.history_dir)).halted
    done, lines = rl.run_clear_halt(e.fake, SETTINGS, now + 2 * HOUR, e.paths, True)
    state = load_state(state_path(e.paths.history_dir))
    assert done and not state.halted and state.peak == pytest.approx(e.fake.equity)


# --- 設定と、PCに置くファイル ---
@pytest.mark.parametrize("keys, value", [
    (("run", "lock_file"), ""), (("run", "lock_stale_minutes"), 0), (("run", "clock_behind_warn_sec"), 0),
    (("calendar", "csv_env"), ""), (("calendar", "max_file_age_days"), 0),
])
def test_bad_run_settings_are_rejected(keys, value):
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["live"][keys[0]][keys[1]] = value
    with pytest.raises(LiveConfigError):
        LiveSettings.from_config(cfg)


def test_bat_file():
    raw = (ROOT / "tools" / "windows" / "run_hourly.bat").read_bytes()
    text = raw.decode("ascii")                      # 日本語を入れない（コマンドプロンプトの文字コードで壊れない）
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    assert "set PYTHONPATH=src" in text and "python -m fxsys.execution.run_live" in text
    assert 'cd /d "%~dp0..\\.."' in text and "--clear-halt" not in text and "demo" not in text


def test_mt5_tools_have_no_trade_functions():
    """MT5の中で動かすプログラム（カレンダーの書き出し）に、売買の関数が無い。"""
    banned = ("OrderSend", "OrderCheck", "CTrade", "Trade.mqh", "PositionClose", "TRADE_ACTION", "OrderCalc")
    files = sorted((ROOT / "tools" / "mt5").glob("*.mq*"))
    assert {f.name for f in files} >= {"I01_ExportCalendar.mq5", "I01_CalendarService.mq5"}
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert not [w for w in banned if w in text], f.name
    assert "#property service" in (ROOT / "tools" / "mt5" / "I01_CalendarService.mq5").read_text(encoding="utf-8")
