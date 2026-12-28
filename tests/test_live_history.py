"""T10: ライブの履歴へMT5の確定足を足す。足の追加、欠落の検出、止まる条件、PCでの確認スクリプト。"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from fxsys.config import load_config
from fxsys.data.bars import BAR_COLUMNS, GAP_HOLIDAY, GAP_UNKNOWN, HOUR
from fxsys.data.ingest import load_bars
from fxsys.execution.check_read import run_check
from fxsys.execution.fake_mt5 import FakeMT5
from fxsys.execution.history import (
    CatchupLimitError,
    REVISED_LOG,
    HistoryError,
    history_path,
    init_history,
    last_closed_bar_time,
    load_history,
    update_history,
)
from fxsys.execution.settings import LiveSettings

CFG = load_config()
SETTINGS = LiveSettings.from_config(CFG)
SYMBOLS = SETTINGS.symbols
CUT = pd.Timestamp("2026-12-10 00:00", tz="UTC")       # 履歴はこの足まで（水曜）
FIRST = pd.Timestamp("2026-11-20 00:00", tz="UTC")
END = pd.Timestamp("2026-12-15 12:00", tz="UTC")       # 偽のMT5が持つ最後の足（全ペアにある範囲）


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


@pytest.fixture(scope="module")
def full():
    out = {}
    for s in SYMBOLS:
        b = load_bars(s, "H1")
        out[s] = b[(b["time"] >= FIRST) & (b["time"] <= END)].reset_index(drop=True)
    return out


@pytest.fixture
def env(tmp_path, full):
    """data/processed の代わり（CUT まで）と、そこから作った履歴、全部の足を持つ偽のMT5。"""
    processed, live = tmp_path / "processed", tmp_path / "live"
    processed.mkdir()
    for s, b in full.items():
        b[b["time"] <= CUT].to_parquet(processed / f"{s}_H1.parquet", index=False)
    assert init_history(live, processed, SYMBOLS) == list(SYMBOLS)
    fake = FakeMT5({s: b.copy() for s, b in full.items()}, CUT + HOUR)
    return fake, live, processed


def run(fake, live, now, **kw):
    fake.advance(now)
    return update_history(fake, SETTINGS, CFG, now, history_dir=live, **kw)


def test_init_history_copies_once(env, full):
    fake, live, processed = env
    pd.testing.assert_frame_equal(load_history(live, "USDJPY"), full["USDJPY"][full["USDJPY"]["time"] <= CUT][BAR_COLUMNS])
    assert init_history(live, processed, SYMBOLS) == []   # すでにある履歴は作り直さない
    with pytest.raises(HistoryError):
        init_history(live, processed, ["AUDJPY"])


def test_nothing_to_add_right_after_seed(env):
    fake, live, _ = env
    res = run(fake, live, CUT + HOUR + pd.Timedelta(seconds=20))
    for s in SYMBOLS:
        assert res[s].added == 0 and res[s].last == CUT and res[s].missing_h1 == 0
        assert res[s].overlap_checked == 49   # 2日ぶんを取り直して値を確かめる


def test_hourly_steps_reproduce_source_bars(env, full):
    """1時間ずつ進めて足していくと、元の足とまったく同じ履歴になる（週末をまたぐ）。動いている途中の足は入らない。"""
    fake, live, _ = env
    end = ts("2026-12-14 12:00")
    now = CUT + 2 * HOUR + pd.Timedelta(seconds=20)
    added = 0
    while now <= end + HOUR + pd.Timedelta(seconds=20):
        res = run(fake, live, now)
        for s in SYMBOLS:
            assert res[s].added in (0, 1)
            assert res[s].last <= last_closed_bar_time(now)
            assert res[s].unknown_gaps == 0 and res[s].missing_h1 == 0
        added += res["USDJPY"].added
        now += HOUR
    for s in SYMBOLS:
        want = full[s][full[s]["time"] <= end][BAR_COLUMNS].reset_index(drop=True)
        got = load_history(live, s)
        pd.testing.assert_frame_equal(got, want)
        assert got.dtypes.equals(want.dtypes)
    assert added == len(full["USDJPY"][(full["USDJPY"]["time"] > CUT) & (full["USDJPY"]["time"] <= end)])


def test_catch_up_after_stop_is_same_as_hourly(env, full):
    """PCが止まって再開したとき、まとめて足しても同じ履歴になる。2回動かしても足は増えない。"""
    fake, live, _ = env
    now = ts("2026-12-14 12:00") + HOUR + pd.Timedelta(seconds=20)
    res = run(fake, live, now)
    want = full["EURJPY"][full["EURJPY"]["time"] <= ts("2026-12-14 12:00")][BAR_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(load_history(live, "EURJPY"), want)
    assert res["EURJPY"].added == len(want) - len(full["EURJPY"][full["EURJPY"]["time"] <= CUT])
    assert res["EURJPY"].missing_h1 == 0          # 週末は欠落に数えない
    again = run(fake, live, now)
    assert all(r.added == 0 for r in again.values())
    pd.testing.assert_frame_equal(load_history(live, "EURJPY"), want)


def test_gap_inside_session_is_reported_not_filled(env):
    fake, live, _ = env
    missing = [ts("2026-12-10 05:00"), ts("2026-12-10 06:00")]
    fake.drop_bars("USDJPY", missing)
    res = run(fake, live, ts("2026-12-10 12:00:20"))
    g = res["USDJPY"].gaps
    assert res["USDJPY"].missing_h1 == 2 and res["USDJPY"].unknown_gaps == 1
    assert g["start_utc"].iloc[0] == missing[0] and g["end_utc"].iloc[0] == missing[1] and g["kind"].iloc[0] == GAP_UNKNOWN
    assert not load_history(live, "USDJPY")["time"].isin(missing).any()   # 補完しない
    assert res["EURJPY"].missing_h1 == 0


def test_bar_not_delivered_yet_shows_as_gap(env):
    """足が閉じたのにMT5にまだ届いていないとき、最後の確定足までの欠落として分かる（次の実行で足される）。"""
    fake, live, _ = env
    late = ts("2026-12-10 03:00")
    kept = fake._bars["GBPUSD"].copy()
    fake.drop_bars("GBPUSD", [late])
    res = run(fake, live, ts("2026-12-10 04:00:20"))
    assert res["GBPUSD"].last == ts("2026-12-10 02:00") and res["GBPUSD"].unknown_gaps == 1
    assert res["GBPUSD"].gaps["start_utc"].iloc[0] == late
    assert res["USDJPY"].last == late and res["USDJPY"].missing_h1 == 0
    fake._bars["GBPUSD"] = kept
    res = run(fake, live, ts("2026-12-10 04:01:00"))
    assert res["GBPUSD"].added == 1 and res["GBPUSD"].last == late and res["GBPUSD"].missing_h1 == 0


def test_holiday_gap_is_classified(env):
    fake, live, _ = env
    day = pd.date_range("2026-12-11 00:00", "2026-12-11 05:00", freq="h", tz="UTC")
    fake.drop_bars("USDJPY", list(day))
    cfg = {**CFG, "data": {**CFG["data"], "holidays": ["12-11"]}}
    fake.advance(ts("2026-12-11 12:00:20"))
    res = update_history(fake, SETTINGS, cfg, fake.now_utc, history_dir=live)
    assert res["USDJPY"].missing_h1 == 6 and res["USDJPY"].unknown_gaps == 0
    assert set(res["USDJPY"].gaps["kind"]) == {GAP_HOLIDAY}


def test_revised_past_bar_stops_and_saves_nothing(env):
    fake, live, _ = env
    before = {s: load_history(live, s) for s in SYMBOLS}
    t = CUT - 3 * HOUR
    old = float(before["EURUSD"].set_index("time").loc[t, "close"])
    fake.revise_bar("EURUSD", t, close=old + 0.00001)
    with pytest.raises(HistoryError, match="値が違う"):
        run(fake, live, ts("2026-12-10 12:00:20"))
    for s in SYMBOLS:   # 止まったら、ほかのペアも保存しない（ペアで履歴の長さがずれないように）
        pd.testing.assert_frame_equal(load_history(live, s), before[s])


def test_past_bar_missing_in_history_stops(env, tmp_path):
    fake, live, _ = env
    h = load_history(live, "USDJPY")
    h[h["time"] != CUT - 5 * HOUR].to_parquet(history_path(live, "USDJPY"), index=False)
    with pytest.raises(HistoryError, match="履歴に無い過去の足"):
        run(fake, live, ts("2026-12-10 12:00:20"))


def test_catchup_limit(env, full):
    fake, live, _ = env
    small = LiveSettings.from_config({**CFG, "live": {**CFG["live"], "run": {**CFG["live"]["run"], "max_catchup_bars": 10}}})
    fake.advance(ts("2026-12-11 00:00:20"))
    with pytest.raises(CatchupLimitError, match="上限 10"):
        update_history(fake, small, CFG, fake.now_utc, history_dir=live)
    assert load_history(live, "USDJPY")["time"].iloc[-1] == CUT
    res = update_history(fake, small, CFG, fake.now_utc, history_dir=live, max_catchup_bars=None)   # 人が確かめて上限を外す
    assert res["USDJPY"].added == 23
    assert SETTINGS.max_catchup_bars == 240


def test_now_must_be_tz_aware(env):
    fake, live, _ = env
    with pytest.raises(ValueError):
        update_history(fake, SETTINGS, CFG, pd.Timestamp("2026-12-10 05:00"), history_dir=live)


def test_bad_bar_from_mt5_stops(env):
    fake, live, _ = env
    fake.revise_bar("USDJPY", ts("2026-12-10 03:00"), high=1.0)
    with pytest.raises(HistoryError, match="矛盾"):
        run(fake, live, ts("2026-12-10 12:00:20"))


# --- PCでの確認スクリプト ---
def test_check_read_ok(env):
    fake, _, processed = env
    now = ts("2026-12-10 12:00:20")
    fake.advance(now)
    ok, lines = run_check(fake, SETTINGS, CFG, now, processed_dir=processed)
    text = "\n".join(lines)
    assert ok and "OK: デモ口座" in text and text.count("同じ値") == 4 and "結果: OK" in text
    assert "足される確定足 11 本" in text


def test_check_read_stops_on_real_account_and_reports_mismatch(env):
    fake, _, processed = env
    now = ts("2026-12-10 12:00:20")
    fake.advance(now)
    fake.revise_bar("EURJPY", CUT - HOUR, open=float(fake._bars["EURJPY"].set_index("time").loc[CUT - HOUR, "open"]) + 0.001)
    ok, lines = run_check(fake, SETTINGS, CFG, now, processed_dir=processed)
    assert not ok and any("EURJPY: NG" in ln for ln in lines) and sum("同じ値" in ln for ln in lines) == 3
    fake.trade_mode = "real"
    ok, lines = run_check(fake, SETTINGS, CFG, now, processed_dir=processed)
    assert not ok and "NG" in lines[-1] and len(lines) == 3   # 口座の確認で止まり、足は取りにいかない


# --- 作りかけの足への備え（2026-12-28。docs/spec_mt5_reader.md 3.1） ---
def make_partial(fake, full, symbol, t):
    """MT5が受け取り終える前の足を作る: ティックが少なく、終値が確定した値と違う。確定した値を返す。"""
    true = full[symbol].set_index("time").loc[t]
    fake.revise_bar(symbol, t, close=(float(true["open"]) + float(true["close"])) / 2 + 0.003,
                    high=float(true["high"]) + 0.003, tick_volume=max(int(true["tick_volume"]) // 3, 1))
    return true


def restore(fake, symbol, t, true):
    fake.revise_bar(symbol, t, **{c: true[c] for c in ("open", "high", "low", "close", "tick_volume")})


def test_bar_still_moving_is_not_added(env, full):
    """少し待って取り直すと値が違う足は足さない（まだ届いていない足と同じ扱い）。落ち着いたら足す。"""
    fake, live, _ = env
    t = CUT + 2 * HOUR
    true = make_partial(fake, full, "EURJPY", t)
    waits = []

    def sleep(sec):   # 待っているあいだにMT5が受け取り終える
        waits.append(sec)
        restore(fake, "EURJPY", t, true)

    res = run(fake, live, ts("2026-12-10 04:00:20"), sleep=sleep)
    assert waits == [SETTINGS.settle_wait_sec]
    assert res["EURJPY"].unsettled == 1 and res["EURJPY"].added == 1     # 動いた足と、その後ろの足は足さない
    assert res["EURJPY"].last == t - HOUR and res["EURJPY"].unknown_gaps == 1
    assert res["USDJPY"].unsettled == 0 and res["USDJPY"].added == 3
    assert load_history(live, "EURJPY")["time"].iloc[-1] == t - HOUR

    res = run(fake, live, ts("2026-12-10 04:00:40"), sleep=waits.append)   # 取り直し。値は落ち着いている
    assert res["EURJPY"].unsettled == 0 and res["EURJPY"].added == 2 and res["EURJPY"].unknown_gaps == 0
    want = full["EURJPY"][full["EURJPY"]["time"] <= CUT + 3 * HOUR].reset_index(drop=True)
    pd.testing.assert_frame_equal(load_history(live, "EURJPY"), want[BAR_COLUMNS])
    assert not (live / REVISED_LOG).exists()


def test_no_second_read_when_nothing_to_add(env):
    fake, live, _ = env
    waits = []
    run(fake, live, CUT + HOUR + pd.Timedelta(seconds=20), sleep=waits.append)
    assert waits == []


def test_partial_bar_saved_earlier_is_replaced_once_final(env, full):
    """週明けの例（2026-12-28）: 作りかけの値で保存された足が、次の回にMT5で確定していたら置き直して続ける。"""
    fake, live, _ = env
    t = CUT + HOUR
    true = make_partial(fake, full, "EURJPY", t)
    res = run(fake, live, ts("2026-12-10 02:00:20"), sleep=lambda s: None)   # 2回とも同じ作りかけの値だった
    assert res["EURJPY"].added == 1 and res["EURJPY"].unsettled == 0
    saved = load_history(live, "EURJPY").set_index("time").loc[t]
    assert saved["close"] != true["close"] and saved["tick_volume"] < true["tick_volume"]

    restore(fake, "EURJPY", t, true)
    before = {s: load_history(live, s) for s in SYMBOLS}
    res = run(fake, live, ts("2026-12-10 03:00:20"), sleep=lambda s: None)
    (rev,) = res["EURJPY"].revised
    assert rev["time"] == t.isoformat() and rev["old"]["close"] == saved["close"] and rev["new"]["close"] == true["close"]
    assert rev["old"]["tick_volume"] == saved["tick_volume"] and rev["new"]["tick_volume"] == true["tick_volume"]
    assert all(not res[s].revised for s in SYMBOLS if s != "EURJPY")
    want = full["EURJPY"][full["EURJPY"]["time"] <= CUT + 2 * HOUR].reset_index(drop=True)
    pd.testing.assert_frame_equal(load_history(live, "EURJPY"), want[BAR_COLUMNS])   # 全部の列がMT5の確定した値
    for s in SYMBOLS:   # 置き直した1本のほかは、前からあった足を変えていない
        if s != "EURJPY":
            pd.testing.assert_frame_equal(load_history(live, s).iloc[:len(before[s])], before[s])
    logged = [json.loads(x) for x in (live / REVISED_LOG).read_text(encoding="utf-8").splitlines()]
    assert len(logged) == 1 and logged[0]["symbol"] == "EURJPY" and logged[0]["old"]["close"] == saved["close"]

    res = run(fake, live, ts("2026-12-10 04:00:20"), sleep=lambda s: None)   # 次の回は何も置き直さない
    assert not res["EURJPY"].revised and len((live / REVISED_LOG).read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.parametrize("case", ["fewer_ticks", "same_ticks", "too_old", "window_off"])
def test_other_mismatches_still_stop(env, full, case):
    """置き直すのは「閉じたばかり」で「ティックが増えた」足だけ。ほかの食い違いは今までどおり止まり、何も保存しない。"""
    fake, live, _ = env
    t = CUT + HOUR
    run(fake, live, ts("2026-12-10 02:00:20"))
    before = {s: load_history(live, s) for s in SYMBOLS}
    row = before["EURJPY"].set_index("time").loc[t]
    now, settings = ts("2026-12-10 03:00:20"), SETTINGS
    ticks = int(row["tick_volume"]) + 500
    if case == "fewer_ticks":
        ticks = int(row["tick_volume"]) - 1
    elif case == "same_ticks":
        ticks = int(row["tick_volume"])
    elif case == "too_old":   # 閉じてから revise_window_hours を過ぎた足
        now = t + HOUR + pd.Timedelta(hours=SETTINGS.revise_window_hours, seconds=20)
    else:
        settings = LiveSettings.from_config({**CFG, "live": {**CFG["live"], "run": {**CFG["live"]["run"],
                                                                                 "revise_window_hours": 0}}})
    fake.revise_bar("EURJPY", t, close=float(row["close"]) + 0.001, high=float(row["high"]) + 0.001, tick_volume=ticks)
    fake.advance(now)
    with pytest.raises(HistoryError, match="EURJPY: 履歴とMT5で値が違う足が 1 本"):
        update_history(fake, settings, CFG, now, history_dir=live, sleep=lambda s: None)
    for s in SYMBOLS:
        pd.testing.assert_frame_equal(load_history(live, s), before[s])
    assert not (live / REVISED_LOG).exists()


def test_replacement_waits_until_the_value_stops_moving(env, full):
    """置き直す候補の足も、取り直して値が違えば置き直さない（止まりもしない。次の回に回す）。"""
    fake, live, _ = env
    t = CUT + HOUR
    true = make_partial(fake, full, "EURJPY", t)
    run(fake, live, ts("2026-12-10 02:00:20"))
    before = load_history(live, "EURJPY")
    fake.revise_bar("EURJPY", t, tick_volume=int(true["tick_volume"]) - 10, close=float(true["close"]) + 0.001)
    res = run(fake, live, ts("2026-12-10 02:00:40"), sleep=lambda s: restore(fake, "EURJPY", t, true))
    assert res["EURJPY"].unsettled == 1 and not res["EURJPY"].revised
    pd.testing.assert_frame_equal(load_history(live, "EURJPY"), before)
    res = run(fake, live, ts("2026-12-10 02:01:00"), sleep=lambda s: None)
    assert res["EURJPY"].unsettled == 0 and len(res["EURJPY"].revised) == 1


def test_old_bar_wrong_only_while_mt5_is_syncing_does_not_stop(env, full):
    """MT5の起動直後の例（2026-12-26 の --init）: 古い足が一時的に違う値で返っても、取り直して値が変われば止まらない。"""
    fake, live, _ = env
    before = {s: load_history(live, s) for s in SYMBOLS}
    t = CUT - 20 * HOUR
    true = make_partial(fake, full, "EURJPY", t)
    res = run(fake, live, ts("2026-12-10 02:00:20"), sleep=lambda s: restore(fake, "EURJPY", t, true))
    assert res["EURJPY"].unsettled == 1 and not res["EURJPY"].revised and res["EURJPY"].added == 1
    pd.testing.assert_frame_equal(load_history(live, "EURJPY").iloc[:len(before["EURJPY"])], before["EURJPY"])
    make_partial(fake, full, "EURJPY", t)   # 取り直しても同じ値のままなら、本当の食い違いとして止まる
    with pytest.raises(HistoryError, match="値が違う"):
        run(fake, live, ts("2026-12-10 02:00:40"), sleep=lambda s: None)
