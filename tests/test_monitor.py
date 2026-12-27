"""T17: 運用中の監視（SPRT の手計算、監視の表、週次のまとめ）。"""
from __future__ import annotations

import copy
import json
import math

import pandas as pd
import pytest

from fxsys.config import load_config
from fxsys.data.calendar import load_calendar
from fxsys.data.ingest import load_bars
from fxsys.execution import monitor as mo
from fxsys.execution.daily import daily_path
from fxsys.execution.history import history_path
from fxsys.execution.ledger import build_ledger
from fxsys.execution.settings import LiveConfigError, LiveSettings
from fxsys.risk import sprt as sp

CFG = load_config()
SETTINGS = LiveSettings.from_config(CFG)
ASOF = pd.Timestamp("2026-12-15 12:00", tz="UTC")


# --- SPRT の手計算 ---
def test_wald_bounds_by_hand():
    upper, lower = sp.wald_bounds(0.05, 0.20)
    assert upper == pytest.approx(math.log(16)) and lower == pytest.approx(math.log(0.2 / 0.95))   # 2.7726、−1.5581
    with pytest.raises(sp.SprtError):
        sp.wald_bounds(0.0, 0.2)


def test_bernoulli_by_hand():
    """p0=0.5、p1=0.25、α=β=0.1。線は ±ln9=±2.1972。負け1回で +ln1.5=0.4055、勝ち1回で −ln2=−0.6931。"""
    assert sp.bernoulli_increment(False, 0.5, 0.25) == pytest.approx(0.405465)
    assert sp.bernoulli_increment(True, 0.5, 0.25) == pytest.approx(-0.693147)
    five = sp.sprt_bernoulli([False] * 5, 0.5, 0.25, 0.1, 0.1)
    assert five.decision == "continue" and five.llr == pytest.approx(2.027326) and five.decided_at is None
    six = sp.sprt_bernoulli([False] * 6, 0.5, 0.25, 0.1, 0.1)       # 6連敗で 2.4328 ≥ 2.1972
    assert six.decision == "degraded" and six.decided_at == 6 and six.llr == pytest.approx(2.432791)
    three = sp.sprt_bernoulli([True] * 3, 0.5, 0.25, 0.1, 0.1)      # 3連勝は −2.0794 でまだ
    assert three.decision == "continue"
    four = sp.sprt_bernoulli([True] * 4, 0.5, 0.25, 0.1, 0.1)       # 4連勝で −2.7726 ≤ −2.1972
    assert four.decision == "as_expected" and four.decided_at == 4
    mixed = sp.sprt_bernoulli([False, True, False, False, True], 0.5, 0.25, 0.1, 0.1)
    assert mixed.llr == pytest.approx(3 * 0.405465 - 2 * 0.693147) and mixed.path[1] == pytest.approx(-0.287682)
    with pytest.raises(sp.SprtError):
        sp.sprt_bernoulli([True], 0.3, 0.4, 0.1, 0.1)   # 悪くなったときの勝率は、期待より低く置く


def test_decision_is_fixed_once_reached():
    res = sp.sprt_bernoulli([False] * 6 + [True] * 20, 0.5, 0.25, 0.1, 0.1)
    assert res.decision == "degraded" and res.decided_at == 6 and res.n == 26 and len(res.path) == 6


def test_normal_by_hand():
    """mu0=+0.2R、mu1=−0.2R、σ=1。1取引の増分は −0.4×x。α=0.05、β=0.2 で線は 2.7726 と −1.5581。"""
    assert sp.normal_increment(-1.0, 0.2, -0.2, 1.0) == pytest.approx(0.4)
    assert sp.normal_increment(1.5, 0.2, -0.2, 1.0) == pytest.approx(-0.6)
    assert sp.normal_increment(-1.0, 0.2, -0.2, 2.0) == pytest.approx(0.1)   # ばらつきが2倍なら、進みは4分の1
    six = sp.sprt_normal([-1.0] * 6, 0.2, -0.2, 1.0, 0.05, 0.2)
    assert six.decision == "continue" and six.llr == pytest.approx(2.4)
    seven = sp.sprt_normal([-1.0] * 7, 0.2, -0.2, 1.0, 0.05, 0.2)   # 損切り7連続で 2.8 ≥ 2.7726
    assert seven.decision == "degraded" and seven.decided_at == 7
    four = sp.sprt_normal([1.0] * 4, 0.2, -0.2, 1.0, 0.05, 0.2)     # +1R が4回で −1.6 ≤ −1.5581
    assert four.decision == "as_expected" and four.decided_at == 4
    assert sp.sprt_normal([], 0.2, -0.2, 1.0, 0.05, 0.2).decision == "continue"
    with pytest.raises(sp.SprtError):
        sp.sprt_normal([0.0], 0.2, 0.3, 1.0, 0.05, 0.2)


def test_expected_trades_by_hand():
    """1取引で進む量の平均は (0.4)²÷2 = 0.08。期待どおりなら 1.3415÷0.08=16.8回、悪くなったなら 1.9065÷0.08=23.8回。"""
    h0, h1 = sp.expected_trades_normal(0.2, -0.2, 1.0, 0.05, 0.2)
    assert h0 == pytest.approx(16.77, abs=0.01) and h1 == pytest.approx(23.83, abs=0.01)
    b0, b1 = sp.expected_trades_bernoulli(0.5, 0.25, 0.1, 0.1)
    # 進む量の平均: 期待どおり −0.1438、悪くなった +0.1308。線までの距離の平均は 0.8×2.1972=1.7578
    assert b0 == pytest.approx(1.7578 / 0.14384, abs=0.01) and b1 == pytest.approx(1.7578 / 0.13081, abs=0.01)


# --- 監視の表 ---
@pytest.fixture(scope="module")
def ledger():
    h1 = {s: load_bars(s, "H1") for s in CFG["data"]["symbols"]}
    h1 = {s: b[b["time"] < ASOF].reset_index(drop=True) for s, b in h1.items()}
    return build_ledger(h1, CFG, load_calendar(), ASOF, None)


def settings_from(start: str) -> LiveSettings:
    cfg = copy.deepcopy(CFG)
    cfg["live"]["monitor"]["start"] = start
    return LiveSettings.from_config(cfg)


def test_monitor_report_splits_baseline_and_forward(ledger, tmp_path):
    st = settings_from("2026-10-01")
    rep = mo.monitor_report(ledger, CFG, st, tmp_path, ASOF)
    start = pd.Timestamp("2026-10-01", tz="UTC")
    taken = ledger[ledger["taken"] & (ledger["status"] == "closed")]
    base = taken[(taken["entry_time"] >= "2024-01-01") & (taken["exit_time"] < start)]
    fwd = taken[taken["entry_time"] >= start]
    assert rep["baseline"]["n"] == len(base) > 100 and rep["forward"]["n"] == len(fwd) > 5
    assert rep["baseline"]["win_rate"] == pytest.approx((base["pnl_pips"] > 0).mean())
    assert rep["forward"]["pips"] == pytest.approx(fwd["pnl_pips"].sum())
    assert rep["interim_date"] == "2027-01-01" and rep["end_date"] == "2027-04-01"
    s = rep["sprt"]["mean_r"]
    assert s["mu0"] == pytest.approx(base["r_multiple"].mean(), abs=1e-4) and s["mu1"] == pytest.approx(-s["mu0"])
    assert s["n"] == len(fwd) and s["decision"] in ("continue", "degraded", "as_expected")
    w = rep["sprt"]["win_rate"]
    assert 0 < w["p1"] < w["p0"] < 1 and w["expected_trades"]["degraded"] > 30   # 数十回では決まらない
    rows = {r["item"]: r for r in rep["interim"]}
    assert rows["PFがバックテストの70%以上"]["verdict"] == mo.HOLD        # 30回に届くまで判定しない
    assert rows["滑り（バックテストの始値との差）"]["value"] == "発注の記録なし"
    text = mo.format_monitor(rep)
    assert "🧭 運用中の監視（空運転。開始 2026-10-01" in text and "SPRT（平均R）" in text and "中間判定の表" in text
    json.dumps(rep, ensure_ascii=False)   # 記録のファイルに書ける


def test_monitor_report_before_any_forward_trade(ledger, tmp_path):
    rep = mo.monitor_report(ledger, CFG, SETTINGS, tmp_path, ASOF)   # 開始は 2026-12-26（まだ取引なし）
    assert rep["forward"]["n"] == 0 and rep["sprt"]["mean_r"]["decision"] == "continue"
    assert "まだ終わった取引がありません" in mo.format_monitor(rep)
    assert {r["item"]: r["verdict"] for r in rep["interim"]}["SPRTで停止判定が出ない"] == mo.PASS


def test_degraded_trades_are_reported_not_acted_on(ledger, tmp_path):
    st = settings_from("2026-10-01")
    bad = ledger.copy()
    fwd = bad["taken"] & (bad["status"] == "closed") & (bad["entry_time"] >= "2026-10-01")
    bad.loc[fwd, ["r_multiple", "pnl_pips"]] = [-1.0, -30.0]
    extra = bad[fwd].copy()
    rows = [bad]
    for i in range(1, 12):   # 損切りが続いた場合
        e = extra.copy()
        e["signal_time"] = e["signal_time"] + pd.Timedelta(minutes=i)
        rows.append(e)
    rep = mo.monitor_report(pd.concat(rows, ignore_index=True), CFG, st, tmp_path, ASOF)
    assert rep["sprt"]["mean_r"]["decision"] == "degraded" and rep["sprt"]["action"] == "report"
    row = {r["item"]: r for r in rep["interim"]}["SPRTで停止判定が出ない"]
    assert row["verdict"] == mo.FAIL and "悪くなったと判定" in mo.format_monitor(rep)


def test_monitor_settings_validation():
    assert SETTINGS.monitor["sprt"] == {"alpha": 0.05, "beta": 0.20, "action": "report"}
    assert "weekly_summary" in SETTINGS.notify_events
    for path, bad in ((("sprt", "action"), "halt"), (("sprt", "alpha"), 0.7), (("start",), "来週"), (("pf_ratio_min",), 0)):
        cfg = copy.deepcopy(CFG)
        node = cfg["live"]["monitor"]
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = bad
        with pytest.raises(LiveConfigError):
            LiveSettings.from_config(cfg)


# --- 週次のまとめ ---
def daily(day: str, entered=1, diffs=(), equity=5_000_000.0, missing=()):
    return {"day": day, "runs": {"open_hours": 24, "ok": 24 - len(missing), "not_ok": 0, "logged": 24, "missing": list(missing)},
            "live": {"entered": entered, "blocked": {"calendar_stale": 1}, "skipped": {"filter:vol_low": 2},
                     "compare_only": 0, "exits_account": 1, "exits_account_pips": 12.5, "exits_virtual": 3},
            "backtest": {"enters": 4, "exits": 4, "enters_same": 4 - len(diffs), "exits_same": 4, "diffs": list(diffs)},
            "fills": None, "account": {"currency": "JPY", "balance": equity, "equity": equity}}


def test_weekly_summary_adds_up_daily_files(tmp_path):
    assert mo.week_days("2027-01-08") == ["2027-01-04", "2027-01-05", "2027-01-06", "2027-01-07", "2027-01-08"]
    with pytest.raises(mo.MonitorError):
        mo.week_days("2027-01-07")
    assert mo.weekly_due("2027-01-08") and not mo.weekly_due("2027-01-07") and not mo.weekly_due(None)
    for i, d in enumerate(["2027-01-04", "2027-01-05", "2027-01-07", "2027-01-08"]):   # 水曜の記録は無い
        p = daily_path(tmp_path, d)
        p.parent.mkdir(parents=True, exist_ok=True)
        extra = {"diffs": ["新規: S01 01-07 10:00 の entry_price が違う"], "missing": ["2027-01-07T03:00:00+00:00"]} if i == 2 else {}
        p.write_text(json.dumps(daily(d, equity=5_000_000.0 + 10_000 * i, **extra), ensure_ascii=False), encoding="utf-8")
    w = mo.build_weekly("2027-01-08", tmp_path)
    assert w["days_found"] == ["2027-01-04", "2027-01-05", "2027-01-07", "2027-01-08"]
    assert (w["entered"], w["blocked"], w["skipped"], w["exits_account"]) == (4, 4, 8, 4)
    assert w["exits_account_pips"] == 50.0 and w["missing_hours"] == 1 and w["bt_same"] == 31 and len(w["diffs"]) == 1
    text = mo.format_weekly(w, "dry_run")
    assert "🗓 週次のまとめ 2027-01-04〜2027-01-08（空運転）" in text and "日次のまとめ 4/5日" in text
    assert "**違い 1件**（新規と決済 31/32 が同じ）" in text and "週の最初の記録から +30,000" in text
    assert "日次のまとめがありません" in mo.format_weekly(mo.build_weekly("2027-01-15", tmp_path), "dry_run")


def test_weekly_message_is_written_with_monitor_table(tmp_path):
    hist, logs = tmp_path / "live", tmp_path / "logs"
    hist.mkdir()
    for s in SETTINGS.symbols:
        b = load_bars(s, "H1")
        b[b["time"] < ASOF].to_parquet(history_path(hist, s), index=False)
    p = daily_path(logs, "2026-12-11")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(daily("2026-12-11"), ensure_ascii=False), encoding="utf-8")
    msg = mo.write_and_format("2026-12-11", ASOF, settings_from("2026-10-01"), CFG, hist, logs, load_calendar())
    assert msg.event == "weekly_summary" and "🗓 週次のまとめ 2026-12-07〜2026-12-11" in msg.text and "🧭 運用中の監視" in msg.text
    saved = json.loads(mo.weekly_path(logs, "2026-12-11").read_text(encoding="utf-8"))
    assert saved["weekly"]["entered"] == 1 and saved["monitor"]["forward"]["n"] > 5
