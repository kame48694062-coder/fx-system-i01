"""T16: 段階A（空運転）のまとめ。偽のMT5で2取引日ぶん毎時動かした記録を読む。"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from fxsys.config import load_config
from fxsys.data.calendar import load_calendar
from fxsys.data.ingest import load_bars
from fxsys.execution import stage_a as sa
from fxsys.execution.daily import build_summary, day_window
from fxsys.execution.fake_mt5 import FakeMT5
from fxsys.execution.history import REVISED_LOG, history_path
from fxsys.execution.hourly import STATUS_OK, run_hourly
from fxsys.execution.settings import LiveSettings
from fxsys.risk.portfolio import RiskLimits

CFG = load_config()
SETTINGS = LiveSettings.from_config(CFG)
LIMITS = RiskLimits.from_config(dict(CFG))
FIRST = pd.Timestamp("2026-03-02 00:00", tz="UTC")
LAST = pd.Timestamp("2026-12-15 12:00", tz="UTC")
DELAY = pd.Timedelta(seconds=SETTINGS.delay_after_close_sec)
HOUR = pd.Timedelta(hours=1)
DAYS = ("2026-12-01", "2026-12-02")


@pytest.fixture(scope="module")
def calendar():
    return load_calendar()


@pytest.fixture(scope="module")
def two_days(tmp_path_factory, calendar):
    """2026-12-01・12-02 の取引日（11/30 22:00〜12/02 22:00 UTC）を、偽のMT5で毎時動かした記録。"""
    bars = {}
    for s in SETTINGS.symbols:
        b = load_bars(s, "H1")
        bars[s] = b[(b["time"] >= FIRST) & (b["time"] <= LAST)].reset_index(drop=True)
    tmp = tmp_path_factory.mktemp("stage_a")
    hist, logs = tmp / "live", tmp / "logs"
    hist.mkdir()
    start, end = day_window(DAYS[0], LIMITS)[0], day_window(DAYS[1], LIMITS)[1]
    for s, b in bars.items():
        b[b["time"] < start - HOUR].to_parquet(history_path(hist, s), index=False)
    fake = FakeMT5({s: b.copy() for s, b in bars.items()}, start + DELAY)
    for asof in pd.date_range(start, end, freq="h"):
        fake.advance(asof + DELAY)
        assert run_hourly(fake, SETTINGS, CFG, asof + DELAY, history_dir=hist, calendar=calendar, log_dir=logs).status == STATUS_OK
    return {"hist": hist, "logs": logs, "start": start, "end": end, "now": end + DELAY}


def test_clean_run_matches_backtest(two_days, calendar):
    """完了条件: 段階Aの一致の報告が出る。止まらず動いた2日は、一致・記録なし0。日数だけ目安に届かない。"""
    rep = sa.build_stage_a(*DAYS, two_days["now"], SETTINGS, CFG, two_days["hist"], two_days["logs"], calendar)
    t = rep["totals"]
    assert t["market_days"] == 2 and t["ran_days"] == 2 and t["target_days"] == 5
    assert t["open_hours"] == 48 and t["missing_hours"] == 0 and t["not_ok_runs"] == 0
    assert t["compared"] == t["bt_enters"] + t["bt_exits"] >= 2 and t["same"] == t["compared"] and t["diffs"] == 0
    assert rep["checks"] == {"days": False, "matches_backtest": True, "no_stops": True}
    assert rep["modes"] == ["dry_run"] and rep["error_notices"]["count"] == 0 and rep["revised_bars"] == []
    assert rep["spread_pips"]["USDJPY"] == {"mean": 2.0, "max": 2.0, "n": 48}
    # 日ごとの数は、日次のまとめ（台帳をその場で作る）と同じ
    for row, day in zip(rep["days"], DAYS):
        s = build_summary(day, two_days["now"], SETTINGS, CFG, two_days["hist"], two_days["logs"], calendar)
        assert (row["open_hours"], row["ok"], row["bt_enters"], row["bt_exits"], row["diffs"]) == (
            s["runs"]["open_hours"], s["runs"]["ok"], s["backtest"]["enters"], s["backtest"]["exits"], len(s["backtest"]["diffs"]))
    text = sa.format_stage_a(rep, SETTINGS)
    assert "段階A（空運転）のまとめ 2026-12-01〜2026-12-02" in text
    assert "| 5営業日ほど動かす | **満たさない** |" in text
    assert "| 同じ期間のバックテストと取引が一致する | 満たす |" in text and "| 止まらずに動く | 満たす |" in text
    assert "ユーザーが判定する" in text and "バックテストとの違い" not in text


def test_problems_are_reported(two_days, calendar, tmp_path):
    """記録の欠け、バックテストと違う記録、判定を進められなかった回、エラーの通知、置き直した足は、事実として出る。"""
    src = two_days["logs"] / "hourly_202612.jsonl"
    recs = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines()]
    recs += [json.loads(x) for x in (two_days["logs"] / "hourly_202611.jsonl").read_text(encoding="utf-8").splitlines()]
    with_new = [r for r in recs if any(a["event"] == "enter" for a in r.get("actions", []))
                and two_days["start"] <= pd.Timestamp(r["asof"]) < two_days["end"]]
    assert len(with_new) >= 2
    drop, edit = with_new[0], with_new[1]
    for a in edit["actions"]:
        if a["event"] == "enter":
            a["entry_price"] += 0.05
    quiet = next(r for r in recs if r not in (drop, edit) and two_days["start"] <= pd.Timestamp(r["asof"]) < two_days["end"])
    quiet.update(status="retry", reason="USDJPY の確定足がまだ届いていない")
    quiet.pop("actions", None), quiet.pop("positions", None)
    logs, hist = tmp_path / "logs", tmp_path / "live"
    logs.mkdir(), hist.mkdir()
    for month in ("202611", "202612"):
        keep = [r for r in recs if r is not drop and pd.Timestamp(r["asof"]).strftime("%Y%m") == month]
        (logs / f"hourly_{month}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in keep) + "\n", encoding="utf-8")
    inside, outside = two_days["start"] + HOUR, two_days["end"] + HOUR
    notices = [{"time": t.isoformat(), "delivered": ok, "sink": "MemorySink", "error": "",
                "messages": [{"event": ev, "text": text}]}
               for t, ok, ev, text in [(inside, True, "error", "🔴 エラーで止まりました: HistoryError\n詳しい行"),
                                       (inside + HOUR, False, "error", "🔴 エラーで止まりました: HistoryError\n別の行"),
                                       (inside, True, "heartbeat", "💓 動いています"),
                                       (outside, True, "error", "期間の外")]]
    (logs / "notify_202612.jsonl").write_text("\n".join(json.dumps(n, ensure_ascii=False) for n in notices) + "\n", encoding="utf-8")
    for s in SETTINGS.symbols:
        history_path(hist, s).write_bytes(history_path(two_days["hist"], s).read_bytes())
    bar = {"symbol": "EURJPY", "time": inside.isoformat(), "old": {"close": 162.1, "tick_volume": 306.0},
           "new": {"close": 162.2, "tick_volume": 1011.0}}
    (hist / REVISED_LOG).write_text(
        json.dumps(dict(bar, saved_at=(inside + HOUR).isoformat())) + "\n" + json.dumps(dict(bar, saved_at=outside.isoformat())) + "\n",
        encoding="utf-8")

    rep = sa.build_stage_a(*DAYS, two_days["now"], SETTINGS, CFG, hist, logs, calendar)
    assert rep["checks"] == {"days": False, "matches_backtest": False, "no_stops": False}
    assert set(rep["missing"]) == {pd.Timestamp(drop["asof"]).isoformat(), pd.Timestamp(quiet["asof"]).isoformat()}
    assert rep["not_ok"] == [{"asof": pd.Timestamp(quiet["asof"]).isoformat(), "reason": "USDJPY の確定足がまだ届いていない"}]
    assert rep["totals"]["diffs"] == len(rep["diffs"]) >= 2 and any("entry_price" in d for d in rep["diffs"])
    assert rep["error_notices"]["count"] == 2 and rep["error_notices"]["undelivered"] == 1
    assert rep["error_notices"]["by_text"] == {"🔴 エラーで止まりました: HistoryError": 2}
    assert len(rep["revised_bars"]) == 1
    md, text = sa.write_stage_a(rep, SETTINGS, logs)
    assert md.name == "stage_a_2026-12-01_2026-12-02.md" and md.read_text(encoding="utf-8") == text
    assert json.loads(md.with_suffix(".json").read_text(encoding="utf-8"))["totals"] == rep["totals"]
    assert "| 止まらずに動く | **満たさない** |" in text and "判定の記録なし 2時間（足がそろわず判定を進められなかった回 1）" in text
    assert "## バックテストとの違い" in text and "- 2回: 🔴 エラーで止まりました: HistoryError" in text
    assert "EURJPY" in text and "ティック 306 → 1011" in text


def test_closed_days_and_unfinished_day(two_days, calendar, tmp_path):
    """土日は「休み」の行になり、営業日に数えない。まだ終わっていない取引日は受け付けない。"""
    rep = sa.build_stage_a("2026-11-28", "2026-11-29", two_days["now"], SETTINGS, CFG, two_days["hist"], tmp_path, calendar)
    assert rep["totals"]["market_days"] == 0 and rep["totals"]["compared"] == 0 and rep["modes"] == []
    text = sa.format_stage_a(rep, SETTINGS)
    assert "| 2026-11-28 | 休み |" in text and "比べる取引（新規・決済）が1件もありません" in text
    with pytest.raises(sa.StageAError, match="まだ終わっていない"):
        sa.build_stage_a("2026-12-01", "2026-12-03", two_days["now"], SETTINGS, CFG, two_days["hist"], two_days["logs"], calendar)
    with pytest.raises(sa.StageAError, match="期間が空"):
        sa.build_stage_a("2026-12-02", "2026-12-01", two_days["now"], SETTINGS, CFG, two_days["hist"], two_days["logs"], calendar)


def test_stage_a_module_sends_nothing():
    """段階Aのまとめは記録を読むだけ。MT5の入口も、設定を書き換えるコードも持たない。"""
    src = open(sa.__file__, encoding="utf-8").read()
    for word in ("order_send", "MetaTrader5", "RealMT5", "mt5_trader", "i01.yaml"):
        assert word not in src
