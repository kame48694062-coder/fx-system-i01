"""T7: 口座のリスク管理（同時ポジションの上限、日次・月次の停止、最大DDの全停止、ロット）。"""
from dataclasses import replace

import pandas as pd
import pytest

from fxsys.config import load_config
from fxsys.risk.portfolio import RiskLimits, run_portfolio, risk_day

CFG = load_config()
CONFIGURED = RiskLimits.from_config(CFG)
LIMITS = replace(CONFIGURED, risk_per_trade=0.01)   # 手計算のテストは、1取引のリスク1%で確かめる


def trade(entry, exit_, r, pair="USDJPY", side=1):
    return {"pair": pair, "side": side, "entry_time": pd.Timestamp(entry, tz="UTC"), "exit_time": pd.Timestamp(exit_, tz="UTC"), "r_multiple": r}


def run(rows, **kw):
    return run_portfolio(pd.DataFrame(rows), LIMITS, **kw)


def test_limits_come_from_decisions():
    # docs/decisions.md の値（確認なしに変えない）
    assert (CONFIGURED.risk_per_trade, CONFIGURED.max_total, CONFIGURED.max_same_pair_dir) == (0.003, 3, 2)   # リスクは 2026-12-22 に 1% から 0.3% へ
    assert (CONFIGURED.daily_loss_stop, CONFIGURED.monthly_loss_stop, CONFIGURED.max_drawdown_halt) == (0.03, 0.06, 0.15)


def test_risk_is_one_percent_of_balance_at_entry_and_compounds():
    out = run([trade("2024-01-02 01:00", "2024-01-02 05:00", 2.0), trade("2024-01-03 01:00", "2024-01-03 05:00", -1.0)])
    assert out["pnl_money"].iloc[0] == pytest.approx(0.02)
    assert out["balance_at_entry"].iloc[1] == pytest.approx(1.02)
    assert out["pnl_money"].iloc[1] == pytest.approx(-0.0102)


def test_open_trade_result_is_not_used_before_it_closes():
    # 2本目のエントリー時点で1本目はまだ決済していないので、残高は1のまま
    out = run([trade("2024-01-02 01:00", "2024-01-05 05:00", 5.0), trade("2024-01-03 01:00", "2024-01-03 05:00", 1.0, pair="EURJPY")])
    assert out["balance_at_entry"].iloc[1] == pytest.approx(1.0)


def test_same_pair_same_direction_limit_is_two():
    rows = [trade(f"2024-01-02 0{h}:00", "2024-01-04 00:00", 1.0) for h in (1, 2, 3)]
    rows.append(trade("2024-01-02 04:00", "2024-01-04 00:00", 1.0, side=-1))   # 反対方向は別に数える
    out = run(rows)
    assert out["taken"].tolist() == [True, True, False, True]
    assert out["skip_reason"].iloc[2] == "max_same_pair_dir"


def test_total_limit_is_three_and_frees_up_at_exit_time():
    rows = [
        trade("2024-01-02 01:00", "2024-01-03 00:00", 1.0),
        trade("2024-01-02 02:00", "2024-01-04 00:00", 1.0, side=-1),
        trade("2024-01-02 03:00", "2024-01-04 00:00", 1.0, pair="EURJPY"),
        trade("2024-01-02 04:00", "2024-01-04 00:00", 1.0, pair="EURJPY", side=-1),   # 4つ目は見送り
        trade("2024-01-03 00:00", "2024-01-04 00:00", 1.0, pair="EURJPY", side=-1),   # 1本目の決済と同じ時刻なら入れる
    ]
    out = run(rows)
    assert out["taken"].tolist() == [True, True, True, False, True]
    assert out["skip_reason"].iloc[3] == "max_total"


def test_skipped_trade_does_not_hold_a_slot_or_move_the_balance():
    rows = [trade(f"2024-01-02 0{h}:00", "2024-01-02 10:00", -1.0) for h in (1, 2, 3)]
    rows.append(trade("2024-01-02 11:00", "2024-01-02 12:00", 1.0))
    out = run(rows)
    assert out["pnl_money"].iloc[2] == 0.0
    assert out["balance_at_entry"].iloc[3] == pytest.approx(0.98)


def test_daily_stop_blocks_rest_of_day_and_lifts_next_day():
    rows = [
        trade("2024-01-02 01:00", "2024-01-02 03:00", -2.0),
        trade("2024-01-02 02:00", "2024-01-02 03:00", -1.5, pair="EURJPY"),   # 合計 −3.5%
        trade("2024-01-02 04:00", "2024-01-02 05:00", 1.0),                    # 同じ日: 見送り
        trade("2024-01-02 23:00", "2024-01-03 01:00", 1.0),                    # NY17時を過ぎた翌取引日: 入れる
    ]
    out = run(rows)
    assert out["taken"].tolist() == [True, True, False, True]
    assert out["skip_reason"].iloc[2] == "daily_stop"


def test_day_changes_at_ny_17():
    t = pd.Series(pd.to_datetime(["2024-01-02 21:59", "2024-01-02 22:00", "2024-07-02 20:59", "2024-07-02 21:00"], utc=True))
    assert risk_day(t, LIMITS).dt.day.tolist() == [2, 3, 2, 3]   # 冬はUTC22時、夏はUTC21時


def test_monthly_stop_blocks_until_next_month():
    rows = [trade(f"2024-01-{d:02d} 01:00", f"2024-01-{d:02d} 03:00", -2.5) for d in (2, 3, 4)]   # 1日ごとは3%未満、月で約−7.3%
    rows += [trade("2024-01-15 01:00", "2024-01-15 03:00", 1.0), trade("2024-02-01 01:00", "2024-02-01 03:00", 1.0)]
    out = run(rows)
    assert out["taken"].tolist() == [True, True, True, False, True]
    assert out["skip_reason"].iloc[3] == "monthly_stop"


def test_drawdown_halt_stops_everything_after_and_can_be_recorded_only():
    months = [f"2024-{m:02d}" for m in range(1, 10)]
    rows = [trade(f"{m}-10 01:00", f"{m}-10 03:00", 2.0 if i == 0 else -2.5) for i, m in enumerate(months)]   # 月ごとは6%未満
    rows.append(trade("2024-10-10 01:00", "2024-10-10 03:00", 3.0))
    out = run(rows)
    halt = out.attrs["halt_time"]
    assert halt == pd.Timestamp("2024-08-10 03:00", tz="UTC")   # 最高値 1.02 から −15% に届いた決済
    assert out["taken"].tolist() == [True] * 8 + [False, False]
    assert set(out["skip_reason"].iloc[8:]) == {"dd_halt"}
    recorded = run(rows, halt=False)
    assert recorded["taken"].all() and recorded.attrs["halt_time"] == halt


def test_enforce_false_takes_everything():
    rows = [trade(f"2024-01-02 0{h}:00", "2024-01-04 00:00", -4.0) for h in range(1, 6)]
    out = run(rows, enforce=False)
    assert out["taken"].all() and (out["skip_reason"] == "").all()


def test_decisions_do_not_depend_on_later_trades():
    # 先読みの点検: 後ろの取引を足しても、それまでの判定と金額は変わらない
    rows = [trade(f"2024-01-{d:02d} 0{h}:00", f"2024-01-{d + 1:02d} 0{h}:00", r, pair=p, side=s)
            for d, h, r, p, s in [(2, 1, -1, "USDJPY", 1), (2, 2, 2, "USDJPY", 1), (2, 3, -1, "USDJPY", 1), (3, 1, -3, "EURJPY", -1),
                                  (4, 2, 1, "EURJPY", 1), (5, 1, -2, "USDJPY", -1), (8, 1, 1.5, "USDJPY", 1)]]
    full = run(rows)
    for k in range(1, len(rows)):
        part = run(rows[:k])
        cols = ["taken", "skip_reason", "balance_at_entry"]
        pd.testing.assert_frame_equal(part[cols], full[cols].iloc[:k])
