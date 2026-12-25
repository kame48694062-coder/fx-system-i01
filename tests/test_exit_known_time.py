"""口座のリスク管理に渡す決済の時刻（backtest.portfolio_exit_known）。docs/spec_walkforward.md。"""
from __future__ import annotations

import copy

import pandas as pd
import pytest

from fxsys.config import load_config
from fxsys.reports import wf_report
from fxsys.risk.portfolio import RiskLimits, exit_known_time, run_portfolio

CFG = load_config()
H = pd.Timedelta(hours=1)


def test_config_uses_bar_close():
    assert CFG["backtest"]["portfolio_exit_known"] == "bar_close"


def test_exit_known_time():
    t0 = pd.Timestamp("2026-12-01 08:00", tz="UTC")
    tr = pd.DataFrame({"exit_time": [t0, t0, t0, t0], "exit_reason": ["sl", "tp", "signal", "time"]})
    tf = pd.Series([1, 4, 4, 1])
    assert list(exit_known_time(tr, tf, "bar_close")) == [t0 + H, t0 + 4 * H, t0, t0]
    assert list(exit_known_time(tr, tf, "bar_start")) == [t0] * 4
    with pytest.raises(ValueError):
        exit_known_time(tr, tf, "bar_middle")


def test_stop_inside_a_bar_does_not_free_a_slot_early():
    """4時間足の途中で損切りになった取引は、その足が閉じるまで「持っている」ものとして上限を数える。"""
    t0 = pd.Timestamp("2026-12-01 08:00", tz="UTC")
    limits = RiskLimits.from_config(CFG)   # 同じペアの同じ方向は2つまで
    tr = pd.DataFrame({
        "rule": ["A", "B", "C"], "pair": ["USDJPY"] * 3, "side": [1, 1, 1],
        "entry_time": [t0, t0, t0 + 5 * H],            # C は、A が損切りになった4時間足（12時始まり）の途中に入る
        "exit_time": [t0 + 4 * H, t0 + 24 * H, t0 + 30 * H],
        "exit_reason": ["sl", "signal", "signal"], "r_multiple": [-1.0, 1.0, 1.0],
    })
    tf = pd.Series([4, 1, 1])
    old = run_portfolio(tr.assign(exit_time=exit_known_time(tr, tf, "bar_start")), limits)
    new = run_portfolio(tr.assign(exit_time=exit_known_time(tr, tf, "bar_close")), limits)
    assert list(old["taken"]) == [True, True, True]      # 変更前: 12時の時点で A は決済済みと数えていた
    assert list(new["taken"]) == [True, True, False] and new["skip_reason"].iloc[2] == "max_same_pair_dir"


def test_report_values_before_and_after(wf_result):
    """基本の設定で、変更前（bar_start）の値が再現でき、変更後も合格基準の判定が同じ。"""
    old_cfg = copy.deepcopy(CFG)
    old_cfg["backtest"]["portfolio_exit_known"] = "bar_start"
    six = wf_result["raw"][("six", "judge")]
    end = wf_result["end"]
    old = wf_report.fixed_setting(six, old_cfg, CFG["filters"]["base"], end)
    new = wf_report.fixed_setting(six, CFG, CFG["filters"]["base"], end)
    # 回数は 2026-12-24 16:00 UTC までのデータの値（2026-12-18 までのデータでは 667・665 回。最大DDは同じ）
    assert old["full"]["perf"]["n"] == 670 and old["full"]["perf"]["max_dd"] == pytest.approx(0.1257, abs=5e-4)
    assert new["full"]["perf"]["n"] == 668 and new["full"]["perf"]["max_dd"] == pytest.approx(0.1276, abs=5e-4)
    for key in ("n", "wins", "pf"):     # 検証期間は変わらない
        assert new["test"]["perf"][key] == pytest.approx(old["test"]["perf"][key])
    assert new["full"]["perf"]["max_dd"] <= CFG["acceptance"]["max_drawdown_max"]
    # 表に出す決済時刻は、約定シミュレータの値のまま
    port = new["full"]["port"]
    merged = port.merge(six[["rule", "signal_time", "exit_time"]], on=["rule", "signal_time"], suffixes=("", "_sim"))
    assert (merged["exit_time"] == merged["exit_time_sim"]).all() and "exit_time_fill" not in port.columns
