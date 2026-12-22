"""T7: ウォークフォワード（相対PF規則）、成績の指標、合格基準の表、レポート。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from fxsys.backtest.walkforward import folds, profit_factor, relative_pf_exclusions, walk_forward
from fxsys.config import ROOT, load_config
from fxsys.reports import wf_report
from fxsys.reports.metrics import acceptance_rows, performance, yearly
from fxsys.reports.reproduce import TABLE_BEGIN, TABLE_END
from fxsys.risk.portfolio import RiskLimits, run_portfolio

CFG = load_config()
WF = CFG["walkforward"]
RULE = {"min_trades": 4, "pf_ratio": 0.8, "min_worse_years": 2, "candidates": ["bad", "good"]}


def make_trades(spec):
    """spec: (年, 損益pips, bad, good) の一覧。"""
    rows = []
    for k, (year, pnl, bad, good) in enumerate(spec):
        t = pd.Timestamp(f"{year}-03-01", tz="UTC") + pd.Timedelta(days=k % 200)
        rows.append({"entry_time": t, "pnl_pips": float(pnl), "env_bad": bad, "env_good": good})
    return pd.DataFrame(rows)


def window(years, bad_pnl=(-10, -10, 5)):
    spec = []
    for y in years:
        spec += [(y, 20, False, True), (y, 20, False, False), (y, -10, False, False)]
        spec += [(y, p, True, False) for p in bad_pnl]
    return spec


def test_walkforward_settings_match_spec():
    # docs/spec_common.md 6章: 3年で決めて翌1年に適用、2019〜2021年で決めて2022年に適用
    assert folds(WF, 2026) == [(y, [y - 3, y - 2, y - 1]) for y in range(2022, 2027)]
    # 元の検証の相対PF規則（n>=40、PF<0.8×窓全体、3年中2年以上で年の全体PFを下回る）
    r = WF["relative_pf_rule"]
    assert (r["min_trades"], r["pf_ratio"], r["min_worse_years"]) == (40, 0.8, 2)
    assert set(r["candidates"]) <= {c for conds in CFG["filters"]["sets"].values() for c in conds}


def test_profit_factor_counts_zero_as_loss_and_handles_no_loss():
    assert profit_factor(pd.Series([10.0, -4.0, 0.0])) == 2.5
    assert np.isnan(profit_factor(pd.Series([10.0])))


def test_relative_pf_rule_excludes_only_the_weak_condition():
    table = relative_pf_exclusions(make_trades(window([2019, 2020, 2021])), RULE).set_index("condition")
    assert table.loc["bad", "excluded"] and not table.loc["good", "excluded"]
    assert table.loc["bad", "n"] == 9 and table.loc["bad", "worse_years"] == 3
    assert table.loc["bad", "pf"] == pytest.approx(15 / 60)


def test_relative_pf_rule_needs_enough_trades_and_enough_years():
    train = make_trades(window([2019, 2020, 2021]))
    assert not relative_pf_exclusions(train, {**RULE, "min_trades": 10}).set_index("condition").loc["bad", "excluded"]
    # 悪いのが1年だけなら除外しない
    one_year = make_trades(window([2019]) + window([2020, 2021], bad_pnl=(30, 30, -5)))
    assert not relative_pf_exclusions(one_year, RULE).set_index("condition").loc["bad", "excluded"]


def test_walk_forward_uses_only_earlier_years():
    wf = {"train_years": 3, "first_test_year": 2022, "relative_pf_rule": RULE}
    trades = make_trades(window([2019, 2020, 2021, 2022, 2023]))
    picked, choices = walk_forward(trades, wf, 2023)
    assert sorted(choices["year"].unique()) == [2022, 2023]
    assert set(picked["entry_time"].dt.year) == {2022, 2023}
    assert not picked["env_bad"].any()   # 学習窓で弱かった条件は翌年に見送る
    # 適用する年の成績を変えても、その年の判定は変わらない（先読みなし）
    changed = trades.copy()
    changed.loc[changed["entry_time"].dt.year == 2023, "pnl_pips"] *= -3
    _, again = walk_forward(changed, wf, 2023)
    pd.testing.assert_frame_equal(again, choices)


def port_of(rows):
    df = pd.DataFrame(
        [{"pair": "USDJPY", "side": 1, "entry_time": pd.Timestamp(e, tz="UTC"), "exit_time": pd.Timestamp(x, tz="UTC"), "r_multiple": r, "pnl_pips": 10 * r}
         for e, x, r in rows]
    )
    return run_portfolio(df, replace(RiskLimits.from_config(CFG), risk_per_trade=0.01), enforce=False)


def test_performance_by_hand():
    port = port_of([("2024-01-02 01:00", "2024-01-02 05:00", 2.0), ("2024-01-03 01:00", "2024-01-03 05:00", -1.0), ("2024-01-04 01:00", "2024-01-04 05:00", 1.0)])
    p = performance(port, pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05"), 260)
    assert (p["n"], p["wins"]) == (3, 2) and p["pf"] == pytest.approx(3.0)
    bal = [1.0, 1.02, 1.02 * 0.99, 1.02 * 0.99 * 1.01]
    assert p["max_dd"] == pytest.approx(0.01)
    assert p["total_return"] == pytest.approx(bal[-1] - 1)
    ret = pd.Series([0.0, 0.02, -0.01, 0.01, 0.0])   # 月〜金
    assert p["sharpe"] == pytest.approx(ret.mean() / ret.std(ddof=1) * np.sqrt(260))
    y = yearly(port)
    assert y["year"].tolist() == [2024] and y["ret"].iloc[0] == pytest.approx(0.02)


def test_acceptance_rows_use_registered_thresholds():
    acc = CFG["acceptance"]
    # 事前登録の基準（2026-12-19 確定。変えない）
    assert (acc["test_pf_min"], acc["test_winrate_min"], acc["test_trades_min"], acc["max_drawdown_max"]) == (1.30, 0.45, 100, 0.15)
    assert (acc["wf_profitable_year_ratio_min"], acc["test_over_train_pf_min"], acc["net_sharpe_min"]) == (0.70, 0.70, 0.5)
    train = {"pf": 1.2, "max_dd": 0.2, "pf_money": 1.1}
    test = {"pf": 1.3, "win_rate": 0.449, "n": 99, "max_dd": 0.15, "sharpe": 0.5, "pf_money": 1.29}
    rows = acceptance_rows(train, test, {"max_dd": 0.15}, [1.2, 0.9, 1.1, float("nan"), 1.5], acc)
    judged = [r for r in rows if not r.get("reference")]
    assert len(judged) == 7
    assert [r["ok"] for r in judged] == [True, False, None, True, False, True, True]   # 取引回数が足りなければ保留、年の割合は 3/5
    assert [r["ok"] for r in rows if r.get("reference")] == [False, True]
    over = acceptance_rows(train, test, {"max_dd": 0.151}, [1.2], acc)
    assert [r["ok"] for r in over if r["item"].startswith("最大ドローダウン")] == [False]   # 全期間の値で判定する


@pytest.fixture(scope="module")
def result():
    return wf_report.build(CFG)


def test_universes_differ_only_by_s12():
    assert set(wf_report.universe_rules(CFG, "seven")) - set(wf_report.universe_rules(CFG, "six")) == {"S12_EURJPY"}


def test_report_is_consistent(result):
    years = result["years"]
    assert years == [2022, 2023, 2024, 2025, 2026]
    base = result["base"]
    assert base == "no_session_3"
    for key in [(u, s) for u in wf_report.UNIVERSES for s in wf_report.SPREADS]:
        fixed = result["fixed"][(*key, base)]
        raw = result["raw"][key]
        for period in ("train", "test"):
            port = fixed[period]["port"]
            # 口座として取った取引は、時間帯なし3条件に当たらない
            assert not port[["env_ma_against", "env_vol_low", "env_early"]].any(axis=1).any()
            # 同時に持つのは口座全体で3つまで
            taken = port[port["taken"]]
            for t in taken["entry_time"]:
                assert ((taken["entry_time"] <= t) & (taken["exit_time"] > t)).sum() <= CFG["risk"]["max_positions_total"]
        # 検証期間は2024年以降の取引だけ
        assert fixed["test"]["port"]["entry_time"].min() >= pd.Timestamp("2024-01-01", tz="UTC")
        assert fixed["test"]["perf"]["n"] <= (raw["entry_time"] >= pd.Timestamp("2024-01-01", tz="UTC")).sum()
        assert len(result["accept"][key]) == 9
    # コストを下げると、同じ取引で損益が良くなる
    assert result["fixed"][("six", "ref", base, "off")]["test"]["perf"]["pf"] > result["fixed"][("six", "judge", base, "off")]["test"]["perf"]["pf"]
    # 判定のコストは3pips
    assert (result["raw"][("six", "judge")]["cost_pips"] == 3.0).all() and (result["raw"][("six", "ref")]["cost_pips"] == 2.0).all()


def test_report_doc_is_up_to_date(result):
    text = (ROOT / "docs" / wf_report.DOC).read_text(encoding="utf-8")
    body = text.split(TABLE_BEGIN, 1)[1].split(TABLE_END, 1)[0].strip()
    assert body == wf_report.to_markdown(result, CFG).strip()
