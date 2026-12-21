"""T5: 既存の検証PFの再現。比較先は config/reference_i01.yaml、説明は docs/reproduction_T5.md。"""
import pandas as pd
import pytest

from fxsys.config import ROOT, load_config
from fxsys.reports.reproduce import (
    TABLE_BEGIN,
    TABLE_END,
    reproduction_table,
    split_period,
    summarize,
    to_markdown,
    with_overrides,
)

CFG = load_config()
REF = load_config("reference_i01")
# 既存の値と10%を超えてずれる組。原因は元データの時刻の修正（2026-12-15）で、元のコードを今のデータで
# 動かしても同じだけずれる（docs/reproduction_T5.md）。比較先をどうするかはユーザーの確認待ち
NOT_REPRODUCED = {"S07"}


@pytest.fixture(scope="module")
def table():
    return reproduction_table(CFG)


def test_reference_covers_every_rule():
    assert set(REF["rules"]) == set(CFG["rules"])
    for rule in REF["rules"].values():
        for period in ("train", "test"):
            r = rule[period]
            assert r["pf"] == pytest.approx(r["gp"] / r["gl"], abs=0.006)
    for period in ("train", "test"):  # 合計は7組の和
        assert REF["total_7"][period]["n"] == sum(r[period]["n"] for r in REF["rules"].values())
        assert REF["total_7"][period]["gp"] == pytest.approx(sum(r[period]["gp"] for r in REF["rules"].values()), abs=0.5)


def test_reproduce_settings_do_not_touch_judgement_cost():
    assert CFG["reproduce"]["cost_pips"] == {"USDJPY": 1.5, "EURJPY": 2.1}
    assert CFG["cost"]["spread_pips_judge"] == 3.0
    used = with_overrides(CFG)
    assert used["rules"]["S01"]["tp_k"] == 3.0 and CFG["rules"]["S01"]["tp_k"] == 4.0  # 元の設定は変えない


def test_summarize_and_split_by_entry_time():
    trades = pd.DataFrame(
        {
            "entry_time": pd.to_datetime(["2023-12-29 20:00", "2024-01-02 01:00", "2024-03-01 00:00"], utc=True),
            "pnl_pips": [10.0, -4.0, 0.0],
        }
    )
    parts = split_period(trades, CFG)
    assert len(parts["train"]) == 1 and len(parts["test"]) == 2
    assert summarize(trades) == {"n": 3, "wins": 1, "gp": 10.0, "gl": 4.0, "pf": 2.5}


@pytest.mark.parametrize("rule_id", sorted(set(CFG["rules"]) - NOT_REPRODUCED))
def test_rule_reproduces_reference_pf(table, rule_id):
    """学習・検証のPFが既存の値と10%以内。"""
    rows = table[table["rule"] == rule_id]
    assert len(rows) == 2
    assert rows["ok"].all(), rows.to_string()


@pytest.mark.parametrize("rule_id", sorted(NOT_REPRODUCED))
@pytest.mark.xfail(reason="元データの時刻修正によるずれ。元のコードでも同じ（docs/reproduction_T5.md）", strict=True)
def test_rule_not_yet_reproduced(table, rule_id):
    rows = table[table["rule"] == rule_id]
    assert rows["ok"].all(), rows.to_string()


def test_report_table_is_current(table):
    """docs/reproduction_T5.md の表が、今のコードとデータの結果と同じ。"""
    text = (ROOT / "docs" / "reproduction_T5.md").read_text(encoding="utf-8")
    body = text.split(TABLE_BEGIN, 1)[1].split(TABLE_END, 1)[0].strip()
    assert body == to_markdown(table)
