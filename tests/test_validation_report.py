"""検証レポート（T8）のテスト。"""
import pandas as pd

from fxsys.config import ROOT, load_config
from fxsys.reports import validation_report as vr
from fxsys.reports.reproduce import TABLE_BEGIN, TABLE_END

CFG = load_config()
REF = load_config("reference_i01")


def test_main_setting_is_the_registered_one():
    # 基本の設定は 6組・時間帯なし3条件・3pips（docs/decisions.md）。判定の基準は7項目
    assert vr.MAIN == ("six", "judge")
    assert CFG["filters"]["base"] == "no_session_3"
    assert CFG["cost"]["spread_pips_judge"] == 3.0
    assert CFG["report"]["rule_min_trades"] == 30


def test_judged_drops_reference_rows():
    rows = [{"item": "a", "ok": True}, {"item": "b", "ok": False, "reference": True}]
    assert vr.judged(rows) == [{"item": "a", "ok": True}]


def test_sheet_values_come_from_the_acceptance_table(wf_result):
    rows = {r["item"]: r for r in vr.judged(wf_result["accept"][vr.MAIN])}
    assert len(rows) == 7
    vals = {r["col"]: r for r in vr.sheet_values(wf_result, REF)}
    assert list(vals) == ["直近検証の勝率", "直近検証のPF", "数値の出所"]
    # 今回の値は合格基準の表と同じ数字
    assert vals["直近検証の勝率"]["new"] == format(rows["検証期間の勝率"]["value"], ".1%")
    assert vals["直近検証のPF"]["new"] == format(rows["検証期間のPF"]["value"], ".2f")
    # 今の値はスプレッドシートから書き出した値（既存の時間帯なし3条件の検証と同じ）
    assert (vals["直近検証の勝率"]["now"], vals["直近検証のPF"]["now"]) == ("48.1%", "1.50")
    ref = REF["filters"]["no_session_3"]["test"]
    assert (REF["sheet_candidate"]["n"], REF["sheet_candidate"]["pf"]) == (ref["n"], ref["pf"])
    n_ok = sum(1 for r in rows.values() if r["ok"] is True)
    assert f"合格基準 {n_ok}/7" in vals["数値の出所"]["new"]
    assert f"検証 {rows['検証期間の取引回数']['value']}回" in vals["数値の出所"]["new"]


def test_rule_table_adds_up_to_the_portfolio(wf_result):
    t = vr.rule_table(wf_result, CFG)
    fixed = wf_result["fixed"][(*vr.MAIN, wf_result["base"])]
    assert set(t["rule"]) == {r for r, p in CFG["rules"].items() if not p.get("compare_only", False)}
    for period in ("train", "test"):
        part = t[t["period"] == period]
        port = fixed[period]["port"]
        taken = port[port["taken"]]
        assert part["n"].sum() == fixed[period]["perf"]["n"] == len(taken)
        assert abs(part["pips"].sum() - taken["pnl_pips"].sum()) < 1e-6
    # 30回未満のルールは、単体では判定しない
    assert (t["enough"] == (t["n"] >= 30)).all()
    md = vr.md_rules(wf_result, CFG)
    assert md.count("しない（30回未満）") == int((~t["enough"]).sum())


def test_yearly_table_marks_walkforward_years(wf_result):
    md = vr.md_years(wf_result)
    for y in wf_result["years"]:
        assert any(line.startswith(f"| {y} ") and "ウォークフォワードで適用した年" in line for line in md.splitlines())
    assert any(line.startswith("| 2019 ") and "学習だけ" in line for line in md.splitlines())


def test_report_doc_is_up_to_date(wf_result):
    text = (ROOT / "docs" / vr.DOC).read_text(encoding="utf-8")
    body = text.split(TABLE_BEGIN, 1)[1].split(TABLE_END, 1)[0].strip()
    assert body == vr.to_markdown(wf_result, CFG, REF).strip()
    assert pd.notna(wf_result["end"])
