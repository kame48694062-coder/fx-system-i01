"""検証レポート（T8）。docs/report_I-01.md の表を作り直す。

使い方: python -m fxsys.reports.validation_report
T5〜T7の結果を1つにまとめ、統合スプレッドシート「統合候補」タブに入れる値を出す。
数値は wf_report.build と同じ計算（基本の設定は config の filters.base、判定のコストは 3pips）。
合格基準は config の acceptance で、ここでは値を並べるだけ。スプレッドシートの書き換えは、ユーザーの了承を得て手で行う（2026-12-23 に反映済み）。
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.backtest.walkforward import profit_factor
from fxsys.config import ROOT, load_config
from fxsys.reports import wf_report
from fxsys.reports.reproduce import PERIOD_LABEL, TABLE_BEGIN, TABLE_END
from fxsys.reports.wf_report import SPREADS, UNIVERSES, WF_RULE, _mark, _pf, _set_label

DOC = "report_I-01.md"
MAIN = ("six", "judge")   # 基本の設定: 6組（S12なし）、3pips


def judged(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """合格基準の7項目（参考の行を除く）。"""
    return [r for r in rows if not r.get("reference")]


def sheet_values(res: dict[str, Any], reference: dict[str, Any]) -> list[dict[str, str]]:
    """統合候補タブの I-01 の行に入れる値（書き換え前の値 → 今回の値）。採点の列は含めない。"""
    base = res["base"]
    test = res["fixed"][(*MAIN, base)]["test"]["perf"]
    full = res["fixed"][(*MAIN, base)]["full"]["perf"]
    now = reference["sheet_candidate"]
    rows = judged(res["accept"][MAIN])
    n_ok = sum(1 for r in rows if r["ok"] is True)
    return [
        {"col": "直近検証の勝率", "now": f"{now['win_rate']:.1%}", "new": f"{test['win_rate']:.1%}"},
        {"col": "直近検証のPF", "now": f"{now['pf']:.2f}", "new": f"{test['pf']:.2f}"},
        {
            "col": "数値の出所",
            "now": f"{now['source']}（{now['n']}回、7組）",
            "new": (
                f"fx-system-i01 docs/{DOC}（MT5データ {res['end'].year}年まで、検証 {test['n']}回。"
                f"{UNIVERSES[MAIN[0]]}・{_set_label(base)}・{SPREADS[MAIN[1]]}・上限と停止込み。"
                f"全期間の最大DD {full['max_dd']:.1%}、合格基準 {n_ok}/{len(rows)}）"
            ),
        },
    ]


def rule_table(res: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame:
    """基本の設定で口座として取った取引の、ルール別・期間別の成績（pips）。"""
    fixed = res["fixed"][(*MAIN, res["base"])]
    rows = []
    for rule in wf_report.universe_rules(cfg, MAIN[0]):
        for period in PERIOD_LABEL:
            port = fixed[period]["port"]
            pnl = port.loc[port["taken"] & (port["rule"] == rule), "pnl_pips"]
            n = int(len(pnl))
            rows.append(
                {
                    "rule": rule,
                    "pair": cfg["rules"][rule]["pair"],
                    "tf": cfg["rules"][rule]["tf"],
                    "period": period,
                    "n": n,
                    "win_rate": float((pnl > 0).mean()) if n else float("nan"),
                    "pf": profit_factor(pnl) if n else float("nan"),
                    "pips": float(pnl.sum()),
                    "enough": n >= cfg["report"]["rule_min_trades"],
                }
            )
    return pd.DataFrame(rows)


# ---- 表（Markdown） ----
def md_acceptance(res: dict[str, Any]) -> str:
    keys = [MAIN, (MAIN[0], "ref")]
    lines = ["| 項目 | 基準 | 3pips（判定） | 2pips（併記） |", "|---|---|---|---|"]
    for i, row in enumerate(judged(res["accept"][MAIN])):
        cells = []
        for k in keys:
            r = judged(res["accept"][k])[i]
            cells.append(f"{format(r['value'], r['fmt'])} {_mark(r['ok'])}")
        lines.append(f"| {row['item']} | {row['rule']} | " + " | ".join(cells) + " |")
    counts = []
    for k in keys:
        rows = judged(res["accept"][k])
        counts.append(f"{sum(1 for r in rows if r['ok'] is True)}/{len(rows)}")
    lines.append("| 満たした項目 | | " + " | ".join(counts) + " |")
    return "\n".join(lines)


def md_sheet(res: dict[str, Any], reference: dict[str, Any]) -> str:
    lines = ["| 列 | 書き換え前の値 | 今回の値 |", "|---|---|---|"]
    lines += [f"| {r['col']} | {r['now']} | {r['new']} |" for r in sheet_values(res, reference)]
    return "\n".join(lines)


def md_rules(res: dict[str, Any], cfg: dict[str, Any]) -> str:
    t = rule_table(res, cfg)
    lines = ["| ルール | ペア・足 | 期間 | 取引回数 | 勝率 | PF（pips） | 損益（pips） | 単体の判定 |", "|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        wr = "—" if pd.isna(r.win_rate) else f"{r.win_rate:.1%}"
        note = "" if r.enough else f"しない（{cfg['report']['rule_min_trades']}回未満）"
        lines.append(f"| {r.rule} | {r.pair} {r.tf} | {PERIOD_LABEL[r.period]} | {r.n} | {wr} | {_pf(r.pf)} | {r.pips:+,.0f} | {note} |")
    return "\n".join(lines)


def md_compare(res: dict[str, Any]) -> str:
    """組（S12の有無）と条件（基本・比較用）を、3pipsで並べる。"""
    lines = [
        "| 組 | 条件 | 学習PF（回数） | 検証PF（回数） | 検証の勝率 | 全期間の最大DD | 検証のSharpe | WF 通しPF（回数） | PF1超の年 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    spread = MAIN[1]
    for u in UNIVERSES:
        for fs in res["sets"]:
            f = res["fixed"][(u, spread, fs)]
            tr, te, full = f["train"]["perf"], f["test"]["perf"], f["full"]["perf"]
            run = res["wf"][(u, spread)]["runs"][fs]
            pfs = wf_report.year_pfs(run["yearly"], res["years"])
            lines.append(
                f"| {UNIVERSES[u]} | {_set_label(fs)} | {_pf(tr['pf'])}（{tr['n']}） | {_pf(te['pf'])}（{te['n']}） | {te['win_rate']:.1%} "
                f"| {full['max_dd']:.1%} | {_pf(te['sharpe'])} | {_pf(run['perf']['pf'])}（{run['perf']['n']}） | {sum(pf > 1 for pf in pfs)}/{len(pfs)} |"
            )
        run = res["wf"][(u, spread)]["runs"][WF_RULE]
        pfs = wf_report.year_pfs(run["yearly"], res["years"])
        lines.append(
            f"| {UNIVERSES[u]} | {_set_label(WF_RULE)} | — | — | — | — | — | {_pf(run['perf']['pf'])}（{run['perf']['n']}） | {sum(pf > 1 for pf in pfs)}/{len(pfs)} |"
        )
    return "\n".join(lines)


def md_years(res: dict[str, Any]) -> str:
    t = res["fixed"][(*MAIN, res["base"])]["yearly"]
    wf = set(res["years"])
    lines = ["| 年 | 取引回数 | 勝率 | PF（pips） | 損益率 | 区分 |", "|---|---|---|---|---|---|"]
    for r in t.itertuples():
        kind = "ウォークフォワードで適用した年" if r.year in wf else "学習だけ"
        lines.append(f"| {r.year} | {r.n} | {r.wins / r.n:.1%} | {_pf(r.pf)} | {r.ret:+.1%} | {kind} |")
    return "\n".join(lines)


def to_markdown(res: dict[str, Any], cfg: dict[str, Any], reference: dict[str, Any]) -> str:
    end = res["end"]
    risk = cfg["risk"]["risk_per_trade"]
    parts = [
        f"データは {end:%Y-%m-%d %H:%M} UTC まで。基本の設定は {UNIVERSES[MAIN[0]]}・{_set_label(res['base'])}・{SPREADS[MAIN[1]]}・1取引のリスク {risk:.1%}。"
        f"学習は {cfg['periods']['train'][0][:4]}〜{cfg['periods']['train'][1][:4]}年、検証は {cfg['periods']['test'][0][:4]}年以降。",
        "### 1. 合格基準の7項目（基本の設定）\n" + md_acceptance(res),
        "### 2. 統合候補タブ（I-01の行）に入れる値（今のデータでの値）\n" + md_sheet(res, reference),
        "### 3. 年別（基本の設定）\n" + md_years(res),
        "### 4. ルール別（基本の設定で口座として取った取引）\n" + md_rules(res, cfg),
        "### 5. S12の有無と、比較用の条件（3pips）\n" + md_compare(res),
    ]
    return "\n\n".join(parts)


def main() -> None:
    cfg = load_config()
    path = ROOT / "docs" / DOC
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(TABLE_BEGIN, 1)
    tail = rest.split(TABLE_END, 1)[1]
    md = to_markdown(wf_report.build(cfg), cfg, load_config("reference_i01"))
    path.write_text(f"{head}{TABLE_BEGIN}\n{md}\n{TABLE_END}{tail}", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
