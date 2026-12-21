"""既存の検証PFの再現（T5）。各ルールをフィルターなしで動かし、比較先と並べる。

使い方: python -m fxsys.reports.reproduce   （docs/reproduction_T5.md の表を作り直す）
比較先は config/reference_i01.yaml。コストは元の検証と同じ値（config の reproduce.cost_pips）。
"""
from __future__ import annotations

import copy
from typing import Any

import pandas as pd

from fxsys.backtest.costs import CostModel
from fxsys.config import ROOT, load_config
from fxsys.strategies.runner import load_context, run_rule

PERIODS = ("train", "test")
PERIOD_LABEL = {"train": "学習", "test": "検証"}
TABLE_BEGIN = "<!-- table:begin -->"
TABLE_END = "<!-- table:end -->"


def split_period(trades: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """エントリー時刻で学習・検証に分ける（元の検証と同じ分け方）。"""
    test_start = pd.Timestamp(cfg["periods"]["test"][0], tz="UTC")
    is_test = trades["entry_time"] >= test_start
    return {"train": trades[~is_test], "test": trades[is_test]}


def summarize(trades: pd.DataFrame) -> dict[str, float]:
    """取引回数・勝ち数・総利益・総損失・PF。損益0は負けに数える（元の検証と同じ）。"""
    pnl = trades["pnl_pips"]
    gp = float(pnl[pnl > 0].sum())
    gl = float(-pnl[pnl <= 0].sum())
    return {"n": int(len(pnl)), "wins": int((pnl > 0).sum()), "gp": gp, "gl": gl, "pf": gp / gl if gl > 0 else float("nan")}


def with_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """既存PFが出されたときの条件にした設定。

    reproduce.param_overrides を rules に重ね、経済カレンダーの停止（既存PFには入っていない）を外す。
    """
    out = copy.deepcopy(cfg)
    out["filters"]["news_calendar"] = cfg["reproduce"]["news_calendar"]
    for rule_id, params in cfg["reproduce"].get("param_overrides", {}).items():
        out["rules"][rule_id].update(params)
    return out


def run_all(cfg: dict[str, Any], processed_dir: str | None = None) -> pd.DataFrame:
    """全ルールの取引一覧（フィルターなし、元の検証のコスト）。"""
    ctx = load_context(cfg, processed_dir)
    parts = []
    for rule_id, params in cfg["rules"].items():
        cost = CostModel(spread_pips=float(cfg["reproduce"]["cost_pips"][params["pair"]]))
        parts.append(run_rule(rule_id, cfg, cost, ctx, processed_dir, filter_set=None))
    return pd.concat(parts, ignore_index=True)


def compare(trades: pd.DataFrame, cfg: dict[str, Any], reference: dict[str, Any]) -> pd.DataFrame:
    """ルール×期間ごとに、比較先と今回の値、PFの差（今回÷比較先−1）、許容内かどうかを並べる。"""
    tol = cfg["acceptance"]["reproduce_tolerance"]
    rows = []
    groups = [(rule_id, trades[trades["rule"] == rule_id]) for rule_id in cfg["rules"]]
    groups.append(("total_7", trades))
    for name, t in groups:
        ref = reference["rules"][name] if name != "total_7" else reference["total_7"]
        for period, part in split_period(t, cfg).items():
            got = summarize(part)
            diff = got["pf"] / ref[period]["pf"] - 1
            rows.append(
                {
                    "rule": name,
                    "period": period,
                    "ref_n": ref[period]["n"],
                    "n": got["n"],
                    "ref_wins": ref[period]["wins"],
                    "wins": got["wins"],
                    "ref_pf": ref[period]["pf"],
                    "pf": got["pf"],
                    "pf_diff": diff,
                    "ok": abs(diff) <= tol,
                }
            )
    return pd.DataFrame(rows)


def to_markdown(table: pd.DataFrame) -> str:
    lines = [
        "| ルール | 期間 | 取引回数（既存→今回） | 勝ち数（既存→今回） | PF（既存→今回） | PFの差 | 10%以内 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        name = "7組の合計" if r.rule == "total_7" else r.rule
        lines.append(
            f"| {name} | {PERIOD_LABEL[r.period]} | {r.ref_n} → {r.n} | {r.ref_wins} → {r.wins} "
            f"| {r.ref_pf:.2f} → {r.pf:.2f} | {r.pf_diff:+.1%} | {'○' if r.ok else '×'} |"
        )
    return "\n".join(lines)


def reproduction_table(cfg: dict[str, Any] | None = None, overrides: bool = True) -> pd.DataFrame:
    cfg = load_config() if cfg is None else cfg
    reference = load_config("reference_i01")
    used = with_overrides(cfg) if overrides else cfg
    return compare(run_all(used), used, reference)


def main() -> None:
    path = ROOT / "docs" / "reproduction_T5.md"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(TABLE_BEGIN, 1)
    tail = rest.split(TABLE_END, 1)[1]
    md = to_markdown(reproduction_table())
    path.write_text(f"{head}{TABLE_BEGIN}\n{md}\n{TABLE_END}{tail}", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
