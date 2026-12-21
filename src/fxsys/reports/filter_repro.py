"""フィルターありの既存PFの再現（T6）。7組の合計を条件の組ごとに動かし、比較先と並べる。

使い方: python -m fxsys.reports.filter_repro   （docs/reproduction_T6.md の表を作り直す）
比較先は config/reference_i01.yaml の filters。条件は既存PFが出されたときと同じにする:
元の検証のコスト、近似の指標停止、経済カレンダーの停止なし、止め方は shadow（後付けの除外）。
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.config import ROOT, load_config
from fxsys.reports.reproduce import PERIOD_LABEL, TABLE_BEGIN, TABLE_END, run_all, split_period, summarize, with_overrides
from fxsys.strategies.runner import skipped

DOC = "reproduction_T6.md"


def compare_filters(trades: pd.DataFrame, cfg: dict[str, Any], reference: dict[str, Any]) -> pd.DataFrame:
    """条件の組×期間ごとに、比較先と今回の値、PFの差（今回÷比較先−1）、許容内かどうかを並べる。

    trades はフィルターなしの取引一覧（env_ の列つき）。条件に当たる取引を除いて集計する。
    """
    tol = cfg["acceptance"]["reproduce_tolerance"]
    rows = []
    for name, ref in reference["filters"].items():
        kept = trades[~skipped(trades, ref["conditions"])]
        for period, part in split_period(kept, cfg).items():
            got = summarize(part)
            diff = got["pf"] / ref[period]["pf"] - 1
            rows.append(
                {
                    "filter": name,
                    "label": ref["label"],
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


def _num(v: Any) -> str:
    return "—" if v is None or pd.isna(v) else str(int(v))


def to_markdown(table: pd.DataFrame) -> str:
    lines = [
        "| 条件 | 期間 | 取引回数（既存→今回） | 勝ち数（既存→今回） | PF（既存→今回） | PFの差 | 10%以内 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table.itertuples():
        lines.append(
            f"| {r.label} | {PERIOD_LABEL[r.period]} | {_num(r.ref_n)} → {r.n} | {_num(r.ref_wins)} → {r.wins} "
            f"| {r.ref_pf:.2f} → {r.pf:.2f} | {r.pf_diff:+.1%} | {'○' if r.ok else '×'} |"
        )
    return "\n".join(lines)


def filter_table(cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    cfg = load_config() if cfg is None else cfg
    used = with_overrides(cfg)
    return compare_filters(run_all(used), used, load_config("reference_i01"))


def main() -> None:
    path = ROOT / "docs" / DOC
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(TABLE_BEGIN, 1)
    tail = rest.split(TABLE_END, 1)[1]
    md = to_markdown(filter_table())
    path.write_text(f"{head}{TABLE_BEGIN}\n{md}\n{TABLE_END}{tail}", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
