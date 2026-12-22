"""成績の指標と合格基準の表（T7）。定義は docs/spec_walkforward.md、基準は config の acceptance（変えない）。"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fxsys.backtest.walkforward import profit_factor
from fxsys.risk.portfolio import START_BALANCE


def performance(port: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, days_per_year: int) -> dict[str, float]:
    """口座として取った取引（run_portfolio の出力）の成績。

    n・wins・win_rate・pf は pips の損益（コスト込み）で数える。損益0は負け。
    pf_money は金額の損益（リスク額 × r_multiple）で数えたPF。損切り幅の広いルールも狭いルールも
    同じリスクになるので、pips のPFとは値が変わる。
    max_dd は決済ごとの残高の、それまでの最高値からの下落率の最大。total_return は期間の損益率。
    sharpe は取引日ごとの損益率（決済した日に計上、取引のない平日は0）の平均÷標準偏差×√(年の日数)。
    start・end は期間の最初と最後の日（平日を数えるのに使う）。
    """
    t = port[port["taken"]].sort_values("exit_time", kind="stable")
    pnl = t["pnl_pips"]
    n = int(len(t))
    wins = int((pnl > 0).sum())
    balance = START_BALANCE + t["pnl_money"].cumsum().to_numpy()
    curve = np.concatenate([[START_BALANCE], balance])
    max_dd = float((1 - curve / np.maximum.accumulate(curve)).max())
    by_day = t.groupby("risk_day")["pnl_money"].sum()
    days = pd.bdate_range(start, end).union(pd.DatetimeIndex(by_day.index))
    daily = by_day.reindex(days, fill_value=0.0)
    day_start = START_BALANCE + daily.cumsum().shift(1, fill_value=0.0)
    ret = daily / day_start
    sd = float(ret.std(ddof=1)) if len(ret) > 1 else 0.0
    return {
        "n": n,
        "wins": wins,
        "win_rate": wins / n if n else float("nan"),
        "pf": profit_factor(pnl),
        "pf_money": profit_factor(t["pnl_money"]),
        "max_dd": max_dd,
        "total_return": float(curve[-1] / START_BALANCE - 1),
        "sharpe": float(ret.mean() / sd * np.sqrt(days_per_year)) if sd > 0 else float("nan"),
    }


def yearly(port: pd.DataFrame) -> pd.DataFrame:
    """エントリーの年ごとの 取引回数・勝ち数・PF（pips）・損益率の合計（各取引の損益÷エントリー時の残高）。"""
    t = port[port["taken"]]
    rows = []
    for year, g in t.groupby(t["entry_time"].dt.year):
        rows.append(
            {
                "year": int(year),
                "n": len(g),
                "wins": int((g["pnl_pips"] > 0).sum()),
                "pf": profit_factor(g["pnl_pips"]),
                "ret": float((g["pnl_money"] / g["balance_at_entry"]).sum()),
            }
        )
    return pd.DataFrame(rows, columns=["year", "n", "wins", "pf", "ret"])


def acceptance_rows(
    train: dict[str, float], test: dict[str, float], full: dict[str, float], wf_year_pf: list[float], acc: dict[str, Any]
) -> list[dict[str, Any]]:
    """合格基準7項目（docs/spec_common.md 5章）の 値・基準・判定。

    wf_year_pf はウォークフォワードで適用した各年のPF（取引のない年は NaN で、PF1超に数えない）。
    ok は True・False。検証の取引回数が基準未満なら、その行の ok は None（判定保留）。
    最大ドローダウンは全期間（学習の始めから通しで動かした full）の値で判定する（2026-12-22 ユーザー決定）。
    検証期間だけの値と、金額で数えたPFは、参考の行（reference=True）として最後に付ける。
    """
    ratio_years = float(np.mean([pf > 1 for pf in wf_year_pf])) if wf_year_pf else float("nan")
    pf_ratio = test["pf"] / train["pf"]
    enough = test["n"] >= acc["test_trades_min"]
    return [
        {"item": "検証期間のPF", "value": test["pf"], "rule": f"{acc['test_pf_min']:.2f}以上", "ok": bool(test["pf"] >= acc["test_pf_min"]), "fmt": ".2f"},
        {"item": "検証期間の勝率", "value": test["win_rate"], "rule": f"{acc['test_winrate_min']:.0%}以上", "ok": bool(test["win_rate"] >= acc["test_winrate_min"]), "fmt": ".1%"},
        {"item": "検証期間の取引回数", "value": test["n"], "rule": f"{acc['test_trades_min']}回以上", "ok": True if enough else None, "fmt": "d"},
        {"item": "最大ドローダウン（全期間）", "value": full["max_dd"], "rule": f"{acc['max_drawdown_max']:.0%}以内", "ok": bool(full["max_dd"] <= acc["max_drawdown_max"]), "fmt": ".1%"},
        {"item": "WFでPF1超の年の割合", "value": ratio_years, "rule": f"{acc['wf_profitable_year_ratio_min']:.0%}以上", "ok": bool(ratio_years >= acc["wf_profitable_year_ratio_min"]), "fmt": ".0%"},
        {"item": "検証PF÷学習PF", "value": pf_ratio, "rule": f"{acc['test_over_train_pf_min']:.1f}以上", "ok": bool(pf_ratio >= acc["test_over_train_pf_min"]), "fmt": ".2f"},
        {"item": "ネットSharpe（年率、検証期間）", "value": test["sharpe"], "rule": f"{acc['net_sharpe_min']:.1f}以上", "ok": bool(test["sharpe"] >= acc["net_sharpe_min"]), "fmt": ".2f"},
        {"item": "（参考）検証期間のPF（金額で数えたとき）", "value": test["pf_money"], "rule": f"{acc['test_pf_min']:.2f}以上", "ok": bool(test["pf_money"] >= acc["test_pf_min"]), "fmt": ".2f", "reference": True},
        {"item": "（参考）最大ドローダウン（検証期間だけ）", "value": test["max_dd"], "rule": f"{acc['max_drawdown_max']:.0%}以内", "ok": bool(test["max_dd"] <= acc["max_drawdown_max"]), "fmt": ".1%", "reference": True},
    ]
