"""ウォークフォワード（T7）。決まりは docs/spec_walkforward.md と docs/spec_common.md 6章。

学習窓（3年）で除外する条件を決め、翌1年に適用する。1年ずつずらして繰り返す。
除外の決め方は、元の検証（round3_wf.py）の「相対PF規則」。規則は結果を見る前に固定されたもの:
学習窓で、その条件に当たる取引が min_trades 回以上あり、そのPFが窓全体のPFの pf_ratio 倍未満で、
かつ窓の年のうち min_worse_years 年以上で「その年の全体PF」を下回るとき、その条件に当たる取引を翌年は見送る。
年はエントリー時刻（UTC）の年。適用する年のデータは、条件を決めるのに使わない。
"""
from __future__ import annotations

from typing import Any

import pandas as pd


def profit_factor(pnl: pd.Series) -> float:
    """総利益÷総損失。損益0は負けに数える（元の検証と同じ）。損失が無ければ NaN。"""
    gp = float(pnl[pnl > 0].sum())
    gl = float(-pnl[pnl <= 0].sum())
    return gp / gl if gl > 0 else float("nan")


def entry_year(trades: pd.DataFrame) -> pd.Series:
    return trades["entry_time"].dt.year


def folds(wf_cfg: dict[str, Any], last_year: int) -> list[tuple[int, list[int]]]:
    """（適用する年, 学習窓の年の一覧）を古い順に返す。"""
    n = int(wf_cfg["train_years"])
    return [(y, list(range(y - n, y))) for y in range(int(wf_cfg["first_test_year"]), last_year + 1)]


def relative_pf_exclusions(train: pd.DataFrame, rule: dict[str, Any]) -> pd.DataFrame:
    """学習窓の取引（env_ の列つき、フィルターなし）から、候補の条件ごとに除外するかどうかを決める。

    列: condition、n（当たる取引の数）、pf、base_pf（窓全体）、worse_years（年の全体PFを下回った年の数）、excluded。
    """
    years = entry_year(train)
    base = profit_factor(train["pnl_pips"])
    year_pf = {y: profit_factor(g["pnl_pips"]) for y, g in train.groupby(years)}
    rows = []
    for cond in rule["candidates"]:
        hit = train[train[f"env_{cond}"].astype(bool)]
        pf = profit_factor(hit["pnl_pips"])
        worse = sum(1 for y, g in hit.groupby(entry_year(hit)) if profit_factor(g["pnl_pips"]) < year_pf[y])
        excluded = bool(len(hit) >= rule["min_trades"] and pf < rule["pf_ratio"] * base and worse >= rule["min_worse_years"])
        rows.append({"condition": cond, "n": len(hit), "pf": pf, "base_pf": base, "worse_years": worse, "excluded": excluded})
    return pd.DataFrame(rows)


def walk_forward(trades: pd.DataFrame, wf_cfg: dict[str, Any], last_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """相対PF規則のウォークフォワード。

    trades はフィルターなしの取引一覧（env_ の列つき）。返り値は
    （適用した年だけをつなげた取引一覧, 年×条件の判定の表）。判定の表には year 列（適用する年）が付く。
    """
    years = entry_year(trades)
    kept, choices = [], []
    for test_year, train_years in folds(wf_cfg, last_year):
        table = relative_pf_exclusions(trades[years.isin(train_years)], wf_cfg["relative_pf_rule"])
        table.insert(0, "year", test_year)
        choices.append(table)
        test = trades[years == test_year]
        drop = pd.Series(False, index=test.index)
        for cond in table.loc[table["excluded"], "condition"]:
            drop |= test[f"env_{cond}"].astype(bool)
        kept.append(test[~drop])
    return pd.concat(kept, ignore_index=True), pd.concat(choices, ignore_index=True)
