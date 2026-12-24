"""ウォークフォワード検証と年別レポート（T7）。docs/report_T7.md の表を作り直す。

使い方: python -m fxsys.reports.wf_report
合格基準は config の acceptance（docs/spec_common.md 5章）。ここでは値を出すだけで、基準は変えない。
集計の決まりは docs/spec_walkforward.md。
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from fxsys.backtest.costs import CostModel
from fxsys.backtest.walkforward import entry_year, folds, profit_factor, walk_forward
from fxsys.config import ROOT, load_config
from fxsys.data.ingest import load_bars
from fxsys.filters.env import filter_conditions
from fxsys.reports.metrics import acceptance_rows, performance, yearly
from fxsys.reports.reproduce import PERIOD_LABEL, TABLE_BEGIN, TABLE_END, split_period
from fxsys.risk.portfolio import SKIP_REASONS, RiskLimits, exit_known_time, run_portfolio
from fxsys.strategies.runner import TF_HOURS, load_context, run_rule, skipped

DOC = "report_T7.md"
SPREADS = {"judge": "3pips", "ref": "2pips"}
UNIVERSES = {"six": "6組（S12なし）", "seven": "7組（S12あり）"}
SKIP_LABEL = {
    "max_total": "口座全体の上限",
    "max_same_pair_dir": "同じペア・同じ方向の上限",
    "daily_stop": "日次の停止",
    "monthly_stop": "月次の停止",
    "dd_halt": "最大DDの全停止",
}
WF_RULE = "wf_rule"
PERIODS_ALL = {**PERIOD_LABEL, "full": "全期間"}


def universe_rules(cfg: dict[str, Any], universe: str) -> list[str]:
    """six は本番の6組（compare_only を除く）、seven は比較用のS12を足した7組。"""
    if universe == "seven":
        return list(cfg["rules"])
    if universe == "six":
        return [r for r, p in cfg["rules"].items() if not p.get("compare_only", False)]
    raise ValueError(f"universe が不明 {universe!r}")


def all_trades(cfg: dict[str, Any], spread: str, ctx: dict[str, Any] | None = None) -> pd.DataFrame:
    """全ルールのフィルターなしの取引一覧（指標停止は設定どおり、env_ の列つき）。"""
    ctx = load_context(cfg) if ctx is None else ctx
    cost = CostModel.from_config(cfg["cost"], spread)
    return pd.concat([run_rule(r, cfg, cost, ctx, filter_set=None) for r in cfg["rules"]], ignore_index=True)


def data_end(cfg: dict[str, Any]) -> pd.Timestamp:
    return max(load_bars(s, "H1")["time"].max() for s in cfg["symbols"])


MODES = {   # 口座のリスク管理のかけ方 → run_portfolio の (enforce, halt)
    "main": (True, False),   # 上限と日次・月次の停止をかける。最大DDの全停止は届いた日を記録し、止めずに続ける
    "full": (True, True),    # 最大DDに届いたら、以後の新規をすべて止める
    "off": (False, False),   # 上限・停止なし
}
MODE_LABEL = {"off": "上限・停止なし", "main": "上限＋日次・月次の停止", "full": "最大DDの全停止も込み"}


def evaluate(trades: pd.DataFrame, cfg: dict[str, Any], start: pd.Timestamp, end: pd.Timestamp, mode: str = "main") -> dict[str, Any]:
    """取引一覧を口座のリスク管理に通し、成績・年別・見送りの内訳を返す。残高1から始める。"""
    enforce, halt = MODES[mode]
    # 口座の計算には「決済が分かった時刻」を渡す（backtest.portfolio_exit_known。docs/spec_walkforward.md）
    tf_hours = trades["rule"].map(lambda r: TF_HOURS[cfg["rules"][r]["tf"]])
    known = trades.assign(exit_time_fill=trades["exit_time"],
                          exit_time=exit_known_time(trades, tf_hours, cfg["backtest"]["portfolio_exit_known"]))
    port = run_portfolio(known, RiskLimits.from_config(cfg), enforce=enforce, halt=halt)
    perf = performance(port, start.tz_localize(None).normalize(), end.tz_localize(None).normalize(), cfg["report"]["trading_days_per_year"])
    port["exit_time"] = port.pop("exit_time_fill")   # 表に出す決済時刻は、約定シミュレータの値に戻す
    skips = port.loc[~port["taken"], "skip_reason"].value_counts().to_dict()
    return {"perf": perf, "yearly": yearly(port), "skips": skips, "candidates": len(port), "halt": port.attrs["halt_time"], "port": port}


def apply_filter(trades: pd.DataFrame, cfg: dict[str, Any], filter_set: str | None) -> pd.DataFrame:
    """shadow の止め方で条件の組をかける（当たる取引を見送る）。None ならそのまま。"""
    if filter_set is None:
        return trades
    return trades[~skipped(trades, filter_conditions(filter_set, cfg))].reset_index(drop=True)


def fixed_setting(trades: pd.DataFrame, cfg: dict[str, Any], filter_set: str | None, end: pd.Timestamp, mode: str = "main") -> dict[str, Any]:
    """毎年同じ条件で止めたときの、学習・検証・全期間（学習の始めから通し）の成績。それぞれ残高1から始める。"""
    kept = apply_filter(trades, cfg, filter_set)
    parts = split_period(kept, cfg)
    train_start, train_end = (pd.Timestamp(d, tz="UTC") for d in cfg["periods"]["train"])
    test_start = pd.Timestamp(cfg["periods"]["test"][0], tz="UTC")
    out = {
        "train": evaluate(parts["train"], cfg, train_start, train_end, mode),
        "test": evaluate(parts["test"], cfg, test_start, end, mode),
        "full": evaluate(kept, cfg, train_start, end, mode),
    }
    out["yearly"] = pd.concat([out["train"]["yearly"], out["test"]["yearly"]], ignore_index=True)
    return out


def wf_years(cfg: dict[str, Any], end: pd.Timestamp) -> list[int]:
    return [y for y, _ in folds(cfg["walkforward"], end.year)]


def year_pfs(table: pd.DataFrame, years: list[int]) -> list[float]:
    pf = table.set_index("year")["pf"]
    return [float(pf.get(y, float("nan"))) for y in years]


def build(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """レポートに出す数値を全部計算する。"""
    cfg = load_config() if cfg is None else cfg
    end = data_end(cfg)
    ctx = load_context(cfg)
    years = wf_years(cfg, end)
    wf_start = pd.Timestamp(f"{years[0]}-01-01", tz="UTC")
    base = cfg["filters"]["base"]
    sets: list[str | None] = [None, *cfg["walkforward"]["fixed_sets"]]
    out: dict[str, Any] = {"end": end, "years": years, "base": base, "sets": sets, "fixed": {}, "wf": {}, "accept": {}, "raw": {}}
    for spread in SPREADS:
        trades = all_trades(cfg, spread, ctx)
        for uni in UNIVERSES:
            t = trades[trades["rule"].isin(universe_rules(cfg, uni))].reset_index(drop=True)
            key = (uni, spread)
            out["raw"][key] = t
            for fs in sets:
                out["fixed"][(*key, fs)] = fixed_setting(t, cfg, fs, end)
            for mode in ("off", "full"):
                out["fixed"][(*key, base, mode)] = fixed_setting(t, cfg, base, end, mode)
            # ウォークフォワード: 適用した年だけをつなげて、残高1から通しで動かす
            picked, choices = walk_forward(t, cfg["walkforward"], end.year)
            runs = {WF_RULE: evaluate(picked, cfg, wf_start, end)}
            for fs in sets:
                kept = apply_filter(t, cfg, fs)
                runs[fs] = evaluate(kept[entry_year(kept).isin(years)], cfg, wf_start, end)
            out["wf"][key] = {"runs": runs, "choices": choices}
            b = out["fixed"][(*key, base)]
            out["accept"][key] = acceptance_rows(
                b["train"]["perf"], b["test"]["perf"], b["full"]["perf"], year_pfs(runs[base]["yearly"], years), cfg["acceptance"]
            )
    out["trials"] = {
        "wf_decisions": len(years) * len(cfg["walkforward"]["relative_pf_rule"]["candidates"]),
        "fixed_sets": len(sets),
        "universes": len(UNIVERSES),
        "spreads": len(SPREADS),
    }
    return out


# ---- 表（Markdown） ----
def _pf(v: float) -> str:
    return "—" if pd.isna(v) else f"{v:.2f}"


def _day(t: Any) -> str:
    return "—" if pd.isna(t) else f"{t:%Y-%m-%d}"


def _mark(ok: bool | None) -> str:
    return "保留" if ok is None else ("○" if ok else "×")


def _set_label(fs: str | None) -> str:
    return {None: "フィルターなし", "no_session_3": "時間帯なし3条件", "robust4_plus_early": "堅牢4＋序盤除外", "robust4": "堅牢4条件", WF_RULE: "WF: 相対PF規則"}.get(fs, str(fs))


def md_acceptance(res: dict[str, Any]) -> str:
    keys = [(u, s) for u in UNIVERSES for s in SPREADS]
    head = "| 項目 | 基準 | " + " | ".join(f"{UNIVERSES[u]} {SPREADS[s]}" for u, s in keys) + " |"
    lines = [head, "|---|---|" + "---|" * len(keys)]
    for i, row in enumerate(res["accept"][keys[0]]):
        cells = []
        for k in keys:
            r = res["accept"][k][i]
            cells.append(f"{format(r['value'], r['fmt'])} {_mark(r['ok'])}")
        lines.append(f"| {row['item']} | {row['rule']} | " + " | ".join(cells) + " |")
    passed = []
    for k in keys:
        rows = [r for r in res["accept"][k] if not r.get("reference")]
        n_ok = sum(1 for r in rows if r["ok"] is True)
        passed.append(f"{n_ok}/{len(rows)}")
    lines.append("| 満たした項目（参考の行を除く） | | " + " | ".join(passed) + " |")
    return "\n".join(lines)


def md_periods(res: dict[str, Any]) -> str:
    lines = [
        "| 組 | コスト | 条件 | 期間 | 取引回数 | 勝率 | PF（pips） | PF（金額） | 損益率 | 最大DD | Sharpe | 最大DDが15%に届いた日 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for u in UNIVERSES:
        for s in SPREADS:
            for fs in res["sets"]:
                for period in ("train", "test", "full"):
                    e = res["fixed"][(u, s, fs)][period]
                    p = e["perf"]
                    lines.append(
                        f"| {UNIVERSES[u]} | {SPREADS[s]} | {_set_label(fs)} | {PERIODS_ALL[period]} | {p['n']} | {p['win_rate']:.1%} "
                        f"| {_pf(p['pf'])} | {_pf(p['pf_money'])} | {p['total_return']:+.1%} | {p['max_dd']:.1%} | {_pf(p['sharpe'])} | {_day(e['halt'])} |"
                    )
    return "\n".join(lines)


def md_yearly(res: dict[str, Any], uni: str, spread: str) -> str:
    sets = res["sets"]
    lines = ["| 年 | " + " | ".join(_set_label(fs) for fs in sets) + " |", "|---|" + "---|" * len(sets)]
    tables = [res["fixed"][(uni, spread, fs)]["yearly"].set_index("year") for fs in sets]
    for y in sorted(set().union(*(t.index for t in tables))):
        cells = []
        for t in tables:
            cells.append(f"{_pf(t.loc[y, 'pf'])}（{int(t.loc[y, 'n'])}・{t.loc[y, 'ret']:+.1%}）" if y in t.index else "—（0）")
        lines.append(f"| {y} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_wf(res: dict[str, Any], uni: str, spread: str) -> str:
    wf = res["wf"][(uni, spread)]
    order = [None, *[fs for fs in res["sets"] if fs is not None], WF_RULE]
    lines = ["| 年 | " + " | ".join(f"{_set_label(k)}" for k in order) + " | WFが除外した条件 |", "|---|" + "---|" * (len(order) + 1)]
    ch = wf["choices"]
    for y in res["years"]:
        cells = []
        for k in order:
            t = wf["runs"][k]["yearly"].set_index("year")
            cells.append(f"{_pf(t.loc[y, 'pf'])}（{int(t.loc[y, 'n'])}）" if y in t.index else "—（0）")
        ex = ch[(ch["year"] == y) & ch["excluded"]]["condition"].tolist()
        lines.append(f"| {y} | " + " | ".join(cells) + f" | {'、'.join(ex) if ex else 'なし'} |")
    for label, fn in (
        ("通し PF（回数）", lambda p: f"{_pf(p['pf'])}（{p['n']}）"),
        ("通し PF（金額）", lambda p: _pf(p["pf_money"])),
        ("勝率", lambda p: f"{p['win_rate']:.1%}"),
        ("PF1超の年", lambda p: ""),
        ("最大DD", lambda p: f"{p['max_dd']:.1%}"),
        ("Sharpe", lambda p: _pf(p["sharpe"])),
        ("最大DDが15%に届いた日", lambda p: ""),
    ):
        cells = []
        for k in order:
            run = wf["runs"][k]
            if label == "PF1超の年":
                pfs = year_pfs(run["yearly"], res["years"])
                cells.append(f"{sum(pf > 1 for pf in pfs)}/{len(pfs)}")
            elif label == "最大DDが15%に届いた日":
                cells.append(_day(run["halt"]))
            else:
                cells.append(fn(run["perf"]))
        lines.append(f"| {label} | " + " | ".join(cells) + " | |")
    return "\n".join(lines)


def md_limits(res: dict[str, Any]) -> str:
    base = res["base"]
    modes = ("off", "main", "full")
    lines = [
        "| 組 | コスト | 期間 | 候補の取引 | " + " | ".join(SKIP_LABEL[r] for r in SKIP_REASONS if r != "dd_halt")
        + " | " + " | ".join(f"{MODE_LABEL[m]} PF（回数）・最大DD" for m in modes) + " | 15%に届いた日 |",
        "|---|---|---|---|" + "---|" * (len(SKIP_REASONS) - 1 + len(modes)) + "---|",
    ]
    for u in UNIVERSES:
        for s in SPREADS:
            for period in ("train", "test", "full"):
                runs = {"main": res["fixed"][(u, s, base)][period], **{m: res["fixed"][(u, s, base, m)][period] for m in ("off", "full")}}
                skips = " | ".join(str(runs["main"]["skips"].get(r, 0)) for r in SKIP_REASONS if r != "dd_halt")
                cells = " | ".join(f"{_pf(runs[m]['perf']['pf'])}（{runs[m]['perf']['n']}）・{runs[m]['perf']['max_dd']:.1%}" for m in modes)
                lines.append(
                    f"| {UNIVERSES[u]} | {SPREADS[s]} | {PERIODS_ALL[period]} | {runs['main']['candidates']} | {skips} | {cells} | {_day(runs['main']['halt'])} |"
                )
    return "\n".join(lines)


def md_loss_years(res: dict[str, Any], cfg: dict[str, Any], uni: str, spread: str) -> str:
    """負け年に、各条件に当たった取引と当たらなかった取引の成績（フィルターなしの取引、上限・停止なし）。"""
    t = res["raw"][(uni, spread)]
    years = entry_year(t)
    conds = cfg["walkforward"]["relative_pf_rule"]["candidates"]
    lines = ["| 年 | 年全体 PF（回数） | " + " | ".join(f"{c} 当たる→外す" for c in conds) + " |", "|---|---|" + "---|" * len(conds)]
    for y in sorted(years.unique()):
        g = t[years == y]
        cells = []
        for c in conds:
            hit = g[f"env_{c}"].astype(bool)
            cells.append(f"{_pf(profit_factor(g.loc[hit, 'pnl_pips']))}（{int(hit.sum())}）→ {_pf(profit_factor(g.loc[~hit, 'pnl_pips']))}")
        mark = "**" if y in cfg["report"]["loss_years"] else ""
        lines.append(f"| {mark}{y}{mark} | {_pf(profit_factor(g['pnl_pips']))}（{len(g)}） | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_choices(res: dict[str, Any], uni: str, spread: str) -> str:
    ch = res["wf"][(uni, spread)]["choices"]
    lines = ["| 適用する年 | 条件 | 学習窓で当たる取引 | そのPF | 窓全体のPF | 年の全体PFを下回った年 | 除外 |", "|---|---|---|---|---|---|---|"]
    for r in ch.itertuples():
        lines.append(f"| {r.year} | {r.condition} | {r.n} | {_pf(r.pf)} | {_pf(r.base_pf)} | {r.worse_years} | {'する' if r.excluded else 'しない'} |")
    return "\n".join(lines)


def to_markdown(res: dict[str, Any], cfg: dict[str, Any]) -> str:
    end = res["end"]
    tr = res["trials"]
    parts = [
        f"データは {end:%Y-%m-%d %H:%M} UTC まで。検証期間は {cfg['periods']['test'][0]} 以降、ウォークフォワードで適用した年は {res['years'][0]}〜{res['years'][-1]}年。",
        "### 1. 合格基準の7項目（基本の設定: 時間帯なし3条件。上限と日次・月次の停止込み）\n" + md_acceptance(res),
        "### 2. 学習・検証・全期間の成績（上限と日次・月次の停止込み。最大DDの全停止は届いた日を記録）\n" + md_periods(res),
        "### 3. 年別（6組・3pips。PF（回数・損益率））\n" + md_yearly(res, "six", "judge"),
        "### 4. 年別（7組・3pips）\n" + md_yearly(res, "seven", "judge"),
        "### 5. ウォークフォワード（6組・3pips。各年のPF（回数））\n" + md_wf(res, "six", "judge"),
        "### 6. ウォークフォワード（7組・3pips）\n" + md_wf(res, "seven", "judge"),
        "### 7. ウォークフォワード（6組・2pips）\n" + md_wf(res, "six", "ref"),
        "### 8. 上限と停止の効き方（時間帯なし3条件。見送りの数は「上限＋日次・月次の停止」のとき）\n" + md_limits(res),
        "### 9. 年ごとの、条件に当たる取引のPF（6組・3pips、フィルターなしの取引。太字は負け年）\n" + md_loss_years(res, cfg, "six", "judge"),
        "### 10. 相対PF規則の判定（6組・3pips）\n" + md_choices(res, "six", "judge"),
        "### 11. 試した組み合わせの数\n"
        f"- 相対PF規則の判定: 適用する年 {len(res['years'])} × 候補の条件 {len(cfg['walkforward']['relative_pf_rule']['candidates'])} = {tr['wf_decisions']} 回（組・コストごと）\n"
        f"- 毎年同じ条件: {tr['fixed_sets']} 通り（フィルターなし・基本・比較用）× 組 {tr['universes']} × コスト {tr['spreads']}\n"
        "- ルールのパラメータ: 1通り（config の値のまま。T7では動かしていない）",
    ]
    return "\n\n".join(parts)


def main() -> None:
    cfg = load_config()
    path = ROOT / "docs" / DOC
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(TABLE_BEGIN, 1)
    tail = rest.split(TABLE_END, 1)[1]
    md = to_markdown(build(cfg), cfg)
    path.write_text(f"{head}{TABLE_BEGIN}\n{md}\n{TABLE_END}{tail}", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
