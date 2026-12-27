"""運用中の監視（T17）: SPRT、週次のまとめ、3か月の中間判定の表。決まりは docs/spec_monitor.md。

どれも「知らせるだけ」で、発注や停止の動きは変えない（SPRT で「悪くなった」と出ても、自動では止めない。
止めるかどうかはユーザーが決める）。

- 比べる相手（基準）: 台帳のうち、検証期間（2024年〜）に入り、監視の開始日より前に終わった口座の取引
- 運用中の取引: 監視の開始日以降に入って、終わった口座の取引（台帳。空運転では仮想の取引）
- 週次のまとめ: 月〜金の日次のまとめ（logs/live/daily/）を足し合わせる。金曜の日次のまとめのあとに作る

    python -m fxsys.execution.monitor            今の監視の表（SPRT と中間判定）を表示する
    python -m fxsys.execution.monitor --week 2027-01-08   その金曜で終わる週のまとめも表示する
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from fxsys.config import ROOT, load_config
from fxsys.data.calendar import load_calendar, load_live_calendar
from fxsys.execution.daily import daily_path
from fxsys.execution.history import load_history
from fxsys.execution.ledger import STATUS_CLOSED, build_ledger
from fxsys.execution.notify import MODE_TEXT, Message
from fxsys.execution.orders import fills_summary
from fxsys.execution.settings import LiveSettings, env_value
from fxsys.risk.sprt import (
    AS_EXPECTED,
    CONTINUE,
    DEGRADED,
    SprtResult,
    expected_trades_bernoulli,
    expected_trades_normal,
    sprt_bernoulli,
    sprt_normal,
)

EV_WEEKLY = "weekly_summary"
WEEKLY_DIR = "weekly"
DECISION_TEXT = {CONTINUE: "まだ決まらない", DEGRADED: "**悪くなったと判定**", AS_EXPECTED: "期待どおりと判定"}
HOLD, PASS, FAIL = "保留", "満たす", "**満たさない**"


class MonitorError(ValueError):
    """監視の前提が崩れている（基準にする取引が無い など）。"""


def profit_factor(pips: pd.Series) -> float:
    gain, loss = float(pips[pips > 0].sum()), float(-pips[pips < 0].sum())
    return float("nan") if loss == 0 else gain / loss


def stats(trades: pd.DataFrame) -> dict[str, Any]:
    """取引のまとめ（回数、勝率、PF、1取引あたりの平均R とばらつき）。"""
    n = int(len(trades))
    if n == 0:
        return {"n": 0, "win_rate": None, "pf": None, "pips": 0.0, "mean_r": None, "sd_r": None, "payoff": None}
    r, p = trades["r_multiple"].astype(float), trades["pnl_pips"].astype(float)
    wins, losses = r[p > 0], r[p <= 0]
    pf = profit_factor(p)
    return {
        "n": n, "win_rate": float((p > 0).mean()), "pf": None if math.isnan(pf) else pf, "pips": float(p.sum()),
        "mean_r": float(r.mean()), "sd_r": float(r.std(ddof=1)) if n > 1 else None,
        "payoff": None if len(wins) == 0 or len(losses) == 0 or losses.mean() == 0 else float(wins.mean() / -losses.mean()),
    }


def split_trades(ledger: pd.DataFrame, cfg: Mapping[str, Any], start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """（基準の取引、運用中の取引）。どちらも口座で取る取引のうち、終わったもの。決済が分かった順に並べる。"""
    t = ledger[ledger["taken"] & (ledger["status"] == STATUS_CLOSED)].sort_values(["exit_time", "rule"], kind="stable")
    test_start = pd.Timestamp(cfg["periods"]["test"][0], tz="UTC")
    base = t[(t["entry_time"] >= test_start) & (t["exit_time"] < start)]
    forward = t[t["entry_time"] >= start]
    return base.reset_index(drop=True), forward.reset_index(drop=True)


def _sprt_record(res: SprtResult, **params: Any) -> dict[str, Any]:
    return {"decision": res.decision, "n": res.n, "decided_at": res.decided_at, "llr": round(res.llr, 4),
            "upper": round(res.upper, 4), "lower": round(res.lower, 4), **params}


def monitor_report(ledger: pd.DataFrame, cfg: Mapping[str, Any], settings: LiveSettings, log_dir: Path,
                   now_utc: pd.Timestamp) -> dict[str, Any]:
    """今の監視の表（JSONにできる辞書）。基準、運用中の成績、SPRT、中間判定の行。"""
    mon = settings.monitor
    start = pd.Timestamp(mon["start"], tz="UTC")
    base_t, fwd_t = split_trades(ledger, cfg, start)
    base, fwd = stats(base_t), stats(fwd_t)
    if base["n"] < 2 or not base["sd_r"] or base["payoff"] is None:
        raise MonitorError("基準にする取引（検証期間の口座の取引）が足りない")
    alpha, beta = float(mon["sprt"]["alpha"]), float(mon["sprt"]["beta"])

    # 平均R: H0=基準の平均、H1=同じ大きさの負け（0 をはさんで反対側）。ばらつきは基準の値
    mu0, sigma = base["mean_r"], base["sd_r"]
    sprt: dict[str, Any] = {"alpha": alpha, "beta": beta, "action": mon["sprt"]["action"]}
    if mu0 > 0:
        mu1 = -mu0
        need = expected_trades_normal(mu0, mu1, sigma, alpha, beta)
        sprt["mean_r"] = _sprt_record(sprt_normal(list(fwd_t["r_multiple"]), mu0, mu1, sigma, alpha, beta),
                                      mu0=round(mu0, 4), mu1=round(mu1, 4), sigma=round(sigma, 4),
                                      expected_trades={"as_expected": round(need[0]), "degraded": round(need[1])})
    # 勝率: H0=基準の勝率、H1=損益がちょうど0になる勝率（基準の「勝ちの平均÷負けの平均」から）
    p0, p1 = base["win_rate"], 1 / (1 + base["payoff"])
    if 0 < p1 < p0 < 1:
        need = expected_trades_bernoulli(p0, p1, alpha, beta)
        sprt["win_rate"] = _sprt_record(sprt_bernoulli(list(fwd_t["pnl_pips"] > 0), p0, p1, alpha, beta),
                                        p0=round(p0, 4), p1=round(p1, 4),
                                        expected_trades={"as_expected": round(need[0]), "degraded": round(need[1])})

    end = pd.Timestamp(now_utc)
    fills = fills_summary(Path(log_dir), start, end + pd.Timedelta(hours=1))
    pf_min = float(mon["pf_ratio_min"]) * base["pf"]
    min_n = int(cfg["report"]["rule_min_trades"])
    decisions = [v["decision"] for k, v in sprt.items() if isinstance(v, dict)]
    interim = [
        {"item": f"PFがバックテストの{float(mon['pf_ratio_min']):.0%}以上", "need": f"{pf_min:.2f} 以上（基準のPF {base['pf']:.2f}）",
         "value": "—" if fwd["pf"] is None else f"{fwd['pf']:.2f}（{fwd['n']}回）",
         "verdict": HOLD if fwd["n"] < min_n or fwd["pf"] is None else (PASS if fwd["pf"] >= pf_min else FAIL)},
        {"item": "滑り（バックテストの始値との差）", "need": "想定内（判定のコストは "
         f"{float(cfg['cost']['spread_pips_judge']):.1f}pips）",
         "value": "発注の記録なし" if not fills or not fills["entry_diff_pips"] else
         f"平均 {fills['entry_diff_pips']['mean']:+.1f}・最大 {fills['entry_diff_pips']['max']:+.1f}pips（{fills['entry_diff_pips']['n']}回）",
         "verdict": "ユーザーが判定"},
        {"item": "照合エラー", "need": "想定内",
         "value": "発注の記録なし" if not fills else
         f"決済の失敗 {fills['close_failed']}、発注の失敗 {fills['missed'].get('order_failed', 0)}",
         "verdict": "ユーザーが判定"},
        {"item": "SPRTで停止判定が出ない", "need": "「悪くなった」の判定が無い",
         "value": "、".join(DECISION_TEXT[d].strip("*") for d in decisions) or "—",
         "verdict": FAIL if DEGRADED in decisions else (PASS if decisions else HOLD)},
    ]
    months = settings.stages
    return {
        "made_at": end.isoformat(), "mode": settings.mode, "start": start.isoformat(),
        "interim_date": (start + pd.DateOffset(months=int(months["interim_months"]))).date().isoformat(),
        "end_date": (start + pd.DateOffset(months=int(months["forward_months"]))).date().isoformat(),
        "days": max(0, int((end - start) / pd.Timedelta(days=1))),
        "baseline": base, "forward": fwd, "sprt": sprt, "fills": fills, "interim": interim,
        "min_trades": min_n,
    }


def format_monitor(rep: Mapping[str, Any]) -> str:
    """監視の表の文面（SPRT と中間判定）。"""
    b, f = rep["baseline"], rep["forward"]
    lines = [f"🧭 運用中の監視（{MODE_TEXT.get(rep['mode'], rep['mode'])}。開始 {rep['start'][:10]}、{rep['days']}日目。"
             f"中間判定 {rep['interim_date']}、終わり {rep['end_date']}）"]
    lines.append(f"　基準（検証期間のバックテスト）: {b['n']}回、勝率 {b['win_rate']:.1%}、PF {b['pf']:.2f}、平均 {b['mean_r']:+.3f}R")
    if f["n"] == 0:
        lines.append("　運用中の取引: まだ終わった取引がありません")
    else:
        pf = "—" if f["pf"] is None else f"{f['pf']:.2f}"
        lines.append(f"　運用中の取引: {f['n']}回、勝率 {f['win_rate']:.1%}、PF {pf}、{f['pips']:+.1f}pips、平均 {f['mean_r']:+.3f}R")
    for key, label in (("mean_r", "SPRT（平均R）"), ("win_rate", "SPRT（勝率）")):
        s = rep["sprt"].get(key)
        if s is None:
            continue
        when = "" if s["decided_at"] is None else f"（{s['decided_at']}回目で）"
        lines.append(f"　{label}: {DECISION_TEXT[s['decision']]}{when}。対数尤度比 {s['llr']:+.2f}"
                     f"（悪くなった ≥ {s['upper']:+.2f}、期待どおり ≤ {s['lower']:+.2f}）。判定が出るまでの目安は、"
                     f"期待どおりなら約{s['expected_trades']['as_expected']}回、悪くなったなら約{s['expected_trades']['degraded']}回")
    lines.append("　中間判定の表（docs/dev_plan.md の P2 の条件）:")
    lines += [f"　　・{r['item']}: {r['value']} → {r['verdict']}（条件: {r['need']}）" for r in rep["interim"]]
    if any(r["verdict"] == HOLD for r in rep["interim"]):
        lines.append(f"　　保留は、取引が {rep['min_trades']}回に届くまで判定しない項目です")
    return "\n".join(lines)


# --- 週次のまとめ ---
def week_days(friday: str) -> list[str]:
    """金曜の取引日 friday（YYYY-MM-DD）で終わる週の、月〜金の取引日。"""
    end = pd.Timestamp(friday)
    if end.weekday() != 4:
        raise MonitorError(f"{friday} は金曜ではない")
    return [f"{end - pd.Timedelta(days=d):%Y-%m-%d}" for d in range(4, -1, -1)]


def build_weekly(friday: str, log_dir: Path) -> dict[str, Any]:
    """週のまとめ。その週の日次のまとめ（あるものだけ）を足し合わせる。"""
    days = week_days(friday)
    found: list[dict[str, Any]] = []
    for d in days:
        path = daily_path(Path(log_dir), d)
        if path.is_file():
            found.append(json.loads(path.read_text(encoding="utf-8")))
    total = lambda *keys: sum(_dig(s, keys) for s in found)   # noqa: E731
    diffs = [f"{s['day']} {x}" for s in found for x in s["backtest"]["diffs"]]
    out: dict[str, Any] = {
        "week_end": friday, "days": days, "days_found": [s["day"] for s in found],
        "open_hours": total("runs", "open_hours"), "missing_hours": sum(len(s["runs"]["missing"]) for s in found),
        "not_ok": total("runs", "not_ok"),
        "entered": total("live", "entered"),
        "blocked": sum(sum(s["live"]["blocked"].values()) for s in found),
        "skipped": sum(sum(s["live"]["skipped"].values()) for s in found),
        "exits_account": total("live", "exits_account"),
        "exits_account_pips": round(sum(float(s["live"]["exits_account_pips"]) for s in found), 1),
        "bt_enters": total("backtest", "enters"), "bt_exits": total("backtest", "exits"),
        "bt_same": total("backtest", "enters_same") + total("backtest", "exits_same"), "diffs": diffs,
        "fills_opened": sum((s.get("fills") or {}).get("opened", 0) for s in found),
        "account_start": next((s["account"] for s in found if s.get("account")), {}),
        "account_end": next((s["account"] for s in reversed(found) if s.get("account")), {}),
    }
    return out


def _dig(d: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        d = d[k]
    return d


def format_weekly(w: Mapping[str, Any], mode: str) -> str:
    lines = [f"🗓 週次のまとめ {w['days'][0]}〜{w['week_end']}（{MODE_TEXT.get(mode, mode)}）"]
    if not w["days_found"]:
        return "\n".join(lines + ["　この週は日次のまとめがありません（動かしていないか、市場が休み）。"])
    run = f"　日次のまとめ {len(w['days_found'])}/5日。市場が開いていた {w['open_hours']}時間のうち、記録なし {w['missing_hours']}時間"
    if w["not_ok"]:
        run += f"、判定を進められなかった回 {w['not_ok']}"
    lines.append(run)
    lines.append(f"　ライブ: 新規 {w['entered']}、入らず {w['blocked']}、見送り {w['skipped']}、"
                 f"決済 {w['exits_account']}（{w['exits_account_pips']:+.1f}pips）")
    n_bt = w["bt_enters"] + w["bt_exits"]
    verdict = "一致" if not w["diffs"] else f"**違い {len(w['diffs'])}件**"
    lines.append(f"　バックテストとの差: {verdict}（新規と決済 {w['bt_same']}/{n_bt} が同じ）")
    lines += [f"　　・{d}" for d in w["diffs"][:5]]
    if len(w["diffs"]) > 5:
        lines.append(f"　　ほか {len(w['diffs']) - 5}件（日次の記録にあります）")
    if w["fills_opened"]:
        lines.append(f"　発注（デモ）: 約定 {w['fills_opened']}")
    a, b = w["account_start"], w["account_end"]
    if a and b:
        lines.append(f"　口座: 有効証拠金 {b['equity']:,.0f} {b.get('currency', '')}（週の最初の記録から {b['equity'] - a['equity']:+,.0f}）")
    return "\n".join(lines)


def weekly_path(log_dir: Path, friday: str) -> Path:
    return Path(log_dir) / WEEKLY_DIR / f"weekly_{friday}.json"


def weekly_due(day: str | None) -> bool:
    """日次のまとめを作った取引日が金曜なら、週次のまとめも作る。"""
    return day is not None and pd.Timestamp(day).weekday() == 4


def write_and_format(friday: str, now_utc: pd.Timestamp, settings: LiveSettings, cfg: Mapping[str, Any],
                     history_dir: Path, log_dir: Path, calendar: pd.DataFrame | None) -> Message:
    """週次のまとめと監視の表を作り、記録のファイルに書いて、通知の文を返す。"""
    weekly = build_weekly(friday, log_dir)
    rep = monitor_report(_ledger(settings, cfg, history_dir, calendar, now_utc), cfg, settings, log_dir, now_utc)
    path = weekly_path(log_dir, friday)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"weekly": weekly, "monitor": rep}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return Message(EV_WEEKLY, format_weekly(weekly, settings.mode) + "\n" + format_monitor(rep))


def _ledger(settings: LiveSettings, cfg: Mapping[str, Any], history_dir: Path, calendar: pd.DataFrame | None,
            now_utc: pd.Timestamp) -> pd.DataFrame:
    asof = pd.Timestamp(now_utc).floor("h")
    h1 = {s: load_history(history_dir, s) for s in settings.symbols}
    h1 = {s: b[b["time"] < asof].reset_index(drop=True) for s, b in h1.items()}
    if cfg["filters"]["news_calendar"] and calendar is None:
        calendar = load_calendar()
    return build_ledger(h1, cfg, calendar, asof, None)


def main() -> None:
    p = argparse.ArgumentParser(description="I-01 運用中の監視（SPRT、中間判定の表、週次のまとめ）を表示する")
    p.add_argument("--week", default=None, help="この金曜（YYYY-MM-DD）で終わる週のまとめも表示する")
    args = p.parse_args()
    cfg = load_config()
    settings = LiveSettings.from_config(cfg)
    now = pd.Timestamp.now(tz="UTC")
    history_dir, log_dir = ROOT / settings.history_dir, ROOT / settings.log_dir
    csv = env_value(settings.calendar_csv_env, ROOT / ".env")   # ライブと同じ経済カレンダー（無ければ data/processed）
    calendar = load_live_calendar(Path(os.path.expandvars(csv)), dict(cfg)) if csv else None
    if args.week:
        print(format_weekly(build_weekly(args.week, log_dir), settings.mode))
    print(format_monitor(monitor_report(_ledger(settings, cfg, history_dir, calendar, now), cfg, settings, log_dir, now)))


if __name__ == "__main__":
    main()
