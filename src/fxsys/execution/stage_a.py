"""段階A（空運転）のまとめ（T16）。決まりは docs/spec_stage_b.md 2章。発注はしない。MT5にもつながない。

PCに残っている記録だけを読み、段階Aの「次へ進む条件」（docs/spec_P2.md 1章）を事実として並べる。
- 動いた営業日の数（目安は live.stages.dry_run_business_days）
- 同じ期間のバックテストと取引が一致するか（日次のまとめと同じ比べ方を、今の履歴で全部の日にやり直す）
- 止まらずに動いたか（市場が開いていた時刻のうち、判定の記録が無い時刻）
ほかに、エラー・注意の通知、置き直した足、スプレッドを載せる。
段階Bへ進むかどうかは決めない（ユーザーが判定する）。設定も履歴も書き換えない。

使い方（PCの D:\\FX I-01 で、先に set PYTHONPATH=src）:
    python -m fxsys.execution.stage_a                      # 監視の開始日から、終わった最後の取引日まで
    python -m fxsys.execution.stage_a --start 2026-12-28 --end 2027-01-01
結果は logs/live/stage_a/ に .md と .json で残る。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from fxsys.config import ROOT, load_config
from fxsys.data.calendar import load_live_calendar
from fxsys.execution.daily import build_summary, day_window, last_finished_day, load_h1_and_ledger, read_hourly_log
from fxsys.execution.history import REVISED_LOG
from fxsys.execution.hourly import STATUS_OK
from fxsys.execution.notify import EV_ERROR, MODE_TEXT, local_time, reason_text
from fxsys.execution.notify import LOG_NAME as NOTIFY_LOG
from fxsys.execution.settings import LiveSettings, env_value
from fxsys.risk.portfolio import RiskLimits

STAGE_DIR = "stage_a"
PASS, FAIL = "満たす", "**満たさない**"
MAX_LINES = 20   # 文面に並べる行数の上限（全部は .json にある）


class StageAError(ValueError):
    """期間の指定がおかしい。"""


def _months(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    return [m.strftime("%Y%m") for m in pd.period_range(start.tz_localize(None), end.tz_localize(None), freq="M")]


def read_error_notices(log_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
    """start 以上 end 未満に出した、エラー・注意の通知（送れなかったものも含む）。"""
    out: list[dict[str, Any]] = []
    for month in _months(start, end):
        path = Path(log_dir) / NOTIFY_LOG.format(month=month)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            t = pd.Timestamp(rec["time"])
            if not start <= t < end:
                continue
            out += [{"time": t.isoformat(), "text": m["text"], "delivered": bool(rec.get("delivered"))}
                    for m in rec.get("messages", []) if m.get("event") == EV_ERROR]
    return out


def read_revised(history_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
    """start 以上 end 未満に、MT5の値に置き直した足（docs/spec_mt5_reader.md 3.1）。"""
    path = Path(history_dir) / REVISED_LOG
    if not path.is_file():
        return []
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in recs if start <= pd.Timestamp(r["saved_at"]) < end]


def build_stage_a(
    start_day: str,
    end_day: str,
    now_utc: pd.Timestamp,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    history_dir: Path,
    log_dir: Path,
    calendar: pd.DataFrame | None,
) -> dict[str, Any]:
    """取引日 start_day〜end_day（両端を含む。NY17時区切り）のまとめ。JSONにできる辞書を返す。"""
    limits = RiskLimits.from_config(dict(cfg))
    days = [f"{d:%Y-%m-%d}" for d in pd.date_range(start_day, end_day, freq="D")]
    if not days:
        raise StageAError(f"期間が空: {start_day}〜{end_day}")
    start, end = day_window(days[0], limits)[0], day_window(days[-1], limits)[1]
    if end > pd.Timestamp(now_utc):
        raise StageAError(f"{days[-1]} の取引日はまだ終わっていない（終わった最後の取引日は {last_finished_day(now_utc, limits)}）")

    prepared = load_h1_and_ledger(now_utc, settings, cfg, history_dir, calendar)
    daily = [build_summary(d, now_utc, settings, cfg, history_dir, log_dir, calendar, prepared) for d in days]

    rows, missing, diffs = [], [], []
    spread: dict[str, dict[str, float]] = {}
    for s in daily:
        runs, bt = s["runs"], s["backtest"]
        rows.append({"day": s["day"], "open_hours": runs["open_hours"], "ok": runs["ok"], "logged": runs["logged"],
                     "missing": len(runs["missing"]), "not_ok": runs["not_ok"],
                     "bt_enters": bt["enters"], "bt_exits": bt["exits"],
                     "same": bt["enters_same"] + bt["exits_same"], "diffs": len(bt["diffs"]),
                     "entered": s["live"]["entered"]})
        missing += runs["missing"]
        diffs += [f"{s['day']} {x}" for x in bt["diffs"]]
        for pair, v in s["spread_pips"].items():
            acc = spread.setdefault(pair, {"sum": 0.0, "n": 0, "max": 0.0})
            acc["sum"] += v["mean"] * v["n"]
            acc["n"] += v["n"]
            acc["max"] = max(acc["max"], v["max"])

    records: dict[pd.Timestamp, dict[str, Any]] = {}
    for d in days:   # 1日ずつ読む（read_hourly_log は、始まりと終わりの月のファイルだけを見る）
        records.update(read_hourly_log(log_dir, *day_window(d, limits)))
    not_ok = [{"asof": t.isoformat(), "reason": r.get("reason", "")} for t, r in records.items() if r["status"] != STATUS_OK]
    modes = sorted({r.get("mode", "") for r in records.values()})
    notices = read_error_notices(log_dir, start, end)
    texts: dict[str, int] = {}
    for n in notices:
        head = n["text"].splitlines()[0] if n["text"] else ""
        texts[head] = texts.get(head, 0) + 1
    revised = read_revised(history_dir, start, end)

    market_days = [r for r in rows if r["open_hours"] > 0]
    ran_days = [r for r in market_days if r["ok"] > 0]
    compared = sum(r["bt_enters"] + r["bt_exits"] for r in rows if r["logged"] > 0)
    target = int(settings.stages["dry_run_business_days"])
    live_tot: dict[str, Any] = {"entered": 0, "blocked": {}, "skipped": {}, "exits_account": 0, "exits_account_pips": 0.0,
                                "exits_virtual": 0, "compare_only": 0}
    for s in daily:
        lv = s["live"]
        for k in ("entered", "exits_account", "exits_virtual", "compare_only"):
            live_tot[k] += lv[k]
        live_tot["exits_account_pips"] = round(live_tot["exits_account_pips"] + lv["exits_account_pips"], 1)
        for k in ("blocked", "skipped"):
            for reason, n in lv[k].items():
                live_tot[k][reason] = live_tot[k].get(reason, 0) + n
    return {
        "start_day": days[0], "end_day": days[-1], "start": start.isoformat(), "end": end.isoformat(),
        "made_at": pd.Timestamp(now_utc).isoformat(), "modes": modes,
        "days": rows,
        "totals": {
            "market_days": len(market_days), "ran_days": len(ran_days), "target_days": target,
            "open_hours": sum(r["open_hours"] for r in rows), "missing_hours": len(missing),
            "not_ok_runs": len(not_ok), "bt_enters": sum(r["bt_enters"] for r in rows),
            "bt_exits": sum(r["bt_exits"] for r in rows), "compared": compared,
            "same": sum(r["same"] for r in rows), "diffs": len(diffs),
        },
        "checks": {   # docs/spec_P2.md 1章の「次へ進む条件」を、事実として並べる。進むかどうかはユーザーが判定する
            "days": len(ran_days) >= target,
            "matches_backtest": not diffs,
            "no_stops": not missing,
        },
        "live": live_tot,
        "missing": missing, "not_ok": not_ok, "diffs": diffs,
        "error_notices": {"count": len(notices), "undelivered": sum(1 for n in notices if not n["delivered"]),
                          "by_text": dict(sorted(texts.items(), key=lambda kv: -kv[1])), "items": notices},
        "revised_bars": revised,
        "spread_pips": {p: {"mean": round(v["sum"] / v["n"], 2), "max": round(v["max"], 2), "n": int(v["n"])}
                        for p, v in spread.items() if v["n"]},
        "spread_judge_pips": float(cfg["cost"]["spread_pips_judge"]),
    }


def _limited(lines: list[str]) -> list[str]:
    more = len(lines) - MAX_LINES
    return lines[:MAX_LINES] + ([f"- ほか {more}件（.json にあります）"] if more > 0 else [])


def format_stage_a(rep: Mapping[str, Any], settings: LiveSettings) -> str:
    """まとめの文面（Markdown）。"""
    t, chk = rep["totals"], rep["checks"]
    mark = lambda ok: PASS if ok else FAIL   # noqa: E731
    modes = "、".join(MODE_TEXT.get(m, m) for m in rep["modes"]) or "記録なし"
    out = [
        f"# 段階A（空運転）のまとめ {rep['start_day']}〜{rep['end_day']}",
        "",
        f"期間は {local_time(rep['start'], settings)}〜{local_time(rep['end'], settings)}（日本時間。取引日はNY17時区切り）。"
        f"記録のモード: {modes}。作った時刻: {local_time(rep['made_at'], settings)}。",
        "",
        "## 次へ進む条件（docs/spec_P2.md 1章）",
        "| 条件 | 結果 | 中身 |",
        "|---|---|---|",
        f"| {t['target_days']}営業日ほど動かす | {mark(chk['days'])} | 市場が開いていた {t['market_days']}日のうち、判定の記録がある日は {t['ran_days']}日 |",
        f"| 同じ期間のバックテストと取引が一致する | {mark(chk['matches_backtest'])} | "
        f"比べた取引 {t['compared']}件（新規と決済）のうち {t['same']}件が同じ、違い {t['diffs']}件 |",
        f"| 止まらずに動く | {mark(chk['no_stops'])} | 市場が開いていた {t['open_hours']}時間のうち、判定の記録なし {t['missing_hours']}時間"
        f"（足がそろわず判定を進められなかった回 {t['not_ok_runs']}） |",
        "",
        "この表は記録を数えただけで、段階B（デモ発注）へ進むかどうかはユーザーが判定する。",
    ]
    if t["compared"] == 0:
        out.append("**この期間には、比べる取引（新規・決済）が1件もありませんでした。** 「一致」は、取引が出なかったことまでしか示していません。")
    out += ["", "## 日ごと",
            "| 取引日 | 開いていた時間 | 記録あり | 記録なし | 新規（バックテスト） | 決済（バックテスト） | 同じ | 違い |",
            "|---|---|---|---|---|---|---|---|"]
    for r in rep["days"]:
        if r["open_hours"] == 0:
            out.append(f"| {r['day']} | 休み | - | - | - | - | - | - |")
        else:
            out.append(f"| {r['day']} | {r['open_hours']} | {r['open_hours'] - r['missing']} | {r['missing']} | "
                       f"{r['bt_enters']} | {r['bt_exits']} | {r['same']} | {r['diffs']} |")
    lv = rep["live"]
    parts = [f"新規 {lv['entered']}"]
    parts += [f"入らず {n}（{reason_text(k)}）" for k, n in lv["blocked"].items()]
    parts += [f"見送り {n}（{reason_text(k)}）" for k, n in lv["skipped"].items()]
    parts += [f"決済 {lv['exits_account']}（{lv['exits_account_pips']:+.1f}pips）", f"仮想の決済 {lv['exits_virtual']}",
              f"比較用の新規 {lv['compare_only']}"]
    out += ["", "## ライブの動き（毎時の記録）", "、".join(parts)]
    if rep["diffs"]:
        out += ["", "## バックテストとの違い"] + _limited([f"- {d}" for d in rep["diffs"]])
    if rep["missing"]:
        out += ["", "## 判定の記録が無い時刻（日本時間）"] + _limited([f"- {local_time(x, settings)}" for x in rep["missing"]])
    if rep["not_ok"]:
        out += ["", "## 判定を進められなかった回"] + _limited(
            [f"- {local_time(x['asof'], settings)} {x['reason']}" for x in rep["not_ok"]])
    en = rep["error_notices"]
    out += ["", "## エラー・注意の通知", f"{en['count']}件（うち送れなかったもの {en['undelivered']}件）"]
    out += _limited([f"- {n}回: {text}" for text, n in en["by_text"].items()])
    out += ["", "## MT5の値に置き直した足", f"{len(rep['revised_bars'])}本"]
    out += _limited([f"- {r['symbol']} {local_time(r['time'], settings)} の足（終値 {r['old']['close']:g} → {r['new']['close']:g}、"
                     f"ティック {r['old']['tick_volume']:.0f} → {r['new']['tick_volume']:.0f}）" for r in rep["revised_bars"]])
    if rep["spread_pips"]:
        out += ["", "## スプレッド（毎時の実行時点、pips）",
                "、".join(f"{p} 平均 {v['mean']:.1f}・最大 {v['max']:.1f}（{v['n']}回）" for p, v in rep["spread_pips"].items())
                + f"。判定のコストは {rep['spread_judge_pips']:.1f}"]
    return "\n".join(out) + "\n"


def stage_paths(log_dir: Path, start_day: str, end_day: str) -> tuple[Path, Path]:
    base = Path(log_dir) / STAGE_DIR / f"stage_a_{start_day}_{end_day}"
    return base.with_suffix(".md"), base.with_suffix(".json")


def write_stage_a(rep: Mapping[str, Any], settings: LiveSettings, log_dir: Path) -> tuple[Path, str]:
    """まとめを logs/live/stage_a/ に書く。同じ期間で作り直すと置き換える。"""
    md, js = stage_paths(log_dir, rep["start_day"], rep["end_day"])
    md.parent.mkdir(parents=True, exist_ok=True)
    text = format_stage_a(rep, settings)
    md.write_text(text, encoding="utf-8")
    js.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return md, text


def main() -> None:
    p = argparse.ArgumentParser(description="I-01 段階A（空運転）のまとめ。記録を読むだけで、MT5にはつながない")
    p.add_argument("--start", default=None, help="最初の取引日 YYYY-MM-DD（無ければ live.monitor.start）")
    p.add_argument("--end", default=None, help="最後の取引日 YYYY-MM-DD（無ければ、終わった最後の取引日）")
    args = p.parse_args()
    cfg = load_config()
    settings = LiveSettings.from_config(cfg)
    now = pd.Timestamp.now(tz="UTC")
    history_dir, log_dir = ROOT / settings.history_dir, ROOT / settings.log_dir
    csv = env_value(settings.calendar_csv_env, ROOT / ".env")   # ライブと同じ経済カレンダー（無ければ data/processed）
    calendar = load_live_calendar(Path(os.path.expandvars(csv)), dict(cfg)) if csv else None
    start = args.start or settings.monitor["start"]
    end = args.end or last_finished_day(now, RiskLimits.from_config(dict(cfg)))
    rep = build_stage_a(start, end, now, settings, cfg, history_dir, log_dir, calendar)
    path, text = write_stage_a(rep, settings, log_dir)
    print(text)
    print(f"保存: {path}")


if __name__ == "__main__":
    main()
