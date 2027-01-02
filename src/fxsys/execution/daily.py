"""日次のまとめ（T13）。決まりは docs/spec_notify.md。発注はしない。

終わった取引日（NY17時区切り）1日ぶんについて、毎時の記録（logs/live/hourly_YYYYMM.jsonl）を集め、
同じ期間のバックテスト（今の履歴の全部の足で作り直した台帳）と比べる。
- 毎時の実行: 市場が開いていた時刻のうち、判定の記録がある時刻・無い時刻
- ライブの動き: 新規、見送り（理由ごと）、ライブだけの理由で入らなかった新規、決済
- バックテストとの差: 新規と決済が1件ずつ同じか（時刻、価格、取る・見送るの判定、決済の理由と損益）
- スプレッド: 毎時の実行時点の値（判定のコストとの比較用）
- 約定価格の差: 発注を始めてから（T15）。それまでは空
結果は logs/live/daily/daily_YYYY-MM-DD.json に残し、文面を Discord に送る。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fxsys.config import ROOT
from fxsys.data.calendar import load_calendar
from fxsys.execution.history import load_history
from fxsys.execution.hourly import LOG_NAME as HOURLY_LOG
from fxsys.execution.hourly import STATUS_OK
from fxsys.execution.ledger import EVENT_ENTER, EVENT_EXIT, EVENT_STOPPED, SKIP_COMPARE, STATUS_CLOSED, build_ledger
from fxsys.execution.orders import fills_summary, format_fills
from fxsys.execution.notify import EV_DAILY, MODE_TEXT, Message, NotifyState, local_time, reason_text
from fxsys.execution.settings import LiveSettings
from fxsys.risk.portfolio import INTRABAR_REASONS, RiskLimits, risk_day

DAILY_DIR = "daily"
DAILY_NAME = "daily_{day}.json"
KEY = ["rule", "signal_time"]
MAX_DIFF_LINES = 10   # 通知に出す違いの行数（全部は記録のファイルにある）


def day_window(day: str, limits: RiskLimits) -> tuple[pd.Timestamp, pd.Timestamp]:
    """取引日 day（YYYY-MM-DD）の始まりと終わり（UTC）。前日のNY17時〜当日のNY17時。"""
    end_local = pd.Timestamp(day) + pd.Timedelta(hours=limits.day_hour)
    start_local = end_local - pd.Timedelta(days=1)
    return tuple(t.tz_localize(limits.day_tz).tz_convert("UTC") for t in (start_local, end_local))  # type: ignore[return-value]


def last_finished_day(now_utc: pd.Timestamp, limits: RiskLimits) -> str:
    """now_utc の時点で終わっている、いちばん新しい取引日。"""
    current = risk_day(pd.Series([pd.Timestamp(now_utc)]), limits).iloc[0]
    return f"{current - pd.Timedelta(days=1):%Y-%m-%d}"


def summary_due(state: NotifyState, now_utc: pd.Timestamp, settings: LiveSettings, cfg: Mapping[str, Any]) -> str | None:
    """日次のまとめを作る回なら、その取引日を返す。

    決めた時刻（live.log.daily_summary の tz・hour）を過ぎていて、終わった取引日のまとめをまだ作っていないとき。
    PCが止まっていて時刻を過ぎたときは、次に動いた回に作る。
    """
    local = pd.Timestamp(now_utc).tz_convert(settings.daily_summary["tz"])
    if local.hour < int(settings.daily_summary["hour"]):
        return None
    day = last_finished_day(now_utc, RiskLimits.from_config(dict(cfg)))
    return None if state.summary_day is not None and day <= state.summary_day else day


def read_hourly_log(log_dir: Path, start: pd.Timestamp, end: pd.Timestamp) -> dict[pd.Timestamp, dict[str, Any]]:
    """start 以上 end 未満の asof の記録。同じ asof に何行もあるとき（取り直し）は、最後の行を使う。"""
    out: dict[pd.Timestamp, dict[str, Any]] = {}
    for month in sorted({f"{start:%Y%m}", f"{end:%Y%m}"}):
        path = Path(log_dir) / HOURLY_LOG.format(month=month)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            asof = pd.Timestamp(rec["asof"])
            if start <= asof < end:
                out[asof] = rec
    return dict(sorted(out.items()))


def logged_actions(records: Mapping[pd.Timestamp, dict[str, Any]]) -> pd.DataFrame:
    """判定できた回の actions をつないだ表（asof の列つき）。"""
    rows = []
    for asof, rec in records.items():
        if rec["status"] != STATUS_OK:
            continue
        for a in rec.get("actions", []):
            rows.append({**a, "asof": asof})
    cols = ["event", "rule", "pair", "side", "signal_time", "entry_time", "entry_price", "sl_pips", "exit_reason",
            "exit_price", "pnl_pips", "taken", "skip_reason", "blocked", "lot", "asof"]
    df = pd.DataFrame(rows, columns=cols)
    for c in ("signal_time", "entry_time"):
        df[c] = pd.to_datetime(df[c], utc=True)
    df["taken"] = df["taken"].astype(bool)
    df["blocked"] = df["blocked"].fillna("").astype(str)
    df["skip_reason"] = df["skip_reason"].fillna("").astype(str)
    df["pnl_pips"] = pd.to_numeric(df["pnl_pips"], errors="coerce")
    return df


def expected_actions(ledger: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """バックテスト（全部の足で作った台帳）で、この期間に約定した新規と、決済が分かった取引。

    決済が分かる時刻は、損切り・利確なら届いた足が閉じた時刻、ほかは決済した時刻（毎時の判定と同じ）。
    """
    enters = ledger[(ledger["entry_time"] >= start) & (ledger["entry_time"] < end)]
    closed = ledger[ledger["status"] == STATUS_CLOSED]
    intrabar = closed["exit_reason"].isin(INTRABAR_REASONS)
    known = closed["exit_time"] + pd.to_timedelta(np.where(intrabar, closed["tf_hours"], 0), unit="h")
    exits = closed[(known >= start) & (known < end)]
    return enters, exits


def _differs(a: Any, b: Any) -> bool:
    if isinstance(b, (float, np.floating)) or isinstance(a, (float, np.floating)):
        return not np.isclose(float(a), float(b), rtol=0, atol=1e-6, equal_nan=True)
    return a != b


def compare(live: pd.DataFrame, expected: pd.DataFrame, fields: list[str], what: str) -> tuple[int, list[str]]:
    """ライブの記録とバックテストを、取引（ルールとシグナルの時刻）ごとに比べる。返り値: 一致した件数、違いの文。"""
    a = live.drop_duplicates(KEY, keep="last").set_index(KEY)
    b = expected.set_index(KEY)
    diffs = [f"{what}: ライブの記録にだけある {k[0]} {k[1]:%m-%d %H:%M}" for k in a.index.difference(b.index)]
    diffs += [f"{what}: ライブの記録に無い {k[0]} {k[1]:%m-%d %H:%M}（バックテストにはある）"
              for k in b.index.difference(a.index)]
    same = 0
    for k in a.index.intersection(b.index):
        bad = [f for f in fields if _differs(a.at[k, f], b.at[k, f])]
        if bad:
            diffs.append(f"{what}: {k[0]} {k[1]:%m-%d %H:%M} の " + "、".join(
                f"{f}（ライブ {a.at[k, f]} / バックテスト {b.at[k, f]}）" for f in bad) + " が違う")
        else:
            same += 1
    return same, diffs


def load_h1_and_ledger(
    now_utc: pd.Timestamp,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    history_dir: Path,
    calendar: pd.DataFrame | None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """now_utc の時点で確定している足の履歴と、その全部の足で作り直した台帳（バックテスト）。"""
    asof = pd.Timestamp(now_utc).floor("h")
    h1 = {s: load_history(history_dir, s) for s in settings.symbols}
    h1 = {s: b[b["time"] < asof].reset_index(drop=True) for s, b in h1.items()}
    if cfg["filters"]["news_calendar"] and calendar is None:
        calendar = load_calendar()
    return h1, build_ledger(h1, cfg, calendar, asof, None)


def build_summary(
    day: str,
    now_utc: pd.Timestamp,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    history_dir: Path,
    log_dir: Path,
    calendar: pd.DataFrame | None,
    prepared: tuple[Mapping[str, pd.DataFrame], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """取引日 day のまとめ（JSONにできる辞書）。

    prepared は、now_utc までの履歴と、それで作った台帳（`load_h1_and_ledger` の返り値）。
    何日ぶんも続けて作るとき（段階Aのまとめ）に、台帳を1回だけ作って渡す。無ければここで作る。
    """
    limits = RiskLimits.from_config(dict(cfg))
    start, end = day_window(day, limits)
    h1, ledger = prepared if prepared is not None else load_h1_and_ledger(now_utc, settings, cfg, history_dir, calendar)
    records = read_hourly_log(log_dir, start, end)

    # 市場が開いていた時刻（売買するペアのどれかに足がある時刻）と、判定の記録
    open_hours = sorted(set().union(*[set(h1[s].loc[(h1[s]["time"] >= start) & (h1[s]["time"] < end), "time"])
                                      for s in settings.trade_symbols]))
    ok = [t for t, r in records.items() if r["status"] == STATUS_OK]
    missing = [t for t in open_hours if t not in set(ok)]

    acts = logged_actions(records)
    enters = acts[acts["event"] == EVENT_ENTER]
    exits = acts[acts["event"].isin([EVENT_EXIT, EVENT_STOPPED])]
    main = enters[enters["skip_reason"] != SKIP_COMPARE]
    entered = main[main["taken"] & (main["blocked"] == "")]
    blocked = main[main["taken"] & (main["blocked"] != "")]
    skipped = main[~main["taken"]]

    exp_enters, exp_exits = expected_actions(ledger, start, end)
    if not records:   # まだ動かしていない日、PCが1日止まっていた日。1件ずつの違いは並べない
        enters, exits = enters.iloc[0:0], exits.iloc[0:0]
        exp_in, exp_out = exp_enters.iloc[0:0], exp_exits.iloc[0:0]
    else:
        exp_in, exp_out = exp_enters, exp_exits
    same_in, diff_in = compare(enters, exp_in, ["entry_time", "entry_price", "sl_pips", "taken", "skip_reason"], "新規")
    same_out, diff_out = compare(exits, exp_out, ["exit_reason", "exit_price", "pnl_pips", "taken"], "決済")

    spreads: dict[str, dict[str, float]] = {}
    for pair in settings.trade_symbols:
        vals = [float(r["spread_pips"][pair]) for r in records.values()
                if r.get("market_open") and pair in r.get("spread_pips", {})]
        if vals:
            spreads[pair] = {"mean": round(float(np.mean(vals)), 2), "max": round(max(vals), 2), "n": len(vals)}

    last = records[max(records)] if records else {}
    last_ok = records[max(ok)] if ok else {}
    held = last_ok.get("positions", [])
    return {
        "day": day, "start": start.isoformat(), "end": end.isoformat(), "made_at": pd.Timestamp(now_utc).isoformat(),
        "mode": settings.mode,
        "runs": {"open_hours": len(open_hours), "ok": len(ok), "not_ok": len(records) - len(ok), "logged": len(records),
                 "missing": [t.isoformat() for t in missing]},
        "live": {
            "entered": int(len(entered)),
            "blocked": {k: int(v) for k, v in blocked["blocked"].value_counts().items()},
            "skipped": {k: int(v) for k, v in skipped["skip_reason"].value_counts().items()},
            "compare_only": int((enters["skip_reason"] == SKIP_COMPARE).sum()),
            "exits_account": int(exits["taken"].sum()),
            "exits_account_pips": round(float(exits.loc[exits["taken"], "pnl_pips"].sum()), 1),
            "exits_virtual": int((~exits["taken"]).sum()),
        },
        "backtest": {
            "enters": int(len(exp_enters)), "exits": int(len(exp_exits)),
            "enters_same": same_in, "exits_same": same_out, "diffs": diff_in + diff_out,
        },
        "spread_pips": spreads, "spread_judge_pips": float(cfg["cost"]["spread_pips_judge"]),
        "fills": fills_summary(log_dir, start, end),   # 発注と約定（T15）。発注の記録が無ければ None
        "account": last.get("account", {}), "stops": last.get("stops", {}),
        "positions": {"account": sum(1 for p in held if p["taken"]), "virtual": sum(1 for p in held if not p["taken"])},
        "calendar_days_ahead": last.get("calendar", {}).get("days_ahead"),
    }


def format_summary(s: Mapping[str, Any], settings: LiveSettings) -> str:
    """まとめの文面（Discord に送る）。"""
    runs, live, bt = s["runs"], s["live"], s["backtest"]
    lines = [f"📋 日次のまとめ {s['day']}（{MODE_TEXT.get(s['mode'], s['mode'])}。"
             f"{local_time(s['start'], settings)}〜{local_time(s['end'], settings)} 日本時間）"]
    if runs["open_hours"] == 0 and not live["entered"] and not bt["diffs"]:
        return "\n".join(lines + ["　市場は休みでした（足なし）。"])
    if runs["logged"] == 0:
        return "\n".join(lines + [
            f"　この日は毎時の記録がありません（動かす前の日か、PCが止まっていた日）。市場が開いていた時間は {runs['open_hours']}時間、"
            f"バックテストでは 新規 {bt['enters']}、決済 {bt['exits']}。"])
    run = f"　毎時の判定: 市場が開いていた {runs['open_hours']}時間のうち {runs['open_hours'] - len(runs['missing'])}時間で記録あり"
    if runs["missing"]:
        run += f"、**記録なし {len(runs['missing'])}時間**（最初 {local_time(runs['missing'][0], settings)}）"
    if runs["not_ok"]:
        run += f"、判定を進められなかった回 {runs['not_ok']}"
    lines.append(run)
    parts = [f"新規 {live['entered']}"]
    parts += [f"入らず {n}（{reason_text(k)}）" for k, n in live["blocked"].items()]
    parts += [f"見送り {n}（{reason_text(k)}）" for k, n in live["skipped"].items()]
    parts.append(f"決済 {live['exits_account']}（{live['exits_account_pips']:+.1f}pips）")
    parts.append(f"仮想の決済 {live['exits_virtual']}")
    if live["compare_only"]:
        parts.append(f"比較用の新規 {live['compare_only']}")
    lines.append("　ライブ: " + "、".join(parts))
    n_diff = len(bt["diffs"])
    verdict = "一致" if n_diff == 0 else f"**違い {n_diff}件**"
    lines.append(f"　バックテストとの差: {verdict}（新規 {bt['enters_same']}/{bt['enters']}、決済 {bt['exits_same']}/{bt['exits']} が同じ）")
    lines += [f"　　・{d}" for d in bt["diffs"][:MAX_DIFF_LINES]]
    if n_diff > MAX_DIFF_LINES:
        lines.append(f"　　ほか {n_diff - MAX_DIFF_LINES}件（記録のファイルにあります）")
    if s["spread_pips"]:
        lines.append("　スプレッド（毎時の実行時点、pips）: " + "、".join(
            f"{p} 平均 {v['mean']:.1f}・最大 {v['max']:.1f}" for p, v in s["spread_pips"].items())
            + f"（判定のコストは {s['spread_judge_pips']:.1f}）")
    lines.append("　約定価格の差: 発注を始めてから記録します" if s["fills"] is None
                 else f"　発注（デモ）: {format_fills(s['fills'])}")
    acc, st = s["account"], s["stops"]
    if acc:
        tail = f"（日 {st['day_change']:+.2%}、月 {st['month_change']:+.2%}、最高値から −{st['drawdown']:.2%}）" if st else ""
        lines.append(f"　口座: 残高 {acc['balance']:,.0f}、有効証拠金 {acc['equity']:,.0f} {acc.get('currency', '')}{tail}")
    if st.get("block"):
        lines.append(f"　停止中: {reason_text(st['block'])}")
    lines.append(f"　あるべきポジション: 口座 {s['positions']['account']}、仮想 {s['positions']['virtual']}")
    if s["calendar_days_ahead"] is not None:
        lines.append(f"　経済カレンダー: {s['calendar_days_ahead']:.0f}日先まで")
    return "\n".join(lines)


def daily_path(log_dir: Path, day: str) -> Path:
    return Path(log_dir) / DAILY_DIR / DAILY_NAME.format(day=day)


def write_and_format(
    day: str,
    now_utc: pd.Timestamp,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    history_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    calendar: pd.DataFrame | None = None,
) -> Message:
    """取引日 day のまとめを作り、記録のファイルに書いて、通知の文を返す。作り直すと同じファイルを置き換える。"""
    history_dir = Path(history_dir) if history_dir is not None else ROOT / settings.history_dir
    log_dir = Path(log_dir) if log_dir is not None else ROOT / settings.log_dir
    summary = build_summary(day, now_utc, settings, cfg, history_dir, log_dir, calendar)
    path = daily_path(log_dir, day)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return Message(EV_DAILY, format_summary(summary, settings))
