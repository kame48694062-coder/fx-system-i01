"""過去の足を1本ずつ与えて毎時の判定を動かし、バックテストと同じ取引になるかを確かめる（T11）。

使い方:
    python -m fxsys.execution.replay --start 2026-11-02 --end 2026-12-12

偽のMT5に data/processed の足を入れ、時計を1時間ずつ進めて run_hourly を動かす。毎時の台帳を、
全部の足で作った台帳（バックテスト）の「その時点で分かっていた形」と比べる。発注はしない。
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from fxsys.config import load_config
from fxsys.data.bars import HOUR
from fxsys.data.calendar import load_calendar
from fxsys.data.ingest import load_bars
from fxsys.execution.fake_mt5 import FakeMT5
from fxsys.execution.history import history_path
from fxsys.execution.hourly import STATUS_OK, run_hourly
from fxsys.execution.ledger import build_ledger, diff_ledgers, view_at
from fxsys.execution.settings import LiveSettings
from fxsys.strategies.runner import TF_HOURS


def forming_times(bars: Mapping[str, pd.DataFrame], cfg: Mapping[str, Any], asof: pd.Timestamp) -> dict[str, Any]:
    """全部の足から見た、ルールごとの「asof の時点で動いていた足の始まり」（無ければ None）。"""
    out: dict[str, Any] = {}
    for rule_id, p in cfg["rules"].items():
        start = asof.floor(f"{TF_HOURS[p['tf']]}h")
        t = bars[p["pair"]]["time"]
        out[rule_id] = start if ((t >= start) & (t <= asof)).any() else None
    return out


def replay(
    bars: Mapping[str, pd.DataFrame],
    cfg: Mapping[str, Any],
    settings: LiveSettings,
    calendar: pd.DataFrame | None,
    start: pd.Timestamp,
    end: pd.Timestamp,
    workdir: str | Path,
    delay_sec: int | None = None,
) -> dict[str, Any]:
    """start〜end（UTCの正時、両端含む）の毎時に run_hourly を動かし、バックテストとの違いを集める。

    返り値: steps（動かした回数）、ok・retry（回数）、diffs（違いの文）、actions（毎時の actions をつないだ表）、
    full（全部の足で作った台帳）。
    """
    workdir = Path(workdir)
    live = workdir / "live"
    live.mkdir(parents=True, exist_ok=True)
    for s, b in bars.items():
        b[b["time"] < start - HOUR].to_parquet(history_path(live, s), index=False)
    last = max(b["time"].iloc[-1] for b in bars.values())
    full = build_ledger(bars, cfg, calendar, last + HOUR, None)
    delay = pd.Timedelta(seconds=settings.delay_after_close_sec if delay_sec is None else delay_sec)
    fake = FakeMT5({s: b.copy() for s, b in bars.items()}, start + delay)

    counts = {STATUS_OK: 0, "retry": 0}
    diffs: list[str] = []
    actions = []
    steps = pd.date_range(start, end, freq="h")
    for asof in steps:
        now = asof + delay
        fake.advance(now)
        res = run_hourly(fake, settings, cfg, now, history_dir=live, calendar=calendar, log_dir=workdir / "logs")
        counts[res.status] += 1
        if res.status != STATUS_OK:
            continue
        expected = view_at(full, asof, forming_times(bars, cfg, asof))
        diffs += [f"{asof:%Y-%m-%d %H:%M} {d}" for d in diff_ledgers(res.ledger, expected)]
        if len(res.actions):
            actions.append(res.actions.assign(asof=asof))
    return {
        "steps": len(steps), "ok": counts[STATUS_OK], "retry": counts["retry"], "diffs": diffs, "full": full,
        "actions": pd.concat(actions, ignore_index=True) if actions else pd.DataFrame(),
    }


def main() -> None:
    cfg = load_config()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", required=True, help="最初の時刻（UTC）")
    p.add_argument("--end", required=True, help="最後の時刻（UTC）")
    args = p.parse_args()
    settings = LiveSettings.from_config(cfg)
    bars = {s: load_bars(s, "H1") for s in settings.symbols}
    start, end = (pd.Timestamp(t, tz="UTC").floor("h") for t in (args.start, args.end))
    with tempfile.TemporaryDirectory() as tmp:
        out = replay(bars, cfg, settings, load_calendar(), start, end, tmp)
    print(f"{start:%Y-%m-%d %H:%M}〜{end:%Y-%m-%d %H:%M} UTC: {out['steps']}回（判定 {out['ok']}、取り直し {out['retry']}）")
    a = out["actions"]
    if len(a):
        print("この期間の動き:", a.groupby(["event", "taken"]).size().to_dict())
    print(f"バックテストとの違い: {len(out['diffs'])}件")
    for d in out["diffs"][:50]:
        print("  " + d)
    raise SystemExit(1 if out["diffs"] else 0)


if __name__ == "__main__":
    main()
