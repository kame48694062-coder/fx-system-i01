"""PCで1回動かす、MT5の読み取りの確認（T10）。発注はしない。履歴やMT5の設定は書き換えない。

使い方（WindowsのPC、MT5を起動してデモ口座にログインした状態で）:
    python -m fxsys.execution.check_read
    python -m fxsys.execution.check_read --env .env --out logs/live/check_read.txt

確かめること: 口座が demo か、4ペアの銘柄の情報、PCの時計とMT5の時刻の差、
MT5の確定足が data/processed の最後の足と同じ値か、時刻の変換が合っているか、足されるはずの本数と欠落。
口座番号・パスワードは表示しない。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from fxsys.config import ROOT, load_config
from fxsys.data.ingest import load_bars
from fxsys.execution.history import FETCH_AHEAD, OVERLAP, HistoryError, append_bars, last_closed_bar_time
from fxsys.execution.mt5_reader import MT5Error, MT5Reader, clock_skew_seconds, ensure_demo, rates_to_bars
from fxsys.execution.settings import LiveSettings, load_secrets


def run_check(reader: MT5Reader, settings: LiveSettings, cfg: Mapping[str, Any], now_utc: pd.Timestamp,
              processed_dir: str | Path | None = None) -> tuple[bool, list[str]]:
    """確認の結果（すべて良ければ True）と、表示する行を返す。"""
    lines = [f"MT5 読み取りの確認  {pd.Timestamp(now_utc):%Y-%m-%d %H:%M} UTC"]
    ok = True

    acc = reader.account()
    lines.append(f"口座: 種類={acc.trade_mode} サーバー={acc.server} 通貨={acc.currency} "
                 f"残高={acc.balance:,.0f} 有効証拠金={acc.equity:,.0f} レバレッジ={acc.leverage}")
    try:
        ensure_demo(acc, settings.allowed_trade_modes)
        lines.append("  OK: デモ口座")
    except MT5Error as e:
        return False, lines + [f"  NG: {e}"]
    if acc.balance < settings.min_balance_design:
        lines.append(f"  注意: 残高が設計の前提（{settings.min_balance_design:,.0f}）より小さい")

    skew = clock_skew_seconds(reader, settings.symbols[0], now_utc)
    lines.append("時計: MT5の時刻が取れない" if skew is None
                 else f"時計: PCの時計 − MT5の最後の値動き = {skew:,.0f} 秒（取引時間内なら数秒以内が正常）")

    lines.append("銘柄:")
    for s in settings.symbols:
        i = reader.symbol(s)
        lines.append(f"  {s}: 桁={i.digits} point={i.point} スプレッド={i.spread_points}pt 1ロット={i.contract_size:,.0f} "
                     f"最小ロット={i.volume_min} 刻み={i.volume_step} tick_value={i.tick_value} "
                     f"tick_size={i.tick_size} stops_level={i.stops_level_points}")
        if abs(i.volume_min - settings.lot.min_lot) > 1e-12 or abs(i.volume_step - settings.lot.lot_step) > 1e-12:
            ok = False
            lines.append(f"    NG: 最小ロット・刻みが設定（{settings.lot.min_lot}・{settings.lot.lot_step}）と違う")

    lines.append("足（data/processed の最後の足と比べる）:")
    expected_until = last_closed_bar_time(now_utc)
    for s in settings.symbols:
        hist = load_bars(s, "H1", processed_dir)
        start = hist["time"].iloc[-1] - OVERLAP
        bars = rates_to_bars(reader.rates_h1(s, start, pd.Timestamp(now_utc) + FETCH_AHEAD), now_utc)
        bars = bars[bars["time"] >= start]
        try:
            _, r = append_bars(hist, bars, s, cfg["data"]["session"], cfg["data"]["holidays"], None, expected_until)
        except HistoryError as e:
            ok = False
            lines.append(f"  {s}: NG: {e}")
            continue
        if r.overlap_checked == 0:
            ok = False
            lines.append(f"  {s}: NG: 履歴と重なる足がMT5から取れず、値を比べられない")
            continue
        lines.append(f"  {s}: OK: 重なる {r.overlap_checked} 本が同じ値。足される確定足 {r.added} 本、最後 {r.last:%Y-%m-%d %H:%M} UTC、"
                     f"欠落 {r.missing_h1} 本（うち要確認の区間 {r.unknown_gaps}）")

    pos = reader.positions()
    mine = [p for p in pos if p.magic == settings.order.magic]
    lines.append(f"ポジション: 全部で {len(pos)}、うちこのシステムの目印（magic {settings.order.magic}）付き {len(mine)}")
    lines.append("結果: " + ("OK" if ok else "NG（上の NG の行を確認）"))
    return ok, lines


def main() -> None:
    from fxsys.execution.mt5_reader import RealMT5

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--env", default=str(ROOT / ".env"), help=".env のパス（無ければ、MT5で今ログインしている口座につながる）")
    p.add_argument("--out", default=None, help="結果を書き出すファイル（省略すると表示だけ）")
    args = p.parse_args()
    cfg = load_config()
    settings = LiveSettings.from_config(cfg)
    sec = load_secrets(settings, Path(args.env))
    reader = RealMT5(terminal_path=sec.mt5_terminal_path, login=sec.mt5_login, password=sec.mt5_password,
                     server=sec.mt5_server)
    try:
        ok, lines = run_check(reader, settings, cfg, pd.Timestamp.now(tz="UTC"))
    finally:
        reader.close()
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
