"""発注の確認（T15。PCで、人が1回だけ動かす）。手順は docs/spec_orders.md 6章。

デモ口座に最小ロットで1回建て、損切り・利確を置き直し、すぐに成行で閉じて、結果を表示する。
毎時の入口（run_live）からは呼ばれない。live.mode の値に関係なく動くが、口座が demo でなければ何も送らない。

    python -m fxsys.execution.check_order                 何を送るかを表示するだけ（何も送らない）
    python -m fxsys.execution.check_order --yes           実際にデモ口座へ送る（建てる → 置き直す → 閉じる）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Mapping

from fxsys.config import ROOT, load_config
from fxsys.execution.mt5_reader import ensure_demo
from fxsys.execution.mt5_trader import DEMO_ONLY, MT5Trader
from fxsys.execution.settings import LiveSettings, load_secrets

COMMENT = "CHECK"
STOP_PIPS = 50.0   # 確認用の損切り・利確の幅。すぐ閉じるので届かない距離にする


def run_check_order(trader: MT5Trader, settings: LiveSettings, cfg: Mapping[str, Any], symbol: str, send: bool,
                    out: Callable[[str], None] = print) -> bool:
    """確認の本体。send が False なら、送る内容を表示するだけ。成功したら True。"""
    account = trader.account()
    ensure_demo(account, DEMO_ONLY)
    info, pip = trader.symbol(symbol), float(cfg["pip_size"][symbol])
    q = trader.quote(symbol)
    lot, magic = settings.lot.min_lot, settings.order.magic
    comment = f"{settings.order.comment_prefix} {COMMENT}"
    sl = round(q.ask - STOP_PIPS * pip, info.digits)
    tp = round(q.ask + STOP_PIPS * pip, info.digits)
    out(f"口座: demo、{account.currency}、残高 {account.balance:,.0f}")
    out(f"自動売買の許可: {'あり' if trader.trade_allowed() else 'なし（MT5の「アルゴリズム取引」のボタンを確認）'}")
    out(f"送る内容: {symbol} 買い {lot:.2f}ロット（成行、今の買値 {q.ask}、スプレッド {(q.ask - q.bid) / pip:.1f}pips）、"
        f"損切り {sl}、利確 {tp}、目印 {magic}・{comment!r}")
    if any(p.comment == comment for p in trader.positions(magic)):
        out("NG: 前の確認のポジションが残っています。MT5で閉じてから、もう一度動かしてください")
        return False
    if not send:
        out("何も送っていません。実際に確かめるには --yes を付けて動かします")
        return True

    res = trader.open_market(symbol, 1, lot, sl, tp, settings.order.deviation_points, magic, comment)
    if not res.ok:
        out(f"NG: 建てる注文が通らない（{res.retcode} {res.message}）")
        return False
    pos = next((p for p in trader.positions(magic) if p.ticket == res.ticket or p.comment == comment), None)
    if pos is None:
        out("NG: 注文は通ったが、ポジションが見つからない。MT5で確認してください")
        return False
    out(f"OK: 建てた。番号 {pos.ticket}、{pos.volume:.2f}ロット @ {pos.price_open}（送った値との差 "
        f"{(pos.price_open - q.ask) / pip:+.1f}pips）、損切り {pos.sl}、利確 {pos.tp}")
    ok = True
    new_sl = round(pos.price_open - STOP_PIPS * pip, info.digits)
    new_tp = round(pos.price_open + STOP_PIPS * pip, info.digits)
    moved = trader.set_sl_tp(pos, new_sl, new_tp)
    if moved.ok:
        out(f"OK: 損切り・利確を約定価格から置き直した（{new_sl}・{new_tp}）")
    elif (new_sl, new_tp) == (pos.sl, pos.tp):
        out("OK: 損切り・利確は、置き直す必要が無かった（約定価格が送った値と同じ）")
    else:
        ok = False
        out(f"NG: 損切り・利確の置き直しが通らない（{moved.retcode} {moved.message}）")
    closed = trader.close_market(pos, settings.order.deviation_points, comment)
    if not closed.ok:
        out(f"NG: 閉じる注文が通らない（{closed.retcode} {closed.message}）。**MT5で、番号 {pos.ticket} を手で閉じてください**")
        return False
    deal = trader.closing_deal(pos.ticket)
    out(f"OK: 閉じた @ {closed.price or (deal.price if deal else '—')}"
        + ("" if deal is None else f"、損益 {deal.profit:+,.0f} {account.currency}（スプレッドのぶん）"))
    left = [p for p in trader.positions(magic) if p.comment == comment]
    if left:
        out(f"NG: ポジションが残っている（番号 {left[0].ticket}）。MT5で閉じてください")
        return False
    out("結果: " + ("OK（建てる・置き直す・閉じる が通った）" if ok else "NG（上の NG の行を確認）"))
    return ok


def main() -> None:
    from fxsys.execution.mt5_trader import RealMT5Trader

    p = argparse.ArgumentParser(description="I-01 発注の確認（デモ口座に最小ロットで1回建てて、すぐ閉じる）")
    p.add_argument("--symbol", default=None, help="確かめる銘柄（既定は売買するペアの最初）")
    p.add_argument("--yes", action="store_true", help="実際にデモ口座へ注文を送る")
    p.add_argument("--env", default=str(ROOT / ".env"), help=".env の場所")
    args = p.parse_args()
    cfg = load_config()
    settings = LiveSettings.from_config(cfg)
    symbol = args.symbol or settings.trade_symbols[0]
    if symbol not in settings.trade_symbols:
        sys.exit(f"銘柄は {settings.trade_symbols} のどれか")
    secrets = load_secrets(settings, Path(args.env))
    trader = RealMT5Trader(terminal_path=secrets.mt5_terminal_path, login=secrets.mt5_login,
                           password=secrets.mt5_password, server=secrets.mt5_server)
    try:
        ok = run_check_order(trader, settings, cfg, symbol, args.yes)
    finally:
        trader.close()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
