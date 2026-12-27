"""MT5の発注の入口（T15。デモ口座のみ）。決まりは docs/spec_orders.md。

**MT5に注文を送るコードは、このファイルだけに置く。** 読み取りの入口（mt5_reader.RealMT5）には足さない。
どの注文も、送る直前に口座の種類を読み直し、demo でなければ送らずに止まる（設定では外せない）。
実口座に発注する道は無い。

できること（これだけ）:
- 成行で建てる（損切りを必ず付ける。損切りの無い注文は送らない）
- 持っているポジションの損切り・利確を置き直す
- 持っているポジションを成行で全部閉じる
- 閉じたポジションの決済の約定を読む
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import pandas as pd

from fxsys.execution.mt5_reader import MT5Error, MT5Reader, Position, RealMT5, ensure_demo, server_to_utc

DEMO_ONLY = ("demo",)   # 設定からは変えられない
CLOSE_SL, CLOSE_TP, CLOSE_OTHER = "sl", "tp", "other"


class TradeError(MT5Error):
    """注文を送る前の点検で止まった（損切りが無い、ロットが0 など）。MT5には何も送っていない。"""


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float
    time: int   # サーバー時間の秒


@dataclass(frozen=True)
class TradeResult:
    ok: bool
    retcode: int
    message: str
    ticket: int | None = None   # 建てたポジションの番号（建てる注文のとき）
    volume: float = 0.0         # 約定したロット
    price: float = 0.0          # 約定価格（MT5が返さなければ 0）


@dataclass(frozen=True)
class ClosedDeal:
    ticket: int             # ポジションの番号
    price: float
    time: pd.Timestamp      # 決済の時刻（UTC）
    profit: float           # 口座の通貨。スワップと手数料を含む
    reason: str             # sl / tp / other（手動、このシステムの成行 など）


class MT5Trader(MT5Reader, Protocol):
    """読み取りに、発注を足した入口。本物（RealMT5Trader）と偽物（fake_trader.FakeTrader）が同じ形を持つ。"""

    def quote(self, symbol: str) -> Quote: ...

    def trade_allowed(self) -> bool:
        """MT5の自動売買が許可されているか（ボタンと口座の両方）。"""
        ...

    def open_market(self, symbol: str, side: int, volume: float, sl: float, tp: float, deviation_points: int,
                    magic: int, comment: str) -> TradeResult: ...

    def set_sl_tp(self, position: Position, sl: float, tp: float) -> TradeResult: ...

    def close_market(self, position: Position, deviation_points: int, comment: str) -> TradeResult: ...

    def closing_deal(self, ticket: int) -> ClosedDeal | None: ...


def check_open_request(side: int, volume: float, price: float, sl: float, tp: float) -> None:
    """建てる注文を送る前の点検。損切りが無い・向きが逆・ロットが0 なら TradeError。"""
    if side not in (1, -1):
        raise TradeError(f"向きが不正 ({side})")
    if not volume > 0:
        raise TradeError(f"ロットが正でない ({volume})")
    if not price > 0:
        raise TradeError(f"今の値が取れない ({price})")
    if not sl > 0 or (sl - price) * side >= 0:
        raise TradeError(f"損切りが無いか、向きが逆（値 {price}、損切り {sl}、向き {side}）")
    if tp and (tp - price) * side <= 0:
        raise TradeError(f"利確の向きが逆（値 {price}、利確 {tp}、向き {side}）")


class RealMT5Trader(RealMT5):
    """MetaTrader5 パッケージを通した発注。Windows のPCでだけ動く。デモ口座のみ。"""

    def _guard(self) -> None:
        """注文を送る直前に毎回呼ぶ。口座を読み直し、demo でなければ NotDemoAccountError。"""
        ensure_demo(self.account(), DEMO_ONLY)

    def quote(self, symbol: str) -> Quote:
        self._select(symbol)
        t = self._mt5.symbol_info_tick(symbol)
        if t is None:
            raise MT5Error(f"{symbol} の今の値が取れない: {self._mt5.last_error()}")
        return Quote(bid=float(t.bid), ask=float(t.ask), time=int(t.time))

    def trade_allowed(self) -> bool:
        term, acc = self._mt5.terminal_info(), self._mt5.account_info()
        if term is None or acc is None:
            raise MT5Error(f"MT5の状態が取れない: {self._mt5.last_error()}")
        return bool(term.trade_allowed) and bool(acc.trade_allowed) and bool(acc.trade_expert)

    def _filling(self, symbol: str) -> int:
        """銘柄が受け付ける約定の方式（filling_mode の 1=FOK、2=IOC）。どちらも無ければ RETURN。"""
        info = self._mt5.symbol_info(symbol)
        mode = int(getattr(info, "filling_mode", 0) or 0)
        if mode & 1:
            return self._mt5.ORDER_FILLING_FOK
        if mode & 2:
            return self._mt5.ORDER_FILLING_IOC
        return self._mt5.ORDER_FILLING_RETURN

    def _send(self, request: dict[str, Any]) -> Any:
        self._guard()
        res = self._mt5.order_send(request)
        if res is None:
            raise MT5Error(f"注文を送れない: {self._mt5.last_error()}")
        return res

    def _done(self, res: Any) -> bool:
        return int(res.retcode) in (self._mt5.TRADE_RETCODE_DONE, self._mt5.TRADE_RETCODE_DONE_PARTIAL)

    def open_market(self, symbol: str, side: int, volume: float, sl: float, tp: float, deviation_points: int,
                    magic: int, comment: str) -> TradeResult:
        self._guard()
        q = self.quote(symbol)
        price = q.ask if side > 0 else q.bid
        check_open_request(side, volume, price, sl, tp)
        res = self._send({
            "action": self._mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": float(volume),
            "type": self._mt5.ORDER_TYPE_BUY if side > 0 else self._mt5.ORDER_TYPE_SELL,
            "price": price, "sl": float(sl), "tp": float(tp or 0.0), "deviation": int(deviation_points),
            "magic": int(magic), "comment": comment, "type_time": self._mt5.ORDER_TIME_GTC,
            "type_filling": self._filling(symbol),
        })
        ok = self._done(res)
        # 両建てのできる口座では、建てた注文の番号がポジションの番号になる
        return TradeResult(ok=ok, retcode=int(res.retcode), message=str(res.comment),
                           ticket=int(res.order) if ok and int(res.order) else None,
                           volume=float(res.volume) if ok else 0.0, price=float(res.price) if ok else 0.0)

    def set_sl_tp(self, position: Position, sl: float, tp: float) -> TradeResult:
        if not sl > 0:
            raise TradeError("損切りを外す変更はしない")
        res = self._send({
            "action": self._mt5.TRADE_ACTION_SLTP, "symbol": position.symbol, "position": int(position.ticket),
            "sl": float(sl), "tp": float(tp or 0.0), "magic": int(position.magic),
        })
        return TradeResult(ok=self._done(res), retcode=int(res.retcode), message=str(res.comment),
                           ticket=position.ticket)

    def close_market(self, position: Position, deviation_points: int, comment: str) -> TradeResult:
        q = self.quote(position.symbol)
        res = self._send({
            "action": self._mt5.TRADE_ACTION_DEAL, "symbol": position.symbol, "volume": float(position.volume),
            "type": self._mt5.ORDER_TYPE_SELL if position.side > 0 else self._mt5.ORDER_TYPE_BUY,
            "position": int(position.ticket), "price": q.bid if position.side > 0 else q.ask,
            "deviation": int(deviation_points), "magic": int(position.magic), "comment": comment,
            "type_time": self._mt5.ORDER_TIME_GTC, "type_filling": self._filling(position.symbol),
        })
        ok = self._done(res)
        return TradeResult(ok=ok, retcode=int(res.retcode), message=str(res.comment), ticket=position.ticket,
                           volume=float(res.volume) if ok else 0.0, price=float(res.price) if ok else 0.0)

    def closing_deal(self, ticket: int) -> ClosedDeal | None:
        deals = self._mt5.history_deals_get(position=int(ticket))
        if deals is None:
            raise MT5Error(f"約定の履歴が取れない: {self._mt5.last_error()}")
        outs = [d for d in deals if int(d.entry) == self._mt5.DEAL_ENTRY_OUT]
        if not outs:
            return None
        last = max(outs, key=lambda d: int(d.time))
        reason = {self._mt5.DEAL_REASON_SL: CLOSE_SL, self._mt5.DEAL_REASON_TP: CLOSE_TP}.get(int(last.reason), CLOSE_OTHER)
        profit = sum(float(d.profit) + float(d.swap) + float(d.commission) for d in deals)
        return ClosedDeal(ticket=int(ticket), price=float(last.price), time=server_to_utc(int(last.time)),
                          profit=profit, reason=reason)
