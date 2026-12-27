"""発注もできる偽のMT5（T15）。クラウドのテストで、本物の RealMT5Trader の代わりに使う。

注文はすぐに約定する。テストから、次の注文を失敗させる・滑らせる・「返事は失敗だが実は約定していた」状況を作れる。
本物と同じく、口座が demo でなければどの注文も送らずに止まる。
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from fxsys.execution.fake_mt5 import FakeMT5
from fxsys.execution.mt5_reader import MT5Error, Position, ensure_demo
from fxsys.execution.mt5_trader import (
    CLOSE_OTHER,
    DEMO_ONLY,
    ClosedDeal,
    Quote,
    TradeResult,
    check_open_request,
)

RETCODE_DONE = 10009
RETCODE_REJECT = 10006


class FakeTrader(FakeMT5):
    """MT5Trader と同じ形の偽物。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.requests: list[dict[str, Any]] = []   # MT5に届いた注文（失敗したものも含む）
        self.prices: dict[str, float] = {}         # 今の値（中値）。無ければ最後に見える足の始値
        self.allowed = True
        self.fail_next: list[str] = []             # 次の注文から順に使う。"reject"=失敗、"ghost"=失敗と返すが約定している、"error"=例外
        self.slip_points = 0                       # 建てる注文の滑り（不利な向きのポイント数）
        self.fill_ratio = 1.0                      # 約定する割合（一部約定）
        self._next_ticket = 1000
        self._deals: dict[int, ClosedDeal] = {}

    # --- テスト用の操作 ---
    def set_price(self, symbol: str, mid: float) -> None:
        self.prices[symbol] = mid

    def hit_stop(self, ticket: int, reason: str, price: float | None = None) -> None:
        """MT5のサーバー側で損切り・利確に届いた状況を作る（ポジションが消え、決済の約定が残る）。"""
        pos = next(p for p in self._positions if p.ticket == ticket)
        self._positions = [p for p in self._positions if p.ticket != ticket]
        px = price if price is not None else (pos.sl if reason == "sl" else pos.tp)
        self._deals[ticket] = ClosedDeal(ticket, px, self.now_utc, self._profit(pos, px), reason)

    def _profit(self, pos: Position, price: float) -> float:
        info = self.symbol(pos.symbol)
        return (price - pos.price_open) * pos.side / info.tick_size * info.tick_value * pos.volume

    def _guard(self) -> None:
        ensure_demo(self.account(), DEMO_ONLY)

    def _outcome(self) -> str:
        return self.fail_next.pop(0) if self.fail_next else "ok"

    # --- MT5Trader ---
    def quote(self, symbol: str) -> Quote:
        info = self.symbol(symbol)
        mid = self.prices.get(symbol)
        if mid is None:
            b = self._bars[symbol]
            seen = b[b["time"] <= self.now_utc]
            if seen.empty:
                raise MT5Error(f"{symbol} の今の値が取れない")
            mid = float(seen.iloc[-1]["open"])
        half = info.spread_points * info.point / 2
        return Quote(bid=round(mid - half, info.digits), ask=round(mid + half, info.digits),
                     time=int(self.now_utc.timestamp()))

    def trade_allowed(self) -> bool:
        return self.allowed

    def open_market(self, symbol: str, side: int, volume: float, sl: float, tp: float, deviation_points: int,
                    magic: int, comment: str) -> TradeResult:
        self._guard()
        info = self.symbol(symbol)
        q = self.quote(symbol)
        price = q.ask if side > 0 else q.bid
        check_open_request(side, volume, price, sl, tp)
        outcome = self._outcome()
        self.requests.append({"kind": "open", "symbol": symbol, "side": side, "volume": volume, "sl": sl, "tp": tp,
                              "magic": magic, "comment": comment, "outcome": outcome})
        if outcome == "error":
            raise MT5Error("注文を送れない: (-10005, 'IPC timeout')")
        if outcome == "reject":
            return TradeResult(False, RETCODE_REJECT, "Request rejected")
        fill = round(price + side * self.slip_points * info.point, info.digits)
        vol = round(volume * self.fill_ratio, 2)
        self._next_ticket += 1
        self._positions.append(Position(
            ticket=self._next_ticket, symbol=symbol, side=side, volume=vol, price_open=fill, sl=sl, tp=tp or 0.0,
            time=self.now_utc, magic=magic, comment=comment, profit=0.0, swap=0.0))
        if outcome == "ghost":   # 約定したのに、返事は失敗
            return TradeResult(False, RETCODE_REJECT, "No connection")
        return TradeResult(True, RETCODE_DONE, "Request executed", ticket=self._next_ticket, volume=vol, price=fill)

    def set_sl_tp(self, position: Position, sl: float, tp: float) -> TradeResult:
        self._guard()
        outcome = self._outcome()
        self.requests.append({"kind": "sltp", "ticket": position.ticket, "sl": sl, "tp": tp, "outcome": outcome})
        if outcome != "ok":
            return TradeResult(False, RETCODE_REJECT, "Request rejected", ticket=position.ticket)
        self._positions = [replace(p, sl=sl, tp=tp or 0.0) if p.ticket == position.ticket else p
                           for p in self._positions]
        return TradeResult(True, RETCODE_DONE, "Request executed", ticket=position.ticket)

    def close_market(self, position: Position, deviation_points: int, comment: str) -> TradeResult:
        self._guard()
        outcome = self._outcome()
        self.requests.append({"kind": "close", "ticket": position.ticket, "symbol": position.symbol,
                              "volume": position.volume, "comment": comment, "outcome": outcome})
        if outcome == "error":
            raise MT5Error("注文を送れない: (-10005, 'IPC timeout')")
        if outcome != "ok":
            return TradeResult(False, RETCODE_REJECT, "Request rejected", ticket=position.ticket)
        q = self.quote(position.symbol)
        price = q.bid if position.side > 0 else q.ask
        self._positions = [p for p in self._positions if p.ticket != position.ticket]
        self._deals[position.ticket] = ClosedDeal(position.ticket, price, self.now_utc,
                                                  self._profit(position, price), CLOSE_OTHER)
        return TradeResult(True, RETCODE_DONE, "Request executed", ticket=position.ticket, volume=position.volume,
                           price=price)

    def closing_deal(self, ticket: int) -> ClosedDeal | None:
        return self._deals.get(int(ticket))

    def sent(self, kind: str | None = None) -> list[dict[str, Any]]:
        return [r for r in self.requests if kind is None or r["kind"] == kind]

