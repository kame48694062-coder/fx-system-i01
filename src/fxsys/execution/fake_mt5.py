"""偽のMT5（T10）。クラウドのテストと、過去の足を1本ずつ与える確認（T11）で本物の代わりに使う。

手持ちの足（data/processed と同じ形のH1）を入れておき、時計（now_utc）を進めると、
その時刻までの足だけがMT5から見える。動いている途中の足も、本物と同じように返す。
発注の関数は無い。
"""
from __future__ import annotations

from typing import Mapping

import pandas as pd

from fxsys.data.bars import HOUR
from fxsys.execution.mt5_reader import RATE_COLUMNS, AccountInfo, MT5Error, Position, SymbolInfo

_EPOCH = pd.Timestamp("1970-01-01")


def default_symbol_info(name: str) -> SymbolInfo:
    """XMのスタンダード口座に近い値（fx-strategy-data の meta.json: 1ロット10万通貨）。"""
    jpy = name.endswith("JPY")
    return SymbolInfo(
        name=name, digits=3 if jpy else 5, point=0.001 if jpy else 0.00001, spread_points=20,
        contract_size=100000.0, volume_min=0.01, volume_step=0.01, volume_max=50.0,
        tick_value=100.0 if jpy else 160.0, tick_size=0.001 if jpy else 0.00001, stops_level_points=0,
        currency_base=name[:3], currency_profit=name[3:],
    )


class FakeMT5:
    """MT5Reader と同じ形の偽物。"""

    def __init__(self, bars: Mapping[str, pd.DataFrame], now_utc: pd.Timestamp, trade_mode: str = "demo",
                 balance: float = 5_000_000.0, currency: str = "JPY",
                 symbols: Mapping[str, SymbolInfo] | None = None) -> None:
        self._bars = {s: b.sort_values("time").reset_index(drop=True) for s, b in bars.items()}
        self.now_utc = pd.Timestamp(now_utc)
        self.trade_mode = trade_mode
        self.balance = balance
        self.equity = balance
        self.currency = currency
        self._symbols = dict(symbols or {})
        self._positions: list[Position] = []
        self.closed = False

    # --- テスト用の操作 ---
    def advance(self, now_utc: pd.Timestamp) -> None:
        self.now_utc = pd.Timestamp(now_utc)

    def drop_bars(self, symbol: str, times: list[pd.Timestamp]) -> None:
        """MT5側で足が欠けている状況を作る。"""
        b = self._bars[symbol]
        self._bars[symbol] = b[~b["time"].isin(pd.DatetimeIndex(times))].reset_index(drop=True)

    def revise_bar(self, symbol: str, time: pd.Timestamp, **values: float) -> None:
        """MT5側で過去の足の値が変わった状況を作る。"""
        b = self._bars[symbol]
        for k, v in values.items():
            b.loc[b["time"] == pd.Timestamp(time), k] = v

    def set_positions(self, positions: list[Position]) -> None:
        self._positions = list(positions)

    # --- MT5Reader ---
    def account(self) -> AccountInfo:
        return AccountInfo(trade_mode=self.trade_mode, server="Fake-MT5", currency=self.currency,
                           balance=self.balance, equity=self.equity, margin_free=self.equity, leverage=1000, login=0)

    def symbol(self, name: str) -> SymbolInfo:
        if name not in self._bars:
            raise MT5Error(f"銘柄 {name} が無い")
        return self._symbols.get(name) or default_symbol_info(name)

    def positions(self, magic: int | None = None) -> list[Position]:
        return [p for p in self._positions if magic is None or p.magic == magic]

    def rates_h1(self, symbol: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
        if symbol not in self._bars:
            raise MT5Error(f"銘柄 {symbol} が無い")
        b = self._bars[symbol]
        b = b[(b["time"] >= pd.Timestamp(start_utc)) & (b["time"] <= pd.Timestamp(end_utc)) & (b["time"] <= self.now_utc)]
        if b.empty:
            return pd.DataFrame(columns=RATE_COLUMNS)
        out = pd.DataFrame(
            {
                "time": ((b["server_time"] - _EPOCH) // pd.Timedelta(seconds=1)).astype("int64"),
                "open": b["open"], "high": b["high"], "low": b["low"], "close": b["close"],
                "tick_volume": b["tick_volume"], "spread": b["spread"], "real_volume": 0,
            }
        ).reset_index(drop=True)
        forming = (b["time"] + HOUR > self.now_utc).to_numpy()
        if forming.any():   # 動いている途中の足は、まだ始値しか分からない形で返す（使ってはいけない値）
            for c in ("high", "low", "close"):
                out.loc[forming, c] = out.loc[forming, "open"]
            out.loc[forming, "tick_volume"] = 1
        return out[RATE_COLUMNS]

    def tick_time(self, symbol: str) -> int | None:
        b = self._bars.get(symbol)
        if b is None:
            return None
        seen = b[b["time"] <= self.now_utc]
        if seen.empty:
            return None
        last = seen.iloc[-1]
        offset = last["server_time"] - last["time"].tz_localize(None)
        # 最後の足がまだ動いていれば今の時刻、確定していればその足の終わり（週末・休場）
        t = min(self.now_utc, last["time"] + HOUR).tz_localize(None) + offset
        return int((t - _EPOCH) // pd.Timedelta(seconds=1))

    def close(self) -> None:
        self.closed = True
