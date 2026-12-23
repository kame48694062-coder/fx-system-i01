"""MT5の入口（読み取りだけ）。T10、docs/spec_mt5_reader.md。

ここには発注・変更・決済の関数を置かない（発注はT15で別のファイルに作り、ユーザーがマージする）。
MT5とのやり取りは `MT5Reader` の形にそろえ、テストと空運転の確認では偽のMT5（fake_mt5.FakeMT5）に差し替える。

時刻: MT5の足の time は「サーバー時間をUTCとみなした秒」。XMのサーバー時間は、欧州の夏時間中が UTC+3、
それ以外が UTC+2（fx-strategy-data の scripts/sync_mt5.py と同じ規則。2026-12-15 確認）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import pandas as pd

from fxsys.data.bars import BAR_COLUMNS, HOUR

RATE_COLUMNS = ["time", "open", "high", "low", "close", "tick_volume", "spread", "real_volume"]
TRADE_MODES = {0: "demo", 1: "contest", 2: "real"}   # MT5の ACCOUNT_TRADE_MODE
_EU = ZoneInfo("Europe/London")   # 欧州の夏時間の切り替え（UTC 1時）を見るため
_H1_SEC = 3600


class MT5Error(RuntimeError):
    """MT5につながらない、または値が取れない。"""


class NotDemoAccountError(MT5Error):
    """口座の種類が demo でない。何もせず止まる（docs/spec_live.md 2章）。"""


def server_offset_hours(server_ts: int) -> int:
    """サーバー時間（UTCとみなした秒）から、その時刻のサーバー時間とUTCのずれ（時間）を返す。"""
    approx_utc = datetime.fromtimestamp(int(server_ts) - 2 * _H1_SEC, tz=timezone.utc)
    return 3 if approx_utc.astimezone(_EU).dst() != timedelta(0) else 2


def server_to_utc(server_ts: int) -> pd.Timestamp:
    """サーバー時間（UTCとみなした秒）を UTC の時刻にする。"""
    return pd.Timestamp(int(server_ts) - server_offset_hours(server_ts) * _H1_SEC, unit="s", tz="UTC")


@dataclass(frozen=True)
class AccountInfo:
    trade_mode: str            # demo / contest / real
    server: str
    currency: str
    balance: float
    equity: float
    margin_free: float
    leverage: int
    login: int | None = field(repr=False, default=None)   # 表示やログに出さない

    @property
    def is_demo(self) -> bool:
        return self.trade_mode == "demo"


@dataclass(frozen=True)
class SymbolInfo:
    name: str
    digits: int
    point: float
    spread_points: int
    contract_size: float
    volume_min: float
    volume_step: float
    volume_max: float
    tick_value: float          # 1ロットが tick_size 動いたときの損益（口座の通貨）
    tick_size: float
    stops_level_points: int
    currency_base: str
    currency_profit: str


@dataclass(frozen=True)
class Position:
    ticket: int
    symbol: str
    side: int                  # 買い +1、売り −1
    volume: float
    price_open: float
    sl: float
    tp: float
    time: pd.Timestamp         # 建てた時刻（UTC）
    magic: int
    comment: str
    profit: float
    swap: float


class MT5Reader(Protocol):
    """MT5から読むだけの入口。本物（RealMT5）と偽物（FakeMT5）が同じ形を持つ。"""

    def account(self) -> AccountInfo: ...

    def symbol(self, name: str) -> SymbolInfo: ...

    def positions(self, magic: int | None = None) -> list[Position]: ...

    def rates_h1(self, symbol: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
        """H1の足（動いている途中の足を含みうる）。列は RATE_COLUMNS、time はサーバー時間の秒。"""
        ...

    def tick_time(self, symbol: str) -> int | None:
        """最後の値動きの時刻（サーバー時間の秒）。取れなければ None。"""
        ...

    def close(self) -> None: ...


def ensure_demo(account: AccountInfo, allowed: tuple[str, ...] = ("demo",)) -> None:
    """口座の種類が demo でなければ NotDemoAccountError。起動時と発注の直前に呼ぶ。"""
    if account.trade_mode not in allowed:
        raise NotDemoAccountError(f"口座の種類が {account.trade_mode}（demo 以外）なので止まる")


def rates_to_bars(rates: pd.DataFrame, now_utc: pd.Timestamp) -> pd.DataFrame:
    """MT5の足を、履歴（data/processed の H1）と同じ形にする。

    - time は足の始まり（UTC）、server_time は同じ足のサーバー時間
    - 終わりが now_utc より後の足（動いている途中の足）は落とす。判定は確定足だけで行う
    """
    missing = [c for c in RATE_COLUMNS[:-1] if c not in rates.columns]
    if missing:
        raise MT5Error(f"足の列がない {missing}")
    if rates.empty:
        return _empty_bars()
    ts = rates["time"].astype("int64")
    off = ts.map(server_offset_hours)
    out = pd.DataFrame(
        {
            "time": pd.to_datetime(ts - off * _H1_SEC, unit="s", utc=True).astype("datetime64[ns, UTC]"),
            "server_time": pd.to_datetime(ts, unit="s").astype("datetime64[ns]"),
            "open": rates["open"].astype("float64").to_numpy(),
            "high": rates["high"].astype("float64").to_numpy(),
            "low": rates["low"].astype("float64").to_numpy(),
            "close": rates["close"].astype("float64").to_numpy(),
            "tick_volume": rates["tick_volume"].astype("int64").to_numpy(),
            "spread": rates["spread"].astype("int64").to_numpy(),
            "n_h1": 1,
        }
    )
    out = out.drop_duplicates("time").sort_values("time")
    out = out[out["time"] + HOUR <= pd.Timestamp(now_utc)]
    return out[BAR_COLUMNS].reset_index(drop=True)


def _empty_bars() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": pd.Series(dtype="datetime64[ns, UTC]"),
            "server_time": pd.Series(dtype="datetime64[ns]"),
            **{c: pd.Series(dtype="float64") for c in ("open", "high", "low", "close")},
            **{c: pd.Series(dtype="int64") for c in ("tick_volume", "spread", "n_h1")},
        }
    )[BAR_COLUMNS]


def clock_skew_seconds(reader: MT5Reader, symbol: str, now_utc: pd.Timestamp) -> float | None:
    """PCの時計と、MT5の最後の値動きの時刻の差（秒。正ならPCが進んでいる）。

    市場が動いている時間帯なら数秒以内になる。週末や休場では大きくなるので、起動時の点検（T14）は
    取引時間内にだけ判定する。
    """
    t = reader.tick_time(symbol)
    if t is None:
        return None
    return float((pd.Timestamp(now_utc) - server_to_utc(t)).total_seconds())


class RealMT5:
    """MetaTrader5 パッケージを通した読み取り。Windows のPCでだけ動く。

    使うのは initialize・shutdown・account_info・symbol_select・symbol_info・symbol_info_tick・
    copy_rates_range・positions_get だけ。
    """

    def __init__(self, module: Any | None = None, terminal_path: str | None = None, login: int | None = None,
                 password: str | None = None, server: str | None = None) -> None:
        if module is None:
            import MetaTrader5 as module   # Windows のみ。クラウドのテストでは module を渡す
        self._mt5 = module
        kwargs: dict[str, Any] = {}
        if terminal_path:
            kwargs["path"] = terminal_path
        if login and password and server:   # 無ければ、MT5で今ログインしている口座につながる
            kwargs.update(login=int(login), password=password, server=server)
        if not self._mt5.initialize(**kwargs):
            raise MT5Error(f"MT5につながらない: {self._mt5.last_error()}")
        self._selected: set[str] = set()

    def account(self) -> AccountInfo:
        a = self._mt5.account_info()
        if a is None:
            raise MT5Error(f"口座の情報が取れない: {self._mt5.last_error()}")
        return AccountInfo(
            trade_mode=TRADE_MODES.get(int(a.trade_mode), f"unknown({a.trade_mode})"), server=str(a.server),
            currency=str(a.currency), balance=float(a.balance), equity=float(a.equity),
            margin_free=float(a.margin_free), leverage=int(a.leverage), login=int(a.login),
        )

    def _select(self, name: str) -> None:
        if name not in self._selected:
            if not self._mt5.symbol_select(name, True):   # 気配値表示に出す（足を取るのに要る）
                raise MT5Error(f"銘柄 {name} が選べない: {self._mt5.last_error()}")
            self._selected.add(name)

    def symbol(self, name: str) -> SymbolInfo:
        self._select(name)
        i = self._mt5.symbol_info(name)
        if i is None:
            raise MT5Error(f"銘柄 {name} の情報が取れない: {self._mt5.last_error()}")
        return SymbolInfo(
            name=str(i.name), digits=int(i.digits), point=float(i.point), spread_points=int(i.spread),
            contract_size=float(i.trade_contract_size), volume_min=float(i.volume_min),
            volume_step=float(i.volume_step), volume_max=float(i.volume_max),
            tick_value=float(i.trade_tick_value), tick_size=float(i.trade_tick_size),
            stops_level_points=int(i.trade_stops_level), currency_base=str(i.currency_base),
            currency_profit=str(i.currency_profit),
        )

    def positions(self, magic: int | None = None) -> list[Position]:
        res = self._mt5.positions_get()
        if res is None:
            raise MT5Error(f"ポジションが取れない: {self._mt5.last_error()}")
        out = [
            Position(
                ticket=int(p.ticket), symbol=str(p.symbol), side=1 if int(p.type) == 0 else -1,
                volume=float(p.volume), price_open=float(p.price_open), sl=float(p.sl), tp=float(p.tp),
                time=server_to_utc(int(p.time)), magic=int(p.magic), comment=str(p.comment),
                profit=float(p.profit), swap=float(p.swap),
            )
            for p in res
        ]
        return out if magic is None else [p for p in out if p.magic == magic]

    def rates_h1(self, symbol: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
        self._select(symbol)
        a = pd.Timestamp(start_utc).to_pydatetime()
        b = pd.Timestamp(end_utc).to_pydatetime()
        r = self._mt5.copy_rates_range(symbol, self._mt5.TIMEFRAME_H1, a, b)
        if r is None:
            raise MT5Error(f"{symbol} の足が取れない: {self._mt5.last_error()}")
        df = pd.DataFrame(r)
        if df.empty:
            return pd.DataFrame(columns=RATE_COLUMNS)
        if "real_volume" not in df.columns:
            df["real_volume"] = 0
        return df[RATE_COLUMNS].drop_duplicates("time").sort_values("time").reset_index(drop=True)

    def tick_time(self, symbol: str) -> int | None:
        self._select(symbol)
        t = self._mt5.symbol_info_tick(symbol)
        return None if t is None else int(t.time)

    def close(self) -> None:
        self._mt5.shutdown()
