"""T10: MT5の入口（読み取りだけ）、偽のMT5、時刻の変換。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fxsys.config import ROOT, load_config
from fxsys.data.bars import BAR_COLUMNS, HOUR
from fxsys.data.ingest import load_bars
from fxsys.execution.fake_mt5 import FakeMT5
from fxsys.execution.mt5_reader import (
    RATE_COLUMNS,
    AccountInfo,
    MT5Error,
    NotDemoAccountError,
    RealMT5,
    clock_skew_seconds,
    ensure_demo,
    rates_to_bars,
    server_offset_hours,
    server_to_utc,
)

SYMBOLS = load_config()["data"]["symbols"]
EPOCH = pd.Timestamp("1970-01-01")


def _server_ts(bars: pd.DataFrame) -> pd.Series:
    return ((bars["server_time"] - EPOCH) // pd.Timedelta(seconds=1)).astype("int64")


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_server_offset_matches_all_history(symbol):
    """2019年からの全部の足で、規則から出したずれが元データの server_time − time と同じ（夏時間の切り替えを含む）。"""
    bars = load_bars(symbol, "H1")
    ts = _server_ts(bars)
    expected = ((bars["server_time"] - bars["time"].dt.tz_localize(None)) / HOUR).astype(int)
    got = ts.map(server_offset_hours)
    assert set(expected.unique()) == {2, 3}
    assert (got.to_numpy() == expected.to_numpy()).all()


def test_server_offset_at_dst_switch():
    # 欧州の夏時間は 2026-03-29 01:00 UTC に始まり、2026-10-25 01:00 UTC に終わる
    def ts(s):
        return int((pd.Timestamp(s) - EPOCH) // pd.Timedelta(seconds=1))

    assert server_offset_hours(ts("2026-03-29 02:00")) == 2   # UTC 00:00
    assert server_offset_hours(ts("2026-03-29 04:00")) == 3   # UTC 01:00
    # 切り替えは日曜の未明で、市場は閉じている。前の金曜の終わりは UTC+3、次の月曜の始まりは UTC+2
    assert server_offset_hours(ts("2026-10-23 23:00")) == 3
    assert server_offset_hours(ts("2026-10-26 00:00")) == 2
    assert server_to_utc(ts("2026-07-01 12:00")) == pd.Timestamp("2026-07-01 09:00", tz="UTC")
    assert server_to_utc(ts("2026-12-01 12:00")) == pd.Timestamp("2026-12-01 10:00", tz="UTC")


def test_rates_to_bars_roundtrip_and_drops_forming_bar():
    bars = load_bars("USDJPY", "H1").iloc[-300:].reset_index(drop=True)
    now = bars["time"].iloc[-1] + pd.Timedelta(minutes=20, seconds=20)   # 最後の足はまだ動いている
    fake = FakeMT5({"USDJPY": bars}, now)
    rates = fake.rates_h1("USDJPY", bars["time"].iloc[0], now + pd.Timedelta(days=1))
    assert list(rates.columns) == RATE_COLUMNS and len(rates) == 300
    got = rates_to_bars(rates, now)
    pd.testing.assert_frame_equal(got, bars.iloc[:-1][BAR_COLUMNS].reset_index(drop=True))
    # 足が閉じた瞬間からは確定足として入る
    fake.advance(bars["time"].iloc[-1] + HOUR)
    got = rates_to_bars(fake.rates_h1("USDJPY", bars["time"].iloc[0], fake.now_utc), fake.now_utc)
    pd.testing.assert_frame_equal(got, bars[BAR_COLUMNS])


def test_rates_to_bars_empty_and_bad_columns():
    out = rates_to_bars(pd.DataFrame(columns=RATE_COLUMNS), pd.Timestamp("2026-12-01", tz="UTC"))
    assert list(out.columns) == BAR_COLUMNS and out.empty
    with pytest.raises(MT5Error):
        rates_to_bars(pd.DataFrame({"time": [0]}), pd.Timestamp("2026-12-01", tz="UTC"))


def test_ensure_demo():
    acc = FakeMT5({}, pd.Timestamp("2026-12-01", tz="UTC")).account()
    ensure_demo(acc)
    for mode in ("real", "contest", "unknown(9)"):
        bad = AccountInfo(trade_mode=mode, server="x", currency="JPY", balance=1.0, equity=1.0, margin_free=1.0, leverage=1)
        with pytest.raises(NotDemoAccountError):
            ensure_demo(bad)
    assert "login" not in repr(AccountInfo("demo", "x", "JPY", 1.0, 1.0, 1.0, 1, login=12345678))


def test_clock_skew():
    bars = load_bars("USDJPY", "H1").iloc[-50:].reset_index(drop=True)
    now = bars["time"].iloc[-1] + pd.Timedelta(minutes=5)
    fake = FakeMT5({"USDJPY": bars}, now)
    assert clock_skew_seconds(fake, "USDJPY", now) == 0.0
    assert clock_skew_seconds(fake, "USDJPY", now + pd.Timedelta(seconds=90)) == 90.0
    assert clock_skew_seconds(fake, "XXXJPY", now) is None


# --- 本物の入口（RealMT5）を、MetaTrader5 パッケージの代わりの偽モジュールで確かめる ---
class StubModule:
    """MetaTrader5 パッケージのうち、読み取りに使う関数だけを持つ。発注の関数は持たない（呼べば AttributeError）。"""

    TIMEFRAME_H1 = 16385

    def __init__(self, init_ok=True, trade_mode=0):
        self.init_ok, self.trade_mode = init_ok, trade_mode
        self.calls: list[tuple] = []

    def initialize(self, **kw):
        self.calls.append(("initialize", kw))
        return self.init_ok

    def last_error(self):
        return (-1, "stub")

    def shutdown(self):
        self.calls.append(("shutdown",))

    def account_info(self):
        return SimpleNamespace(login=123, trade_mode=self.trade_mode, server="XMTrading-MT5 3", currency="JPY",
                               balance=5_000_000.0, equity=4_990_000.0, margin_free=4_900_000.0, leverage=1000)

    def symbol_select(self, name, enable):
        self.calls.append(("symbol_select", name, enable))
        return name != "NOPE"

    def symbol_info(self, name):
        return SimpleNamespace(name=name, digits=3, point=0.001, spread=20, trade_contract_size=100000.0,
                               volume_min=0.01, volume_step=0.01, volume_max=50.0, trade_tick_value=100.0,
                               trade_tick_size=0.001, trade_stops_level=0, currency_base="USD", currency_profit="JPY")

    def symbol_info_tick(self, name):
        return SimpleNamespace(time=1_797_000_000, bid=1.0, ask=1.0)

    def positions_get(self):
        ts = int((pd.Timestamp("2026-07-01 12:00") - EPOCH) // pd.Timedelta(seconds=1))
        mk = lambda ticket, typ, magic: SimpleNamespace(  # noqa: E731
            ticket=ticket, symbol="USDJPY", type=typ, volume=0.14, price_open=160.0, sl=159.0, tp=163.0, time=ts,
            magic=magic, comment="I01 S07", profit=-12.0, swap=0.0)
        return (mk(1, 0, 10101), mk(2, 1, 999))

    def copy_rates_range(self, symbol, tf, a, b):
        self.calls.append(("copy_rates_range", symbol, tf, a, b))
        dt = np.dtype([("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
                       ("tick_volume", "u8"), ("spread", "i4"), ("real_volume", "u8")])
        t0 = int((pd.Timestamp("2026-12-01 12:00") - EPOCH) // pd.Timedelta(seconds=1))
        return np.array([(t0 + 3600, 2, 3, 1, 2, 10, 20, 0), (t0, 1, 2, 1, 2, 10, 20, 0)], dtype=dt)


def test_real_reader_maps_fields():
    m = StubModule()
    r = RealMT5(module=m, terminal_path=r"C:\mt5\terminal64.exe", login=123, password="pw", server="srv")
    assert m.calls[0] == ("initialize", {"path": r"C:\mt5\terminal64.exe", "login": 123, "password": "pw", "server": "srv"})
    acc = r.account()
    assert acc.is_demo and acc.currency == "JPY" and acc.balance == 5_000_000.0 and acc.equity == 4_990_000.0
    s = r.symbol("USDJPY")
    assert (s.volume_min, s.volume_step, s.contract_size, s.tick_value) == (0.01, 0.01, 100000.0, 100.0)
    pos = r.positions()
    assert [(p.ticket, p.side) for p in pos] == [(1, 1), (2, -1)]
    assert pos[0].time == pd.Timestamp("2026-07-01 09:00", tz="UTC")   # 夏は UTC+3
    assert [p.ticket for p in r.positions(magic=10101)] == [1]
    start, end = pd.Timestamp("2026-12-01", tz="UTC"), pd.Timestamp("2026-12-02", tz="UTC")
    rates = r.rates_h1("USDJPY", start, end)
    assert list(rates.columns) == RATE_COLUMNS and rates["time"].is_monotonic_increasing
    bars = rates_to_bars(rates, end)
    assert list(bars["time"]) == [pd.Timestamp("2026-12-01 10:00", tz="UTC"), pd.Timestamp("2026-12-01 11:00", tz="UTC")]
    assert r.tick_time("USDJPY") == 1_797_000_000
    r.close()
    assert m.calls[-1] == ("shutdown",)


def test_real_reader_without_login_attaches_to_terminal():
    m = StubModule()
    RealMT5(module=m)
    assert m.calls[0] == ("initialize", {})


def test_real_reader_errors():
    with pytest.raises(MT5Error):
        RealMT5(module=StubModule(init_ok=False))
    r = RealMT5(module=StubModule(trade_mode=2))
    assert r.account().trade_mode == "real"
    with pytest.raises(NotDemoAccountError):
        ensure_demo(r.account())
    with pytest.raises(MT5Error):
        r.symbol("NOPE")


def test_no_order_functions_in_reader_and_fake():
    """読み取りの入口と偽のMT5には、発注・変更・決済の関数が無い。

    T15で発注の入口（mt5_trader.py）を足した。注文を送る呼び出しがそのファイルだけにあることは
    tests/test_live_orders.py の test_order_calls_live_only_in_the_trader_file で確かめる。
    """
    banned = ("order_send", "order_check", "TRADE_ACTION", "ORDER_TYPE", "order_calc")
    for name in ("mt5_reader.py", "fake_mt5.py", "history.py", "hourly.py", "ledger.py"):
        text = (Path(ROOT) / "src" / "fxsys" / "execution" / name).read_text(encoding="utf-8")
        for word in banned:
            assert word not in text, f"{name} に {word} がある"
    for cls in (RealMT5, FakeMT5):
        names = [n for n in dir(cls) if not n.startswith("_")]
        assert not [n for n in names if any(w in n.lower() for w in ("order", "send", "buy", "sell", "close_position", "modify"))]
