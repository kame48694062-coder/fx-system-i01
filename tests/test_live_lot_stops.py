"""T12: ロットの計算（手計算と一致）と、有効証拠金での停止（停止がかかる）。"""
from __future__ import annotations

import dataclasses
import json

import pandas as pd
import pytest

from fxsys.config import load_config
from fxsys.data.bars import HOUR
from fxsys.data.calendar import load_calendar
from fxsys.data.ingest import load_bars
from fxsys.execution.fake_mt5 import FakeMT5, default_symbol_info
from fxsys.execution.history import history_path
from fxsys.execution.hourly import BLOCK_CALENDAR, LOT_COLUMNS, describe, run_hourly, size_and_block, split_actions
from fxsys.execution.ledger import EVENT_ENTER
from fxsys.execution.mt5_reader import AccountInfo
from fxsys.execution.settings import LiveSettings, LotRules
from fxsys.execution.sizing import (
    BELOW_MIN,
    SizingError,
    account_basis,
    calc_lot,
    lot_grid,
    pip_value_per_lot,
)
from fxsys.execution.stops import (
    STOP_DAILY,
    STOP_HALT,
    STOP_MONTHLY,
    StopStateError,
    clear_halt,
    evaluate,
    load_state,
    state_path,
    update_stops,
)
from fxsys.risk.portfolio import RiskLimits

CFG = load_config()
SETTINGS = LiveSettings.from_config(CFG)
LIMITS = RiskLimits.from_config(CFG)
RULES = SETTINGS.lot
RISK = CFG["risk"]["risk_per_trade"]
USDJPY = default_symbol_info("USDJPY")
EURUSD = dataclasses.replace(default_symbol_info("EURUSD"), tick_value=161.7)   # 2026-12-24 のPCでの確認の値
DELAY = pd.Timedelta(seconds=SETTINGS.delay_after_close_sec)


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def acct(equity: float, balance: float | None = None, currency: str = "JPY") -> AccountInfo:
    return AccountInfo(trade_mode="demo", server="Fake", currency=currency,
                       balance=equity if balance is None else balance, equity=equity, margin_free=equity,
                       leverage=1000)


# --- ロット ---
def test_pip_value():
    assert pip_value_per_lot(USDJPY, 0.01) == pytest.approx(1000.0)     # 1ロット10万通貨で1pip＝1,000円
    assert pip_value_per_lot(EURUSD, 0.0001) == pytest.approx(1617.0)   # USDJPYのレートで動く
    with pytest.raises(SizingError):
        pip_value_per_lot(dataclasses.replace(USDJPY, tick_value=0.0), 0.01)


@pytest.mark.parametrize(
    "balance, sl_pips, lot, risk_money",
    [
        # 手計算: 500万円 × 0.3% = 15,000円。÷（損切り幅 × 1,000円）を 0.01 の刻みに切り捨て
        (5_000_000, 107.0, 0.14, 14_980.0),    # 0.1401… → 0.14（docs/spec_live.md 7章の例）
        (5_000_000, 30.0, 0.50, 15_000.0),     # ちょうど 0.50
        (5_000_000, 9.0, 1.66, 14_940.0),      # 1.666… → 1.66（四捨五入なら 1.67）
        (5_000_000, 337.0, 0.04, 13_480.0),    # 0.0445… → 0.04
        (3_000_000, 107.0, 0.08, 8_560.0),     # 9,000円 ÷ 107,000 = 0.0841… → 0.08（docs/spec_P2.md の例）
        (5_000_000, 150.0, 0.10, 15_000.0),    # ちょうど 0.10（誤差で 0.09 にならない）
    ],
)
def test_lot_matches_hand_calculation(balance, sl_pips, lot, risk_money):
    r = calc_lot(balance, RISK, sl_pips, USDJPY, 0.01, RULES)
    assert r.lot == pytest.approx(lot, abs=1e-12) and r.skip_reason == ""
    assert r.risk_money == pytest.approx(risk_money)
    assert r.risk_target == pytest.approx(balance * RISK)
    assert r.risk_money <= r.risk_target + 1e-6          # 切り捨てなので、リスクは設定を超えない
    assert r.risk_target - r.risk_money < 0.01 * sl_pips * 1000 + 1e-6   # 差は1刻みぶん未満


def test_lot_is_never_rounded_up():
    for sl in (9.0, 12.3, 27.7, 45.1, 88.8, 107.0, 213.4, 337.0):
        for bal in (300_000, 3_000_000, 5_000_000, 5_123_456):
            r = calc_lot(bal, RISK, sl, USDJPY, 0.01, RULES)
            assert r.lot * sl * 1000 <= bal * RISK + 1e-6
            assert round(r.lot * 100) == pytest.approx(r.lot * 100, abs=1e-9)   # 0.01 の刻みの上


def test_lot_below_minimum_is_skipped():
    r = calc_lot(8_000, RISK, 30.0, USDJPY, 0.01, RULES)   # 24円 ÷ 30,000円 = 0.0008 ロット
    assert r.lot == 0.0 and r.skip_reason == BELOW_MIN and r.risk_money == 0.0
    r = calc_lot(360_000, RISK, 107.0, USDJPY, 0.01, RULES)   # 1,080円 ÷ 107,000 = 0.01009… → 0.01
    assert r.lot == pytest.approx(0.01) and r.skip_reason == ""
    r = calc_lot(350_000, RISK, 107.0, USDJPY, 0.01, RULES)   # 0.0098 → 最小に届かない（切り上げない）
    assert r.lot == 0.0 and r.skip_reason == BELOW_MIN


def test_lot_uses_symbol_limits():
    big_min = dataclasses.replace(USDJPY, volume_min=0.1)          # 銘柄の最小が設定よりきびしい
    assert calc_lot(5_000_000, RISK, 200.0, big_min, 0.01, RULES).skip_reason == BELOW_MIN   # 0.07 < 0.1
    capped = calc_lot(5_000_000_000, RISK, 9.0, USDJPY, 0.01, RULES)   # 1,666ロット → 最大50
    assert capped.lot == 50.0 and capped.capped
    coarse = dataclasses.replace(USDJPY, volume_step=0.03)
    with pytest.raises(SizingError, match="刻み"):
        lot_grid(coarse, RULES)
    step10 = LotRules(min_lot=0.1, lot_step=0.1, rounding="floor", below_min="skip", risk_basis="balance")
    assert calc_lot(5_000_000, RISK, 107.0, USDJPY, 0.01, step10).lot == pytest.approx(0.1)


def test_lot_other_quote_currency():
    r = calc_lot(5_000_000, RISK, 25.0, EURUSD, 0.0001, RULES)   # 15,000 ÷ (25 × 1,617) = 0.371… → 0.37
    assert r.lot == pytest.approx(0.37) and r.risk_money == pytest.approx(0.37 * 25 * 1617)


def test_lot_rejects_bad_input():
    for sl in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(SizingError):
            calc_lot(5_000_000, RISK, sl, USDJPY, 0.01, RULES)
    with pytest.raises(SizingError):
        calc_lot(0.0, RISK, 30.0, USDJPY, 0.01, RULES)
    with pytest.raises(SizingError):
        calc_lot(5_000_000, 1.5, 30.0, USDJPY, 0.01, RULES)
    up = dataclasses.replace(RULES, rounding="round")
    with pytest.raises(SizingError):
        calc_lot(5_000_000, RISK, 30.0, USDJPY, 0.01, up)


def test_account_basis():
    a = acct(equity=4_900_000, balance=5_000_000)
    assert account_basis(a, RULES) == 5_000_000   # config は balance
    assert account_basis(a, dataclasses.replace(RULES, risk_basis="equity")) == 4_900_000


# --- 有効証拠金での停止 ---
T0 = ts("2026-12-01 00:00:20")   # 火曜。取引日は NY17時（22時UTC）に変わる


def test_stops_first_run_and_no_stop():
    state, st = evaluate(None, acct(5_000_000), T0, LIMITS, "equity")
    assert st.block_reason == "" and st.day == "2026-12-01" and st.drawdown == 0
    assert state.day_start == state.month_start == state.peak == 5_000_000
    state, st = evaluate(state, acct(4_900_000), T0 + HOUR, LIMITS, "equity")   # −2%: まだ止めない
    assert st.block_reason == "" and st.day_change == pytest.approx(-0.02)


def test_daily_stop_triggers_latches_and_resets_next_day():
    state, _ = evaluate(None, acct(5_000_000), T0, LIMITS, "equity")
    state, st = evaluate(state, acct(4_850_000), T0 + HOUR, LIMITS, "equity")   # ちょうど −3%
    assert st.daily_stop and st.block_reason == STOP_DAILY
    state, st = evaluate(state, acct(4_990_000), T0 + 2 * HOUR, LIMITS, "equity")   # 戻っても、その日は止めたまま
    assert st.daily_stop and st.block_reason == STOP_DAILY
    state, st = evaluate(state, acct(4_990_000), ts("2026-12-01 21:00:20"), LIMITS, "equity")   # NY16時: 同じ取引日
    assert st.daily_stop and st.day == "2026-12-01"
    state, st = evaluate(state, acct(4_990_000), ts("2026-12-01 22:00:20"), LIMITS, "equity")   # NY17時: 翌取引日
    assert not st.daily_stop and st.block_reason == "" and st.day == "2026-12-02"
    assert state.day_start == 4_990_000 and state.month_start == 5_000_000


def test_daily_stop_uses_unrealized_loss():
    """含み損だけで止まる（残高は変わっていない）。basis が balance なら止まらない。"""
    state, _ = evaluate(None, acct(5_000_000), T0, LIMITS, "equity")
    _, st = evaluate(state, acct(equity=4_800_000, balance=5_000_000), T0 + HOUR, LIMITS, "equity")
    assert st.block_reason == STOP_DAILY
    state_b, _ = evaluate(None, acct(5_000_000), T0, LIMITS, "balance")
    _, st_b = evaluate(state_b, acct(equity=4_800_000, balance=5_000_000), T0 + HOUR, LIMITS, "balance")
    assert st_b.block_reason == ""


def test_monthly_stop_triggers_and_resets_next_month():
    state, _ = evaluate(None, acct(5_000_000), T0, LIMITS, "equity")
    t = T0
    for eq in (4_900_000, 4_800_000, 4_710_000):   # 1日 −2% ずつ（日次の停止はかからない）
        t += pd.Timedelta(days=1)
        state, st = evaluate(state, acct(eq), t, LIMITS, "equity")
        assert not st.daily_stop
    assert not st.monthly_stop and st.month_change == pytest.approx(-0.058)
    state, st = evaluate(state, acct(4_700_000), t + HOUR, LIMITS, "equity")   # ちょうど −6%
    assert st.monthly_stop and st.block_reason == STOP_MONTHLY
    state, st = evaluate(state, acct(4_750_000), t + pd.Timedelta(days=5), LIMITS, "equity")   # 同じ月は止めたまま
    assert st.block_reason == STOP_MONTHLY and not st.daily_stop
    state, st = evaluate(state, acct(4_750_000), ts("2026-12-31 22:00:20"), LIMITS, "equity")   # 取引日が1月1日
    assert st.block_reason == "" and state.month == "2027-01" and state.month_start == 4_750_000


def test_drawdown_halt_is_from_peak_and_stays():
    state, _ = evaluate(None, acct(5_000_000), T0, LIMITS, "equity")
    t = T0 + pd.Timedelta(days=40)
    state, st = evaluate(state, acct(6_000_000), t, LIMITS, "equity")   # 最高値が上がる
    assert state.peak == 6_000_000 and st.drawdown == 0
    state, st = evaluate(state, acct(5_110_000), t + pd.Timedelta(days=40), LIMITS, "equity")   # −14.8%
    assert not st.halted
    state, st = evaluate(state, acct(5_100_000), t + pd.Timedelta(days=80), LIMITS, "equity")   # ちょうど −15%
    assert st.halted and st.block_reason == STOP_HALT and state.halt_time is not None
    halt_time = state.halt_time
    # 月が変わっても、最高値を超えても、自動では戻らない
    state, st = evaluate(state, acct(6_500_000), t + pd.Timedelta(days=200), LIMITS, "equity")
    assert st.halted and st.block_reason == STOP_HALT and state.halt_time == halt_time


def test_stop_state_is_persisted_and_guarded(tmp_path):
    assert load_state(state_path(tmp_path)) is None
    update_stops(tmp_path, acct(5_000_000), T0, LIMITS, "equity")
    st = update_stops(tmp_path, acct(4_840_000), T0 + HOUR, LIMITS, "equity")
    assert st.block_reason == STOP_DAILY
    saved = json.loads(state_path(tmp_path).read_text(encoding="utf-8"))
    assert saved["daily_stop"] and saved["day_start"] == 5_000_000 and "login" not in saved
    # 再起動しても（ファイルから読み直しても）止めたまま
    assert update_stops(tmp_path, acct(4_990_000), T0 + 2 * HOUR, LIMITS, "equity").block_reason == STOP_DAILY
    with pytest.raises(StopStateError, match="戻って"):
        update_stops(tmp_path, acct(4_990_000), T0 - pd.Timedelta(days=1), LIMITS, "equity")
    assert update_stops(tmp_path, acct(4_990_000), T0 + HOUR, LIMITS, "equity").daily_stop   # 同じ日の中の戻りは許す
    with pytest.raises(StopStateError, match="口座か設定"):
        update_stops(tmp_path, acct(4_990_000, currency="USD"), T0 + 3 * HOUR, LIMITS, "equity")
    with pytest.raises(StopStateError):
        update_stops(tmp_path, acct(0.0), T0 + 3 * HOUR, LIMITS, "equity")
    # 壊れたファイルは、作り直さずに止まる（全停止の印を消さない）
    state_path(tmp_path).write_text("{", encoding="utf-8")
    with pytest.raises(StopStateError, match="読めない"):
        update_stops(tmp_path, acct(5_000_000), T0 + 3 * HOUR, LIMITS, "equity")


def test_clear_halt_is_manual(tmp_path):
    update_stops(tmp_path, acct(5_000_000), T0, LIMITS, "equity")
    with pytest.raises(StopStateError):
        clear_halt(tmp_path, acct(5_000_000), T0, "equity")   # 全停止でなければ何もしない
    assert update_stops(tmp_path, acct(4_200_000), T0 + HOUR, LIMITS, "equity").halted
    assert update_stops(tmp_path, acct(4_300_000), T0 + 2 * HOUR, LIMITS, "equity").halted
    state = clear_halt(tmp_path, acct(4_300_000), T0 + 3 * HOUR, "equity")
    assert not state.halted and state.peak == 4_300_000
    st = update_stops(tmp_path, acct(4_300_000), T0 + 4 * HOUR, LIMITS, "equity")
    assert not st.halted and st.monthly_stop   # 月次の停止は残る


# --- 毎時の判定への組み込み ---
FIRST = ts("2026-03-02 00:00")
END = ts("2026-12-15 12:00")
ASOF = ts("2026-12-01 20:00")   # S07 の新規（USDJPY 買い）が約定する時刻（tests/test_live_hourly.py と同じ）


@pytest.fixture(scope="module")
def bars():
    out = {}
    for s in SETTINGS.symbols:
        b = load_bars(s, "H1")
        out[s] = b[(b["time"] >= FIRST) & (b["time"] <= END)].reset_index(drop=True)
    return out


@pytest.fixture(scope="module")
def calendar():
    return load_calendar()


def start_live(tmp_path, bars, asof, **fake_kw):
    live = tmp_path / "live"
    live.mkdir()
    for s, b in bars.items():
        b[b["time"] < asof - HOUR].to_parquet(history_path(live, s), index=False)
    return FakeMT5({s: b.copy() for s, b in bars.items()}, asof + DELAY, **fake_kw), live


def hourly(fake, live, tmp_path, calendar, asof):
    fake.advance(asof + DELAY)
    return run_hourly(fake, SETTINGS, CFG, asof + DELAY, history_dir=live, calendar=calendar,
                      log_dir=tmp_path / "logs")


def test_hourly_attaches_lot(tmp_path, bars, calendar):
    fake, live = start_live(tmp_path, bars, ASOF)
    res = hourly(fake, live, tmp_path, calendar, ASOF)
    row = res.actions[res.actions["event"] == EVENT_ENTER].iloc[0]
    assert row["rule"] == "S07" and row["blocked"] == ""
    raw = 5_000_000 * RISK / (row["sl_pips"] * 1000)          # 手計算
    assert row["lot"] == pytest.approx(int(raw * 100 + 1e-9) / 100)
    assert 0 < row["risk_money"] <= 15_000 and row["risk_money"] == pytest.approx(row["lot"] * row["sl_pips"] * 1000)
    assert set(LOT_COLUMNS) <= set(res.actions.columns)
    assert any("入る" in line and "ロット" in line for line in describe(res))
    rec = json.loads((tmp_path / "logs" / "hourly_202612.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert rec["account"] == {"currency": "JPY", "balance": 5_000_000.0, "equity": 5_000_000.0, "below_design": False}
    assert rec["stops"]["block"] == "" and rec["stops"]["basis"] == "equity"
    assert [a["lot"] for a in rec["actions"] if a["event"] == EVENT_ENTER] == [pytest.approx(row["lot"])]
    assert state_path(live).is_file()


def test_hourly_skips_entry_below_min_lot(tmp_path, bars, calendar):
    fake, live = start_live(tmp_path, bars, ASOF, balance=8_000.0)   # 2026-12-23 までのデモ口座の残高
    res = hourly(fake, live, tmp_path, calendar, ASOF)
    row = res.actions[res.actions["event"] == EVENT_ENTER].iloc[0]
    assert row["taken"] and row["lot"] == 0.0 and row["blocked"] == BELOW_MIN
    assert "S07" not in set(res.positions.loc[res.positions["taken"], "rule"])   # あるべきポジションから外れる
    assert "S07" in set(res.ledger.loc[res.ledger["status"] == "open", "rule"])  # 台帳では仮想の取引として追う
    assert res.account["below_design"]
    assert any(f"見送り（{BELOW_MIN}）" in line for line in describe(res))


@pytest.mark.parametrize("equity, reason", [(4_850_000.0, STOP_DAILY), (4_250_000.0, STOP_HALT)])
def test_hourly_blocks_new_entry_when_equity_stop_is_on(tmp_path, bars, calendar, equity, reason):
    fake, live = start_live(tmp_path, bars, ASOF - HOUR)
    before = hourly(fake, live, tmp_path, calendar, ASOF - HOUR)   # 有効証拠金 500万円で始まる
    assert before.stops["block"] == ""
    held_before = set(before.positions.loc[before.positions["taken"], "rule"])
    fake.equity = equity                                           # 含み損で有効証拠金が減る（残高はそのまま）
    res = hourly(fake, live, tmp_path, calendar, ASOF)
    assert res.stops["block"] == reason
    row = res.actions[res.actions["event"] == EVENT_ENTER].iloc[0]
    assert row["rule"] == "S07" and row["taken"] and row["blocked"] == reason and row["lot"] > 0
    held = set(res.positions.loc[res.positions["taken"], "rule"])
    assert "S07" not in held and held_before <= held               # 新規だけ止める。持っているものは閉じない
    assert any("有効証拠金での停止" in line for line in describe(res))


def test_calendar_block_keeps_its_reason(bars, calendar):
    """すでに理由が付いている新規（予定切れ）は、その理由のまま。ロットは記録する。"""
    led = _ledger_at(bars, calendar, ASOF)
    actions, positions = split_actions(led, BLOCK_CALENDAR)
    fake = FakeMT5(bars, ASOF + DELAY)
    out, pos = size_and_block(actions, positions, fake, fake.account(), SETTINGS, CFG, STOP_DAILY)
    row = out[out["event"] == EVENT_ENTER].iloc[0]
    assert row["blocked"] == BLOCK_CALENDAR and row["lot"] > 0
    assert len(pos) == len(positions)
    # 新規が無い時刻でも列がそろう
    empty, _ = size_and_block(actions.iloc[0:0], positions, fake, fake.account(), SETTINGS, CFG)
    assert empty.empty and set(LOT_COLUMNS) <= set(empty.columns)


def _ledger_at(bars, calendar, asof):
    from fxsys.execution.hourly import forming_bars
    from fxsys.execution.ledger import build_ledger

    fake = FakeMT5(bars, asof + DELAY)
    h1 = {s: b[b["time"] < asof].reset_index(drop=True) for s, b in bars.items()}
    return build_ledger(h1, CFG, calendar, asof, forming_bars(fake, SETTINGS.symbols, asof))
