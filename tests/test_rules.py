"""T5: 売買ルール。部品は手計算で、ルールは元の検証と同じ式での計算し直しと、先読みの打ち切りテストで確認する。"""
import copy

import numpy as np
import pandas as pd
import pytest

from fxsys.backtest.costs import CostModel
from fxsys.config import load_config
from fxsys.strategies import s18_strength
from fxsys.strategies.base import (
    build_signals,
    cross_down,
    cross_up,
    engulfing,
    entry_gate,
    in_sessions,
    news_approx_block,
    pin_bar,
    resample_utc,
)
from fxsys.strategies.runner import LOGIC, load_context, rule_bars, rule_signals, run_rule

CFG = load_config()
COMMON = CFG["strategy_common"]
CANDLES = COMMON["candles"]


def make_bars(rows, start="2024-01-02 00:00"):
    """rows は (始値, 高値, 安値, 終値)。1時間足、サーバー時間は UTC+2。"""
    time = pd.date_range(start, periods=len(rows), freq="h", tz="UTC")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    df.insert(0, "time", time)
    df.insert(1, "server_time", time.tz_localize(None) + pd.Timedelta(hours=2))
    return df


def times(*stamps):
    return pd.Series(pd.to_datetime(list(stamps), utc=True))


@pytest.fixture(scope="module")
def ctx():
    return load_context(CFG)


@pytest.fixture(scope="module")
def all_bars():
    return {rule_id: rule_bars(params, COMMON) for rule_id, params in CFG["rules"].items()}


# ---------- 部品 ----------
def test_cross_up_and_down():
    a = pd.Series([1.0, 1.0, 3.0, 3.0, 1.0])
    b = pd.Series([2.0, 2.0, 2.0, 2.0, 2.0])
    assert cross_up(a, b).tolist() == [False, False, True, False, False]
    assert cross_down(a, b).tolist() == [False, False, False, False, True]


def test_resample_utc_cuts_at_0_4_8():
    rows = [(100 + i, 100 + i + 0.5, 100 + i - 0.5, 100 + i + 0.2) for i in range(7)]
    h1 = make_bars(rows, start="2024-01-02 02:00")  # 2〜8時の7本
    h4 = resample_utc(h1, 4)
    assert h4["time"].dt.hour.tolist() == [0, 4, 8]
    first = h4.iloc[0]  # 2時と3時の2本
    assert (first["open"], first["high"], first["low"], first["close"]) == (100.0, 101.5, 99.5, 101.2)
    assert h4.iloc[1]["open"] == 102.0 and h4.iloc[1]["close"] == 105.2
    assert first["server_time"] == pd.Timestamp("2024-01-02 04:00")


def test_sessions_use_local_time_with_dst():
    # 冬: ロンドン7時=UTC7時、NY17時=UTC22時。夏: ロンドン7時=UTC6時
    t = times("2024-01-10 06:00", "2024-01-10 07:00", "2024-01-10 21:00", "2024-01-10 22:00", "2024-07-10 06:00")
    assert in_sessions(t, ["europe", "ny"], COMMON["sessions"]).tolist() == [False, True, True, False, True]
    assert in_sessions(t, ["tokyo"], COMMON["sessions"]).tolist() == [False] * 5


def test_news_approx_block_hours():
    # 冬のNY: 8:30の前後 [8:00, 9:30) と 10:00の前後 [9:30, 11:00) → 足の始まりが NY 8・9・10時（UTC 13・14・15時）
    # ロンドン7:00の前後 [6:30, 8:00) → 足の始まりがロンドン7時（UTC 7時）
    day = "2024-01-10 "
    t = times(*[day + f"{h:02d}:00" for h in (6, 7, 8, 12, 13, 14, 15, 16)])
    assert news_approx_block(t, COMMON["news_approx"]).tolist() == [False, True, False, False, True, True, True, False]


def test_entry_gate_combines_session_and_news():
    bars = make_bars([(1, 1, 1, 1)] * 4, start="2024-01-10 05:00")  # UTC 5〜8時
    assert entry_gate(bars, ["europe", "ny"], COMMON).tolist() == [False, False, False, True]
    assert entry_gate(bars, None, COMMON).tolist() == [True, True, False, True]
    off = copy.deepcopy(COMMON)
    off["news_approx"]["enabled"] = False
    assert entry_gate(bars, None, off).tolist() == [True] * 4


def test_engulfing_by_hand():
    # 足1: 陰線（実体0.4）。足2: 陽線で足1の実体を包み、実体0.6。ATRは1.0とする（前の実体 0.4 >= 0.3）
    bars = make_bars([(100.4, 100.5, 99.9, 100.0), (99.9, 100.6, 99.8, 100.5), (100.5, 100.6, 100.3, 100.4)])
    bull, bear = engulfing(bars, pd.Series(1.0, index=bars.index), CANDLES)
    assert bull.tolist() == [False, True, False]
    assert bear.tolist() == [False, False, False]
    # 前の実体がATRに比べて小さいと包み足にしない（0.4 < 0.3 × 2.0）
    bull, _ = engulfing(bars, pd.Series(2.0, index=bars.index), CANDLES)
    assert not bull.any()
    # 上下を逆にすると陰の包み足
    flipped = bars.copy()
    for col in ("open", "high", "low", "close"):
        flipped[col] = 200 - bars[col]
    flipped[["high", "low"]] = flipped[["low", "high"]].to_numpy()
    _, bear = engulfing(flipped, pd.Series(1.0, index=bars.index), CANDLES)
    assert bear.tolist() == [False, True, False]


def test_pin_bar_by_hand():
    # 足0: 実体0.1、下ヒゲ0.6、上ヒゲ0.1、値幅0.8 → 買いのピンバー。足1: 上ヒゲが長い → 売りのピンバー
    bars = make_bars([(100.0, 100.2, 99.4, 100.1), (100.1, 100.8, 100.0, 100.0), (100.0, 100.4, 99.6, 100.3)])
    bull, bear = pin_bar(bars, pd.Series(1.0, index=bars.index), CANDLES)
    assert bull.tolist() == [True, False, False]
    assert bear.tolist() == [False, True, False]
    bull, bear = pin_bar(bars, pd.Series(2.0, index=bars.index), CANDLES)  # 値幅がATRの半分に届かない
    assert not bull.any() and not bear.any()


def test_build_signals_rules():
    bars = make_bars([(1, 1, 1, 1)] * 4)
    yes, no = pd.Series(True, index=bars.index), pd.Series(False, index=bars.index)
    sl = pd.Series([0.5, np.nan, 0.5, 0.5])
    gate = pd.Series([True, True, False, True])
    sig = build_signals(bars, long=yes, short=yes, sl_dist=sl, tp_dist=sl * 2, exit_long=yes, gate=gate)
    assert sig["entry"].tolist() == [1, 0, 0, 1]  # 両方出たら買い。損切り幅なし・gate外は入らない
    assert sig["sl_dist"].isna().tolist() == [False, True, True, False]
    assert sig["tp_dist"].tolist()[0] == 1.0
    assert sig["exit_long"].all() and not sig["exit_short"].any()  # 決済は gate に関係なく出る
    sig = build_signals(bars, long=no, short=yes, sl_dist=sl)
    assert sig["entry"].tolist() == [-1, 0, -1, -1] and sig["tp_dist"].isna().all()


def test_currency_strength_by_hand():
    closes = pd.DataFrame(
        {"USDJPY": [100.0, 102.0], "EURUSD": [1.0, 1.01], "GBPUSD": [1.0, 0.99], "EURJPY": [100.0, 103.0]}
    )
    s = s18_strength.currency_strength(closes, 1).iloc[1]
    assert s["USD"] == pytest.approx((0.02 - 0.01 + 0.01) / 3)
    assert s["EUR"] == pytest.approx((0.01 + 0.03) / 2)
    assert s["JPY"] == pytest.approx(-(0.02 + 0.03) / 2)
    assert s["GBP"] == pytest.approx(-0.01)
    closes.loc[1, "GBPUSD"] = np.nan  # 1ペアでも欠ければ、その時刻は全通貨 NaN
    assert s18_strength.currency_strength(closes, 1).iloc[1].isna().all()


# ---------- ルール（実データで、元の検証と同じ式で計算し直して比べる） ----------
def _ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def _atr(b, n=14):
    pc = b.close.shift()
    tr = pd.concat([b.high - b.low, (b.high - pc).abs(), (b.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def _gate(bars, rule_id):
    return entry_gate(bars, CFG["rules"][rule_id].get("sessions"), COMMON)


WARMUP = 500  # 指標の出し始めの違い（最初の数百本）を除いて比べる


def test_s07_matches_original_formula(all_bars, ctx):
    b = all_bars["S07"]
    p = CFG["rules"]["S07"]
    sig = rule_signals("S07", CFG, b, ctx)
    hh, ll = b.high.rolling(p["n_in"]).max().shift(), b.low.rolling(p["n_in"]).min().shift()
    h2, l2 = b.high.rolling(p["n_out"]).max().shift(), b.low.rolling(p["n_out"]).min().shift()
    gate = _gate(b, "S07")
    expect = np.where((b.close > hh) & gate, 1, np.where((b.close < ll) & gate, -1, 0))
    assert (sig["entry"].to_numpy() == expect)[WARMUP:].all()
    assert (sig["exit_long"] == (b.close < l2))[WARMUP:].all()
    assert (sig["exit_short"] == (b.close > h2))[WARMUP:].all()
    entered = sig["entry"] != 0
    assert np.allclose(sig["sl_dist"][entered][WARMUP:], (p["sl_k"] * _atr(b))[entered][WARMUP:], rtol=1e-6)
    assert sig["tp_dist"].isna().all()
    assert abs(sig["entry"]).sum() > 100


def test_s01_matches_original_formula(all_bars, ctx):
    b = all_bars["S01"]
    p = CFG["rules"]["S01"]
    sig = rule_signals("S01", CFG, b, ctx)
    f, s, t = _ema(b.close, p["fast"]), _ema(b.close, p["slow"]), _ema(b.close, p["trend"])
    up = (f > s) & (f.shift() <= s.shift()) & (b.close > t)
    down = (f < s) & (f.shift() >= s.shift()) & (b.close < t)
    gate = _gate(b, "S01")
    expect = np.where(up & gate, 1, np.where(down & gate, -1, 0))
    assert (sig["entry"].to_numpy() == expect)[WARMUP:].all()
    entered = (sig["entry"] != 0) & (b.index >= WARMUP)
    assert np.allclose(sig["tp_dist"][entered] / sig["sl_dist"][entered], p["tp_k"] / p["sl_k"])
    assert not sig["exit_long"].any() and not sig["exit_short"].any()


def test_s08_matches_original_formula(all_bars, ctx):
    b = all_bars["S08"]
    p = CFG["rules"]["S08"]
    sig = rule_signals("S08", CFG, b, ctx)

    def mid(n):
        return (b.high.rolling(n).max() + b.low.rolling(n).min()) / 2

    tk, kj = mid(p["tenkan"]), mid(p["kijun"])
    span = pd.concat([((tk + kj) / 2).shift(p["kijun"]), mid(p["senkou_b"]).shift(p["kijun"])], axis=1)
    up = (tk > kj) & (tk.shift() <= kj.shift()) & (b.close > span.max(axis=1))
    down = (tk < kj) & (tk.shift() >= kj.shift()) & (b.close < span.min(axis=1))
    gate = _gate(b, "S08")
    expect = np.where(up & gate, 1, np.where(down & gate, -1, 0))
    assert (sig["entry"].to_numpy() == expect)[WARMUP:].all()
    assert (sig["exit_long"] == (b.close < kj))[WARMUP:].all()
    assert (sig["exit_short"] == (b.close > kj))[WARMUP:].all()


def test_s02_entries_respect_conditions(all_bars, ctx):
    b = all_bars["S02"]
    p = CFG["rules"]["S02"]
    sig = rule_signals("S02", CFG, b, ctx)
    m = _ema(b.close, p["macd_fast"]) - _ema(b.close, p["macd_slow"])
    s = _ema(m, p["macd_signal"])
    up = ((m > s) & (m.shift() <= s.shift()))[WARMUP:]
    down = ((m < s) & (m.shift() >= s.shift()))[WARMUP:]
    part = sig[WARMUP:]
    trend = _ema(b.close, p["trend"])[WARMUP:]
    close = b.close[WARMUP:]
    assert (part["exit_long"] == down).all() and (part["exit_short"] == up).all()
    assert up[part["entry"] == 1].all() and (close > trend)[part["entry"] == 1].all()
    assert down[part["entry"] == -1].all() and (close < trend)[part["entry"] == -1].all()
    assert _gate(b, "S02")[WARMUP:][part["entry"] != 0].all()
    assert (part["entry"] != 0).sum() > 300


@pytest.mark.parametrize("rule_id", ["S18_USDJPY", "S18_EURJPY"])
def test_s18_entries_respect_conditions(all_bars, ctx, rule_id):
    b = all_bars[rule_id]
    p = CFG["rules"][rule_id]
    sig = rule_signals(rule_id, CFG, b, ctx)
    base, quote = s18_strength.PAIR_LEGS[p["pair"]]
    strength = s18_strength.currency_strength(ctx["closes"], p["n"]).reindex(b["time"])
    longs, shorts = (sig["entry"] == 1).to_numpy(), (sig["entry"] == -1).to_numpy()
    assert longs.sum() > 20 and shorts.sum() > 20
    # 買いは 基軸通貨が最強・決済通貨が最弱 のときだけ。足は陽線、前の足は陰線
    assert (strength[longs].idxmax(axis=1) == base).all() and (strength[longs].idxmin(axis=1) == quote).all()
    assert (strength[shorts].idxmax(axis=1) == quote).all() and (strength[shorts].idxmin(axis=1) == base).all()
    assert (b.close > b.open)[longs].all() and (b.close.shift() < b.open.shift())[longs].all()
    assert (b.close < b.open)[shorts].all()
    assert np.allclose(sig["tp_dist"][longs] / sig["sl_dist"][longs], p["tp_k"] / p["sl_k"])


def test_s12_uses_both_regimes(all_bars, ctx):
    b = all_bars["S12_EURJPY"]
    p = CFG["rules"]["S12_EURJPY"]
    sig = rule_signals("S12_EURJPY", CFG, b, ctx)
    entered = sig[sig["entry"] != 0]
    ratio = entered["tp_dist"] / entered["sl_dist"]
    trend_side = np.isclose(ratio, p["tp_k"] / p["sl_k"])
    assert trend_side.sum() > 50 and (~trend_side).sum() > 50  # トレンド時とレンジ時の両方が出ている
    assert (entered["tp_dist"] > 0).all()


# ---------- 先読みの点検と実行 ----------
@pytest.mark.parametrize("rule_id", list(CFG["rules"]))
def test_signals_do_not_change_when_data_is_truncated(all_bars, ctx, rule_id):
    """データを途中で切って計算し直しても、それまでのシグナルが変わらない（未来の足を使っていない）。"""
    bars = all_bars[rule_id]
    full = rule_signals(rule_id, CFG, bars, ctx)
    for frac in (0.35, 0.6, 0.85):
        k = int(len(bars) * frac)
        cut_ctx = {"closes": ctx["closes"][ctx["closes"].index <= bars["time"].iloc[k - 1]]}
        part = rule_signals(rule_id, CFG, bars.iloc[:k], cut_ctx)
        pd.testing.assert_frame_equal(part, full.iloc[:k])


def test_every_rule_has_logic_and_runs(ctx):
    for rule_id, params in CFG["rules"].items():
        assert params["logic"] in LOGIC
    trades = run_rule("S08", CFG, CostModel(spread_pips=3.0), ctx)
    assert (trades["rule"] == "S08").all() and (trades["pair"] == "USDJPY").all()
    assert len(trades) > 100 and (trades["cost_pips"] == 3.0).all()
    assert (trades["entry_time"] > trades["signal_time"]).all()


def test_h4_cut_switch():
    params = CFG["rules"]["S07"]
    utc = rule_bars(params, COMMON)
    assert set(utc["time"].dt.hour.unique()) <= {0, 4, 8, 12, 16, 20}
    server = rule_bars(params, {**COMMON, "h4_cut": "server"})
    assert len(server) != len(utc) or not (server["time"].to_numpy() == utc["time"].to_numpy()).all()
    with pytest.raises(ValueError):
        rule_bars(params, {**COMMON, "h4_cut": "x"})
