"""T4: 約定シミュレータとコストモデル。次足始値での約定、損切り優先、コスト控除を手計算で確認する。"""
import numpy as np
import pandas as pd
import pytest

from fxsys.backtest.costs import CostModel
from fxsys.backtest.simulator import (
    EXIT_END,
    EXIT_SIGNAL,
    EXIT_SL,
    EXIT_TIME,
    EXIT_TP,
    make_signals,
    simulate,
)
from fxsys.config import load_config
from fxsys.data.ingest import load_bars

PIP = 0.01
FREE = CostModel(spread_pips=0.0)


def make_bars(rows, start="2024-01-02 00:00", freq="h"):
    """rows は (始値, 高値, 安値, 終値)。サーバー時間は UTC+2 とする。"""
    time = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float)
    df.insert(0, "time", time)
    df.insert(1, "server_time", time.tz_localize(None) + pd.Timedelta(hours=2))
    return df


def enter(bars, at, side, sl, tp=np.nan):
    sig = make_signals(bars.index)
    sig.loc[at, ["entry", "sl_dist", "tp_dist"]] = [side, sl, tp]
    return sig


def one(trades):
    assert len(trades) == 1
    return trades.iloc[0]


def test_entry_fills_at_next_bar_open():
    # 足0の確定でシグナル。足0の終値 100.50 ではなく、足1の始値 100.60 で約定する
    bars = make_bars([(100.0, 100.6, 99.9, 100.5), (100.6, 100.8, 100.4, 100.7), (100.7, 100.9, 100.5, 100.8)])
    t = one(simulate(bars, enter(bars, 0, 1, sl=1.0), PIP, FREE))
    assert t["signal_time"] == bars["time"][0]
    assert t["entry_time"] == bars["time"][1]
    assert t["entry_price"] == 100.6
    assert t["sl_price"] == pytest.approx(99.6)
    # 残ったポジションは最後の足の終値で閉じる: (100.8 − 100.6) / 0.01 = 20pips
    assert t["exit_reason"] == EXIT_END
    assert t["gross_pips"] == pytest.approx(20.0)


def test_signal_on_last_bar_is_not_filled():
    bars = make_bars([(100.0, 100.5, 99.5, 100.2), (100.2, 100.6, 100.0, 100.4)])
    assert simulate(bars, enter(bars, 1, 1, sl=1.0), PIP, FREE).empty


def test_stop_loss_and_take_profit_prices():
    rows = [(100.0, 100.1, 99.9, 100.0), (100.0, 100.3, 99.8, 100.2), (100.2, 101.1, 100.1, 101.0)]
    bars = make_bars(rows)
    # 買い: 100.00で約定、利確 101.00 に足2で届く → +100pips
    t = one(simulate(bars, enter(bars, 0, 1, sl=0.5, tp=1.0), PIP, FREE))
    assert (t["exit_reason"], t["exit_price"], t["exit_time"]) == (EXIT_TP, 101.0, bars["time"][2])
    assert t["pnl_pips"] == pytest.approx(100.0)
    # 売り: 100.00で約定、損切り 100.50 に足2で届く → −50pips
    t = one(simulate(bars, enter(bars, 0, -1, sl=0.5, tp=1.0), PIP, FREE))
    assert (t["exit_reason"], t["exit_price"]) == (EXIT_SL, 100.5)
    assert t["pnl_pips"] == pytest.approx(-50.0)
    assert t["r_multiple"] == pytest.approx(-1.0)


@pytest.mark.parametrize("side", [1, -1])
def test_stop_first_when_both_hit_in_same_bar(side):
    # 足1は高値 101.0・安値 99.0 で、損切り（±0.5）にも利確（±0.5）にも届く → 損切り
    bars = make_bars([(100.0, 100.1, 99.9, 100.0), (100.0, 101.0, 99.0, 100.9), (100.9, 101.0, 100.8, 100.9)])
    t = one(simulate(bars, enter(bars, 0, side, sl=0.5, tp=0.5), PIP, FREE))
    assert t["exit_reason"] == EXIT_SL
    assert t["exit_time"] == bars["time"][1]
    assert t["pnl_pips"] == pytest.approx(-50.0)


def test_stop_checked_on_entry_bar():
    # 約定した足の中で損切りに届く
    bars = make_bars([(100.0, 100.1, 99.9, 100.0), (100.0, 100.2, 99.4, 99.6), (99.6, 99.7, 99.5, 99.6)])
    t = one(simulate(bars, enter(bars, 0, 1, sl=0.5), PIP, FREE))
    assert (t["exit_reason"], t["bars_held"], t["exit_price"]) == (EXIT_SL, 0, 99.5)


def test_gap_through_stop_fills_at_open_and_gap_through_target_at_target():
    rows = [(100.0, 100.1, 99.9, 100.0), (100.0, 100.2, 99.8, 100.0), (99.0, 99.2, 98.9, 99.1)]
    bars = make_bars(rows)
    # 買いの損切り 99.50 を越えて 99.00 で始まる → 99.00 で決済（−100pips）
    t = one(simulate(bars, enter(bars, 0, 1, sl=0.5), PIP, FREE))
    assert (t["exit_reason"], t["exit_price"]) == (EXIT_SL, 99.0)
    assert t["pnl_pips"] == pytest.approx(-100.0)
    # 売りの利確 99.50 を越えて始まる → 利確の値 99.50 で決済（+50pips、有利な側に寄せない）
    t = one(simulate(bars, enter(bars, 0, -1, sl=0.5, tp=0.5), PIP, FREE))
    assert (t["exit_reason"], t["exit_price"]) == (EXIT_TP, 99.5)
    assert t["pnl_pips"] == pytest.approx(50.0)


def test_exit_signal_fills_at_next_open_and_can_reverse():
    rows = [
        (100.0, 100.1, 99.9, 100.0),
        (100.0, 100.4, 99.9, 100.3),
        (100.3, 100.5, 100.2, 100.4),  # この足の確定で決済と売りのシグナル
        (100.2, 100.3, 100.0, 100.1),  # 始値 100.20 で買いを決済し、同じ値で売る
        (100.1, 100.2, 99.9, 100.0),
    ]
    bars = make_bars(rows)
    sig = enter(bars, 0, 1, sl=1.0)
    sig.loc[2, ["entry", "sl_dist", "exit_long"]] = [-1, 1.0, True]
    trades = simulate(bars, sig, PIP, FREE)
    assert len(trades) == 2
    first, second = trades.iloc[0], trades.iloc[1]
    assert (first["exit_reason"], first["exit_price"], first["exit_time"]) == (EXIT_SIGNAL, 100.2, bars["time"][3])
    assert first["pnl_pips"] == pytest.approx(20.0)
    assert (second["side"], second["entry_price"], second["entry_time"]) == (-1, 100.2, bars["time"][3])
    assert second["exit_reason"] == EXIT_END
    assert second["pnl_pips"] == pytest.approx(20.0)


def test_entry_ignored_while_holding_and_exit_flag_of_other_side_ignored():
    rows = [(100.0, 100.1, 99.9, 100.0)] * 5
    bars = make_bars(rows)
    sig = enter(bars, 0, 1, sl=1.0)
    sig.loc[1, ["entry", "sl_dist"]] = [-1, 1.0]  # 保有中の反対シグナル（決済の指示なし）は無視
    sig.loc[2, "exit_short"] = True  # 買いを持っているので関係ない
    t = one(simulate(bars, sig, PIP, FREE))
    assert (t["side"], t["exit_reason"]) == (1, EXIT_END)


def test_reentry_after_stop_on_same_bar_signal():
    # 足1で損切り。同じ足1の確定で出たシグナルは足2の始値で約定する
    rows = [(100.0, 100.1, 99.9, 100.0), (100.0, 100.1, 99.4, 99.6), (99.7, 99.9, 99.6, 99.8)]
    bars = make_bars(rows)
    sig = enter(bars, 0, 1, sl=0.5)
    sig.loc[1, ["entry", "sl_dist"]] = [1, 0.5]
    trades = simulate(bars, sig, PIP, FREE)
    assert list(trades["exit_reason"]) == [EXIT_SL, EXIT_END]
    assert trades.iloc[1]["entry_price"] == 99.7


def test_cost_is_deducted():
    # 利確 +100pips から、スプレッド3 + スリッページ0.5 を引く
    rows = [(100.0, 100.1, 99.9, 100.0), (100.0, 100.3, 99.8, 100.2), (100.2, 101.1, 100.1, 101.0)]
    bars = make_bars(rows)
    cost = CostModel(spread_pips=3.0, slippage_pips=0.5)
    t = one(simulate(bars, enter(bars, 0, 1, sl=0.5, tp=1.0), PIP, cost))
    assert t["gross_pips"] == pytest.approx(100.0)
    assert t["cost_pips"] == pytest.approx(3.5)
    assert t["pnl_pips"] == pytest.approx(96.5)
    assert t["r_multiple"] == pytest.approx(96.5 / 50.0)
    # 損切りは −50 − 3.5
    t = one(simulate(bars, enter(bars, 0, -1, sl=0.5), PIP, cost))
    assert t["pnl_pips"] == pytest.approx(-53.5)


def test_swap_counts_server_days():
    # サーバー時間 22時・23時・0時・1時の足。23時の足で約定し、翌日1時の足の始値で決済 → 1日分
    rows = [(100.0, 100.1, 99.9, 100.0)] * 4
    bars = make_bars(rows, start="2024-01-02 20:00")
    sig = enter(bars, 0, 1, sl=1.0)
    sig.loc[2, "exit_long"] = True
    cost = CostModel(spread_pips=2.0, swap_long_pips=-0.4, swap_short_pips=0.1)
    t = one(simulate(bars, sig, PIP, cost))
    assert t["nights"] == 1
    assert t["swap_pips"] == pytest.approx(-0.4)
    assert t["pnl_pips"] == pytest.approx(0.0 - 2.0 - 0.4)
    sig.loc[0, "entry"] = -1
    sig.loc[2, "exit_short"] = True
    t = one(simulate(bars, sig, PIP, cost))
    assert t["pnl_pips"] == pytest.approx(0.0 - 2.0 + 0.1)


def test_mfe_mae():
    rows = [
        (100.0, 100.1, 99.9, 100.0),
        (100.0, 100.4, 99.8, 100.2),  # 約定 100.00。含み益の最大 +40、含み損の最大 −20
        (100.2, 100.3, 99.4, 99.5),  # 損切り 99.50。この足の高値は数えない
    ]
    bars = make_bars(rows)
    t = one(simulate(bars, enter(bars, 0, 1, sl=0.5), PIP, FREE))
    assert t["mfe_pips"] == pytest.approx(40.0)
    assert t["mae_pips"] == pytest.approx(50.0)


def test_invalid_inputs():
    bars = make_bars([(100.0, 100.1, 99.9, 100.0)] * 3)
    with pytest.raises(ValueError):
        simulate(bars, enter(bars, 0, 1, sl=np.nan), PIP, FREE)
    with pytest.raises(ValueError):
        simulate(bars, enter(bars, 0, 1, sl=0.5, tp=-1.0), PIP, FREE)
    with pytest.raises(ValueError):
        simulate(bars, enter(bars, 0, 2, sl=0.5), PIP, FREE)
    with pytest.raises(ValueError):
        simulate(bars, make_signals(bars.index[:2]), PIP, FREE)
    with pytest.raises(ValueError):
        CostModel(spread_pips=-1.0)


def test_cost_model_from_config():
    cfg = load_config()
    judge = CostModel.from_config(cfg["cost"], "judge")
    ref = CostModel.from_config(cfg["cost"], "ref")
    # docs/decisions.md: 合格判定は3pips、2pipsを併記
    assert judge.spread_pips == 3.0
    assert ref.spread_pips == 2.0
    assert judge.trade_cost_pips() == 3.0 + cfg["cost"]["slippage_pips"]
    assert set(cfg["pip_size"]) == set(cfg["data"]["symbols"])
    with pytest.raises(ValueError):
        CostModel.from_config(cfg["cost"], "other")


def random_signals(n, seed=0):
    rng = np.random.default_rng(seed)
    sig = make_signals(pd.RangeIndex(n))
    at = rng.choice(n, size=n // 40, replace=False)
    sig.loc[at, "entry"] = rng.choice([-1, 1], size=len(at))
    sig.loc[at, "sl_dist"] = rng.uniform(0.2, 0.8, size=len(at))
    sig.loc[at[::2], "tp_dist"] = rng.uniform(0.3, 1.5, size=len(at[::2]))
    sig.loc[rng.choice(n, size=n // 60, replace=False), "exit_long"] = True
    sig.loc[rng.choice(n, size=n // 60, replace=False), "exit_short"] = True
    return sig


def test_real_data_no_lookahead_and_accounting():
    """実データで、(1) データを途中で切っても、それまでに閉じた取引が変わらない（先読みなし）、
    (2) 損益の内訳が合う、(3) 約定値がシグナルの次の足の始値、を確認する。"""
    cfg = load_config()
    bars = load_bars("USDJPY", "H1").iloc[:6000].reset_index(drop=True)
    sig = random_signals(len(bars))
    cost = CostModel.from_config(cfg["cost"], "judge")
    full = simulate(bars, sig, cfg["pip_size"]["USDJPY"], cost)
    assert len(full) > 50
    assert set(full["exit_reason"]) >= {EXIT_SL, EXIT_TP, EXIT_SIGNAL}

    cut = 3500
    part = simulate(bars.iloc[:cut], sig.iloc[:cut], cfg["pip_size"]["USDJPY"], cost)
    closed = part[part["exit_reason"] != EXIT_END]
    pd.testing.assert_frame_equal(closed.reset_index(drop=True), full.iloc[: len(closed)].reset_index(drop=True))

    np.testing.assert_allclose(full["pnl_pips"], full["gross_pips"] - full["cost_pips"] + full["swap_pips"])
    np.testing.assert_allclose(
        full["gross_pips"], full["side"] * (full["exit_price"] - full["entry_price"]) / cfg["pip_size"]["USDJPY"]
    )
    by_time = bars.set_index("time")
    assert (by_time.loc[full["entry_time"], "open"].to_numpy() == full["entry_price"].to_numpy()).all()
    pos_of = pd.Series(np.arange(len(bars)), index=bars["time"])
    assert (pos_of[full["entry_time"]].to_numpy() - pos_of[full["signal_time"]].to_numpy() == 1).all()
    # 決済値はその足の高値・安値の範囲内。取引は重ならない
    ex = by_time.loc[full["exit_time"]]
    assert ((full["exit_price"].to_numpy() <= ex["high"].to_numpy()) & (full["exit_price"].to_numpy() >= ex["low"].to_numpy())).all()
    assert (full["entry_time"].to_numpy()[1:] >= full["exit_time"].to_numpy()[:-1]).all()
    assert (full["mfe_pips"] >= -1e-9).all() and (full["mae_pips"] >= -1e-9).all()


# ---------- T5で足した決まり: 時間切れと、決済した足のシグナル ----------
def test_max_bars_exits_at_next_open():
    # 足1で約定。3本目（足3）の確定で時間切れ、足4の始値で決済
    bars = make_bars([(100, 100.1, 99.9, 100)] * 2 + [(100, 100.2, 99.9, 100.1), (100.1, 100.3, 100, 100.2), (100.25, 100.3, 100.2, 100.3), (100.3, 100.4, 100.2, 100.3)])
    sig = enter(bars, 0, 1, 1.0)
    sig["max_bars"] = np.nan
    sig.loc[0, "max_bars"] = 3
    t = one(simulate(bars, sig, PIP, FREE))
    assert t["exit_reason"] == EXIT_TIME
    assert t["exit_time"] == bars["time"][4] and t["exit_price"] == 100.25
    assert t["bars_held"] == 3
    assert t["pnl_pips"] == pytest.approx(25.0)


def test_max_bars_does_not_override_stop():
    bars = make_bars([(100, 100.1, 99.9, 100), (100, 100.1, 99.9, 100), (100, 100.1, 99.4, 99.5), (99.5, 99.6, 99.4, 99.5)])
    sig = enter(bars, 0, 1, 0.5)
    sig["max_bars"] = 2.0
    t = one(simulate(bars, sig, PIP, FREE))
    assert t["exit_reason"] == EXIT_SL and t["exit_price"] == 99.5


def test_max_bars_must_be_positive():
    bars = make_bars([(100, 100.1, 99.9, 100)] * 3)
    sig = enter(bars, 0, 1, 0.5)
    sig["max_bars"] = 0.0
    with pytest.raises(ValueError):
        simulate(bars, sig, PIP, FREE)


def test_entry_signal_on_stop_bar_is_dropped_when_disabled():
    # 足1で約定、足2で損切り。足2にも買いシグナルがある
    bars = make_bars([(100, 100.1, 99.9, 100), (100, 100.1, 99.9, 100), (100, 100.1, 99.4, 99.6), (99.6, 99.7, 99.5, 99.6), (99.6, 99.7, 99.5, 99.6)])
    sig = enter(bars, 0, 1, 0.5)
    sig.loc[2, ["entry", "sl_dist"]] = [1, 0.5]
    assert len(simulate(bars, sig, PIP, FREE)) == 2  # 既定では足3の始値で入り直す
    assert len(simulate(bars, sig, PIP, FREE, entry_on_exit_bar=False)) == 1
    sig.loc[3, ["entry", "sl_dist"]] = [1, 0.5]  # 次の足のシグナルは使う
    t = simulate(bars, sig, PIP, FREE, entry_on_exit_bar=False)
    assert len(t) == 2 and t.iloc[1]["entry_time"] == bars["time"][4]


def test_no_reversal_on_exit_signal_bar_when_disabled():
    bars = make_bars([(100, 100.1, 99.9, 100)] * 5)
    sig = enter(bars, 0, 1, 1.0)
    sig.loc[2, "exit_long"] = True
    sig.loc[2, ["entry", "sl_dist"]] = [-1, 1.0]
    t = simulate(bars, sig, PIP, FREE)
    assert len(t) == 2 and t.iloc[1]["side"] == -1  # 既定では同じ始値で持ち替える
    t = one(simulate(bars, sig, PIP, FREE, entry_on_exit_bar=False))
    assert t["exit_reason"] == EXIT_SIGNAL and t["exit_time"] == bars["time"][3]
