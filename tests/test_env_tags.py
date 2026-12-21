"""T3: 環境タグが手計算と一致し、先の足を見ていないことを確認する。"""
import copy

import numpy as np
import pandas as pd
import pytest

from fxsys.config import ROOT, load_config
from fxsys.features import env_tags as et

CFG = load_config()


def assert_values(series, expected):
    np.testing.assert_allclose(series.to_numpy(dtype=float), np.array(expected, dtype=float), rtol=1e-12, equal_nan=True)


def test_config_matches_original_analysis():
    """元の環境分析のコード（env_analysis.py、engine.py。docs/spec_env_tags.md）と同じ値であること。"""
    f = CFG["features"]
    assert f["daily_cut_hour_utc"] == 22
    assert f["ma_align"] == {"hours": 4, "cut_hour_utc": 0, "periods": [20, 50, 100, 200], "warmup": False}
    assert f["vol"] == {"atr_period": 14, "atr_method": "ewm", "median_window": 250, "median_min_periods": 120}
    assert f["atr"] == {"period": 14, "method": "ewm"}
    assert f["swing"] == {"lookback_days": 20, "swing_days": 5, "skip_days": 5, "progress_price": "daily_close"}
    assert list(f["sessions"]) == ["overlap", "europe", "ny", "tokyo"]
    assert f["sessions"]["overlap"] == {"tz": "America/New_York", "start": 8, "end": 12, "also": "europe"}
    assert f["sessions"]["europe"] == {"tz": "Europe/London", "start": 7, "end": 16}
    assert f["sessions"]["ny"] == {"tz": "America/New_York", "start": 8, "end": 17}
    assert f["sessions"]["tokyo"] == {"tz": "Asia/Tokyo", "start": 9, "end": 15}
    assert CFG["filters"]["low_vol_ratio"] == 0.85
    assert CFG["filters"]["early_move_ratio"] == 0.5


def test_ma_alignment():
    # EMA1=終値そのもの、EMA2（係数2/3）: 1, 5/3, 26/9, 26/27, 8/81
    close = pd.Series([1.0, 2.0, 3.0, 0.0, 0.0 - 1 / 3, 8 / 81])
    out = et.ma_alignment(close, [2, 1])
    # 2本目から判定。上 → 上 → 下 → 下。最後は終値=EMA2 ではないので確認: EMA2=8/81−… を下で計算
    e2 = close.ewm(span=2, adjust=False).mean()
    expected = [np.nan] + [1.0 if c > e else -1.0 if c < e else 0.0 for c, e in zip(close[1:], e2[1:])]
    assert_values(out, expected)
    assert list(out[1:4]) == [1.0, 1.0, -1.0]


def test_ma_alignment_mixed_is_zero():
    # 短期 > 中期 だが 中期 < 長期 のとき 0
    close = pd.Series([10.0, 10.0, 10.0, 10.0, 4.0, 4.0, 6.0])
    out = et.ma_alignment(close, [1, 2, 4])
    e2 = close.ewm(span=2, adjust=False).mean().iloc[-1]
    e4 = close.ewm(span=4, adjust=False).mean().iloc[-1]
    assert 6.0 > e2 and e2 < e4
    assert out.iloc[-1] == 0.0
    assert out.iloc[:3].isna().all()
    # warmup=False は最初の足から値を出す（元の環境分析と同じ）。出そろった後の値は同じ
    raw = et.ma_alignment(close, [1, 2, 4], warmup=False)
    assert raw.notna().all() and raw.iloc[0] == 0.0
    assert list(raw.iloc[3:]) == list(out.iloc[3:])


def test_vol_ratio():
    high = pd.Series([2.0, 3.0, 5.0, 4.0])
    low = pd.Series([1.0, 1.0, 2.0, 3.0])
    close = pd.Series([1.5, 2.0, 4.0, 3.5])
    # TR = 1, 2, 3, 1。ATR(1) = TR。直近3本の中央値（2本以上で出す）: -, 1.5, 2, 2
    out = et.vol_ratio(high, low, close, atr_period=1, median_window=3, median_min_periods=2)
    assert_values(out, [np.nan, 2 / 1.5, 3 / 2, 1 / 2])


def test_swing_levels():
    close = pd.Series([10.0, 11.0, 13.0, 12.0, 9.0, 10.0, 10.0])
    high, low = close + 1, close - 1
    out = et.swing_levels(high, low, close, lookback=3, swing=2, skip=1)
    # 2本間の値幅: -, -, +3, +1, -4, -2, +1。上昇幅 [.,.,3,1,0,0,1]、下落幅 [.,.,0,0,4,2,0]
    # 直近1本を除いた、その前の3本での最大
    assert_values(out["prev_up"], [np.nan, np.nan, np.nan, np.nan, np.nan, 3.0, 1.0])
    assert_values(out["prev_down"], [np.nan, np.nan, np.nan, np.nan, np.nan, 4.0, 4.0])
    assert_values(out["high_n"], [np.nan, np.nan, 14.0, 14.0, 14.0, 13.0, 11.0])
    assert_values(out["low_n"], [np.nan, np.nan, 9.0, 10.0, 8.0, 8.0, 8.0])


def test_bars_utc_daily_cut_at_22():
    times = pd.to_datetime(["2025-01-06 20:00", "2025-01-06 21:00", "2025-01-06 22:00", "2025-01-07 21:00", "2025-01-07 22:00"], utc=True)
    h1 = pd.DataFrame(
        {"time": times, "open": [1.0, 2.0, 3.0, 4.0, 5.0], "high": [1.5, 2.5, 3.5, 9.0, 5.5], "low": [0.5, 1.5, 0.1, 3.5, 4.5], "close": [1.2, 2.2, 3.2, 4.2, 5.2]}
    )
    d = et.bars_utc(h1, 24, 22)
    assert list(d["time"]) == list(pd.to_datetime(["2025-01-05 22:00", "2025-01-06 22:00", "2025-01-07 22:00"], utc=True))
    assert list(d["open"]) == [1.0, 3.0, 5.0]
    assert list(d["high"]) == [2.5, 9.0, 5.5]
    assert list(d["low"]) == [0.5, 0.1, 4.5]
    assert list(d["close"]) == [2.2, 4.2, 5.2]


def test_bars_utc_h4_cut_at_utc_0_4_8():
    # 元の環境分析の h.resample("4h") と同じ。サーバー時間ではなくUTCで区切る
    times = pd.to_datetime(["2025-01-06 03:00", "2025-01-06 04:00", "2025-01-06 07:00", "2025-01-06 12:00"], utc=True)
    h1 = pd.DataFrame({"time": times, "open": [1.0, 2.0, 3.0, 4.0], "high": [1.5, 2.5, 3.5, 4.5], "low": [0.5, 1.5, 2.5, 3.5], "close": [1.2, 2.2, 3.2, 4.2]})
    b = et.bars_utc(h1, 4)
    # 8〜12時はH1が無いので足を作らない
    assert list(b["time"]) == list(pd.to_datetime(["2025-01-06 00:00", "2025-01-06 04:00", "2025-01-06 12:00"], utc=True))
    assert list(b["open"]) == [1.0, 2.0, 4.0]
    assert list(b["high"]) == [1.5, 3.5, 4.5]
    assert list(b["low"]) == [0.5, 1.5, 3.5]
    assert list(b["close"]) == [1.2, 3.2, 4.2]


@pytest.mark.parametrize(
    "utc, expected",
    [
        ("2025-01-15 00:00", "tokyo"),     # 冬 東京9時
        ("2025-01-15 05:59", "tokyo"),
        ("2025-01-15 06:00", "other"),     # 東京15時
        ("2025-01-15 07:00", "europe"),    # ロンドン7時
        ("2025-01-15 12:59", "europe"),
        ("2025-01-15 13:00", "overlap"),   # NY 8時
        ("2025-01-15 15:59", "overlap"),
        ("2025-01-15 16:00", "ny"),        # ロンドン16時（NY 11時）で欧州が終わる
        ("2025-01-15 21:59", "ny"),
        ("2025-01-15 22:00", "other"),     # NY 17時
        ("2025-07-15 06:00", "europe"),    # 夏 ロンドン7時
        ("2025-07-15 12:00", "overlap"),   # 夏 NY 8時
        ("2025-07-15 14:59", "overlap"),
        ("2025-07-15 15:00", "ny"),        # 夏 ロンドン16時
        ("2025-07-15 20:59", "ny"),
        ("2025-07-15 21:00", "other"),     # 夏 NY 17時
        ("2025-03-12 15:59", "overlap"),   # 米国だけ夏時間の週: NY 8〜12時がすべてロンドン16時より前
        ("2025-03-12 16:00", "ny"),        # NY 12時で重複が終わる
    ],
)
def test_session_tag(utc, expected):
    times = pd.DatetimeIndex([pd.Timestamp(utc, tz="UTC")])
    assert et.session_tag(times, CFG["features"]["sessions"]).iloc[0] == expected


def test_join_higher_waits_for_close():
    h1 = pd.DataFrame({"server_time": pd.date_range("2025-01-06 00:00", periods=9, freq="h")})
    h4 = pd.DataFrame({"server_time": pd.to_datetime(["2025-01-06 00:00", "2025-01-06 04:00"]), "x": [1.0, 2.0]})
    out = et.join_higher(h1, h4, 1, 4)
    # 0〜4時のH4は、3時のH1（4時に確定）で初めて使える。4〜8時のH4は7時のH1から
    assert_values(out["x"], [np.nan, np.nan, np.nan, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0])


def test_join_higher_on_utc_time():
    h1 = pd.DataFrame({"time": pd.date_range("2025-01-06 20:00", periods=4, freq="h", tz="UTC")})
    d1 = pd.DataFrame({"time": pd.to_datetime(["2025-01-05 22:00", "2025-01-06 22:00"], utc=True), "x": [1.0, 2.0]})
    out = et.join_higher(h1, d1, 1, 24, on="time")
    # 22時に閉じる日足は、21時のH1（22時に確定）から使える。次の日足はまだ閉じていない
    assert_values(out["x"], [np.nan, 1.0, 1.0, 1.0])


def test_join_higher_rejects_unsorted():
    h1 = pd.DataFrame({"server_time": pd.to_datetime(["2025-01-06 01:00", "2025-01-06 00:00"])})
    h4 = pd.DataFrame({"server_time": pd.to_datetime(["2025-01-06 00:00"]), "x": [1.0]})
    with pytest.raises(ValueError):
        et.join_higher(h1, h4, 1, 4)


def _synthetic_h1(n_days: int = 40) -> pd.DataFrame:
    """月〜金の24時間、サーバー時間=UTC+2 の作り物のH1。"""
    server = pd.date_range("2025-01-06 00:00", periods=n_days * 24, freq="h")
    server = server[server.dayofweek < 5]
    rng = np.random.default_rng(1)
    close = 150 + rng.normal(0, 0.1, len(server)).cumsum()
    spread = rng.uniform(0.02, 0.2, len(server))
    return pd.DataFrame(
        {
            "time": (server - pd.Timedelta(hours=2)).tz_localize("UTC"),
            "server_time": server,
            "open": np.r_[close[0], close[:-1]],
            "high": np.maximum(close, np.r_[close[0], close[:-1]]) + spread,
            "low": np.minimum(close, np.r_[close[0], close[:-1]]) - spread,
            "close": close,
            "tick_volume": 1,
            "spread": 1.0,
            "n_h1": 1,
        }
    )


SMALL_CFG = {
    "data": {"timeframes": {"H1": 1, "H4": 4, "D1": 24}},
    "filters": {"low_vol_ratio": 0.85, "early_move_ratio": 0.5},
    "features": {
        "daily_cut_hour_utc": 22,   # 作り物のH1はサーバー時間=UTC+2なので、サーバー時間の0時区切りと同じ
        "ma_align": {"hours": 4, "cut_hour_utc": 0, "periods": [2, 3, 5], "warmup": False},
        "vol": {"atr_period": 3, "atr_method": "ewm", "median_window": 10, "median_min_periods": 5},
        "swing": {"lookback_days": 5, "swing_days": 2, "skip_days": 2},
        "sessions": CFG["features"]["sessions"],
    },
}


def _build(h1: pd.DataFrame) -> pd.DataFrame:
    return et.build_env_tags(h1, SMALL_CFG)


def test_build_env_tags_by_hand():
    h1 = _synthetic_h1()
    d1 = et.bars_utc(h1, 24, 22)
    tags = _build(h1)
    # 4時間足はUTC 0・4・8…時区切り。UTC 8〜12時の足の値は、11時のH1（12時に確定）から使える
    h4 = et.bars_utc(h1, 4)
    align = et.ma_alignment(h4["close"], [2, 3, 5], warmup=False)
    i = 10
    assert h4["time"].iloc[i].hour % 4 == 0
    at_close = tags[tags["time"] == h4["time"].iloc[i] + pd.Timedelta(hours=3)].iloc[0]
    before = tags[tags["time"] == h4["time"].iloc[i] + pd.Timedelta(hours=2)].iloc[0]
    assert at_close["ma_align_h4"] == align.iloc[i]
    assert before["ma_align_h4"] == align.iloc[i - 1]
    assert len(tags) == len(h1)
    # k+1日目の最初のH1は、k日目までの日足だけを使う
    sw = et.swing_levels(d1["high"], d1["low"], d1["close"], 5, 2, 2)
    k = next(
        i
        for i in range(10, len(d1))
        if sw["prev_up"].iloc[i - 1] > 0 and sw["prev_down"].iloc[i - 1] > 0 and d1["time"].iloc[i].dayofweek != 6
    )
    day = d1["time"].iloc[k]
    row = tags[tags["time"] == day].iloc[0]
    past = d1.iloc[:k]
    move = past["close"].diff(2)
    # 直近2本を除いた、その前の5本
    prev_up = move.clip(lower=0).iloc[-7:-2].max()
    prev_down = (-move).clip(lower=0).iloc[-7:-2].max()
    low5, high5 = past["low"].iloc[-5:].min(), past["high"].iloc[-5:].max()
    close_now = past["close"].iloc[-1]   # 今回の進みは、確定した最後の日足の終値で測る（元の round3.py と同じ）
    assert row["prev_up"] == pytest.approx(prev_up)
    assert row["prev_down"] == pytest.approx(prev_down)
    assert row["progress_long"] == pytest.approx(max(close_now - low5, 0) / prev_up)
    assert row["progress_short"] == pytest.approx(max(high5 - close_now, 0) / prev_down)
    assert row["early_long"] == (row["progress_long"] < 0.5)
    assert row["early_short"] == (row["progress_short"] < 0.5)
    # progress_price を h1_close にすると、判定するH1の終値で測る
    h1_cfg = copy.deepcopy(SMALL_CFG)
    h1_cfg["features"]["swing"]["progress_price"] = "h1_close"
    row_h1 = et.build_env_tags(h1, h1_cfg)
    row_h1 = row_h1[row_h1["time"] == day].iloc[0]
    assert row_h1["progress_long"] == pytest.approx(max(h1.loc[h1["time"] == day, "close"].iloc[0] - low5, 0) / prev_up)
    # 前日の最後のH1（確定は前日の日足が閉じた時刻）から同じ日足の値になる
    prev_row = tags[tags["time"] == day - pd.Timedelta(hours=1)].iloc[0]
    assert prev_row["prev_up"] == pytest.approx(prev_up)
    two_back = tags[tags["time"] == day - pd.Timedelta(hours=2)].iloc[0]
    assert two_back["prev_up"] == pytest.approx(d1["close"].iloc[: k - 1].diff(2).clip(lower=0).iloc[-7:-2].max())
    # 前回値幅が0のときは比を出さない（序盤かどうかも不明のまま）
    zero = tags[tags["prev_up"] == 0]
    assert len(zero) > 0 and zero["progress_long"].isna().all() and zero["early_long"].isna().all()
    # 値が出る前は NA のまま
    assert pd.isna(tags["vol_low"].iloc[0]) and pd.isna(tags["early_long"].iloc[0])
    assert pd.isna(tags["ma_align_h4"].iloc[0])   # 最初の4時間足が閉じるまでは分からない
    assert tags["vol_low"].dropna().isin([True, False]).all()
    assert set(tags["ma_align_h4"].dropna().unique()) <= {-1.0, 0.0, 1.0}


def test_build_env_tags_no_lookahead():
    """H1を途中で切って上位足から作り直しても、それまでのタグは変わらない。"""
    h1 = _synthetic_h1()
    full = _build(h1)
    for cut in (301, 500, 777):
        part = _build(h1.iloc[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_exact=False, rtol=1e-12)


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "USDJPY_H1.parquet").is_file(), reason="整備済みデータがない")
def test_real_data_tags():
    from fxsys.data.ingest import load_bars

    h1 = load_bars("USDJPY", "H1")
    tags = et.load_env_tags("USDJPY", CFG)
    assert len(tags) == len(h1)
    assert (tags["time"] == h1["time"]).all()
    # 1年中央値は120日分たまってから。2019年後半には出ている
    known = tags.loc[tags["vol_ratio"].notna(), "time"]
    assert pd.Timestamp("2019-06-01", tz="UTC") < known.iloc[0] < pd.Timestamp("2019-09-01", tz="UTC")
    late = tags[tags["time"] >= pd.Timestamp("2020-01-01", tz="UTC")]
    assert late[["ma_align_h4", "vol_ratio", "prev_up", "prev_down"]].notna().all().all()
    assert 0.1 < late["vol_low"].mean() < 0.5
    assert set(late["session_next"].unique()) == {"tokyo", "europe", "overlap", "ny", "other"}
    # 実データでも、途中で切って作り直した値と一致する（先読みなし）
    cut = 20000
    part = et.build_env_tags(h1.iloc[:cut], CFG)
    pd.testing.assert_frame_equal(part, tags.iloc[:cut], check_exact=False, rtol=1e-9)
