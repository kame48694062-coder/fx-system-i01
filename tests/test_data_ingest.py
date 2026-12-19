"""T2: 足データの取り込み（H1→H4・D1、欠落一覧）のテスト。"""
import json

import pandas as pd
import pytest

from fxsys.config import ROOT, load_config
from fxsys.data.bars import (
    GAP_HOLIDAY,
    GAP_UNKNOWN,
    DataError,
    expected_h1_times,
    find_gaps,
    prepare_h1,
    read_h1_csv,
    resample_server,
    validate_h1,
)
from fxsys.data.ingest import load_bars, run, write_gap_report

CFG = load_config()
DATA = CFG["data"]
PROCESSED = ROOT / DATA["processed_dir"]


def make_raw(start_utc: str, n: int, offset_h: int = 2, base: float = 100.0) -> pd.DataFrame:
    """連続するH1をn本。i本目は open=base+i、high=open+0.5、low=open-0.5、close=open+0.1。"""
    time = pd.date_range(start_utc, periods=n, freq="h", tz="UTC")
    o = base + pd.Series(range(n), dtype=float)
    return pd.DataFrame(
        {
            "time": time,
            "server_time": time.tz_localize(None) + pd.Timedelta(hours=offset_h),
            "server_utc_offset_h": offset_h,
            "open": o,
            "high": o + 0.5,
            "low": o - 0.5,
            "close": o + 0.1,
            "tick_volume": 10,
            "spread": 20,
            "real_volume": 0,
        }
    )


def write_csv(df: pd.DataFrame, path) -> None:
    out = df.copy()
    out["time"] = out["time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out["server_time"] = out["server_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_csv(path, index=False)


# ---- 読み込みと点検 ----

def test_read_csv_roundtrip(tmp_path):
    raw = make_raw("2024-01-02 22:00", 6)
    write_csv(raw, tmp_path / "X_H1.csv")
    got = read_h1_csv(tmp_path / "X_H1.csv")
    assert str(got["time"].dt.tz) == "UTC"
    assert got["server_time"].dt.tz is None
    assert got["time"].iloc[0] == pd.Timestamp("2024-01-02 22:00", tz="UTC")
    assert got["server_time"].iloc[0] == pd.Timestamp("2024-01-03 00:00")
    validate_h1(got, "X")


@pytest.mark.parametrize(
    "breaker, word",
    [
        (lambda d: pd.concat([d, d.iloc[[2]]], ignore_index=True), "昇順"),
        (lambda d: pd.concat([d.iloc[:3], d.iloc[[2]], d.iloc[3:]], ignore_index=True), "重複"),
        (lambda d: d.assign(high=d["open"] - 1.0), "矛盾"),
        (lambda d: d.assign(server_utc_offset_h=3), "server_utc_offset_h"),
        (lambda d: d.assign(close=d["close"].where(d.index != 1)), "欠損"),
        (lambda d: d.assign(time=d["time"] + pd.Timedelta(minutes=5), server_time=d["server_time"] + pd.Timedelta(minutes=5)), "正時"),
    ],
)
def test_validate_rejects_bad_data(breaker, word):
    with pytest.raises(DataError, match=word):
        validate_h1(breaker(make_raw("2024-01-02 22:00", 6)), "X")


def test_prepare_drops_before_start_and_unfinished_bar():
    raw = make_raw("2018-12-31 22:00", 6)  # 22,23 が2018年
    h1 = prepare_h1(raw, "2019-01-01", known_until=pd.Timestamp("2019-01-01 03:30", tz="UTC"))
    # 03:00の足は04:00に確定するので、03:30時点では未確定
    assert list(h1["time"].dt.hour) == [0, 1, 2]
    assert (h1["n_h1"] == 1).all()


# ---- H4・D1（サーバー時間区切り） ----

def test_h4_uses_server_time_boundaries_winter():
    # UTC+2: サーバー0時 = UTC22時。H4は UTC 22, 02, 06, ... で区切られる
    h1 = prepare_h1(make_raw("2024-01-02 22:00", 8, offset_h=2), "2019-01-01")
    h4 = resample_server(h1, 4)
    assert list(h4["time"]) == [pd.Timestamp("2024-01-02 22:00", tz="UTC"), pd.Timestamp("2024-01-03 02:00", tz="UTC")]
    assert list(h4["server_time"]) == [pd.Timestamp("2024-01-03 00:00"), pd.Timestamp("2024-01-03 04:00")]
    first = h4.iloc[0]  # H1の0〜3本目
    assert first["open"] == 100.0
    assert first["high"] == 103.5
    assert first["low"] == 99.5
    assert first["close"] == 103.1
    assert first["tick_volume"] == 40
    assert first["n_h1"] == 4


def test_h4_uses_server_time_boundaries_summer():
    # UTC+3: サーバー0時 = UTC21時
    h1 = prepare_h1(make_raw("2024-07-02 21:00", 8, offset_h=3), "2019-01-01")
    h4 = resample_server(h1, 4)
    assert list(h4["time"].dt.hour) == [21, 1]
    assert list(h4["server_time"].dt.hour) == [0, 4]


def test_h4_starting_mid_bucket_and_unfinished_last_bar_dropped():
    # サーバー02時から7本: [02,03] [04..07] [08] → 最後の08時台は1本しかなく未確定
    h1 = prepare_h1(make_raw("2024-01-03 00:00", 7, offset_h=2), "2019-01-01")
    h4 = resample_server(h1, 4)
    assert list(h4["server_time"].dt.hour) == [0, 4]
    assert list(h4["n_h1"]) == [2, 4]
    # 最初のH1が欠けていても、足の時刻は区切りの始まり（サーバー0時 = UTC22時）
    assert h4["time"].iloc[0] == pd.Timestamp("2024-01-02 22:00", tz="UTC")


def test_h4_keeps_short_bar_inside_history():
    # 途中の欠け（休場など）は補完せず、本数の少ない足として残す
    raw = make_raw("2024-01-02 22:00", 12, offset_h=2).drop(index=[5, 6]).reset_index(drop=True)
    h4 = resample_server(prepare_h1(raw, "2019-01-01"), 4)
    assert list(h4["n_h1"]) == [4, 2, 4]
    assert h4.iloc[1]["open"] == 104.0 and h4.iloc[1]["close"] == 107.1


def test_d1_is_server_day():
    # サーバー日付 1/3 = UTC 1/2 22:00 〜 1/3 21:00
    h1 = prepare_h1(make_raw("2024-01-02 22:00", 30, offset_h=2), "2019-01-01")
    d1 = resample_server(h1, 24)
    assert len(d1) == 1  # 2日目は6本しかなく未確定
    row = d1.iloc[0]
    assert row["time"] == pd.Timestamp("2024-01-02 22:00", tz="UTC")
    assert row["server_time"] == pd.Timestamp("2024-01-03 00:00")
    assert row["n_h1"] == 24
    assert row["open"] == 100.0 and row["close"] == 123.1
    assert row["high"] == 123.5 and row["low"] == 99.5


def test_resample_does_not_use_later_bars():
    # 先の足を足しても、確定済みの上位足は変わらない
    raw = make_raw("2024-01-02 22:00", 40, offset_h=2)
    full = resample_server(prepare_h1(raw, "2019-01-01"), 4)
    cut = resample_server(prepare_h1(raw.iloc[:17], "2019-01-01"), 4)
    pd.testing.assert_frame_equal(full.iloc[: len(cut)], cut)
    assert len(cut) == 4


# ---- 取引時間と欠落 ----

def test_expected_session_is_sunday_17_to_friday_17_new_york():
    # 2024-01-05 は金曜（冬時間: NY17時 = UTC22時）
    idx = expected_h1_times(pd.Timestamp("2024-01-05 20:00", tz="UTC"), pd.Timestamp("2024-01-08 00:00", tz="UTC"), DATA["session"])
    assert list(idx) == [
        pd.Timestamp("2024-01-05 20:00", tz="UTC"),
        pd.Timestamp("2024-01-05 21:00", tz="UTC"),
        pd.Timestamp("2024-01-07 22:00", tz="UTC"),
        pd.Timestamp("2024-01-07 23:00", tz="UTC"),
        pd.Timestamp("2024-01-08 00:00", tz="UTC"),
    ]
    # 夏時間: NY17時 = UTC21時
    idx = expected_h1_times(pd.Timestamp("2024-07-05 19:00", tz="UTC"), pd.Timestamp("2024-07-07 21:00", tz="UTC"), DATA["session"])
    assert list(idx.hour) == [19, 20, 21]


def test_find_gaps_ignores_weekend_and_classifies():
    # 木曜から翌週月曜まで。週末は欠落にしない
    raw = make_raw("2024-01-04 00:00", 24 * 5, offset_h=2)
    session_idx = expected_h1_times(raw["time"].iloc[0], raw["time"].iloc[-1], DATA["session"])
    raw = raw[raw["time"].isin(session_idx)].reset_index(drop=True)
    h1 = prepare_h1(raw, "2019-01-01")
    assert find_gaps(h1, "X", DATA["session"], DATA["holidays"]).empty

    # 木曜の3本を抜く → 要確認の欠落が1区間
    cut = h1[~h1["time"].isin(pd.date_range("2024-01-04 10:00", periods=3, freq="h", tz="UTC"))].reset_index(drop=True)
    gaps = find_gaps(cut, "X", DATA["session"], DATA["holidays"])
    assert len(gaps) == 1
    g = gaps.iloc[0]
    assert g["start_utc"] == pd.Timestamp("2024-01-04 10:00", tz="UTC")
    assert g["end_utc"] == pd.Timestamp("2024-01-04 12:00", tz="UTC")
    assert g["start_server"] == pd.Timestamp("2024-01-04 12:00")
    assert g["missing_h1"] == 3
    assert g["kind"] == GAP_UNKNOWN


def test_find_gaps_holiday_and_short_tail():
    raw = make_raw("2024-12-24 00:00", 72, offset_h=2)  # 火〜木
    h1 = prepare_h1(raw, "2019-01-01")
    cut = h1[~h1["time"].isin(pd.date_range("2024-12-24 20:00", periods=30, freq="h", tz="UTC"))].reset_index(drop=True)
    gaps = find_gaps(cut, "X", DATA["session"], DATA["holidays"])
    assert list(gaps["kind"]) == [GAP_HOLIDAY]
    assert gaps.iloc[0]["missing_h1"] == 30

    # 他ペアより末尾が短いと、その分が欠落として出る
    short = h1.iloc[:-5]
    gaps = find_gaps(short, "X", DATA["session"], DATA["holidays"], end=h1["time"].iloc[-1])
    assert len(gaps) == 1 and gaps.iloc[0]["missing_h1"] == 5


# ---- 一連の流れ ----

def test_run_end_to_end(tmp_path):
    src, out = tmp_path / "mt5", tmp_path / "processed"
    src.mkdir()
    for i, symbol in enumerate(DATA["symbols"]):
        raw = make_raw("2024-01-02 22:00", 48, offset_h=2, base=100.0 + i)
        if i == 0:
            raw = raw.drop(index=[10, 11]).reset_index(drop=True)
        write_csv(raw, src / f"{symbol}_H1.csv")
    (src / "meta.json").write_text(json.dumps({"exported_at_utc": "2024-01-04T21:30:00+00:00"}), encoding="utf-8")

    manifest = run(src, out, CFG)
    first = DATA["symbols"][0]
    for symbol in DATA["symbols"]:
        for tf in DATA["timeframes"]:
            bars = load_bars(symbol, tf, out)
            assert len(bars) == manifest["files"][f"{symbol}_{tf}.parquet"]["rows"]
            assert str(bars["time"].dt.tz) == "UTC"
            assert bars["time"].is_monotonic_increasing
    # 最後のH1（21:00）は書き出し時刻21:30には未確定なので落ちる
    assert len(load_bars(DATA["symbols"][1], "H1", out)) == 47
    assert manifest["gaps"][first] == {"ranges": 1, "missing_h1": 2, "unknown_ranges": 1}
    assert manifest["gaps"][DATA["symbols"][1]]["ranges"] == 0

    write_gap_report(out, tmp_path / "data_gaps.md")
    text = (tmp_path / "data_gaps.md").read_text(encoding="utf-8")
    assert f"| {first} | 2024-01-03 08:00 | 2024-01-03 09:00 |" in text


# ---- コミット済みの整備済みデータ ----

@pytest.mark.parametrize("symbol", DATA["symbols"])
@pytest.mark.parametrize("tf", list(DATA["timeframes"]))
def test_processed_files(symbol, tf):
    bars = load_bars(symbol, tf)
    hours = DATA["timeframes"][tf]
    assert bars["time"].iloc[0] < pd.Timestamp("2019-01-08", tz="UTC")  # 2019年の初めから
    assert bars["time"].iloc[0] >= pd.Timestamp(DATA["start"], tz="UTC")
    assert bars["time"].is_monotonic_increasing and not bars["time"].duplicated().any()
    assert not bars.isna().any().any()
    assert bars["n_h1"].between(1, hours).all()
    assert (bars["high"] >= bars[["open", "close"]].max(axis=1)).all()
    assert (bars["low"] <= bars[["open", "close"]].min(axis=1)).all()
    assert (bars["server_time"] == bars["server_time"].dt.floor(f"{hours}h")).all()
    offset_h = (bars["server_time"] - bars["time"].dt.tz_localize(None)) / pd.Timedelta(hours=1)
    assert offset_h.isin([2, 3]).all()


def test_processed_h4_matches_h1():
    h1, h4 = load_bars("USDJPY", "H1"), load_bars("USDJPY", "H4")
    row = h4.iloc[1000]
    part = h1[(h1["server_time"] >= row["server_time"]) & (h1["server_time"] < row["server_time"] + pd.Timedelta(hours=4))]
    assert len(part) == row["n_h1"]
    assert row["open"] == part["open"].iloc[0] and row["close"] == part["close"].iloc[-1]
    assert row["high"] == part["high"].max() and row["low"] == part["low"].min()
    assert h4["n_h1"].sum() <= len(h1)  # 末尾の未確定分だけ少ない


def test_gap_list_and_manifest_exist():
    manifest = json.loads((PROCESSED / "manifest.json").read_text(encoding="utf-8"))
    gaps = pd.read_csv(PROCESSED / "gaps.csv")
    assert manifest["source_commit"]
    for symbol in DATA["symbols"]:
        assert manifest["gaps"][symbol]["ranges"] == int((gaps["symbol"] == symbol).sum())
    assert set(gaps["kind"]) <= {GAP_HOLIDAY, GAP_UNKNOWN}
    assert (ROOT / "docs" / "data_gaps.md").is_file()
