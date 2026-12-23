"""T6: 経済指標カレンダーの取り込み。時刻の換算（UTC+2 固定）と点検。"""
import json

import pandas as pd
import pytest

from fxsys.config import ROOT, load_config
from fxsys.data.bars import DataError
from fxsys.data.calendar import COLUMNS, MANIFEST, calendar_coverage, check_times, load_calendar, read_calendar_csv, run

CFG = load_config()
CHECK = CFG["data"]["calendar"]["check"]
HIGH = "CALENDAR_IMPORTANCE_HIGH"
HEADER = "time,country,currency,event,importance,actual,forecast,previous,impact\n"


def write_csv(path, rows):
    path.write_text(HEADER + "".join(",".join(r) + ",1,1,1,CALENDAR_IMPACT_NA\n" for r in rows), encoding="utf-16")


def nfp(stamp):
    return (stamp, "US", "USD", CHECK["event"], HIGH)


def test_read_converts_fixed_offset_to_utc(tmp_path):
    # 冬も夏も time 列は UTC+2。米雇用統計はNY 8:30 = 冬 13:30 UTC（15:30）、夏 12:30 UTC（14:30）
    write_csv(tmp_path / "calendar.csv", [nfp("2024.07.05 14:30"), nfp("2024.01.05 15:30"), ("2024.01.05 15:30", "JP", "JPY", "x", HIGH)])
    cal = read_calendar_csv(tmp_path / "calendar.csv", 2)
    assert list(cal.columns) == COLUMNS
    assert cal["time"].is_monotonic_increasing and str(cal["time"].dtype) == "datetime64[ns, UTC]"
    assert cal["time"].tolist() == [pd.Timestamp(t, tz="UTC") for t in ("2024-01-05 13:30", "2024-01-05 13:30", "2024-07-05 12:30")]
    assert cal["currency"].tolist() == ["USD", "JPY", "USD"]   # 同じ時刻は元の並び順
    assert cal["source_time"].iloc[2] == pd.Timestamp("2024-07-05 14:30")
    assert check_times(cal, CHECK) == 1.0


def test_check_stops_when_offset_is_wrong(tmp_path):
    # 夏に書き出したファイル（UTC+3）を UTC+2 として読むと、米雇用統計が 9:30 になって止まる
    write_csv(tmp_path / "calendar.csv", [nfp("2024.07.05 15:30"), nfp("2024.01.05 16:30")])
    cal = read_calendar_csv(tmp_path / "calendar.csv", 2)
    with pytest.raises(DataError, match="時刻がずれている"):
        check_times(cal, CHECK)
    assert check_times(read_calendar_csv(tmp_path / "calendar.csv", 3), CHECK) == 1.0
    with pytest.raises(DataError, match="点検用の指標が無い"):
        check_times(cal[cal["currency"] == "JPY"], CHECK)


def test_read_rejects_missing_columns(tmp_path):
    (tmp_path / "calendar.csv").write_text("time,currency\n2024.01.05 15:30,USD\n", encoding="utf-16")
    with pytest.raises(DataError, match="列がない"):
        read_calendar_csv(tmp_path / "calendar.csv", 2)


def test_run_writes_parquet_and_manifest(tmp_path):
    src = tmp_path / "mt5"
    src.mkdir()
    write_csv(src / "calendar.csv", [nfp("2018.12.07 15:30"), nfp("2024.01.05 15:30"), nfp("2024.07.05 14:30")])
    manifest = run(src, tmp_path / "out", CFG)
    cal = load_calendar(tmp_path / "out")
    assert len(cal) == manifest["rows"] == 2   # data.start（2019年）より前は落とす
    assert manifest["utc_offset_hours"] == 2 and manifest["time_check_ratio"] == 1.0
    assert json.loads((tmp_path / "out" / MANIFEST).read_text(encoding="utf-8")) == manifest


def test_processed_calendar():
    cal = load_calendar()
    manifest = json.loads((ROOT / CFG["data"]["processed_dir"] / MANIFEST).read_text(encoding="utf-8"))
    assert list(cal.columns) == COLUMNS and len(cal) == manifest["rows"] > 20000
    assert cal["time"].is_monotonic_increasing
    assert cal["time"].iloc[0] >= pd.Timestamp(CFG["data"]["start"], tz="UTC")
    assert set(CFG["filters"]["news_importance"]) <= set(cal["importance"])
    for currencies in CFG["filters"]["news_currencies"].values():
        assert set(currencies) <= set(cal["currency"])
    assert check_times(cal, CHECK) >= CHECK["min_ratio"]
    # 夏も冬も、日銀の金利決定は東京の昼前後、ECBの金利決定はフランクフルトの午後になる
    boj = cal[(cal["event"] == "日銀金利決定")]["time"].dt.tz_convert("Asia/Tokyo").dt.hour
    assert len(boj) > 50 and boj.between(10, 14).all()
    ecb = cal[(cal["event"] == "ECB金利決定")]["time"].dt.tz_convert("Europe/Berlin").dt.strftime("%H:%M")
    assert len(ecb) > 50 and set(ecb) <= {"13:45", "14:15"}


# --- T10: 書き出しスクリプトのずれの列と、先の予定がどこまであるか ---
def test_offset_column_overrides_config(tmp_path):
    # 夏に書き出したファイルは全行 UTC+3。utc_offset_h 列があれば、config の値（2）より優先する
    p = tmp_path / "calendar.csv"
    p.write_text(HEADER.strip() + ",utc_offset_h\n" + ",".join(nfp("2024.07.05 15:30")) + ",1,1,1,CALENDAR_IMPACT_NA,3\n"
                 + ",".join(nfp("2024.01.05 16:30")) + ",,,,CALENDAR_IMPACT_NA,3\n", encoding="utf-16")
    cal = read_calendar_csv(p, 2)
    assert list(cal["time"]) == [pd.Timestamp("2024-01-05 13:30", tz="UTC"), pd.Timestamp("2024-07-05 12:30", tz="UTC")]
    assert check_times(cal, CHECK) == 1.0
    p.write_text(HEADER.strip() + ",utc_offset_h\n" + ",".join(nfp("2024.07.05 15:30")) + ",1,1,1,CALENDAR_IMPACT_NA,3\n"
                 + ",".join(nfp("2024.01.05 16:30")) + ",1,1,1,CALENDAR_IMPACT_NA,2\n", encoding="utf-16")
    with pytest.raises(DataError):
        read_calendar_csv(p, 2)


def test_calendar_coverage():
    cal = pd.DataFrame({
        "time": pd.to_datetime(["2026-12-15 02:00", "2026-12-30 13:30", "2027-01-20 00:00"], utc=True),
        "importance": [HIGH, HIGH, "CALENDAR_IMPORTANCE_MODERATE"],
    })
    now = pd.Timestamp("2026-12-24 00:00", tz="UTC")
    c = calendar_coverage(cal, now, 7)
    assert c["last"] == pd.Timestamp("2027-01-20", tz="UTC") and c["days_ahead"] == 27.0 and not c["stale"]
    c = calendar_coverage(cal, now, 7, importance=[HIGH])
    assert round(c["days_ahead"], 2) == 6.56 and c["stale"]
    assert calendar_coverage(cal.iloc[:0], now, 7)["stale"]


def test_current_calendar_has_no_future_events():
    """今の calendar.csv は書き出した日（2026-12-15）までしか無い。ライブの前に更新が要る（docs/spec_mt5_reader.md 4章）。"""
    c = calendar_coverage(load_calendar(), pd.Timestamp("2026-12-24", tz="UTC"), CFG["live"]["calendar"]["max_age_days"])
    assert c["stale"] and c["days_ahead"] < 0
