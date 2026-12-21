"""元の環境分析コード（fx-strategy/scripts の env_analysis.py・round3.py・round3_wf.py）のうち、
I-01 のフィルターに使う部分。

テストと再現レポートの比較相手としてだけ使う（本体のコードからは呼ばない）。式は元のまま写してある。
元の全文は 2026-12-21 にユーザーが共有（プロジェクトの共有ファイル）。違いは読み込み部分だけで、
元は load_mt5 の表と保存済みの取引（pkl）、ここは H1 の表と取引一覧を引数で受け取る。
取引の後からタグを付けて、当てはまる取引を除く（元の検証のフィルターは「後付けの除外」）。
"""
import numpy as np
import pandas as pd

from original_engine import atr, ema


def _h(h1: pd.DataFrame) -> pd.DataFrame:
    return h1.set_index("time")[["open", "high", "low", "close"]]


def features(h1: pd.DataFrame):
    """env_analysis.features。日足（UTC22時区切り）のボラと、4時間足（UTC区切り）のMA整列。索引は確定時刻。"""
    h = _h(h1)
    hh = h.copy()
    hh.index = hh.index + pd.Timedelta(hours=2)
    d = hh.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    f = pd.DataFrame(index=d.index + pd.Timedelta(days=1) - pd.Timedelta(hours=2))
    a = atr(d)
    f["vol_ratio"] = (a / a.rolling(250, min_periods=120).median()).values
    h4 = h.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    es = [ema(h4.close, n) for n in (20, 50, 100, 200)]
    al = np.where((es[0] > es[1]) & (es[1] > es[2]) & (es[2] > es[3]), 1,
                  np.where((es[0] < es[1]) & (es[1] < es[2]) & (es[2] < es[3]), -1, 0))
    g = pd.DataFrame({"h4_align": al}, index=h4.index + pd.Timedelta(hours=4))
    return f.sort_index(), g.sort_index()


def daily(h1: pd.DataFrame) -> pd.DataFrame:
    """round3.daily。索引は日足の確定時刻。"""
    hh = _h(h1).copy()
    hh.index += pd.Timedelta(hours=2)
    d = hh.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    d.index = d.index + pd.Timedelta(days=1) - pd.Timedelta(hours=2)
    return d


def v03(d: pd.DataFrame) -> pd.DataFrame:
    """round3.v03。前回の同方向値幅と今回の進み（どちらも日足の値）。"""
    a = atr(d)
    rise5 = (d.close - d.close.shift(5)).clip(lower=0)
    fall5 = (d.close.shift(5) - d.close).clip(lower=0)
    prev_up = rise5.shift(5).rolling(20).max()
    prev_dn = fall5.shift(5).rolling(20).max()
    cur_up = d.close - d.low.rolling(20).min()
    cur_dn = d.high.rolling(20).max() - d.close
    return pd.DataFrame(dict(atr_d=a, prev_up=prev_up, prev_dn=prev_dn, cur_up=cur_up, cur_dn=cur_dn))


def sess_name(ts):
    ld = ts.tz_convert("Europe/London")
    ny = ts.tz_convert("America/New_York")
    tk = ts.tz_convert("Asia/Tokyo")
    th, lh, nh = tk.hour, ld.hour, ny.hour
    if 8 <= nh < 12 and 7 <= lh < 16:
        return "欧米重複"
    if 7 <= lh < 16:
        return "欧州"
    if 8 <= nh < 17:
        return "NY"
    if 9 <= th < 15:
        return "東京"
    return "その他"


def tag(trades: pd.DataFrame, h1: pd.DataFrame) -> pd.DataFrame:
    """env_analysis.tag と round3 のタグ付け。trades は original_engine.run の結果（1ペア分）。"""
    F, G = features(h1)
    t = trades.copy()
    t["entry"] = pd.to_datetime(t.entry, utc=True)
    t = t.sort_values("entry").reset_index(drop=True)
    x = pd.merge_asof(t, F, left_on="entry", right_index=True, direction="backward")
    x = pd.merge_asof(x, G, left_on="entry", right_index=True, direction="backward")
    x["MA整列(4H)"] = np.where(x.h4_align == 0, "混在", np.where(x.h4_align == x.dir, "同方向", "逆方向"))
    x["ボラ(日足ATR/1年中央値)"] = pd.cut(x.vol_ratio, [-1, 0.85, 1.15, 99], labels=["低 <0.85", "中", "高 >1.15"]).astype(str)
    x["時間帯"] = [sess_name(ts) for ts in x.entry]
    x["期間"] = np.where(x.entry.dt.year <= 2023, "学習", "検証")
    f = v03(daily(h1)).dropna()
    x = pd.merge_asof(x.sort_values("entry"), f, left_on="entry", right_index=True, direction="backward")
    L = x.dir > 0
    prev_same = np.where(L, x.prev_up, x.prev_dn) / x.atr_d
    cur_same = np.where(L, x.cur_up, x.cur_dn) / x.atr_d
    x["消化率"] = cur_same / pd.Series(prev_same, index=x.index).replace(0, np.nan)
    x["今回の進み/前回値幅"] = pd.cut(
        x.消化率, [-1, 0.5, 1.0, 1.5, 99], labels=["<0.5 まだ序盤", "0.5-1.0", "1.0-1.5 前回並み超え", ">1.5 伸び切り"]
    ).astype(str)
    return x


MA = lambda g: g["MA整列(4H)"] != "逆方向"  # noqa: E731
VOL = lambda g: g["ボラ(日足ATR/1年中央値)"] != "低 <0.85"  # noqa: E731
NOT_NY = lambda g: g["時間帯"] != "NY"  # noqa: E731
NOT_OVERLAP = lambda g: g["時間帯"] != "欧米重複"  # noqa: E731
NOT_EARLY = lambda g: g["今回の進み/前回値幅"] != "<0.5 まだ序盤"  # noqa: E731
# 条件の名前は config/i01.yaml の filters.sets と同じ
KEEP = {
    "ma_against": MA,
    "vol_low": VOL,
    "session_ny": NOT_NY,
    "session_overlap": NOT_OVERLAP,
    "early": NOT_EARLY,
}


def keep_mask(x: pd.DataFrame, conditions: list[str]) -> pd.Series:
    """conditions のどれにも当たらない取引（残す取引）。"""
    m = pd.Series(True, index=x.index)
    for c in conditions:
        m &= KEEP[c](x)
    return m
