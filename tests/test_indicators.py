"""T3: 指標が、数本の足の手計算と一致することを確認する。"""
import numpy as np
import pandas as pd
import pytest

from fxsys.features import indicators as ind

# 手計算に使う5本の足
HIGH = pd.Series([10.0, 11.0, 12.0, 11.0, 13.0])
LOW = pd.Series([9.0, 9.5, 10.5, 9.0, 11.0])
CLOSE = pd.Series([9.5, 10.5, 11.0, 10.0, 12.5])


def assert_values(series, expected):
    np.testing.assert_allclose(series.to_numpy(dtype=float), np.array(expected, dtype=float), rtol=1e-12, equal_nan=True)


def test_sma():
    assert_values(ind.sma(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 3), [np.nan, np.nan, 2.0, 3.0, 4.0])


def test_ema():
    # 係数 2/(3+1)=0.5、初期値は最初の値: 1 → 1.5 → 2.25 → 3.125 → 4.0625
    assert_values(ind.ema(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 3), [np.nan, np.nan, 2.25, 3.125, 4.0625])


def test_true_range():
    # 2本目以降は max(高−安, |高−前終|, |安−前終|)
    assert_values(ind.true_range(HIGH, LOW, CLOSE), [1.0, 1.5, 1.5, 2.0, 3.0])


def test_atr_wilder():
    # 初期値 (1+1.5+1.5)/3=4/3、次 (4/3×2+2)/3=14/9、次 (14/9×2+3)/3=55/27
    assert_values(ind.atr(HIGH, LOW, CLOSE, 3, "wilder"), [np.nan, np.nan, 4 / 3, 14 / 9, 55 / 27])


def test_atr_sma():
    assert_values(ind.atr(HIGH, LOW, CLOSE, 3, "sma"), [np.nan, np.nan, 4 / 3, 5 / 3, 13 / 6])


def test_atr_ewm_matches_original_engine():
    # 元の検証コード: tr.ewm(alpha=1/n, adjust=False).mean()。最初のTRが初期値で、最初の足から値が出る
    # 1 → 1+(1.5-1)/3=7/6 → 7/6+(1.5-7/6)/3=23/18 → 23/18+(2-23/18)/3=41/27 → 41/27+(3-41/27)/3=163/81
    assert_values(ind.atr(HIGH, LOW, CLOSE, 3, "ewm"), [1.0, 7 / 6, 23 / 18, 41 / 27, 163 / 81])


def test_atr_unknown_method():
    with pytest.raises(ValueError):
        ind.atr(HIGH, LOW, CLOSE, 3, "x")


def test_adx():
    # n=2。+DM=[-,1,1,0,2]、−DM=[-,0,0,1.5,0]、TR=[1,1.5,1.5,2,3]
    # ATR: 1.25, 1.375, 1.6875, 2.34375（2本目から）
    # 平滑+DM: 1, 0.5, 1.25 / 平滑−DM: 0, 0.75, 0.375（3本目から）
    out = ind.adx(HIGH, LOW, CLOSE, 2)
    assert_values(out["plus_di"], [np.nan, np.nan, 100 * 1 / 1.375, 100 * 0.5 / 1.6875, 100 * 1.25 / 2.34375])
    assert_values(out["minus_di"], [np.nan, np.nan, 0.0, 100 * 0.75 / 1.6875, 100 * 0.375 / 2.34375])
    # DX: 100, 100×0.25/1.25=20, 100×0.875/1.625。ADX: (100+20)/2=60、(60+DX)/2
    dx_last = 100 * 0.875 / 1.625
    assert_values(out["adx"], [np.nan, np.nan, np.nan, 60.0, (60.0 + dx_last) / 2])


def test_macd():
    close = pd.Series([1.0, 2.0, 4.0, 7.0, 11.0])
    out = ind.macd(close, fast=2, slow=3, signal=2)
    # EMA2（係数2/3）: 1, 5/3, 29/9, 155/27, 749/81 / EMA3（係数1/2）: 1, 1.5, 2.75, 4.875, 7.9375
    m2, m3, m4 = 29 / 9 - 2.75, 155 / 27 - 4.875, 749 / 81 - 7.9375
    assert_values(out["macd"], [np.nan, np.nan, m2, m3, m4])
    s3 = m2 + (2 / 3) * (m3 - m2)
    s4 = s3 + (2 / 3) * (m4 - s3)
    assert_values(out["signal"], [np.nan, np.nan, np.nan, s3, s4])
    assert_values(out["hist"], [np.nan, np.nan, np.nan, m3 - s3, m4 - s4])


def test_donchian_excludes_current_bar():
    out = ind.donchian(HIGH, LOW, 2)
    assert_values(out["upper"], [np.nan, np.nan, 11.0, 12.0, 12.0])
    assert_values(out["lower"], [np.nan, np.nan, 9.0, 9.5, 9.0])


def test_ichimoku():
    high = pd.Series([10.0, 12.0, 11.0, 14.0, 13.0, 15.0])
    low = pd.Series([8.0, 9.0, 10.0, 11.0, 12.0, 11.0])
    out = ind.ichimoku(high, low, tenkan=2, kijun=3, senkou_b=4, shift=2)
    # 転換線=(直近2本の高値+安値)/2、基準線=(直近3本)/2
    assert_values(out["tenkan"], [np.nan, 10.0, 10.5, 12.0, 12.5, 13.0])
    assert_values(out["kijun"], [np.nan, np.nan, 10.0, 11.5, 12.0, 13.0])
    # 先行スパンは2本前の値: A=(転換+基準)/2、B=(直近4本の高値+安値)/2
    assert_values(out["span_a"], [np.nan, np.nan, np.nan, np.nan, 10.25, 11.75])
    assert_values(out["span_b"], [np.nan, np.nan, np.nan, np.nan, np.nan, 11.0])


def test_bollinger():
    out = ind.bollinger(pd.Series([1.0, 2.0, 3.0, 4.0]), 4, 2.0)
    sd = np.sqrt(1.25)  # 母標準偏差
    assert_values(out["mid"], [np.nan, np.nan, np.nan, 2.5])
    assert_values(out["upper"], [np.nan, np.nan, np.nan, 2.5 + 2 * sd])
    assert_values(out["lower"], [np.nan, np.nan, np.nan, 2.5 - 2 * sd])
    # ddof=1 は標本標準偏差（元の検証コードと同じ）
    sample = ind.bollinger(pd.Series([1.0, 2.0, 3.0, 4.0]), 4, 2.0, ddof=1)
    assert_values(sample["upper"], [np.nan, np.nan, np.nan, 2.5 + 2 * np.sqrt(5 / 3)])


def test_wilder_skips_leading_nan_and_rejects_inner_nan():
    assert_values(ind.wilder(pd.Series([np.nan, 2.0, 4.0, 6.0]), 2), [np.nan, np.nan, 3.0, 4.5])
    assert ind.wilder(pd.Series([np.nan, 1.0]), 2).isna().all()
    with pytest.raises(ValueError):
        ind.wilder(pd.Series([1.0, np.nan, 2.0]), 2)


def test_no_lookahead_when_truncated():
    """途中で切ったデータで計算し直しても、それまでの値は変わらない。"""
    rng = np.random.default_rng(0)
    close = pd.Series(100 + rng.normal(0, 1, 300).cumsum())
    high, low = close + rng.uniform(0.1, 1, 300), close - rng.uniform(0.1, 1, 300)

    def calc(h, l, c):
        return pd.concat(
            [
                ind.ema(c, 20).rename("ema"),
                ind.atr(h, l, c, 14).rename("atr"),
                ind.atr(h, l, c, 14, "ewm").rename("atr_ewm"),
                ind.adx(h, l, c, 14),
                ind.macd(c, 12, 26, 9),
                ind.donchian(h, l, 20),
                ind.ichimoku(h, l),
                ind.bollinger(c, 20, 2.0).add_prefix("bb_"),
            ],
            axis=1,
        )

    full = calc(high, low, close)
    for cut in (120, 200, 299):
        part = calc(high[:cut], low[:cut], close[:cut])
        pd.testing.assert_frame_equal(part, full.iloc[:cut], check_exact=False, rtol=1e-12)


# ---------- T5で足した選択肢（元の検証コードと同じ出し始め） ----------
def test_ema_without_warmup_starts_at_first_bar():
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    out = ind.ema(x, 3, warmup=False)
    assert out.tolist() == pytest.approx([1.0, 1.5, 2.25, 3.125])  # 係数0.5、最初の値が初期値
    assert ind.ema(x, 3).isna().tolist() == [True, True, False, False]
    assert ind.ema(x, 3).iloc[3] == pytest.approx(3.125)  # 値そのものは同じ


def test_adx_ewm_matches_original_formula():
    rng = np.random.default_rng(0)
    close = pd.Series(100 + rng.normal(0, 0.3, 300).cumsum())
    high, low = close + rng.uniform(0.05, 0.3, 300), close - rng.uniform(0.05, 0.3, 300)
    out = ind.adx(high, low, close, 14, method="ewm")
    up, dn = high.diff(), -low.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0))
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0))
    pc = close.shift()
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    a = tr.ewm(alpha=1 / 14, adjust=False).mean()
    pdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / a
    expect = (100 * (pdi - mdi).abs() / (pdi + mdi)).ewm(alpha=1 / 14, adjust=False).mean()
    assert np.allclose(out["adx"], expect, equal_nan=True)
    # 十分に本数がたまれば、ワイルダーの初期値で始めたものとほぼ同じ
    assert abs(out["adx"].iloc[-1] - ind.adx(high, low, close, 14)["adx"].iloc[-1]) < 0.01
    with pytest.raises(ValueError):
        ind.adx(high, low, close, 14, method="x")
