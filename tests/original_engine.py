"""元の検証コード（fx-strategy/scripts の engine.py・strategies.py、2026-12-08 版）のうち、I-01 の7組に使う部分。

テストの比較相手としてだけ使う（本体のコードからは呼ばない）。式は元のまま写してある。
元の全文は 2026-12-21 にユーザーが共有（docs/spec_rules.md）。違いは読み込み部分だけで、
元は CSV の time 列を索引にした表（load_mt5）、ここは同じ形の表を引数で受け取る。
"""
import numpy as np
import pandas as pd

PAIRS = ["EURUSD", "USDJPY", "GBPUSD", "EURJPY"]
PIP = {"EURUSD": 1e-4, "GBPUSD": 1e-4, "USDJPY": 1e-2, "EURJPY": 1e-2}


def frame(h1: pd.DataFrame, tf: str = "1h") -> pd.DataFrame:
    """load_mt5 と同じ形の表。h1 は time（UTC）と open/high/low/close の列を持つ。"""
    df = h1.set_index("time")[["open", "high", "low", "close"]]
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    if tf != "1h":
        df = df.resample(tf).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    df.index = df.index.tz_localize("UTC")
    add_time(df)
    return df


def add_time(df):
    idx = df.index
    for name, tz in [("tk", "Asia/Tokyo"), ("ld", "Europe/London"), ("ny", "America/New_York")]:
        loc = idx.tz_convert(tz)
        df[name + "_h"] = loc.hour + loc.minute / 60.0
    return df


def session(df, name):
    if name == "tokyo":
        return (df.tk_h >= 9) & (df.tk_h < 15)
    if name == "europe":
        return (df.ld_h >= 7) & (df.ld_h < 16)
    if name == "ny":
        return (df.ny_h >= 8) & (df.ny_h < 17)
    if name == "eu_ny":
        return session(df, "europe") | session(df, "ny")
    raise ValueError(name)


def news_block(df, before=0.5, after=1.0):
    h = df.ny_h
    us830 = (h >= 8.5 - before) & (h < 8.5 + after)
    us1000 = (h >= 10 - before) & (h < 10 + after)
    uk700 = (df.ld_h >= 7 - before) & (df.ld_h < 7 + after) & (df.ld_h >= 6.5)
    return us830 | us1000 | uk700


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up = df.high.diff(); dn = -df.low.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(pdm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * pd.Series(mdm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def bbands(s, n=20, k=2):
    m = s.rolling(n).mean(); sd = s.rolling(n).std()
    return m, m + k * sd, m - k * sd


def macd(s, f=12, sl=26, sig=9):
    m = ema(s, f) - ema(s, sl)
    return m, ema(m, sig)


def cross_up(a, b):
    return (a > b) & (a.shift() <= b.shift())


def cross_dn(a, b):
    return (a < b) & (a.shift() >= b.shift())


def candles(df, a):
    o, h, l, c = df.open, df.high, df.low, df.close
    body = (c - o).abs(); rng = (h - l).replace(0, np.nan)
    upw = h - np.maximum(o, c); low = np.minimum(o, c) - l
    p = pd.DataFrame(index=df.index)
    p["pin_bull"] = (low >= 2 * body) & (upw <= 0.25 * rng) & (rng >= 0.5 * a)
    p["pin_bear"] = (upw >= 2 * body) & (low <= 0.25 * rng) & (rng >= 0.5 * a)
    po, pc = o.shift(), c.shift(); pbody = (pc - po).abs()
    p["eng_bull"] = (c > o) & (pc < po) & (c >= po) & (o <= pc) & (body > pbody) & (pbody >= 0.3 * a)
    p["eng_bear"] = (c < o) & (pc > po) & (c <= po) & (o >= pc) & (body > pbody) & (pbody >= 0.3 * a)
    return p.fillna(False)


def simulate(df, pair, cost, long_sig, short_sig, sl, tp=None, allow=None, exit_long=None, exit_short=None, max_bars=None):
    """元の simulate から、7組が使わない trail・partial・force_exit・entry_at_close を除いたもの。cost は引数で渡す。"""
    o = df.open.values; h = df.high.values; l = df.low.values; c = df.close.values
    n = len(df); pip = PIP[pair]
    L = np.asarray(long_sig, bool); S = np.asarray(short_sig, bool)
    if allow is not None:
        al = np.asarray(allow, bool); L = L & al; S = S & al
    sl = np.asarray(sl, float); tp = None if tp is None else np.asarray(tp, float)
    xl = None if exit_long is None else np.asarray(exit_long, bool)
    xs = None if exit_short is None else np.asarray(exit_short, bool)
    trades = []
    i = 0
    times = df.index
    while i < n - 1:
        d = 1 if L[i] else (-1 if S[i] else 0)
        if d == 0 or not np.isfinite(sl[i]) or sl[i] <= 0:
            i += 1; continue
        e_i = i + 1
        ep = o[e_i]
        stop = ep - d * sl[i]
        tgt = None if tp is None or not np.isfinite(tp[i]) else ep + d * tp[i]
        j = e_i
        while True:
            hit = None
            if (d == 1 and l[j] <= stop) or (d == -1 and h[j] >= stop):
                hit = stop if not ((d == 1 and o[j] < stop) or (d == -1 and o[j] > stop)) else o[j]
            if hit is None and tgt is not None and ((d == 1 and h[j] >= tgt) or (d == -1 and l[j] <= tgt)):
                hit = tgt
            if hit is None:
                ex = False
                if d == 1 and xl is not None and xl[j]: ex = True
                if d == -1 and xs is not None and xs[j]: ex = True
                if max_bars is not None and j - e_i + 1 >= max_bars: ex = True
                if j >= n - 1: ex = True
                if ex:
                    hit = c[j]
            if hit is not None:
                trades.append((times[e_i], times[j], d, d * (hit - ep) / pip - cost))
                i = j  # 決済足でのシグナルは次足以降
                break
            j += 1
        i += 1
    return pd.DataFrame(trades, columns=["entry", "exit", "dir", "pips"])


def s01(df, fast=21, slow=55, sl_k=2.0, tp_k=3.0):
    a = atr(df); e200 = ema(df.close, 200); f = ema(df.close, fast); s = ema(df.close, slow)
    allow = session(df, "eu_ny") & ~news_block(df)
    return dict(long_sig=cross_up(f, s) & (df.close > e200), short_sig=cross_dn(f, s) & (df.close < e200),
                sl=sl_k * a, tp=tp_k * a, allow=allow)


def s02(df, adx_min=25, sl_k=2.0):
    a = atr(df); ad, _, _ = adx(df); m, sg = macd(df.close); e200 = ema(df.close, 200)
    allow = session(df, "eu_ny") & ~news_block(df) & (ad >= adx_min)
    return dict(long_sig=cross_up(m, sg) & (df.close > e200), short_sig=cross_dn(m, sg) & (df.close < e200),
                sl=sl_k * a, allow=allow, exit_long=cross_dn(m, sg), exit_short=cross_up(m, sg))


def s07(df, n_in=20, n_out=10, sl_k=2.0):
    a = atr(df)
    hh = df.high.rolling(n_in).max().shift(); ll = df.low.rolling(n_in).min().shift()
    xh = df.high.rolling(n_out).max().shift(); xl_ = df.low.rolling(n_out).min().shift()
    return dict(long_sig=df.close > hh, short_sig=df.close < ll, sl=sl_k * a, allow=~news_block(df),
                exit_long=df.close < xl_, exit_short=df.close > xh)


def s08(df, sl_k=2.0):
    a = atr(df)
    ten = (df.high.rolling(9).max() + df.low.rolling(9).min()) / 2
    kij = (df.high.rolling(26).max() + df.low.rolling(26).min()) / 2
    sa = ((ten + kij) / 2).shift(26); sb = ((df.high.rolling(52).max() + df.low.rolling(52).min()) / 2).shift(26)
    top = np.maximum(sa, sb); bot = np.minimum(sa, sb)
    return dict(long_sig=cross_up(ten, kij) & (df.close > top), short_sig=cross_dn(ten, kij) & (df.close < bot),
                sl=sl_k * a, allow=~news_block(df), exit_long=df.close < kij, exit_short=df.close > kij)


def s12(df, sl_k=1.5, tp_k=3.0):
    a = atr(df); ad, _, _ = adx(df); e200 = ema(df.close, 200); e21 = ema(df.close, 21)
    m, up, lo = bbands(df.close); cd = candles(df, a)
    trend = ad >= 25; rangem = ad < 20
    near_e = (df.low <= e21 + 0.3 * a) & (df.high >= e21 - 0.3 * a)
    Lt = trend & (df.close > e200) & near_e & cd.eng_bull
    St = trend & (df.close < e200) & near_e & cd.eng_bear
    Lr = rangem & (df.low <= lo) & cd.pin_bull
    Sr = rangem & (df.high >= up) & cd.pin_bear
    allow = ~news_block(df) & (session(df, "eu_ny") | (rangem & session(df, "tokyo")))
    tp = pd.Series(np.where(trend, tp_k * a, np.nan), index=df.index)
    return dict(long_sig=Lt | Lr, short_sig=St | Sr, sl=sl_k * a, tp=tp, allow=allow,
                exit_long=rangem & (df.close >= m), exit_short=rangem & (df.close <= m), max_bars=72)


def strength_table(frames, n=20):
    """frames は ペア名 → frame(h1) の表。"""
    c = pd.DataFrame({p: frames[p].close for p in PAIRS}).dropna()
    r = np.log(c / c.shift(n)) * 100
    st = pd.DataFrame(index=c.index)
    st["EUR"] = (r.EURUSD + r.EURJPY) / 2
    st["USD"] = (-r.EURUSD + r.USDJPY - r.GBPUSD) / 3
    st["JPY"] = (-r.USDJPY - r.EURJPY) / 2
    st["GBP"] = r.GBPUSD
    diff = pd.DataFrame({p: st[p[:3]] - st[p[3:]] for p in PAIRS}).dropna()
    best = diff.abs().idxmax(axis=1)
    return diff, best


def s18(df, pair, frames, sl_k=1.5, tp_k=3.0, n=20):
    diff, best = strength_table(frames, n)
    d = diff[pair].reindex(df.index); sel = (best.reindex(df.index) == pair)
    a = atr(df); cd = candles(df, a)
    allow = session(df, "eu_ny") & ~news_block(df) & sel
    return dict(long_sig=(d > 0) & cd.eng_bull, short_sig=(d < 0) & cd.eng_bear, sl=sl_k * a, tp=tp_k * a, allow=allow)


# results_mt5.pkl のパラメータ（学習2019〜2023年のPFが最大のもの。元のプロジェクトの回答 c）
RULES = {
    "S07": ("USDJPY", "4h", lambda df, fr: s07(df, n_in=55, n_out=10, sl_k=3.0)),
    "S01": ("USDJPY", "1h", lambda df, fr: s01(df, fast=21, slow=55, sl_k=2.0, tp_k=3.0)),
    "S18_USDJPY": ("USDJPY", "1h", lambda df, fr: s18(df, "USDJPY", fr, sl_k=1.5, tp_k=3.0, n=20)),
    "S08": ("USDJPY", "4h", lambda df, fr: s08(df, sl_k=1.5)),
    "S02": ("USDJPY", "1h", lambda df, fr: s02(df, adx_min=20, sl_k=2.0)),
    "S18_EURJPY": ("EURJPY", "1h", lambda df, fr: s18(df, "EURJPY", fr, sl_k=1.5, tp_k=2.0, n=20)),
    "S12_EURJPY": ("EURJPY", "1h", lambda df, fr: s12(df, sl_k=2.0, tp_k=3.0)),
}


def run(rule_id: str, h1_by_pair: dict, cost_pips: dict) -> pd.DataFrame:
    """元のコードで1組を動かした取引一覧（entry, exit, dir, pips）。h1_by_pair は4ペアのH1。"""
    pair, tf, make = RULES[rule_id]
    frames = {p: frame(h1_by_pair[p]) for p in PAIRS}
    df = frames[pair] if tf == "1h" else frame(h1_by_pair[pair], tf)
    return simulate(df, pair, cost_pips[pair], **make(df, frames))
