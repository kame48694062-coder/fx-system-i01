"""T6: 環境フィルターと指標カレンダー停止。条件は手計算、実データでは元の環境分析コードと比べる。"""
import copy

import numpy as np
import pandas as pd
import pytest

import original_engine
import original_env
from fxsys.backtest.costs import CostModel
from fxsys.backtest.simulator import make_signals
from fxsys.config import ROOT, load_config
from fxsys.data.ingest import load_bars
from fxsys.features.env_tags import build_env_tags
from fxsys.filters.env import CONDITIONS, bar_tags, block_entries, condition_hit, entry_blocked, filter_conditions
from fxsys.filters.news import news_blocked, pair_events
from fxsys.reports.filter_repro import DOC, compare_filters, filter_table, to_markdown
from fxsys.reports.reproduce import TABLE_BEGIN, TABLE_END, run_all, split_period, summarize, with_overrides
from fxsys.strategies.runner import load_context, rule_bars, rule_blocks, rule_signals, run_rule, skipped

CFG = load_config()
REPRO = with_overrides(CFG)
REF = load_config("reference_i01")
# 既存の値と10%を超えてずれる条件（検証期間）。原因は元データの時刻の修正（2026-12-15）で、元のコードを
# 今のデータで動かしても同じだけずれる（test_filtered_totals_match_original_code）。どちらも比較用の条件。
# 2026-12-22 にユーザーが認めた（docs/decisions.md）
DATA_SHIFT = {("robust4", "test"), ("robust4_plus_early", "test")}


def utc(*stamps):
    return pd.Series(pd.to_datetime(list(stamps), utc=True))


def make_tags(**cols):
    n = len(next(iter(cols.values())))
    base = {
        "ma_align_h4": [0.0] * n,
        "vol_low": pd.array([False] * n, dtype="boolean"),
        "early_long": pd.array([False] * n, dtype="boolean"),
        "early_short": pd.array([False] * n, dtype="boolean"),
        "session": ["other"] * n,
    }
    base.update(cols)
    return pd.DataFrame(base)


# ---------- 設定 ----------
def test_filter_sets_follow_spec():
    f = CFG["filters"]
    assert f["base"] == "no_session_3" and f["compare"] == ["robust4_plus_early"]
    assert filter_conditions("no_session_3", CFG) == ["ma_against", "vol_low", "early"]   # 仕様書4章の 1・2・5
    assert filter_conditions("robust4_plus_early", CFG) == ["ma_against", "vol_low", "session_ny", "session_overlap", "early"]
    assert (f["low_vol_ratio"], f["early_move_ratio"]) == (0.85, 0.5)
    assert f["news_calendar"] is True and f["news_block_minutes"] == [-30, 60]
    assert f["news_currencies"] == {"USDJPY": ["USD", "JPY"], "EURJPY": ["EUR", "JPY"]}
    assert f["apply"] == "shadow"   # 2026-12-22 ユーザー決定（docs/decisions.md）
    assert REPRO["filters"]["news_calendar"] is False and REPRO["strategy_common"]["news_approx"]["enabled"] is True
    with pytest.raises(ValueError):
        filter_conditions("no_such_set", CFG)
    for name, ref in REF["filters"].items():
        assert set(ref["conditions"]) <= set(CONDITIONS)
        if name in f["sets"]:
            assert ref["conditions"] == f["sets"][name]


# ---------- 条件（手計算） ----------
def test_ma_against_depends_on_side():
    tags = make_tags(ma_align_h4=[1.0, 1.0, -1.0, -1.0, 0.0, 0.0, np.nan, 1.0])
    side = pd.Series([1, -1, 1, -1, 1, -1, -1, 0])
    # 上昇整列で売り、下降整列で買いだけが「逆」。整列なし・不明・シグナルなしは当たらない
    assert condition_hit(tags, side, "ma_against", CFG).tolist() == [False, True, True, False, False, False, False, False]


def test_vol_low_and_early_and_unknown():
    tags = make_tags(
        vol_low=pd.array([True, False, pd.NA, True], dtype="boolean"),
        early_long=pd.array([True, False, pd.NA, True], dtype="boolean"),
        early_short=pd.array([False, True, pd.NA, False], dtype="boolean"),
    )
    side = pd.Series([1, -1, 1, -1])
    assert condition_hit(tags, side, "vol_low", CFG).tolist() == [True, False, False, True]
    assert condition_hit(tags, side, "early", CFG).tolist() == [True, True, False, False]   # 買いは early_long、売りは early_short
    assert condition_hit(tags, pd.Series([0, 0, 0, 0]), "early", CFG).tolist() == [False] * 4


def test_session_conditions_and_sets():
    tags = make_tags(session=["ny", "overlap", "europe", "tokyo", "other"], ma_align_h4=[0.0, 0.0, -1.0, 0.0, 0.0])
    side = pd.Series([1, 1, 1, 1, 1])
    assert condition_hit(tags, side, "session_ny", CFG).tolist() == [True, False, False, False, False]
    assert condition_hit(tags, side, "session_overlap", CFG).tolist() == [False, True, False, False, False]
    # 時間帯なし3条件は時間帯で止めない。堅牢4＋序盤除外は NY と欧米重複も止める
    assert entry_blocked(tags, side, filter_conditions("no_session_3", CFG), CFG).tolist() == [False, False, True, False, False]
    assert entry_blocked(tags, side, filter_conditions("robust4_plus_early", CFG), CFG).tolist() == [True, True, True, False, False]
    with pytest.raises(ValueError):
        condition_hit(tags, side, "no_such", CFG)


def test_block_entries_keeps_exits():
    sig = make_signals(pd.RangeIndex(4))
    sig["entry"] = [1, -1, 0, 1]
    sig["sl_dist"] = [0.5, 0.6, np.nan, 0.7]
    sig["tp_dist"] = [1.0, 1.2, np.nan, 1.4]
    sig["exit_long"] = [False, True, True, False]
    out = block_entries(sig, pd.Series([True, False, True, False]))
    assert out["entry"].tolist() == [0, -1, 0, 1]
    assert np.isnan(out["sl_dist"].iloc[0]) and np.isnan(out["tp_dist"].iloc[0]) and out["sl_dist"].iloc[1] == 0.6
    assert out["exit_long"].tolist() == sig["exit_long"].tolist()
    assert sig["entry"].tolist() == [1, -1, 0, 1]   # 元の表は変えない


def test_bar_tags_uses_last_h1_closed_by_bar_close():
    h1_time = pd.date_range("2024-01-08 00:00", periods=12, freq="h", tz="UTC")
    env = pd.DataFrame({"time": h1_time, "ma_align_h4": np.arange(12.0), "vol_ratio": 1.0})
    for col in ("vol_low", "progress_long", "progress_short", "early_long", "early_short"):
        env[col] = 1.0 if col.startswith("progress") else pd.array([False] * 12, dtype="boolean")
    h4 = pd.DataFrame({"time": pd.to_datetime(["2024-01-08 00:00", "2024-01-08 04:00", "2024-01-08 08:00"], utc=True)})
    t4 = bar_tags(h4, 4, env, CFG)
    # 0〜4時の4時間足は4時に閉じる。3時のH1（4時に確定）のタグを使い、4時のH1のタグは使わない
    assert t4["ma_align_h4"].tolist() == [3.0, 7.0, 11.0]
    # 約定する時刻は次の足の始まり。最後の足は、足が閉じる時刻
    assert t4["entry_time"].tolist() == list(pd.to_datetime(["2024-01-08 04:00", "2024-01-08 08:00", "2024-01-08 12:00"], utc=True))
    t1 = bar_tags(env[["time"]], 1, env, CFG)
    assert t1["ma_align_h4"].tolist() == list(np.arange(12.0))
    # 週末をまたぐ足: 約定は月曜の最初の足の時刻、タグは金曜の最後のH1のもの
    gap = pd.DataFrame({"time": pd.to_datetime(["2024-01-08 10:00", "2024-01-08 11:00", "2024-01-10 23:00"], utc=True)})
    tg = bar_tags(gap, 1, env, CFG)
    assert tg["entry_time"].iloc[1] == pd.Timestamp("2024-01-10 23:00", tz="UTC") and tg["ma_align_h4"].iloc[1] == 11.0
    assert tg["session"].iloc[0] == "europe"   # 11時UTC（冬）= ロンドン11時


# ---------- 指標カレンダーの停止 ----------
def test_news_blocked_window_edges():
    events = pd.DatetimeIndex(pd.to_datetime(["2024-01-05 13:30"], utc=True))
    t = utc("2024-01-05 12:59", "2024-01-05 13:00", "2024-01-05 13:30", "2024-01-05 14:30", "2024-01-05 14:31", "2024-01-06 13:30")
    # 13:30 の発表なら 13:00〜14:30 に約定する足を止める（両端を含む）
    assert news_blocked(t, events, [-30, 60]).tolist() == [False, True, True, True, False, False]
    assert news_blocked(t, pd.DatetimeIndex([], dtype="datetime64[ns, UTC]"), [-30, 60]).tolist() == [False] * 6
    two = pd.DatetimeIndex(pd.to_datetime(["2024-01-05 08:00", "2024-01-05 13:30", "2024-01-05 15:00"], utc=True))
    h = utc(*[f"2024-01-05 {x:02d}:00" for x in range(7, 18)])
    assert h[news_blocked(h, two, [-30, 60])].dt.hour.tolist() == [8, 9, 13, 14, 15, 16]


def test_pair_events_selects_currency_and_importance():
    cal = pd.DataFrame(
        {
            "time": pd.to_datetime(["2024-01-05 13:30", "2024-01-05 03:00", "2024-01-05 10:00", "2024-01-05 13:30", "2024-01-05 15:00"], utc=True),
            "currency": ["USD", "JPY", "EUR", "USD", "GBP"],
            "importance": ["CALENDAR_IMPORTANCE_HIGH", "CALENDAR_IMPORTANCE_HIGH", "CALENDAR_IMPORTANCE_HIGH", "CALENDAR_IMPORTANCE_MODERATE", "CALENDAR_IMPORTANCE_HIGH"],
        }
    )
    assert pair_events(cal, "USDJPY", CFG).hour.tolist() == [3, 13]   # USD と JPY の重要指標（同じ時刻は1つに）
    assert pair_events(cal, "EURJPY", CFG).hour.tolist() == [3, 10]


# ---------- 実データ ----------
@pytest.fixture(scope="module")
def ctx():
    return load_context(CFG)


@pytest.fixture(scope="module")
def unfiltered():
    """フィルターなしの取引一覧（既存PFと同じ条件）。"""
    return run_all(REPRO)


@pytest.fixture(scope="module")
def original_tagged():
    """元の検証コードの取引に、元の環境分析コードでタグを付けたもの。"""
    h1 = {p: load_bars(p, "H1") for p in original_engine.PAIRS}
    parts = []
    for rule_id, (pair, _, _) in original_engine.RULES.items():
        x = original_env.tag(original_engine.run(rule_id, h1, REPRO["reproduce"]["cost_pips"]), h1[pair])
        x["rule"] = rule_id
        parts.append(x)
    return pd.concat(parts, ignore_index=True).sort_values(["rule", "entry"]).reset_index(drop=True)


def test_conditions_match_original_tags(unfiltered, original_tagged):
    """取引1件ごとの条件の当たり外れが、元の環境分析コードのタグとほぼ同じ。

    違いうるのは、週末・休場をまたぐエントリーだけ（元は休場中に確定時刻が来る上位足も使う。docs/spec_filters.md）。
    """
    ours = unfiltered.sort_values(["rule", "entry_time"]).reset_index(drop=True)
    assert (ours["entry_time"].to_numpy() == original_tagged["entry"].to_numpy()).all()
    for name, keep in original_env.KEEP.items():
        orig_hit = ~keep(original_tagged)
        differ = int((orig_hit.to_numpy() != ours[f"env_{name}"].to_numpy()).sum())
        assert orig_hit.sum() > 100
        assert differ <= 2, (name, differ)


@pytest.mark.parametrize("name", list(REF["filters"]))
def test_filtered_totals_match_original_code(unfiltered, original_tagged, name):
    """条件の組ごとの合計が、元のコードを同じデータで動かした値と合う（回数は±2回、PFは2%以内）。"""
    conditions = REF["filters"][name]["conditions"]
    ours = split_period(unfiltered[~skipped(unfiltered, conditions)], REPRO)
    orig = original_tagged[original_env.keep_mask(original_tagged, conditions)]
    orig = split_period(orig.rename(columns={"entry": "entry_time", "pips": "pnl_pips"}), REPRO)
    for period in ("train", "test"):
        a, b = summarize(ours[period]), summarize(orig[period])
        assert abs(a["n"] - b["n"]) <= 2
        assert a["pf"] == pytest.approx(b["pf"], rel=0.02)


@pytest.fixture(scope="module")
def table(unfiltered):
    return compare_filters(unfiltered, REPRO, REF)


def test_filtered_pf_against_reference(table):
    """既存の値と10%以内。超えるのは、データの時刻修正でずれる比較用の2条件の検証期間だけ。"""
    off = table[~table["ok"]]
    assert set(zip(off["filter"], off["period"])) == DATA_SHIFT
    assert off["pf_diff"].abs().max() < 0.12
    base = table[table["filter"] == CFG["filters"]["base"]]
    assert base["ok"].all() and len(base) == 2


def test_report_table_is_current(table):
    text = (ROOT / "docs" / DOC).read_text(encoding="utf-8")
    body = text.split(TABLE_BEGIN, 1)[1].split(TABLE_END, 1)[0].strip()
    assert body == to_markdown(table)
    assert body == to_markdown(filter_table(CFG))


def test_run_rule_apply_modes(ctx):
    cost = CostModel(spread_pips=3.0)
    conditions = filter_conditions("no_session_3", CFG)
    for rule_id in ("S01", "S08"):
        plain = run_rule(rule_id, CFG, cost, ctx)
        shadow = run_rule(rule_id, CFG, cost, ctx, filter_set="no_session_3", filter_apply="shadow")
        signal = run_rule(rule_id, CFG, cost, ctx, filter_set="no_session_3", filter_apply="signal")
        default = run_rule(rule_id, CFG, cost, ctx, filter_set="no_session_3")
        pd.testing.assert_frame_equal(default, shadow if CFG["filters"]["apply"] == "shadow" else signal)
        # shadow: フィルターなしの取引から、条件に当たるものを除いただけ
        pd.testing.assert_frame_equal(shadow, plain[~skipped(plain, conditions)].reset_index(drop=True))
        assert 0 < len(shadow) < len(plain)
        # signal: 条件に当たる足では入らない。見送った後のシグナルで入れるので、回数は shadow 以上
        assert not skipped(signal, conditions).any() and len(signal) >= len(shadow)
        # どちらも指標の前後では入らない。約定はシグナルの次の足
        for t in (plain, shadow, signal):
            assert not t["env_news"].any()
            assert (t["entry_time"] > t["signal_time"]).all()
    with pytest.raises(ValueError):
        run_rule("S01", CFG, cost, ctx, filter_set="no_session_3", filter_apply="other")


def test_news_calendar_stops_entries_near_events(ctx):
    cost = CostModel(spread_pips=3.0)
    events = pair_events(ctx["calendar"], "USDJPY", CFG)
    with_cal = run_rule("S02", CFG, cost, ctx)
    without = run_rule("S02", REPRO, cost, load_context(REPRO))
    near = lambda t: news_blocked(t["entry_time"], events, CFG["filters"]["news_block_minutes"])  # noqa: E731
    assert not near(with_cal).any() and near(without).sum() > 0
    assert not without["env_news"].any()   # 無効のときは止めない


@pytest.mark.parametrize("rule_id", ["S01", "S07", "S12_EURJPY"])
def test_blocks_do_not_change_when_data_is_truncated(rule_id):
    """データを途中で切って作り直しても、それまでの足の判定が変わらない（未来の足を使っていない）。

    最後の足だけは、約定する時刻（次の足の時刻）がまだ無いので比べない。
    """
    params = CFG["rules"][rule_id]
    h1 = {s: load_bars(s, "H1") for s in CFG["data"]["symbols"]}
    cal = load_context(CFG)["calendar"]

    def blocks_until(k_time):
        cut = {s: b[b["time"] <= k_time] for s, b in h1.items()}
        ctx = {
            "closes": pd.DataFrame({s: b.set_index("time")["close"] for s, b in cut.items()}),
            "env_tags": {params["pair"]: build_env_tags(cut[params["pair"]], CFG)},
            "calendar": cal,
        }
        bars = rule_bars(params, CFG["strategy_common"])
        bars = bars[bars["time"] + pd.Timedelta(hours=4 if params["tf"] == "H4" else 1) <= k_time + pd.Timedelta(hours=1)]
        return rule_blocks(rule_id, CFG, bars, rule_signals(rule_id, CFG, bars, ctx), ctx)

    full = blocks_until(h1[params["pair"]]["time"].iloc[-1])
    for frac in (0.4, 0.75):
        k_time = h1[params["pair"]]["time"].iloc[int(len(h1[params["pair"]]) * frac)]
        part = blocks_until(k_time)
        assert len(part) > 1000
        pd.testing.assert_frame_equal(part.iloc[:-1], full.iloc[: len(part) - 1])
