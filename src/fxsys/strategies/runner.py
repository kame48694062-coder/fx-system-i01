"""ルールを設定どおりに動かして取引一覧を作る（T5）。バックテストとライブで同じシグナル関数を使う。"""
from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from fxsys.backtest.costs import CostModel
from fxsys.backtest.simulator import simulate
from fxsys.data.calendar import load_calendar
from fxsys.data.ingest import load_bars
from fxsys.features.env_tags import build_env_tags
from fxsys.filters.env import bar_tags, block_entries, entry_blocked, filter_conditions
from fxsys.filters.news import news_blocked, pair_events
from fxsys.strategies import s01_ema_cross, s02_macd_adx, s07_donchian, s08_ichimoku, s12_regime, s18_strength
from fxsys.strategies.base import BAR_COLUMNS, resample_utc

SignalFn = Callable[[pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]], pd.DataFrame]
LOGIC: dict[str, SignalFn] = {
    "S01": s01_ema_cross.signals,
    "S02": s02_macd_adx.signals,
    "S07": s07_donchian.signals,
    "S08": s08_ichimoku.signals,
    "S12": s12_regime.signals,
    "S18": s18_strength.signals,
}
H4_HOURS = 4
TF_HOURS = {"H1": 1, "H4": H4_HOURS}


def rule_bars(params: dict[str, Any], common: dict[str, Any], processed_dir: str | None = None) -> pd.DataFrame:
    """ルールが判定に使う足。4時間足は common["h4_cut"] が utc ならH1から作り、server ならT2のH4を使う。"""
    pair, tf = params["pair"], params["tf"]
    if tf == "H1":
        return load_bars(pair, "H1", processed_dir)[BAR_COLUMNS]
    if tf == "H4":
        if common["h4_cut"] == "utc":
            return resample_utc(load_bars(pair, "H1", processed_dir), H4_HOURS)
        if common["h4_cut"] == "server":
            return load_bars(pair, "H4", processed_dir)[BAR_COLUMNS]
        raise ValueError(f"h4_cut が不明 {common['h4_cut']!r}")
    raise ValueError(f"tf が不明 {tf!r}")


def load_context(cfg: dict[str, Any], processed_dir: str | None = None) -> dict[str, Any]:
    """ルールとフィルターが足のほかに使うデータ。

    closes は4ペアのH1終値（S18の通貨強弱）、env_tags は取引するペアの環境タグ（H1の1本ごと）、
    calendar は経済指標カレンダー（filters.news_calendar が有効なときだけ読む）。
    """
    closes = pd.DataFrame(
        {s: load_bars(s, "H1", processed_dir).set_index("time")["close"] for s in cfg["data"]["symbols"]}
    )
    env_tags = {s: build_env_tags(load_bars(s, "H1", processed_dir), cfg) for s in cfg["symbols"]}
    calendar = load_calendar(processed_dir) if cfg["filters"]["news_calendar"] else None
    return {"closes": closes, "env_tags": env_tags, "calendar": calendar}


def rule_signals(rule_id: str, cfg: dict[str, Any], bars: pd.DataFrame, ctx: dict[str, Any]) -> pd.DataFrame:
    params = cfg["rules"][rule_id]
    return LOGIC[params["logic"]](bars, params, cfg["strategy_common"], ctx)


def rule_blocks(
    rule_id: str, cfg: dict[str, Any], bars: pd.DataFrame, signals: pd.DataFrame, ctx: dict[str, Any]
) -> pd.DataFrame:
    """ルールの足の1本ごとに、環境タグと「どの条件で止まるか」を並べた表（bars と同じ索引）。

    列は環境タグ（filters.env.bar_tags）のほか、条件ごとの真偽（ma_against、vol_low、early、
    session_ny、session_overlap）と news（経済カレンダーの停止。無効なら全部 False）。
    条件の判定には、その足のエントリーシグナルの方向を使う（シグナルが無い足は方向つきの条件に当たらない）。
    """
    params = cfg["rules"][rule_id]
    pair = params["pair"]
    tags = bar_tags(bars, TF_HOURS[params["tf"]], ctx["env_tags"][pair], cfg)
    side = signals["entry"]
    for name in sorted({c for conds in cfg["filters"]["sets"].values() for c in conds}):
        tags[name] = entry_blocked(tags, side, [name], cfg)
    if cfg["filters"]["news_calendar"]:
        events = pair_events(ctx["calendar"], pair, cfg)
        tags["news"] = news_blocked(tags["entry_time"], events, cfg["filters"]["news_block_minutes"])
    else:
        tags["news"] = False
    return tags


def run_rule(
    rule_id: str,
    cfg: dict[str, Any],
    cost: CostModel,
    ctx: dict[str, Any] | None = None,
    processed_dir: str | None = None,
    filter_set: str | None = None,
    filter_apply: str | None = None,
    bars: pd.DataFrame | None = None,
    forming: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """1ルールを全期間で動かした取引一覧。rule と pair の列を足して返す。

    bars を渡すと、その足（確定足だけ）で動かす（ライブ。docs/spec_hourly.md）。forming は、今動いている足の
    time・server_time・open。渡すと、シグナルを確定足だけで作ったあとに、始値だけの足として最後に足す
    （最後の確定足のシグナルと決済が、その始値で約定する。高値・安値・終値は使わない）。

    filter_set は条件の組の名前（config の filters.sets。no_session_3 など）。None なら環境フィルターなし。
    止め方 filter_apply（None なら config の filters.apply）:
    - shadow: フィルターなしで動かした取引のうち、シグナルの足が条件に当たるものを見送る（元の検証と同じ）。
      見送った取引が続いているあいだに出た同じルールのシグナルでは入らない
    - signal: 条件に当たる足のエントリーシグナルを消してから約定させる。見送った後、次のシグナルですぐ入れる
    filters.news_calendar が有効なら、指標の前後のシグナルはどちらの止め方でも先に消す。
    取引一覧には、シグナルが出た足の環境タグと条件の真偽（env_ で始まる列）を付ける。
    """
    params = cfg["rules"][rule_id]
    if bars is None:
        bars = rule_bars(params, cfg["strategy_common"], processed_dir)
    ctx = load_context(cfg, processed_dir) if ctx is None else ctx
    signals = rule_signals(rule_id, cfg, bars, ctx)
    if forming is not None:
        bars, signals = add_forming_bar(bars, signals, forming)
    blocks = rule_blocks(rule_id, cfg, bars, signals, ctx)
    conditions = filter_conditions(filter_set, cfg) if filter_set is not None else []
    apply = cfg["filters"]["apply"] if filter_apply is None else filter_apply
    if apply not in ("shadow", "signal"):
        raise ValueError(f"filters.apply が不明 {apply!r}")
    stop = blocks["news"].copy()
    if apply == "signal":
        for name in conditions:
            stop |= blocks[name]
    trades = simulate(
        bars,
        block_entries(signals, stop),
        cfg["pip_size"][params["pair"]],
        cost,
        entry_on_exit_bar=cfg["backtest"]["entry_on_exit_bar"],
    )
    trades.insert(0, "rule", rule_id)
    trades.insert(1, "pair", params["pair"])
    trades = attach_tags(trades, bars, blocks)
    if apply == "shadow" and conditions:
        trades = trades[~skipped(trades, conditions)].reset_index(drop=True)
    return trades


def add_forming_bar(
    bars: pd.DataFrame, signals: pd.DataFrame, forming: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """確定足とそのシグナルの最後に、今動いている足を「始値だけの足」として足す。

    足した行は 高値＝安値＝終値＝始値 で、シグナルは無し。この足では損切り・利確は起きず、
    前の足で決まったエントリーと決済だけが始値で約定する。
    """
    t = pd.Timestamp(forming["time"])
    if len(bars) and t <= bars["time"].iloc[-1]:
        raise ValueError(f"動いている足 {t} が、最後の確定足 {bars['time'].iloc[-1]} より後でない")
    price = float(forming["open"])
    row = {"time": t, "server_time": pd.Timestamp(forming["server_time"]),
           "open": price, "high": price, "low": price, "close": price}
    ext_bars = pd.concat([bars[BAR_COLUMNS], pd.DataFrame([row])[BAR_COLUMNS]], ignore_index=True)
    ext_bars["time"] = ext_bars["time"].astype(bars["time"].dtype)
    ext_bars["server_time"] = ext_bars["server_time"].astype(bars["server_time"].dtype)
    quiet = {c: (0 if c == "entry" else False if c in ("exit_long", "exit_short") else np.nan) for c in signals.columns}
    ext_sig = pd.concat([signals, pd.DataFrame([quiet])], ignore_index=True)
    ext_sig["entry"] = ext_sig["entry"].astype(signals["entry"].dtype)
    for c in ("exit_long", "exit_short"):
        ext_sig[c] = ext_sig[c].astype(bool)
    return ext_bars, ext_sig


def skipped(trades: pd.DataFrame, conditions: list[str]) -> pd.Series:
    """取引一覧（env_ の列つき）のうち、conditions のどれかに当たる取引。"""
    return trades[[f"env_{c}" for c in conditions]].any(axis=1)


def attach_tags(trades: pd.DataFrame, bars: pd.DataFrame, blocks: pd.DataFrame) -> pd.DataFrame:
    """取引一覧に、シグナルが出た足の環境タグと条件の真偽を env_ で始まる列として付ける。"""
    at = blocks.drop(columns=["entry_time"]).add_prefix("env_")
    at.index = pd.DatetimeIndex(bars["time"])
    picked = at.reindex(pd.DatetimeIndex(trades["signal_time"])).reset_index(drop=True)
    picked.index = trades.index
    return pd.concat([trades, picked], axis=1)
