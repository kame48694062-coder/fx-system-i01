"""ルールを設定どおりに動かして取引一覧を作る（T5）。バックテストとライブで同じシグナル関数を使う。"""
from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from fxsys.backtest.costs import CostModel
from fxsys.backtest.simulator import simulate
from fxsys.data.ingest import load_bars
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
    """ルールが足のほかに使うデータ。closes は4ペアのH1終値（S18の通貨強弱）。"""
    closes = pd.DataFrame(
        {s: load_bars(s, "H1", processed_dir).set_index("time")["close"] for s in cfg["data"]["symbols"]}
    )
    return {"closes": closes}


def rule_signals(rule_id: str, cfg: dict[str, Any], bars: pd.DataFrame, ctx: dict[str, Any]) -> pd.DataFrame:
    params = cfg["rules"][rule_id]
    return LOGIC[params["logic"]](bars, params, cfg["strategy_common"], ctx)


def run_rule(
    rule_id: str,
    cfg: dict[str, Any],
    cost: CostModel,
    ctx: dict[str, Any] | None = None,
    processed_dir: str | None = None,
) -> pd.DataFrame:
    """1ルールを全期間で動かした取引一覧（フィルターなし）。rule と pair の列を足して返す。"""
    params = cfg["rules"][rule_id]
    bars = rule_bars(params, cfg["strategy_common"], processed_dir)
    ctx = load_context(cfg, processed_dir) if ctx is None else ctx
    trades = simulate(
        bars,
        rule_signals(rule_id, cfg, bars, ctx),
        cfg["pip_size"][params["pair"]],
        cost,
        entry_on_exit_bar=cfg["backtest"]["entry_on_exit_bar"],
    )
    trades.insert(0, "rule", rule_id)
    trades.insert(1, "pair", params["pair"])
    return trades
