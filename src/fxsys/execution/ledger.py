"""ある時点までの確定足から、取引の台帳を作る（T11）。決まりは docs/spec_hourly.md。

台帳は「その時点で分かっている足だけ」で全履歴を計算し直した取引一覧。バックテストと同じ関数
（run_rule、環境タグ、shadow のフィルター、run_portfolio）を使い、ライブ専用の判定は持たない。

- 使うのは確定したH1だけ。4時間足は、閉じたもの（始まり＋4時間が asof 以前）だけでシグナルを作る
- 今動いている足は「始値だけの足」として最後に足す。前の足で決まったエントリーと決済が、その始値で約定する
- 口座のリスク管理（同時ポジションの上限、日次・月次の停止、最大DD）に渡す決済の時刻は、
  「決済が分かった時刻」にする。損切り・利確は、届いた足が閉じた時刻。持っている取引は未決済のまま
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from fxsys.backtest.costs import CostModel
from fxsys.backtest.simulator import EXIT_END, EXIT_SIGNAL, EXIT_SL, EXIT_TIME, EXIT_TP
from fxsys.features.env_tags import build_env_tags
from fxsys.filters.env import filter_conditions
from fxsys.risk.portfolio import RiskLimits, run_portfolio
from fxsys.strategies.base import BAR_COLUMNS, resample_utc
from fxsys.strategies.runner import TF_HOURS, run_rule

STATUS_OPEN = "open"
STATUS_CLOSED = "closed"
EVENT_ENTER = "enter"          # この時刻に新しく入る（見送りを含む）
EVENT_EXIT = "exit"            # この時刻に、決済シグナル・時間切れで閉じる
EVENT_STOPPED = "stopped"      # 直前に閉じた足で、損切り・利確に届いていた
SKIP_FILTER = "filter"
SKIP_COMPARE = "compare_only"
FAR = pd.Timedelta(days=36500)   # 未決済の取引に付ける、遠い先の決済時刻（口座の計算用）
KEY = ["rule", "signal_time"]


class LedgerError(ValueError):
    """台帳を作る前提が崩れている（asof より後の足がある など）。"""


@dataclass(frozen=True)
class Forming:
    """今動いているH1。使うのは時刻と始値だけ。"""
    time: pd.Timestamp
    server_time: pd.Timestamp
    open: float


def effective_exit_time(trades: pd.DataFrame) -> pd.Series:
    """決済が分かった時刻。損切り・利確は届いた足が閉じた時刻、未決済は遠い先、ほかは決済した時刻。

    約定シミュレータの exit_time は、損切り・利確でも足の始まりの時刻なので、そのまま口座の計算に
    渡すと、その足の途中に入る別の取引が「もう決済が済んだ」ものとして数えられる。ライブではその時点で
    まだ分からないので、足が閉じた時刻にそろえる。
    """
    tf = pd.to_timedelta(trades["tf_hours"], unit="h")
    out = trades["exit_time"].copy()
    intrabar = trades["exit_reason"].isin([EXIT_SL, EXIT_TP])
    out[intrabar] = trades.loc[intrabar, "exit_time"] + tf[intrabar]
    still_open = trades["exit_reason"] == EXIT_END
    out[still_open] = trades.loc[still_open, "entry_time"] + FAR
    return out


def live_context(h1: Mapping[str, pd.DataFrame], cfg: Mapping[str, Any], calendar: pd.DataFrame | None) -> dict[str, Any]:
    """load_context と同じ中身を、渡されたH1（確定足だけ）から作る。"""
    closes = pd.DataFrame({s: h1[s].set_index("time")["close"] for s in cfg["data"]["symbols"]})
    env_tags = {s: build_env_tags(h1[s], cfg) for s in cfg["symbols"]}
    if cfg["filters"]["news_calendar"] and calendar is None:
        raise LedgerError("filters.news_calendar が有効なのに、経済カレンダーが渡されていない")
    return {"closes": closes, "env_tags": env_tags, "calendar": calendar}


def rule_frame(
    h1: pd.DataFrame, tf: str, h4_cut: str, asof: pd.Timestamp, forming: Forming | None
) -> tuple[pd.DataFrame, dict[str, Any] | None, bool]:
    """ルールが判定に使う確定足、今動いている足（無ければ None）、その足がちょうど今始まったか。

    4時間足は、UTC 0・4・8…時区切りの足のうち閉じたものだけを確定足にする。閉じていない区切りにH1が
    あれば、最初のH1の始値を「今動いている4時間足の始値」にする（その区切りの高値・安値・終値は使わない）。
    """
    if tf == "H1":
        frame = h1[BAR_COLUMNS].reset_index(drop=True)
        if forming is None:
            return frame, None, False
        return frame, {"time": forming.time, "server_time": forming.server_time, "open": forming.open}, True
    if tf != "H4":
        raise LedgerError(f"tf が不明 {tf!r}")
    if h4_cut != "utc":
        raise LedgerError("ライブの4時間足は strategy_common.h4_cut: utc だけ（H1から作る）")
    hours = TF_HOURS["H4"]
    full = resample_utc(h1, hours)
    start = asof.floor(f"{hours}h")
    closed = full[full["time"] < start].reset_index(drop=True)
    part = full[full["time"] == start]
    if len(part):
        p = part.iloc[0]
        return closed, {"time": start, "server_time": p["server_time"], "open": float(p["open"])}, False
    if forming is not None:
        return closed, {"time": start, "server_time": forming.server_time, "open": forming.open}, True
    return closed, None, False


def build_ledger(
    h1: Mapping[str, pd.DataFrame],
    cfg: Mapping[str, Any],
    calendar: pd.DataFrame | None,
    asof: pd.Timestamp,
    forming: Mapping[str, Forming | None] | None = None,
    spread: str = "judge",
) -> pd.DataFrame:
    """asof（今動いているH1の始まり）の時点の台帳。

    h1 はペアごとの確定したH1（time が asof より前のものだけ）。forming は、ペアごとの今動いているH1
    （市場が閉じていれば None）。返り値は全ルールの取引一覧（run_rule の列）に、次の列を足したもの。
    - tf_hours、status（open=持っている、closed=決済済み）
    - in_universe（本番の6組か。比較用のルールは False）、filter_skip・filter_hits（基本のフィルターに当たったか）
    - taken（口座として取るか）、skip_reason（取らない理由。filter:条件名 / 上限・停止の名前 / compare_only）
    - balance_at_entry・pnl_money（run_portfolio。残高は最初を1とした比）
    - event（この時刻にすること・分かったこと。enter / exit / stopped / 空）
    """
    asof = pd.Timestamp(asof)
    if asof.tzinfo is None or asof != asof.floor("h"):
        raise LedgerError("asof はUTCの正時で渡す")
    forming = dict(forming or {})
    for s, b in h1.items():
        if len(b) and b["time"].iloc[-1] >= asof:
            raise LedgerError(f"{s}: asof {asof} 以降の足が入っている（最後 {b['time'].iloc[-1]}）")
        f = forming.get(s)
        if f is not None and pd.Timestamp(f.time) != asof:
            raise LedgerError(f"{s}: 動いている足の時刻 {f.time} が asof {asof} と違う")
    cost = CostModel.from_config(cfg["cost"], spread)
    ctx = live_context(h1, cfg, calendar)

    parts = []
    for rule_id, params in cfg["rules"].items():
        pair, tf = params["pair"], params["tf"]
        bars, fbar, new_bar = rule_frame(h1[pair], tf, cfg["strategy_common"]["h4_cut"], asof, forming.get(pair))
        t = run_rule(rule_id, dict(cfg), cost, ctx, filter_set=None, bars=bars, forming=fbar)
        t["tf_hours"] = TF_HOURS[tf]
        t["status"] = np.where(t["exit_reason"] == EXIT_END, STATUS_OPEN, STATUS_CLOSED)
        t["event"] = ""
        if fbar is not None and new_bar:
            now_bar = fbar["time"]
            t.loc[(t["status"] == STATUS_OPEN) & (t["entry_time"] == now_bar), "event"] = EVENT_ENTER
            by_signal = t["exit_reason"].isin([EXIT_SIGNAL, EXIT_TIME]) & (t["exit_time"] == now_bar)
            t.loc[by_signal, "event"] = EVENT_EXIT
        hit_now = t["exit_reason"].isin([EXIT_SL, EXIT_TP]) & (
            t["exit_time"] + pd.Timedelta(hours=TF_HOURS[tf]) == asof
        )
        t.loc[hit_now, "event"] = EVENT_STOPPED
        t["in_universe"] = not params.get("compare_only", False)
        parts.append(t)
    led = pd.concat(parts, ignore_index=True)

    conditions = filter_conditions(cfg["filters"]["base"], dict(cfg))
    hits = led[[f"env_{c}" for c in conditions]].fillna(False).astype(bool)
    led["filter_skip"] = hits.any(axis=1)
    led["filter_hits"] = [",".join(c for c, h in zip(conditions, row) if h) for row in hits.to_numpy()]

    cand = led[led["in_universe"] & ~led["filter_skip"]].copy()
    cand["exit_time"] = effective_exit_time(cand)
    port = run_portfolio(cand, RiskLimits.from_config(dict(cfg)))
    led = led.merge(port[KEY + ["taken", "skip_reason", "balance_at_entry", "pnl_money"]], on=KEY, how="left")
    led["taken"] = led["taken"].fillna(False).astype(bool)
    led["skip_reason"] = led["skip_reason"].fillna("")
    led.loc[led["filter_skip"], "skip_reason"] = SKIP_FILTER + ":" + led.loc[led["filter_skip"], "filter_hits"]
    led.loc[~led["in_universe"], "skip_reason"] = SKIP_COMPARE
    led.attrs["halt_time"] = port.attrs["halt_time"]
    led.attrs["asof"] = asof
    return led.sort_values(["entry_time", "rule"], kind="stable").reset_index(drop=True)


def view_at(full: pd.DataFrame, asof: pd.Timestamp, forming_times: Mapping[str, pd.Timestamp | None]) -> pd.DataFrame:
    """あとから全部の足で作った台帳 full を、asof の時点で分かっていた形に直す（一致の確認用）。

    forming_times は、ルールごとの「asof の時点で動いていた足の始まり」（無ければ None）。
    - その時点でまだ約定していない取引は除く
    - 決済がまだ分かっていない取引は、持っている取引（status=open）に戻す
    """
    rows = []
    for rule_id, g in full.groupby("rule", sort=False):
        ft = forming_times.get(rule_id)
        tf = pd.to_timedelta(g["tf_hours"], unit="h")
        entered = (g["entry_time"] + tf <= asof) | ((g["entry_time"] == ft) if ft is not None else False)
        g = g[entered].copy()
        tf = pd.to_timedelta(g["tf_hours"], unit="h")
        intrabar = g["exit_reason"].isin([EXIT_SL, EXIT_TP])
        known = np.where(
            intrabar,
            g["exit_time"] + tf <= asof,
            (g["exit_time"] + tf <= asof) | ((g["exit_time"] == ft) if ft is not None else False),
        ) & (g["exit_reason"] != EXIT_END).to_numpy()
        g["status"] = np.where(known, STATUS_CLOSED, STATUS_OPEN)
        rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else full.iloc[0:0].copy()


ENTRY_FIELDS = ["rule", "pair", "side", "signal_time", "entry_time", "entry_price", "sl_price", "tp_price",
                "sl_pips", "in_universe", "filter_skip", "filter_hits", "taken", "skip_reason", "status"]
EXIT_FIELDS = ["exit_time", "exit_price", "exit_reason", "bars_held", "pnl_pips", "r_multiple"]


def diff_ledgers(live: pd.DataFrame, expected: pd.DataFrame) -> list[str]:
    """ライブの台帳と、view_at で直した台帳の違いを文で返す（同じなら空）。

    どの取引も、エントリーの中身と「取る・見送る」の判定を比べる。決済済みの取引は決済の中身も比べる。
    """
    out: list[str] = []
    a = live.set_index(KEY).sort_index()
    b = expected.set_index(KEY).sort_index()
    for k in a.index.difference(b.index):
        out.append(f"ライブにだけある取引 {k}")
    for k in b.index.difference(a.index):
        out.append(f"ライブに無い取引 {k}")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    closed = (b["status"] == STATUS_CLOSED).to_numpy()
    for col in [c for c in ENTRY_FIELDS if c not in KEY] + EXIT_FIELDS:
        x, y = a[col], b[col]
        if col in EXIT_FIELDS:
            x, y = x[closed], y[closed]
        if pd.api.types.is_float_dtype(y):
            bad = ~np.isclose(x.to_numpy(dtype=float), y.to_numpy(dtype=float), rtol=0, atol=1e-9, equal_nan=True)
        else:
            bad = (x != y).to_numpy()
        for k in x.index[bad]:
            out.append(f"{k} の {col} が違う: ライブ {a.at[k, col]!r} / バックテスト {b.at[k, col]!r}")
    return out
