"""ライブ（P2）の設定の読み込みと点検。docs/spec_live.md。

数値は config/i01.yaml の live、秘密（MT5のログイン、Discord のURL）は .env から読む。
実口座で動かす設定は用意しない。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

MODES = ("dry_run", "demo")   # 空運転 / デモ口座に発注。実口座は無い
DEMO_TRADE_MODE = "demo"
NOTIFY_EVENTS = ("signal", "skip", "order", "stop", "error", "heartbeat", "daily_summary", "weekly_summary")
DISCORD_MAX_CHARS = 2000   # Discord の1通の上限（外部の仕様）


class LiveConfigError(ValueError):
    """ライブの設定が仕様に合わない。"""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise LiveConfigError(msg)


@dataclass(frozen=True)
class LotRules:
    min_lot: float
    lot_step: float
    rounding: str
    below_min: str
    risk_basis: str


@dataclass(frozen=True)
class OrderRules:
    magic: int
    comment_prefix: str
    deviation_points: int
    attach_sl_tp: bool
    sl_tp_from: str
    exit_signal: str
    retries: int
    retry_wait_sec: float
    max_entry_delay_min: float
    late_entry: str
    state_file: str


@dataclass(frozen=True)
class LiveSettings:
    mode: str
    timeframe: str
    symbols: tuple[str, ...]          # MT5から足を取るペア（data.symbols）
    trade_symbols: tuple[str, ...]    # 売買するペア（symbols）
    delay_after_close_sec: int
    recompute: str
    max_catchup_bars: int
    data_retries: int
    data_retry_wait_sec: float
    settle_wait_sec: float            # 足す前に、もう一度取り直すまで待つ秒数（作りかけの足を入れない）
    revise_window_hours: float        # 閉じてからこの時間以内の足だけ、ティック数が増えた食い違いを置き直す（0 なら置き直さない）
    lock_file: str
    lock_stale_minutes: float
    clock_behind_warn_sec: float
    history_dir: str
    require_demo: bool
    allowed_trade_modes: tuple[str, ...]
    min_balance_design: float
    lot: LotRules
    order: OrderRules
    stop_basis: str
    max_dd_resume: str
    kill_switch_file: str
    calendar_max_age_days: int
    calendar_on_stale: str
    calendar_csv_env: str
    calendar_max_file_age_days: float
    notify_channel: str
    webhook_env: str
    heartbeat_hours: int
    notify_events: tuple[str, ...]
    notify_timeout_sec: float
    notify_max_chars: int
    notify_url_prefixes: tuple[str, ...]
    error_repeat_hours: float
    notify_state_file: str
    log_dir: str
    daily_summary: Mapping[str, Any]
    env_names: Mapping[str, str]
    stages: Mapping[str, int]
    risk: Mapping[str, float] = field(repr=False, default_factory=dict)   # config の risk をそのまま持つ
    monitor: Mapping[str, Any] = field(default_factory=dict)   # 運用中の監視（T17。docs/spec_monitor.md）

    @property
    def orders_enabled(self) -> bool:
        """発注するのは demo のときだけ。dry_run では発注しない。"""
        return self.mode == "demo"

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "LiveSettings":
        _require("live" in cfg, "config に live の節が無い")
        lv = cfg["live"]
        _require(lv["mode"] in MODES, f"live.mode は {MODES} のどれか: {lv['mode']!r}")
        acc = lv["account"]
        _require(acc["require_demo"] is True, "live.account.require_demo は true のみ（デモ口座以外では動かさない）")
        _require(list(acc["allowed_trade_modes"]) == [DEMO_TRADE_MODE],
                 "live.account.allowed_trade_modes は [demo] のみ（実口座への発注はしない）")
        _require(lv["timeframe"] == "H1", "live.timeframe は H1（4時間足・日足はH1から作る）")
        _require(lv["run"]["recompute"] == "full_history", "live.run.recompute は full_history のみ")
        _require(lv["run"]["delay_after_close_sec"] >= 0 and lv["run"]["max_catchup_bars"] > 0,
                 "live.run の値が不正")
        _require(lv["run"]["data_retries"] >= 0 and lv["run"]["data_retry_wait_sec"] >= 0,
                 "live.run の data_retries・data_retry_wait_sec が不正")
        _require(0 <= lv["run"]["settle_wait_sec"] <= 60 and 0 <= lv["run"]["revise_window_hours"] <= 24,
                 "live.run の settle_wait_sec（0〜60）・revise_window_hours（0〜24）が不正")
        lot = LotRules(**lv["lot"])
        _require(0 < lot.lot_step <= lot.min_lot, "live.lot の min_lot・lot_step が不正")
        _require(lot.rounding == "floor", "live.lot.rounding は floor のみ（リスクを設定より大きくしない）")
        _require(lot.below_min == "skip", "live.lot.below_min は skip のみ（最小ロットへ切り上げない）")
        _require(lot.risk_basis in ("balance", "equity"), "live.lot.risk_basis は balance か equity")
        order = OrderRules(**lv["order"])
        _require(order.attach_sl_tp is True, "live.order.attach_sl_tp は true のみ（損切りはMT5の注文に付ける）")
        _require(order.sl_tp_from in ("fill_price", "signal_price"), "live.order.sl_tp_from が不正")
        _require(order.exit_signal == "market_next_bar", "live.order.exit_signal は market_next_bar のみ")
        _require(order.retries >= 0 and order.deviation_points >= 0, "live.order の値が不正")
        _require(order.late_entry == "skip", "live.order.late_entry は skip のみ（入る足を過ぎた取引には、あとから入らない）")
        _require(0 < order.max_entry_delay_min < 60 and str(order.state_file).strip() != "",
                 "live.order の max_entry_delay_min・state_file が不正")
        _require(len(f"{order.comment_prefix} ") <= 8, "live.order.comment_prefix が長すぎる（注文の目印は31字まで）")
        st = lv["stops"]
        _require(st["basis"] in ("equity", "balance"), "live.stops.basis は equity か balance")
        _require(st["max_dd_resume"] == "manual", "live.stops.max_dd_resume は manual のみ（docs/decisions.md）")
        cal = lv["calendar"]
        _require(cal["on_stale"] in ("block_new", "warn"), "live.calendar.on_stale は block_new か warn")
        _require(str(cal["csv_env"]).strip() != "" and cal["max_file_age_days"] > 0,
                 "live.calendar の csv_env・max_file_age_days が不正")
        _require(str(lv["run"]["lock_file"]).strip() != "" and lv["run"]["lock_stale_minutes"] > 0
                 and lv["run"]["clock_behind_warn_sec"] > 0,
                 "live.run の lock_file・lock_stale_minutes・clock_behind_warn_sec が不正")
        nt = lv["notify"]
        _require(nt["channel"] == "discord", "live.notify.channel は discord のみ")
        _require(set(nt["events"]) <= set(NOTIFY_EVENTS), f"live.notify.events は {NOTIFY_EVENTS} から選ぶ")
        _require(nt["heartbeat_hours"] > 0 and nt["timeout_sec"] > 0 and nt["error_repeat_hours"] >= 0,
                 "live.notify の heartbeat_hours・timeout_sec・error_repeat_hours が不正")
        _require(0 < nt["max_chars"] <= DISCORD_MAX_CHARS, f"live.notify.max_chars は 1〜{DISCORD_MAX_CHARS}")
        _require(len(nt["url_prefixes"]) > 0 and all(str(u).startswith("https://") for u in nt["url_prefixes"]),
                 "live.notify.url_prefixes は https:// で始まるものだけ")
        mon = lv["monitor"]
        try:
            import datetime as _dt
            _dt.date.fromisoformat(str(mon["start"]))
        except ValueError:
            raise LiveConfigError(f"live.monitor.start は YYYY-MM-DD: {mon['start']!r}") from None
        _require(0 < mon["sprt"]["alpha"] < 0.5 and 0 < mon["sprt"]["beta"] < 0.5, "live.monitor.sprt の alpha・beta は 0〜0.5")
        _require(mon["sprt"]["action"] == "report", "live.monitor.sprt.action は report のみ（判定は知らせるだけで、自動では止めない）")
        _require(0 < mon["pf_ratio_min"] <= 1, "live.monitor.pf_ratio_min が不正")
        trade_symbols = tuple(cfg["symbols"])
        symbols = tuple(cfg["data"]["symbols"])
        _require(set(trade_symbols) <= set(symbols), "symbols は data.symbols に含まれること")
        env = dict(lv["env"])
        _require(set(env) == {"mt5_login", "mt5_password", "mt5_server", "mt5_terminal_path"}, "live.env の名前が不正")
        return cls(
            mode=lv["mode"], timeframe=lv["timeframe"], symbols=symbols, trade_symbols=trade_symbols,
            delay_after_close_sec=int(lv["run"]["delay_after_close_sec"]), recompute=lv["run"]["recompute"],
            max_catchup_bars=int(lv["run"]["max_catchup_bars"]),
            data_retries=int(lv["run"]["data_retries"]),
            data_retry_wait_sec=float(lv["run"]["data_retry_wait_sec"]),
            settle_wait_sec=float(lv["run"]["settle_wait_sec"]),
            revise_window_hours=float(lv["run"]["revise_window_hours"]),
            lock_file=str(lv["run"]["lock_file"]), lock_stale_minutes=float(lv["run"]["lock_stale_minutes"]),
            clock_behind_warn_sec=float(lv["run"]["clock_behind_warn_sec"]), history_dir=lv["history_dir"],
            require_demo=True, allowed_trade_modes=(DEMO_TRADE_MODE,),
            min_balance_design=float(acc["min_balance_design"]), lot=lot, order=order,
            stop_basis=st["basis"], max_dd_resume=st["max_dd_resume"], kill_switch_file=st["kill_switch_file"],
            calendar_max_age_days=int(cal["max_age_days"]), calendar_on_stale=cal["on_stale"],
            calendar_csv_env=str(cal["csv_env"]), calendar_max_file_age_days=float(cal["max_file_age_days"]),
            notify_channel=lv["notify"]["channel"], webhook_env=lv["notify"]["webhook_env"],
            heartbeat_hours=int(lv["notify"]["heartbeat_hours"]), notify_events=tuple(lv["notify"]["events"]),
            notify_timeout_sec=float(nt["timeout_sec"]), notify_max_chars=int(nt["max_chars"]),
            notify_url_prefixes=tuple(str(u) for u in nt["url_prefixes"]),
            error_repeat_hours=float(nt["error_repeat_hours"]), notify_state_file=str(nt["state_file"]),
            log_dir=lv["log"]["dir"], daily_summary=dict(lv["log"]["daily_summary"]),
            env_names=env, stages=dict(lv["stages"]), risk=dict(cfg["risk"]),
            monitor={"start": str(mon["start"]), "sprt": dict(mon["sprt"]), "pf_ratio_min": float(mon["pf_ratio_min"])},
        )

    def env_keys(self) -> tuple[str, ...]:
        """.env に入れる名前の一覧（.env.example と同じ）。"""
        return (*self.env_names.values(), self.webhook_env, self.calendar_csv_env)


def read_env_file(path: Path) -> dict[str, str]:
    """.env を読む（NAME=値、# はコメント）。ファイルが無ければ空。"""
    out: dict[str, str] = {}
    if not Path(path).is_file():
        return out
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        out[key.strip()] = val
    return out


@dataclass(frozen=True)
class Secrets:
    """MT5のログインと Discord のURL。表示やログに値を出さない。"""
    mt5_login: int | None = field(repr=False, default=None)
    mt5_password: str | None = field(repr=False, default=None)
    mt5_server: str | None = field(repr=False, default=None)
    mt5_terminal_path: str | None = field(repr=False, default=None)
    discord_webhook_url: str | None = field(repr=False, default=None)

    def missing(self, need_webhook: bool = True) -> list[str]:
        """足りない項目の名前（値は返さない）。"""
        names = ["mt5_login", "mt5_password", "mt5_server"] + (["discord_webhook_url"] if need_webhook else [])
        return [n for n in names if getattr(self, n) in (None, "")]


def env_value(name: str, env_file: Path | None = None, environ: Mapping[str, str] | None = None) -> str | None:
    """秘密でない設定（PCごとに違うファイルの場所など）を、環境変数 → .env の順に読む。空なら None。"""
    environ = os.environ if environ is None else environ
    file_vals = read_env_file(env_file) if env_file is not None else {}
    return (environ.get(name) or file_vals.get(name) or "").strip() or None


def load_secrets(settings: LiveSettings, env_file: Path | None = None,
                 environ: Mapping[str, str] | None = None) -> Secrets:
    """環境変数を優先し、無ければ .env から読む。空の値は未設定として扱う。"""
    environ = os.environ if environ is None else environ
    file_vals = read_env_file(env_file) if env_file is not None else {}

    def get(name: str) -> str | None:
        return (environ.get(name) or file_vals.get(name) or "").strip() or None

    login = get(settings.env_names["mt5_login"])
    if login is not None and not login.isdigit():
        raise LiveConfigError(f"{settings.env_names['mt5_login']} は数字（口座番号）")
    return Secrets(
        mt5_login=int(login) if login else None,
        mt5_password=get(settings.env_names["mt5_password"]),
        mt5_server=get(settings.env_names["mt5_server"]),
        mt5_terminal_path=get(settings.env_names["mt5_terminal_path"]),
        discord_webhook_url=get(settings.webhook_env),
    )
