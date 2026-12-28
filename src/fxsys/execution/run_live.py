"""毎時の入口（T14。空運転の起動）。決まりと手順は docs/spec_run_live.md。

live.mode が dry_run（空運転）のあいだは発注しない。demo のときだけ、毎時の判定のあとに発注と照合
（fxsys.execution.orders。T15、docs/spec_orders.md）を行う。demo への切り替えはユーザーが行う（T16）。

使い方（WindowsのPC、`D:\\FX I-01` で。タスクスケジューラからは tools/windows/run_hourly.bat が呼ぶ）:
    python -m fxsys.execution.run_live               毎時の判定を1回動かし、通知する
    python -m fxsys.execution.run_live --check       起動前の点検だけ（何も書き換えない、通知もしない）
    python -m fxsys.execution.run_live --init        ライブの履歴（data/live）を data/processed から作り、MT5の確定足で今まで足す
    python -m fxsys.execution.run_live --clear-halt  最大DDの全停止の状態を表示する（--yes を付けると解く）

1回の流れ: 前の回が動いていないか確かめる → 足が閉じて20秒たつまで待つ → MT5につなぐ → 経済カレンダーを読む →
起動時の点検 → 毎時の判定（run_hourly_with_retry）→ （demo のときだけ）発注と照合 → 通知（notify_hourly）。
例外で止まったら notify_error で知らせる。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time as _time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from fxsys.config import ROOT, load_config
from fxsys.data.bars import expected_h1_times
from fxsys.data.calendar import calendar_coverage, load_calendar, load_live_calendar
from fxsys.execution.history import (
    FETCH_AHEAD,
    OVERLAP,
    HistoryError,
    append_bars,
    history_path,
    init_history,
    last_closed_bar_time,
    load_history,
    update_history,
)
from fxsys.execution.hourly import STATUS_OK, describe, run_hourly_with_retry
from fxsys.execution.mt5_reader import MT5Error, MT5Reader, clock_skew_seconds, ensure_demo, rates_to_bars
from fxsys.execution.notify import EV_ERROR, Message, Sink, error_message, make_sink, notify_error, notify_hourly
from fxsys.execution.orders import execute, kill_switch_on
from fxsys.execution.settings import LiveSettings, Secrets, env_value, load_secrets
from fxsys.execution.stops import clear_halt, load_state, state_path

OK, WARN, NG = "OK", "注意", "NG"
EXIT_OK, EXIT_ERROR, EXIT_NOT_JUDGED, EXIT_BUSY = 0, 1, 2, 3
CAL_MT5, CAL_PROCESSED = "mt5_files", "processed"


class PreflightError(RuntimeError):
    """起動時の点検で、動かしてはいけない状態が見つかった。"""


class AlreadyRunning(RuntimeError):
    """前の回がまだ動いている。この回は何もしない。"""


@dataclass(frozen=True)
class Check:
    level: str   # OK / 注意 / NG
    text: str

    def line(self) -> str:
        return f"{self.level}: {self.text}"


@dataclass(frozen=True)
class Paths:
    history_dir: Path
    log_dir: Path
    processed_dir: Path
    calendar_csv: Path | None   # MT5が書き出す calendar.csv。None なら data/processed のカレンダーを読む
    kill_switch: Path | None = None   # 手動の停止スイッチ（このファイルがあるあいだは新規の発注をしない。T15）

    @classmethod
    def from_settings(cls, settings: LiveSettings, cfg: Mapping[str, Any], env_file: Path | None,
                      environ: Mapping[str, str] | None = None, root: Path = ROOT) -> "Paths":
        csv = env_value(settings.calendar_csv_env, env_file, environ)
        return cls(history_dir=root / settings.history_dir, log_dir=root / settings.log_dir,
                   processed_dir=root / cfg["data"]["processed_dir"],
                   calendar_csv=Path(os.path.expandvars(csv)) if csv else None,   # %APPDATA% などを展開する
                   kill_switch=root / settings.kill_switch_file)


# --- 二重に動かさないための印 ---
class RunLock:
    """history_dir に印のファイルを置く。前の回の印が新しければ AlreadyRunning、古ければ引き継ぐ。"""

    def __init__(self, path: Path, now_utc: pd.Timestamp, stale_minutes: float) -> None:
        self.path, self.now, self.stale = Path(path), pd.Timestamp(now_utc), pd.Timedelta(minutes=stale_minutes)
        self.took_over = False

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps({"pid": os.getpid(), "time": self.now.isoformat()})
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if self.now - self._started() < self.stale:
                    raise AlreadyRunning(f"前の回がまだ動いている（{self.path.name}）") from None
                self.path.unlink(missing_ok=True)   # 前の回が途中で落ちた
                self.took_over = True
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(body)
            return self
        raise AlreadyRunning(f"印のファイルを作れない（{self.path.name}）")

    def _started(self) -> pd.Timestamp:
        try:
            return pd.Timestamp(json.loads(self.path.read_text(encoding="utf-8"))["time"])
        except (OSError, ValueError, KeyError, TypeError):
            return pd.Timestamp(0, tz="UTC")   # 読めない印は古いものとして扱う

    def __exit__(self, *exc: Any) -> None:
        self.path.unlink(missing_ok=True)


def wait_after_close(clock: Callable[[], pd.Timestamp], sleep: Callable[[float], None], settings: LiveSettings) -> None:
    """足が閉じてから delay_after_close_sec たつまで待つ（タスクスケジューラは毎時0分に起こす）。"""
    now = clock()
    passed = (now - now.floor("h")).total_seconds()
    if passed < settings.delay_after_close_sec:
        sleep(settings.delay_after_close_sec - passed)


# --- 経済カレンダー ---
def load_run_calendar(paths: Paths, cfg: Mapping[str, Any], now_utc: pd.Timestamp,
                      settings: LiveSettings) -> tuple[pd.DataFrame | None, list[Check]]:
    """ライブで使う経済カレンダーと、その点検。

    .env に場所があれば、MT5が書き出した calendar.csv をそのまま読む（写しは作らない）。読めなければ例外で止まる。
    場所が入っていなければ data/processed のカレンダーを読み、注意を出す（先の予定が無いので、新規は止まる）。
    """
    if not cfg["filters"]["news_calendar"]:
        return None, []
    checks: list[Check] = []
    if paths.calendar_csv is None:
        cal = load_calendar(paths.processed_dir)
        checks.append(Check(WARN, f".env の {settings.calendar_csv_env} が空なので、リポジトリの経済カレンダー"
                                  "（先の予定なし）を読んでいます"))
    else:
        cal = load_live_calendar(paths.calendar_csv, dict(cfg))
        age = pd.Timestamp(now_utc) - pd.Timestamp(paths.calendar_csv.stat().st_mtime, unit="s", tz="UTC")
        if age > pd.Timedelta(days=settings.calendar_max_file_age_days):
            checks.append(Check(WARN, f"経済カレンダーのファイルが {settings.calendar_max_file_age_days:g} 日以上"
                                      "更新されていません（MT5の毎日の書き出しが止まっていないか確認）"))
        else:
            checks.append(Check(OK, f"経済カレンダー: MT5の calendar.csv（{age / pd.Timedelta(hours=1):.0f} 時間前に更新）"))
    cov = calendar_coverage(cal, now_utc, settings.calendar_max_age_days, list(cfg["filters"]["news_importance"]))
    if cov["stale"]:   # 通知は notify の「予定が切れています」が出すので、ここは表示用
        checks.append(Check(WARN, "経済カレンダーの予定が切れている" + (
            "" if cov["last"] is None else f"（重要度が高の最後の予定 {cov['last']:%Y-%m-%d}）")))
    else:
        checks.append(Check(OK, f"経済カレンダー: 重要度が高の予定が {cov['days_ahead']:.0f} 日先まである"))
    return cal, checks


# --- 起動時の点検 ---
def in_session(now_utc: pd.Timestamp, cfg: Mapping[str, Any]) -> bool:
    """今が週の取引時間内か（休場日は見ない）。"""
    asof = pd.Timestamp(now_utc).floor("h")
    return len(expected_h1_times(asof, asof, dict(cfg["data"]["session"]))) > 0


def preflight(reader: MT5Reader, settings: LiveSettings, cfg: Mapping[str, Any], secrets: Secrets,
              now_utc: pd.Timestamp, paths: Paths) -> list[Check]:
    """毎時の判定の前に見ること。NG が1つでもあれば、その回は判定しない。何も書き換えない。"""
    out: list[Check] = []
    acc = reader.account()
    try:
        ensure_demo(acc, settings.allowed_trade_modes)
        out.append(Check(OK, f"口座: demo、{acc.currency}、残高 {acc.balance:,.0f}、有効証拠金 {acc.equity:,.0f}"))
    except MT5Error as e:
        return [Check(NG, str(e))]   # デモでなければ、ほかは見ない
    out.append(Check(OK, f"モード: {settings.mode}（{'発注する' if settings.orders_enabled else '発注しない'}）"))

    for s in settings.symbols:
        i = reader.symbol(s)
        if abs(i.volume_min - settings.lot.min_lot) > 1e-12 or abs(i.volume_step - settings.lot.lot_step) > 1e-12:
            out.append(Check(NG, f"{s}: 最小ロット・刻み（{i.volume_min}・{i.volume_step}）が設定"
                                 f"（{settings.lot.min_lot}・{settings.lot.lot_step}）と違う"))

    missing = [s for s in settings.symbols if not history_path(paths.history_dir, s).is_file()]
    if missing:
        out.append(Check(NG, f"ライブの履歴が無い（{', '.join(missing)}）。先に python -m fxsys.execution.run_live --init"))
    else:
        out.append(Check(OK, f"ライブの履歴: {len(settings.symbols)} ペアともある"))

    skews = [x for x in (clock_skew_seconds(reader, s, now_utc) for s in settings.symbols) if x is not None]
    if skews and min(skews) < -settings.clock_behind_warn_sec:
        out.append(Check(WARN, "PCの時計が遅れています（MT5の最後の値動きの時刻のほうが先）。Windows の時刻の同期を確認"))
    elif skews:
        out.append(Check(OK, f"時計: PCの時計 − MT5の最後の値動き = {min(skews):,.0f} 秒"
                             + ("" if in_session(now_utc, cfg) else "（取引時間外）")))

    if not secrets.discord_webhook_url:
        out.append(Check(WARN, f".env に {settings.webhook_env} が入っていない（通知は送られず、記録だけ残る）"))
    else:
        out.append(Check(OK, f"通知: {settings.webhook_env} は入っている"))

    if settings.orders_enabled:
        if not hasattr(reader, "open_market"):
            out.append(Check(NG, "モードが demo なのに、発注の入口につながっていない"))
        elif not reader.trade_allowed():
            out.append(Check(WARN, "MT5の自動売買が許可されていません（MT5の「アルゴリズム取引」のボタンを確認）。新規は入りません"))
        if kill_switch_on(paths.kill_switch):
            out.append(Check(WARN, f"停止スイッチ（{paths.kill_switch.name} ファイル）が入っています。新規の発注はしません"))
    mine = reader.positions(settings.order.magic)
    if mine and not settings.orders_enabled:
        out.append(Check(WARN, f"空運転なのに、このシステムの目印（magic {settings.order.magic}）のポジションが "
                               f"{len(mine)} 件あります"))
    state = load_state(state_path(paths.history_dir))
    if state is not None and state.halted:
        out.append(Check(WARN, f"最大DDの全停止がかかったまま（{state.halt_time}）。新規は入らない"))
    return out


def history_report(reader: MT5Reader, settings: LiveSettings, cfg: Mapping[str, Any], now_utc: pd.Timestamp,
                   paths: Paths) -> list[Check]:
    """履歴にこれから足される足と欠落を、保存せずに調べる（--check 用）。"""
    out: list[Check] = []
    until = last_closed_bar_time(now_utc)
    for s in settings.symbols:
        if not history_path(paths.history_dir, s).is_file():
            continue
        hist = load_history(paths.history_dir, s)
        start = hist["time"].iloc[-1] - OVERLAP
        bars = rates_to_bars(reader.rates_h1(s, start, pd.Timestamp(now_utc) + FETCH_AHEAD), now_utc)
        revise_from = (pd.Timestamp(now_utc) - pd.Timedelta(hours=settings.revise_window_hours)
                       if settings.revise_window_hours > 0 else None)
        try:
            _, r = append_bars(hist, bars[bars["time"] >= start], s, cfg["data"]["session"], cfg["data"]["holidays"],
                               settings.max_catchup_bars, until, revise_from=revise_from)
        except HistoryError as e:
            out.append(Check(NG, str(e)))
            continue
        level = WARN if r.unknown_gaps or r.revised else OK
        same = r.overlap_checked - len(r.revised)
        out.append(Check(level, f"{s}: 履歴の最後 {hist['time'].iloc[-1]:%Y-%m-%d %H:%M} UTC、重なる {same} 本が同じ値、"
                                f"足される確定足 {r.added} 本、欠落 {r.missing_h1} 本（うち要確認の区間 {r.unknown_gaps}）"
                                + (f"、次の回にMT5の値へ置き直される閉じたばかりの足 {len(r.revised)} 本" if r.revised else "")))
    return out


def secret_values(secrets: Secrets) -> tuple[str, ...]:
    vals = (secrets.mt5_password, secrets.mt5_server, None if secrets.mt5_login is None else str(secrets.mt5_login),
            secrets.discord_webhook_url)
    return tuple(v for v in vals if v)


# --- 毎時の1回 ---
def run_once(
    connect: Callable[[], MT5Reader],
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    secrets: Secrets,
    sink: Sink,
    paths: Paths,
    clock: Callable[[], pd.Timestamp] = lambda: pd.Timestamp.now(tz="UTC"),
    sleep: Callable[[float], None] = _time.sleep,
    out: Callable[[str], None] = print,
) -> int:
    """毎時の判定を1回動かして通知する。返り値は終了コード（0=判定した、1=エラー、2=足がそろわず判定せず、3=前の回が動作中）。

    live.mode が demo のときだけ、判定のあとに発注と照合を行う（デモ口座のみ）。dry_run では発注しない。
    エラーは通知して 1 を返す（例外を外に出さない）。
    """
    reader: MT5Reader | None = None
    try:
        with RunLock(paths.history_dir / settings.lock_file, clock(), settings.lock_stale_minutes) as lock:
            wait_after_close(clock, sleep, settings)
            reader = connect()
            now = clock()
            calendar, cal_checks = load_run_calendar(paths, cfg, now, settings)
            checks = preflight(reader, settings, cfg, secrets, now, paths) + cal_checks
            if lock.took_over:
                checks.append(Check(WARN, "前の回が途中で終わっていました（印のファイルが残っていた）"))
            bad = [c.text for c in checks if c.level == NG]
            if bad:
                raise PreflightError("起動時の点検: " + " / ".join(bad))
            result = run_hourly_with_retry(reader, settings, cfg, clock, sleep, history_dir=paths.history_dir,
                                           calendar=calendar, log_dir=paths.log_dir)
            for line in describe(result) + [c.line() for c in checks if c.level != OK]:
                out(line)
            # 予定切れは notify が自分で知らせるので、点検の注意からは外す（同じことを2回言わない）
            extra = [Message(EV_ERROR, f"⚠ {c.text}") for c in checks
                     if c.level == WARN and "予定が切れている" not in c.text]
            orders_live = settings.orders_enabled and result.status == STATUS_OK
            failed = False
            if orders_live:   # 発注と照合（デモ口座のみ。T15）。止まっても、この回の通知は送る
                try:
                    report = execute(result, reader, settings, cfg, paths.history_dir, paths.log_dir,
                                     paths.kill_switch, clock, sleep)
                    extra = report.messages + extra
                    for m in report.messages:
                        out(m.text)
                except Exception as e:
                    failed = True
                    extra.insert(0, error_message(e, settings, secret_values(secrets)))
                    out(extra[0].text)
            notify_hourly(result, settings, cfg, sink, paths.history_dir, paths.log_dir, calendar, extra=extra,
                          orders_live=orders_live)
            if failed:
                return EXIT_ERROR
            return EXIT_OK if result.status == STATUS_OK else EXIT_NOT_JUDGED
    except AlreadyRunning as e:
        out(f"何もしない: {e}")
        return EXIT_BUSY
    except Exception as e:   # どんな止まり方でも知らせる
        msgs = notify_error(e, settings, sink, clock(), paths.history_dir, paths.log_dir, secret_values(secrets))
        out(msgs[0].text if msgs else f"エラー（同じ文は通知ずみ）: {type(e).__name__}")
        return EXIT_ERROR
    finally:
        if reader is not None:
            reader.close()


# --- 人が動かす操作 ---
def run_check(reader: MT5Reader, settings: LiveSettings, cfg: Mapping[str, Any], secrets: Secrets,
              now_utc: pd.Timestamp, paths: Paths) -> tuple[bool, list[str]]:
    """起動前の点検。何も書き換えず、通知もしない。"""
    lines = [f"I-01 起動前の点検  {pd.Timestamp(now_utc):%Y-%m-%d %H:%M} UTC"]
    checks = preflight(reader, settings, cfg, secrets, now_utc, paths)
    if not any(c.level == NG for c in checks):
        try:
            checks += load_run_calendar(paths, cfg, now_utc, settings)[1]
        except Exception as e:
            checks.append(Check(NG, f"経済カレンダーが読めない: {e}"))
        checks += history_report(reader, settings, cfg, now_utc, paths)
    ok = not any(c.level == NG for c in checks)
    return ok, lines + [c.line() for c in checks] + ["結果: " + ("OK" if ok else "NG（上の NG の行を確認）")]


def run_init(reader: MT5Reader, settings: LiveSettings, cfg: Mapping[str, Any], now_utc: pd.Timestamp,
             paths: Paths, sleep: Callable[[float], None] | None = None) -> list[str]:
    """ライブの履歴を作る（まだ無いペアだけ data/processed から写す）。そのあと、MT5の確定足で今まで足す。

    最初の1回は足す本数の上限をかけない（data/processed の最後からの日数ぶん足す）。値の突き合わせは行う。
    """
    ensure_demo(reader.account(), settings.allowed_trade_modes)
    created = init_history(paths.history_dir, paths.processed_dir, settings.symbols)
    lines = [f"履歴を作ったペア: {', '.join(created) if created else 'なし（すでにある）'}"]
    for s, r in update_history(reader, settings, cfg, now_utc, history_dir=paths.history_dir,
                               max_catchup_bars=None, sleep=sleep).items():
        lines.append(f"  {s}: 足した確定足 {r.added} 本、最後 {r.last:%Y-%m-%d %H:%M} UTC、重なる {r.overlap_checked} 本を確認、"
                     f"欠落 {r.missing_h1} 本（うち要確認の区間 {r.unknown_gaps}）"
                     + (f"、MT5の値に置き直した足 {len(r.revised)} 本" if r.revised else "")
                     + (f"、値がまだ動いている足 {r.unsettled} 本（少し待ってもう一度 --init）" if r.unsettled else ""))
    return lines


def run_clear_halt(reader: MT5Reader, settings: LiveSettings, now_utc: pd.Timestamp, paths: Paths,
                   yes: bool) -> tuple[bool, list[str]]:
    """最大DDの全停止を解く。--yes が無ければ状態を表示するだけ。解くのはユーザーが見直したあと。"""
    acc = reader.account()
    ensure_demo(acc, settings.allowed_trade_modes)
    state = load_state(state_path(paths.history_dir))
    if state is None or not state.halted:
        return False, ["全停止の状態ではない（何もしない）"]
    lines = [f"全停止: {state.halt_time} から。最高値 {state.peak:,.0f}（{state.peak_time}）、"
             f"今の有効証拠金 {acc.equity:,.0f} {acc.currency}"]
    if not yes:
        return False, lines + ["解くには --yes を付けて、もう一度実行する（最高値は今の値に置き直される）"]
    new = clear_halt(paths.history_dir, acc, now_utc, settings.stop_basis)
    return True, lines + [f"全停止を解いた。最高値を {new.peak:,.0f} に置き直した"]


def main() -> None:
    from fxsys.execution.mt5_reader import RealMT5

    p = argparse.ArgumentParser(description="I-01 毎時の入口（dry_run は発注しない。demo はデモ口座に発注する）")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="起動前の点検だけ（何も書き換えない）")
    g.add_argument("--init", action="store_true", help="ライブの履歴を作り、MT5の確定足で今まで足す")
    g.add_argument("--clear-halt", action="store_true", help="最大DDの全停止の状態を表示する（--yes で解く）")
    p.add_argument("--yes", action="store_true", help="--clear-halt で、実際に解く")
    p.add_argument("--env", default=str(ROOT / ".env"), help=".env の場所")
    args = p.parse_args()

    cfg = load_config()
    settings = LiveSettings.from_config(cfg)
    env_file = Path(args.env)
    secrets = load_secrets(settings, env_file)
    paths = Paths.from_settings(settings, cfg, env_file)

    def connect() -> MT5Reader:
        if settings.orders_enabled:   # 発注の入口は、モードが demo のときだけ作る
            from fxsys.execution.mt5_trader import RealMT5Trader
            return RealMT5Trader(terminal_path=secrets.mt5_terminal_path, login=secrets.mt5_login,
                                 password=secrets.mt5_password, server=secrets.mt5_server)
        return RealMT5(terminal_path=secrets.mt5_terminal_path, login=secrets.mt5_login,
                       password=secrets.mt5_password, server=secrets.mt5_server)

    if not (args.check or args.init or args.clear_halt):
        sys.exit(run_once(connect, settings, cfg, secrets, make_sink(secrets, settings), paths))
    reader = connect()
    try:
        now = pd.Timestamp.now(tz="UTC")
        if args.check:
            ok, lines = run_check(reader, settings, cfg, secrets, now, paths)
        elif args.init:
            ok, lines = True, run_init(reader, settings, cfg, now, paths, _time.sleep)
        else:
            ok, lines = run_clear_halt(reader, settings, now, paths, args.yes)
            ok = ok or not args.yes
    finally:
        reader.close()
    print("\n".join(lines))
    sys.exit(EXIT_OK if ok else EXIT_ERROR)


if __name__ == "__main__":
    main()
