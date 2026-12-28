"""Discord への通知（T13）。決まりは docs/spec_notify.md。発注はしない。

毎時の判定（run_hourly）の結果から通知の文面を作り、Discord の Webhook に送る。
- 送るもの: シグナル（新規・決済）、見送り、停止、エラー・注意、動いている印、日次のまとめ
- URL は PC の .env から読み、表示・ログ・例外の文に出さない
- 通知に失敗しても、毎時の判定は止めない（失敗は logs/live の通知の記録に残す）
- 同じ停止・同じ注意を毎時くり返さないよう、送った印を data/live/notify_state.json に覚える

使い方（PCで、.env にURLを入れたあとの確認）:
    python -m fxsys.execution.notify --check   # URLが入っているかだけを見る（送らない）
    python -m fxsys.execution.notify --test    # テストの通知を1通送る
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import pandas as pd

from fxsys.config import ROOT, load_config
from fxsys.execution.hourly import BLOCK_CALENDAR, STATUS_OK, HourlyResult
from fxsys.execution.ledger import EVENT_ENTER, EVENT_EXIT, EVENT_STOPPED, SKIP_COMPARE, SKIP_FILTER
from fxsys.execution.settings import LiveSettings, Secrets, load_secrets
from fxsys.execution.sizing import BELOW_MIN
from fxsys.execution.stops import STOP_DAILY, STOP_HALT, STOP_MONTHLY
from fxsys.risk.portfolio import SKIP_DAILY, SKIP_HALT, SKIP_MONTHLY, SKIP_SAME, SKIP_TOTAL

EV_SIGNAL = "signal"
EV_SKIP = "skip"
EV_ORDER = "order"
EV_STOP = "stop"
EV_ERROR = "error"
EV_HEARTBEAT = "heartbeat"
EV_DAILY = "daily_summary"
LOG_NAME = "notify_{month}.jsonl"
STATE_VERSION = 1
REDACTED = "（URLは伏せた）"
USER_AGENT = "fxsys-notify"

REASON_TEXT = {
    SKIP_TOTAL: "同時ポジションの上限",
    SKIP_SAME: "同じペア・同じ向きの上限",
    SKIP_DAILY: "日次の停止（決済済みの損益）",
    SKIP_MONTHLY: "月次の停止（決済済みの損益）",
    SKIP_HALT: "最大DDの全停止（決済済みの損益）",
    SKIP_COMPARE: "比較用のルール",
    BLOCK_CALENDAR: "経済カレンダーの予定切れ",
    STOP_DAILY: "有効証拠金での日次の停止",
    STOP_MONTHLY: "有効証拠金での月次の停止",
    STOP_HALT: "有効証拠金での最大DDの全停止",
    BELOW_MIN: "最小ロット未満",
}
EXIT_TEXT = {"sl": "損切り", "tp": "利確", "signal": "決済シグナル", "time": "時間切れ"}
MODE_TEXT = {"dry_run": "空運転", "demo": "デモ"}


class NotifyError(RuntimeError):
    """通知を送れなかった。文にURLは入れない。"""


@dataclass(frozen=True)
class Message:
    event: str   # live.notify.events のどれか
    text: str


class Sink(Protocol):
    """通知の送り先。テストでは MemorySink を使う。"""

    def deliver(self, text: str) -> None: ...


class MemorySink:
    """偽の送り先。渡された文をためるだけ。fail=True なら送信の失敗を起こす。"""

    def __init__(self, fail: bool = False) -> None:
        self.texts: list[str] = []
        self.fail = fail

    def deliver(self, text: str) -> None:
        if self.fail:
            raise NotifyError("偽の送り先: 送信に失敗")
        self.texts.append(text)


class NullSink:
    """URLが入っていないときの送り先。どこにも送らない（記録には残る）。"""

    def deliver(self, text: str) -> None:
        return None


class DiscordWebhook:
    """Discord の Webhook に1通送る。URLは表示やエラーの文に出さない。"""

    def __init__(self, url: str, prefixes: tuple[str, ...], timeout_sec: float,
                 opener: Callable[..., Any] = urllib.request.urlopen) -> None:
        if not any(url.startswith(p) for p in prefixes):
            raise NotifyError("Discord のURLの形が違う（https://discord.com/api/webhooks/ で始まるものを入れる）")
        self._url = url
        self._timeout = timeout_sec
        self._opener = opener

    def __repr__(self) -> str:
        return "DiscordWebhook(url=***)"

    def deliver(self, text: str) -> None:
        body = json.dumps({"content": text}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self._url, data=body, method="POST",
                                     headers={"Content-Type": "application/json", "User-Agent": USER_AGENT})
        try:
            with self._opener(req, timeout=self._timeout) as resp:
                status = int(getattr(resp, "status", 200))
        except urllib.error.HTTPError as e:
            raise NotifyError(f"Discord への送信に失敗（HTTP {e.code}）") from None
        except Exception as e:   # 回線の切断、時間切れなど。元の例外の文にはURLが入りうるので種類だけ残す
            raise NotifyError(f"Discord への送信に失敗（{type(e).__name__}）") from None
        if not 200 <= status < 300:
            raise NotifyError(f"Discord への送信に失敗（HTTP {status}）")


def make_sink(secrets: Secrets, settings: LiveSettings) -> Sink:
    """.env にURLがあれば Discord、無ければどこにも送らない送り先。"""
    if not secrets.discord_webhook_url:
        return NullSink()
    return DiscordWebhook(secrets.discord_webhook_url, settings.notify_url_prefixes, settings.notify_timeout_sec)


def redact(text: str, settings: LiveSettings, secret_values: tuple[str, ...] = ()) -> str:
    """文の中の Webhook のURLと、渡された秘密の値を伏せる。"""
    for value in secret_values:
        if value:
            text = text.replace(value, REDACTED)
    for prefix in settings.notify_url_prefixes:
        while prefix in text:
            start = text.index(prefix)
            end = start
            while end < len(text) and not text[end].isspace() and text[end] not in "\"'）)>":
                end += 1
            text = text[:start] + REDACTED + text[end:]
    return text


# --- 送った印（同じ通知をくり返さないため） ---
@dataclass
class NotifyState:
    heartbeat_last: str | None = None          # 動いている印を最後に送った時刻
    summary_day: str | None = None             # 日次のまとめを作った最後の取引日
    stop_key: str = ""                         # 最後に知らせた停止（種類と日・月）
    notices: dict[str, str] = field(default_factory=dict)   # エラー・注意の文 → 最後に送った時刻
    version: int = STATE_VERSION


def state_path(history_dir: str | Path, settings: LiveSettings) -> Path:
    return Path(history_dir) / settings.notify_state_file


def load_state(path: Path) -> NotifyState:
    """送った印を読む。無い・壊れているときは最初から（通知が1回多く出るだけで、判定には関係しない）。"""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("version") != STATE_VERSION:
            return NotifyState()
        return NotifyState(**raw)
    except (OSError, ValueError, TypeError):
        return NotifyState()


def save_state(path: Path, state: NotifyState) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(state), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# --- 文面 ---
def local_time(t: Any, settings: LiveSettings) -> str:
    """通知に出す時刻（日次のまとめと同じタイムゾーン。日本時間）。"""
    return f"{pd.Timestamp(t).tz_convert(settings.daily_summary['tz']):%m/%d %H:%M}"


def reason_text(reason: str) -> str:
    if reason.startswith(SKIP_FILTER + ":"):
        return f"環境フィルター（{reason.split(':', 1)[1]}）"
    return REASON_TEXT.get(reason, reason)


def _side(side: Any) -> str:
    return "買い" if float(side) > 0 else "売り"


def _price(x: Any) -> str:
    return "—" if x is None or pd.isna(x) else f"{float(x):.3f}"


def action_messages(result: HourlyResult, settings: LiveSettings, orders_live: bool = False) -> list[Message]:
    """この時刻の新規・見送り・決済の文。

    比較用のルール（S12）と、見送った仮想の取引の決済は、毎時の通知には出さない（日次のまとめで数える）。
    orders_live（発注している回。T15）では、新規と決済の文は出さない。実際の約定と決済を、発注の側
    （fxsys.execution.orders）が知らせる。見送りの文はそのまま出す。
    """
    if result.status != STATUS_OK or result.actions is None:
        return []
    mode = MODE_TEXT.get(result.mode, result.mode)
    out: list[Message] = []
    for a in result.actions.to_dict("records"):
        head = f"{a['rule']} {a['pair']} {_side(a['side'])}"
        if a["event"] == EVENT_ENTER:
            if a["skip_reason"] == SKIP_COMPARE:
                continue
            if a["taken"] and not a["blocked"]:
                if orders_live:
                    continue
                out.append(Message(EV_SIGNAL, (
                    f"🟢 新規（{mode}） {head} {a['lot']:.2f}ロット\n"
                    f"　始値 {_price(a['entry_price'])}、損切り {_price(a['sl_price'])}（{a['sl_pips']:.1f}pips）、"
                    f"利確 {_price(a['tp_price'])}、損切り時の損失 {a['risk_money']:,.0f} {result.account.get('currency', '')}")))
            else:
                why = a["blocked"] or a["skip_reason"]
                out.append(Message(EV_SKIP, f"⚪ 見送り {head}（損切り幅 {a['sl_pips']:.1f}pips）: {reason_text(why)}"))
        elif a["event"] in (EVENT_EXIT, EVENT_STOPPED) and a["taken"] and not orders_live:
            why = EXIT_TEXT.get(a["exit_reason"], str(a["exit_reason"]))
            out.append(Message(EV_SIGNAL, (
                f"🔵 決済（{mode}） {head} {why} {_price(a['exit_price'])} {float(a['pnl_pips']):+.1f}pips")))
    return out


def stop_key(stops: Mapping[str, Any]) -> str:
    """今かかっている停止の印（種類と、その日・月）。かかっていなければ空。"""
    block = stops.get("block", "")
    if block == STOP_HALT:
        return STOP_HALT
    if block == STOP_MONTHLY:
        return f"{STOP_MONTHLY}:{str(stops.get('day', ''))[:7]}"
    if block == STOP_DAILY:
        return f"{STOP_DAILY}:{stops.get('day', '')}"
    return ""


def stop_message(result: HourlyResult, state: NotifyState) -> Message | None:
    """有効証拠金での停止が新しくかかったときに1回だけ出す。"""
    key = stop_key(result.stops)
    if not key or key == state.stop_key:
        return None
    s = result.stops
    tail = "ユーザーが見直すまで再開しません（解き方は docs/spec_lot_stops.md）。" if s["block"] == STOP_HALT else \
        "新規だけを止めます。持っているポジションはそのままです。"
    return Message(EV_STOP, (
        f"🛑 停止: {reason_text(s['block'])}\n"
        f"　有効証拠金 {s['value']:,.0f}（日 {s['day_change']:+.2%}、月 {s['month_change']:+.2%}、"
        f"最高値から −{s['drawdown']:.2%}）。{tail}"))


def notice_messages(result: HourlyResult, settings: LiveSettings) -> list[Message]:
    """判定を進められなかった・予定が切れている・残高が前提より少ない、の注意。"""
    out: list[Message] = []
    if result.status != STATUS_OK:
        out.append(Message(EV_ERROR, f"⚠ 判定を進められませんでした（{result.attempts}回試行）: {result.reason}"))
    for r in (x for a in result.appended.values() for x in a.revised):
        out.append(Message(EV_ERROR, (
            f"⚠ {r['symbol']} の {local_time(r['time'], settings)} の足を、MT5の確定した値に置き直しました"
            f"（終値 {r['old']['close']:g} → {r['new']['close']:g}、ティック {r['old']['tick_volume']:.0f} → "
            f"{r['new']['tick_volume']:.0f}）。保存したときMT5が受け取り終えていなかった足です。"
            "前の値での判定との違いがあれば、日次のまとめに出ます")))
    cal = result.calendar
    if cal and cal.get("stale"):
        last = "予定なし" if cal.get("last") is None else f"最後の予定 {pd.Timestamp(cal['last']):%Y-%m-%d}"
        effect = "更新するまで新規は入りません。" if settings.calendar_on_stale == "block_new" else ""
        out.append(Message(EV_ERROR, f"⚠ 経済カレンダーの予定が切れています（{last}）。{effect}"))
    if result.account.get("below_design"):
        out.append(Message(EV_ERROR, (
            f"⚠ 残高が設計の前提（{settings.min_balance_design:,.0f}）を下回っています: "
            f"{result.account['balance']:,.0f} {result.account.get('currency', '')}")))
    return out


def error_message(exc: BaseException, settings: LiveSettings, secret_values: tuple[str, ...] = ()) -> Message:
    """例外で止まったときの文。秘密の値とURLは伏せる。"""
    text = redact(f"{type(exc).__name__}: {exc}", settings, secret_values)
    return Message(EV_ERROR, f"🔴 エラーで止まりました: {text}")


def heartbeat_message(result: HourlyResult, settings: LiveSettings) -> Message:
    lines = [f"💓 動いています（{MODE_TEXT.get(result.mode, result.mode)}） 最後の判定 {local_time(result.asof, settings)} "
             f"{'OK' if result.status == STATUS_OK else '取り直し中'}、市場 {'開' if result.market_open else '閉'}"]
    acc = result.account
    if acc:
        lines.append(f"　残高 {acc['balance']:,.0f}、有効証拠金 {acc['equity']:,.0f} {acc.get('currency', '')}")
    if result.positions is not None:
        held = result.positions
        lines.append(f"　あるべきポジション: 口座 {int(held['taken'].sum())}、仮想 {int((~held['taken']).sum())}")
    if result.calendar.get("days_ahead") is not None:
        lines.append(f"　経済カレンダー: {result.calendar['days_ahead']:.0f}日先まで")
    return Message(EV_HEARTBEAT, "\n".join(lines))


def heartbeat_due(state: NotifyState, now_utc: pd.Timestamp, settings: LiveSettings) -> bool:
    if state.heartbeat_last is None:
        return True
    return pd.Timestamp(now_utc) - pd.Timestamp(state.heartbeat_last) >= pd.Timedelta(hours=settings.heartbeat_hours)


def _fresh_notices(messages: list[Message], state: NotifyState, now_utc: pd.Timestamp,
                   settings: LiveSettings) -> list[Message]:
    """同じ文のエラー・注意は、error_repeat_hours が過ぎるまで出さない。出すものは印を付ける。"""
    now = pd.Timestamp(now_utc)
    gap = pd.Timedelta(hours=settings.error_repeat_hours)
    state.notices = {k: v for k, v in state.notices.items() if now - pd.Timestamp(v) < gap}
    out = []
    for m in messages:
        if m.event == EV_ERROR:
            if m.text in state.notices:
                continue
            state.notices[m.text] = now.isoformat()
        out.append(m)
    return out


# --- 送信 ---
def chunk(lines: list[str], max_chars: int) -> list[str]:
    """文をつないで、1通の上限までで分ける。1つの文が上限を超えるときは切る。"""
    out: list[str] = []
    cur = ""
    for line in lines:
        while len(line) > max_chars:
            if cur:
                out.append(cur)
                cur = ""
            out.append(line[:max_chars])
            line = line[max_chars:]
        if cur and len(cur) + 1 + len(line) > max_chars:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out


def dispatch(messages: list[Message], sink: Sink, settings: LiveSettings, now_utc: pd.Timestamp,
             log_dir: str | Path | None = None) -> bool:
    """設定で選んだ種類の通知をまとめて送り、記録する。失敗しても例外は出さない。

    返り値: 送れたか（送るものが無いときも True）。
    """
    chosen = [m for m in messages if m.event in settings.notify_events]
    if not chosen:
        return True
    error = ""
    try:
        for part in chunk([m.text for m in chosen], settings.notify_max_chars):
            sink.deliver(part)
    except Exception as e:   # 通知の失敗で毎時の判定を止めない
        error = redact(f"{type(e).__name__}: {e}", settings)
    log_dir = Path(log_dir) if log_dir is not None else ROOT / settings.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp(now_utc)
    rec = {"time": now.isoformat(), "delivered": not error, "sink": type(sink).__name__, "error": error,
           "messages": [asdict(m) for m in chosen]}
    with (log_dir / LOG_NAME.format(month=f"{now:%Y%m}")).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return not error


def notify_hourly(
    result: HourlyResult,
    settings: LiveSettings,
    cfg: Mapping[str, Any],
    sink: Sink,
    history_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    calendar: pd.DataFrame | None = None,
    extra: list[Message] | None = None,
    orders_live: bool = False,
) -> list[Message]:
    """毎時の判定のあとに呼ぶ。この回に出す通知を作って送り、送った印を進める。

    extra は、呼ぶ側（毎時の入口の点検。T14）が足す注意。同じ文は error_repeat_hours のあいだくり返さない。

    日次のまとめは、決めた時刻（live.log.daily_summary）を過ぎた最初の回に作る（fxsys.execution.daily）。
    送信に失敗したときは印を進めないので、次の回にもう一度出す（新規・決済の文は、その回だけ）。
    """
    from fxsys.execution.daily import summary_due, write_and_format   # daily は notify の文面を使うので、ここで読む

    history_dir = Path(history_dir) if history_dir is not None else ROOT / settings.history_dir
    path = state_path(history_dir, settings)
    state = load_state(path)
    now = result.now_utc

    messages = action_messages(result, settings, orders_live)
    stop = stop_message(result, state)
    if stop is not None:
        messages.append(stop)
    messages += notice_messages(result, settings)
    messages += list(extra or [])
    beat = heartbeat_due(state, now, settings)
    if beat:
        messages.append(heartbeat_message(result, settings))
    day = summary_due(state, now, settings, cfg) if result.status == STATUS_OK else None
    if day is not None:
        try:
            messages.append(write_and_format(day, now, settings, cfg, history_dir, log_dir, calendar))
        except Exception as e:   # まとめが作れなくても、ほかの通知は送る。次の回にもう一度作る
            messages.append(Message(EV_ERROR, redact(
                f"⚠ 日次のまとめ（{day}）を作れませんでした: {type(e).__name__}: {e}", settings)))
            day = None
    if day is not None:
        from fxsys.execution.monitor import weekly_due, write_and_format as write_weekly

        if weekly_due(day):   # 金曜の日次のまとめのあとに、週次のまとめと監視の表（T17）
            try:
                messages.append(write_weekly(day, now, settings, cfg, history_dir,
                                             Path(log_dir) if log_dir is not None else ROOT / settings.log_dir, calendar))
            except Exception as e:   # 作れなくても、ほかの通知は送る
                messages.append(Message(EV_ERROR, redact(
                    f"⚠ 週次のまとめ（{day}）を作れませんでした: {type(e).__name__}: {e}", settings)))

    before = dict(state.notices)
    messages = _fresh_notices(messages, state, now, settings)
    if dispatch(messages, sink, settings, now, log_dir):
        if stop is not None or not stop_key(result.stops):
            state.stop_key = stop_key(result.stops)
        if beat:
            state.heartbeat_last = pd.Timestamp(now).isoformat()
        if day is not None:
            state.summary_day = day
    else:
        state.notices = before
    save_state(path, state)
    return messages


def notify_error(exc: BaseException, settings: LiveSettings, sink: Sink, now_utc: pd.Timestamp,
                 history_dir: str | Path | None = None, log_dir: str | Path | None = None,
                 secret_values: tuple[str, ...] = ()) -> list[Message]:
    """毎時の実行が例外で止まったときに呼ぶ（呼ぶ側はT14の起動の入口）。同じ文はくり返さない。"""
    history_dir = Path(history_dir) if history_dir is not None else ROOT / settings.history_dir
    path = state_path(history_dir, settings)
    state = load_state(path)
    before = dict(state.notices)
    messages = _fresh_notices([error_message(exc, settings, secret_values)], state, now_utc, settings)
    if not dispatch(messages, sink, settings, now_utc, log_dir):
        state.notices = before
    save_state(path, state)
    return messages


def main() -> None:
    p = argparse.ArgumentParser(description="Discord の通知の確認（PCで .env にURLを入れたあとに使う）")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="URLが入っているかだけを見る（送らない。値は表示しない）")
    g.add_argument("--test", action="store_true", help="テストの通知を1通送る")
    p.add_argument("--env", default=str(ROOT / ".env"), help=".env の場所")
    args = p.parse_args()
    settings = LiveSettings.from_config(load_config())
    secrets = load_secrets(settings, Path(args.env))
    if not secrets.discord_webhook_url:
        print(f"NG: {settings.webhook_env} が入っていません（{args.env}）")
        raise SystemExit(1)
    try:
        sink = make_sink(secrets, settings)
        if args.test:
            sink.deliver("✅ I-01 通知テスト: このメッセージが見えていれば、設定はできています。")
    except NotifyError as e:
        print(f"NG: {e}")
        raise SystemExit(1) from None
    print("OK: テストの通知を送りました。Discord を見てください。" if args.test
          else f"OK: {settings.webhook_env} は入っています（値は表示しません）")


if __name__ == "__main__":
    main()
