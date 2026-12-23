"""T9: ライブの設定（config の live、.env）の読み込みと点検。docs/spec_live.md。"""
import copy

import pytest

from fxsys.config import ROOT, load_config
from fxsys.execution.settings import (LiveConfigError, LiveSettings, Secrets, load_secrets, read_env_file)


@pytest.fixture()
def cfg():
    return copy.deepcopy(load_config())


def test_defaults_follow_spec(cfg):
    s = LiveSettings.from_config(cfg)
    assert s.mode == "dry_run" and s.orders_enabled is False   # 最初は空運転
    assert s.require_demo is True and s.allowed_trade_modes == ("demo",)
    assert s.symbols == ("USDJPY", "EURJPY", "EURUSD", "GBPUSD")
    assert s.trade_symbols == ("USDJPY", "EURJPY")
    assert s.timeframe == "H1" and s.recompute == "full_history"
    assert (s.lot.min_lot, s.lot.lot_step, s.lot.rounding, s.lot.below_min) == (0.01, 0.01, "floor", "skip")
    assert s.order.attach_sl_tp is True and s.order.sl_tp_from == "fill_price"
    assert s.stop_basis == "equity" and s.max_dd_resume == "manual"
    assert s.stages == {"dry_run_business_days": 5, "forward_months": 6, "interim_months": 3}


def test_risk_is_not_duplicated_in_live(cfg):
    """リスクの値は risk の節だけに置く（ライブ用に別の値を持たない）。"""
    s = LiveSettings.from_config(cfg)
    assert s.risk == cfg["risk"] and s.risk["risk_per_trade"] == 0.003
    flat = str(cfg["live"])
    for key in cfg["risk"]:
        assert key not in flat


def test_demo_mode_enables_orders(cfg):
    cfg["live"]["mode"] = "demo"
    assert LiveSettings.from_config(cfg).orders_enabled is True


@pytest.mark.parametrize("path, value", [
    (("mode",), "real"),
    (("mode",), "live"),
    (("account", "require_demo"), False),
    (("account", "allowed_trade_modes"), ["demo", "real"]),
    (("account", "allowed_trade_modes"), ["real"]),
    (("timeframe",), "M5"),
    (("run", "recompute"), "incremental"),
    (("lot", "rounding"), "round"),
    (("lot", "below_min"), "use_min"),
    (("lot", "lot_step"), 0.1),
    (("order", "attach_sl_tp"), False),
    (("stops", "max_dd_resume"), "auto"),
    (("calendar", "on_stale"), "ignore"),
])
def test_rejects_settings_outside_spec(cfg, path, value):
    node = cfg["live"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(LiveConfigError):
        LiveSettings.from_config(cfg)


def test_missing_live_section(cfg):
    del cfg["live"]
    with pytest.raises(LiveConfigError):
        LiveSettings.from_config(cfg)


def test_env_example_lists_keys_without_values(cfg):
    s = LiveSettings.from_config(cfg)
    example = read_env_file(ROOT / ".env.example")
    assert set(example) == set(s.env_keys())
    assert all(v == "" for v in example.values())   # 値は入れない


def test_gitignore_covers_env_and_live_outputs():
    lines = (ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in lines and "data/live/" in lines and "logs/" in lines


def test_load_secrets_from_file_and_environ(cfg, tmp_path):
    s = LiveSettings.from_config(cfg)
    env = tmp_path / ".env"
    env.write_text("# c\nMT5_LOGIN=123456\nMT5_PASSWORD='p w=1'\nMT5_SERVER=Demo-Server\nDISCORD_WEBHOOK_URL=\n", encoding="utf-8")
    sec = load_secrets(s, env, environ={})
    assert sec.mt5_login == 123456 and sec.mt5_password == "p w=1" and sec.mt5_server == "Demo-Server"
    assert sec.missing() == ["discord_webhook_url"] and sec.missing(need_webhook=False) == []
    sec2 = load_secrets(s, env, environ={"MT5_SERVER": "Other", "DISCORD_WEBHOOK_URL": "https://example.invalid/x"})
    assert sec2.mt5_server == "Other" and sec2.missing() == []   # 環境変数を優先


def test_secrets_are_not_shown(cfg, tmp_path):
    sec = Secrets(mt5_login=1, mt5_password="hunter2", mt5_server="srv", discord_webhook_url="https://example.invalid/x")
    assert "hunter2" not in repr(sec) and "example.invalid" not in repr(sec) and "srv" not in repr(sec)


def test_no_file_and_bad_login(cfg, tmp_path):
    s = LiveSettings.from_config(cfg)
    assert load_secrets(s, tmp_path / "none", environ={}).missing() == ["mt5_login", "mt5_password", "mt5_server", "discord_webhook_url"]
    with pytest.raises(LiveConfigError):
        load_secrets(s, None, environ={"MT5_LOGIN": "abc"})


def test_spec_live_exists():
    text = (ROOT / "docs" / "spec_live.md").read_text(encoding="utf-8")
    for word in ["dry_run", "デモ口座", "0.3%", "切り捨て", "有効証拠金"]:
        assert word in text
