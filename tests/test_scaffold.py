"""T1: 構成と設定が共通資料・決定事項と一致することを確認する。"""
from pathlib import Path

import pytest

from fxsys.config import ROOT, load_config

PACKAGES = ["data", "features", "strategies", "filters", "risk", "backtest", "execution", "reports"]


@pytest.mark.parametrize("pkg", PACKAGES)
def test_package_dirs_exist(pkg):
    assert (ROOT / "src" / "fxsys" / pkg / "__init__.py").is_file()


@pytest.mark.parametrize("doc", ["spec_I-01.md", "spec_common.md", "decisions.md", "dev_plan.md", "handoff.md"])
def test_docs_exist(doc):
    assert (ROOT / "docs" / doc).is_file()


def test_risk_matches_decisions():
    risk = load_config()["risk"]
    assert risk == {
        "risk_per_trade": 0.003,   # 2026-12-22 ユーザー決定（1% から変更）
        "max_positions_total": 3,
        "max_positions_same_pair_same_dir": 2,
        "daily_loss_stop": 0.03,
        "monthly_loss_stop": 0.06,
        "max_drawdown_halt": 0.15,
    }


def test_acceptance_matches_preregistration():
    acc = load_config()["acceptance"]
    assert acc["test_pf_min"] == 1.30
    assert acc["test_winrate_min"] == 0.45
    assert acc["test_trades_min"] == 100
    assert acc["max_drawdown_max"] == 0.15
    assert acc["wf_profitable_year_ratio_min"] == 0.70
    assert acc["test_over_train_pf_min"] == 0.70
    assert acc["net_sharpe_min"] == 0.5


def test_cost_and_periods():
    cfg = load_config()
    assert cfg["cost"]["spread_pips_judge"] == 3.0
    assert cfg["cost"]["spread_pips_ref"] == 2.0
    assert cfg["periods"]["train"][1] < "2024-01-01"


def test_s12_is_compare_only():
    rules = load_config()["rules"]
    assert rules["S12_EURJPY"]["compare_only"] is True
    live = [k for k, v in rules.items() if not v.get("compare_only")]
    assert len(live) == 6


def test_no_secrets_tracked():
    assert not (ROOT / ".env").exists() or ".env" in (ROOT / ".gitignore").read_text()
