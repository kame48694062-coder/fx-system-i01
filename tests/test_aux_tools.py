"""検証の補助ツール（.claude/skills、overfit-audit）が使える状態かを確かめる。"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".claude" / "skills"


def test_skill_files_exist():
    names = [
        "market-data-hygiene",
        "lookahead-audit",
        "backtest-audit",
        "audit-search",
        "check-lookahead",
        "trade-null",
    ]
    for name in names:
        assert (SKILLS / name / "SKILL.md").is_file(), name


def test_check_data_runs_on_clean_bars(tmp_path):
    n = 48
    time = pd.date_range("2024-01-02 00:00", periods=n, freq="1h", tz="UTC")
    close = 150.0 + np.arange(n) * 0.01
    bars = pd.DataFrame(
        {
            "time": time,
            "open": close - 0.005,
            "high": close + 0.02,
            "low": close - 0.02,
            "close": close,
            "volume": 100.0,
        }
    )
    path = tmp_path / "bars.parquet"
    bars.to_parquet(path)
    script = SKILLS / "market-data-hygiene" / "scripts" / "check_data.py"
    result = subprocess.run(
        [sys.executable, str(script), "--input", str(path), "--kind", "bars", "--interval", "1h"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 fail" in result.stdout


def test_overfit_audit_flags_noise():
    from overfit_audit import audit

    rng = np.random.default_rng(0)
    returns = pd.DataFrame(rng.normal(0.0, 0.01, size=(320, 20)))
    report = audit(returns, n_trials=50, n_boot=200, pbo_blocks=8, seed=0).to_dict()
    # 純粋な乱数20本から最良を選んだだけなので、実力ありと判定されてはいけない
    assert report["n_trials"] == 50
    assert report["dsr"]["probability"] < 0.95
    assert report["reality_check"]["p_value"] > 0.05
