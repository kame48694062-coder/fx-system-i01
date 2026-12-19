"""設定ファイル（config/*.yaml）の読み込み。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(name: str = "i01") -> dict[str, Any]:
    path = ROOT / "config" / f"{name}.yaml"
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)
