"""コストモデル（T4）。数値は config/*.yaml の cost から渡す。

- スプレッドとスリッページは、1取引（往復）あたりの pips を損益から引く
- スワップは、保有中にまたいだ日数（サーバー日付の変わり目＝NY17時）× 1日あたりの pips を損益に足す。
  受け取りが正、支払いが負（MT5と同じ向き）。金曜から月曜まで持てば3日分になる
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SPREAD_KEYS = {"judge": "spread_pips_judge", "ref": "spread_pips_ref"}


@dataclass(frozen=True)
class CostModel:
    spread_pips: float
    slippage_pips: float = 0.0
    swap_long_pips: float = 0.0
    swap_short_pips: float = 0.0

    def __post_init__(self) -> None:
        if self.spread_pips < 0 or self.slippage_pips < 0:
            raise ValueError("CostModel: スプレッドとスリッページは0以上")

    @classmethod
    def from_config(cls, cost_cfg: dict[str, Any], spread: str = "judge") -> "CostModel":
        """cost 設定から作る。spread は "judge"（合格判定、3pips）か "ref"（併記、2pips）。"""
        if spread not in SPREAD_KEYS:
            raise ValueError(f"CostModel: spread が不明 {spread!r}")
        swap = cost_cfg.get("swap_pips_per_night", {})
        return cls(
            spread_pips=float(cost_cfg[SPREAD_KEYS[spread]]),
            slippage_pips=float(cost_cfg.get("slippage_pips", 0.0)),
            swap_long_pips=float(swap.get("long", 0.0)),
            swap_short_pips=float(swap.get("short", 0.0)),
        )

    def trade_cost_pips(self) -> float:
        """1取引（往復）で引く pips。"""
        return self.spread_pips + self.slippage_pips

    def swap_pips(self, side: int, nights: int) -> float:
        """保有で受け取る（正）・支払う（負）スワップの pips。"""
        per_night = self.swap_long_pips if side > 0 else self.swap_short_pips
        return per_night * nights
