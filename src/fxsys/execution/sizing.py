"""ロットの計算（T12）。決まりは docs/spec_live.md 3章と docs/spec_lot_stops.md。発注はしない。

ロット = 残高 × risk_per_trade ÷（損切り幅 pips × 1ロットの1pipの金額）。
1ロットの1pipの金額は、MT5の銘柄情報の tick_value（1ロットが tick_size 動いたときの損益。口座の通貨）から出す。
刻みに切り捨て、最小ロットに届かなければ見送る（切り上げない。リスクを設定より大きくしない）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal

from fxsys.execution.mt5_reader import AccountInfo, SymbolInfo
from fxsys.execution.settings import LotRules

BELOW_MIN = "below_min_lot"
_EPS = Decimal("1e-9")   # 0.14 が 0.13999999… になる誤差で1刻み小さくならないようにする


class SizingError(ValueError):
    """ロットを計算する前提が崩れている（損切り幅が0、銘柄情報がおかしい など）。"""


@dataclass(frozen=True)
class LotResult:
    lot: float              # 発注するロット。見送りなら 0
    raw_lot: float          # 切り捨てる前の値
    risk_target: float      # 残高 × risk_per_trade（口座の通貨）
    risk_money: float       # lot で損切りに届いたときの損失（コストを除く。口座の通貨）。risk_target 以下
    pip_value: float        # 1ロットの1pipの金額（口座の通貨）
    basis_money: float      # 計算に使った金額（残高か有効証拠金）
    skip_reason: str = ""   # 見送りなら below_min_lot
    capped: bool = False    # 銘柄の最大ロットで頭を打ったか


def pip_value_per_lot(info: SymbolInfo, pip_size: float) -> float:
    """1ロットが1pip動いたときの損益（口座の通貨）。"""
    if not (info.tick_value > 0 and info.tick_size > 0 and pip_size > 0):
        raise SizingError(f"{info.name}: tick_value・tick_size・pip_size が正でない "
                          f"({info.tick_value}, {info.tick_size}, {pip_size})")
    return info.tick_value * pip_size / info.tick_size


def lot_grid(info: SymbolInfo, rules: LotRules) -> tuple[Decimal, Decimal, Decimal]:
    """（最小ロット、刻み、最大ロット）。設定と銘柄情報のきびしいほうを使う。

    設定の刻みが銘柄の刻みの整数倍でなければ止まる（MT5が受け付けないロットになるため）。
    """
    step, sym_step = Decimal(str(rules.lot_step)), Decimal(str(info.volume_step))
    if sym_step <= 0 or step % sym_step != 0:
        raise SizingError(f"{info.name}: 設定の刻み {step} が銘柄の刻み {sym_step} の整数倍でない")
    lo = max(Decimal(str(rules.min_lot)), Decimal(str(info.volume_min)))
    lo = (lo / step).to_integral_value(rounding="ROUND_CEILING") * step   # 最小も刻みの上に置く
    hi = (Decimal(str(info.volume_max)) / step).to_integral_value(rounding=ROUND_FLOOR) * step
    if hi < lo:
        raise SizingError(f"{info.name}: 最大ロット {hi} が最小ロット {lo} より小さい")
    return lo, step, hi


def account_basis(account: AccountInfo, rules: LotRules) -> float:
    """ロットの計算に使う金額（live.lot.risk_basis。balance=残高、equity=有効証拠金）。"""
    return float(account.balance if rules.risk_basis == "balance" else account.equity)


def calc_lot(basis_money: float, risk_per_trade: float, sl_pips: float, info: SymbolInfo, pip_size: float,
             rules: LotRules) -> LotResult:
    """1取引のロット。切り捨てなので、risk_money は basis_money × risk_per_trade を超えない。"""
    if not (math.isfinite(sl_pips) and sl_pips > 0):
        raise SizingError(f"{info.name}: 損切り幅が正でない ({sl_pips})")
    if not (math.isfinite(basis_money) and basis_money > 0):
        raise SizingError(f"残高が正でない ({basis_money})")
    if not 0 < risk_per_trade < 1:
        raise SizingError(f"risk_per_trade が不正 ({risk_per_trade})")
    if rules.rounding != "floor" or rules.below_min != "skip":
        raise SizingError("ロットは切り捨てと見送りだけ（docs/spec_live.md 3章）")
    pip_value = pip_value_per_lot(info, pip_size)
    lo, step, hi = lot_grid(info, rules)
    target = basis_money * risk_per_trade
    raw = target / (sl_pips * pip_value)
    lot = (Decimal(str(float(raw))) / step + _EPS).to_integral_value(rounding=ROUND_FLOOR) * step
    capped = lot > hi
    lot = min(lot, hi)
    if lot < lo:
        return LotResult(0.0, raw, target, 0.0, pip_value, basis_money, BELOW_MIN)
    lot_f = float(lot)
    return LotResult(lot_f, raw, target, lot_f * sl_pips * pip_value, pip_value, basis_money, "", capped)
