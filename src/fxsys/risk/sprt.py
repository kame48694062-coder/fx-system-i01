"""逐次確率比検定（SPRT、Wald）。運用中の成績が「期待どおり」か「悪くなった」かを、取引ごとに見ていく（T17）。

決まりは docs/spec_monitor.md。2つの仮説を置く。
- H0: 期待どおり（バックテストの検証期間と同じ）
- H1: 悪くなった

取引が1つ終わるたびに、対数尤度比 LLR = Σ log( H1での確からしさ ÷ H0での確からしさ ) を足す。
- LLR が上の線 log((1−β)/α) 以上 → 「悪くなった」と判定（degraded）
- LLR が下の線 log(β/(1−α)) 以下 → 「期待どおり」と判定（as_expected）
- あいだ → まだ決まらない（continue）
α は、期待どおりなのに「悪くなった」と誤る確率。β は、悪くなったのに「期待どおり」と誤る確率。
一度どちらかの線に届いたら、そこで判定を固定する（あとの取引で戻さない）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

CONTINUE, DEGRADED, AS_EXPECTED = "continue", "degraded", "as_expected"


class SprtError(ValueError):
    """検定の前提が崩れている（確率が0〜1の外、ばらつきが0 など）。"""


@dataclass(frozen=True)
class SprtResult:
    n: int                    # 見た取引の数（判定が出たあとの取引も数える）
    llr: float                # 判定が出た時点（出ていなければ最後）の対数尤度比
    upper: float              # 上の線（悪くなった）
    lower: float              # 下の線（期待どおり）
    decision: str             # continue / degraded / as_expected
    decided_at: int | None    # 判定が出た取引の番号（1から）。出ていなければ None
    path: tuple[float, ...]   # 取引ごとの対数尤度比（判定が出たところまで）


def wald_bounds(alpha: float, beta: float) -> tuple[float, float]:
    """（上の線、下の線）。"""
    if not (0 < alpha < 0.5 and 0 < beta < 0.5):
        raise SprtError(f"alpha・beta は 0〜0.5 の間 ({alpha}, {beta})")
    return math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))


def run_sprt(increments: Iterable[float], alpha: float, beta: float) -> SprtResult:
    """取引ごとの対数尤度比の増分を足していき、線に届いたところで判定を固定する。"""
    upper, lower = wald_bounds(alpha, beta)
    llr, n, decision, decided_at = 0.0, 0, CONTINUE, None
    path: list[float] = []
    for z in increments:
        n += 1
        if decision != CONTINUE:
            continue
        llr += float(z)
        path.append(llr)
        if llr >= upper:
            decision, decided_at = DEGRADED, n
        elif llr <= lower:
            decision, decided_at = AS_EXPECTED, n
    return SprtResult(n=n, llr=llr, upper=upper, lower=lower, decision=decision, decided_at=decided_at,
                      path=tuple(path))


def bernoulli_increment(win: bool, p0: float, p1: float) -> float:
    """勝ち負け1回ぶんの増分。p0 は期待どおりの勝率、p1 は悪くなったときの勝率。"""
    return math.log(p1 / p0) if win else math.log((1 - p1) / (1 - p0))


def sprt_bernoulli(wins: Sequence[bool], p0: float, p1: float, alpha: float, beta: float) -> SprtResult:
    """勝率の検定。wins は取引ごとの勝ち（True）・負け（False）を、終わった順に並べたもの。"""
    if not (0 < p1 < p0 < 1):
        raise SprtError(f"勝率は 0 < p1 < p0 < 1 ({p0}, {p1})")
    return run_sprt((bernoulli_increment(bool(w), p0, p1) for w in wins), alpha, beta)


def normal_increment(x: float, mu0: float, mu1: float, sigma: float) -> float:
    """1取引の成績 x（損切り幅の何倍か）の増分。ばらつき sigma は分かっているものとして置く。"""
    return (mu1 - mu0) * (x - (mu0 + mu1) / 2) / sigma ** 2


def sprt_normal(values: Sequence[float], mu0: float, mu1: float, sigma: float, alpha: float, beta: float) -> SprtResult:
    """1取引あたりの平均の検定（正規分布の近似）。mu0 は期待どおりの平均、mu1 は悪くなったときの平均。"""
    if not (mu1 < mu0 and sigma > 0):
        raise SprtError(f"平均は mu1 < mu0、ばらつきは正 ({mu0}, {mu1}, {sigma})")
    return run_sprt((normal_increment(float(x), mu0, mu1, sigma) for x in values), alpha, beta)


def expected_trades_normal(mu0: float, mu1: float, sigma: float, alpha: float, beta: float) -> tuple[float, float]:
    """判定が出るまでの取引数の目安（Wald の近似）。（期待どおりのとき、悪くなったとき）。"""
    upper, lower = wald_bounds(alpha, beta)
    step = (mu0 - mu1) ** 2 / (2 * sigma ** 2)   # 1取引で進む量の平均（H1 のとき ＋、H0 のとき −）
    under_h0 = ((1 - alpha) * lower + alpha * upper) / -step
    under_h1 = (beta * lower + (1 - beta) * upper) / step
    return under_h0, under_h1


def expected_trades_bernoulli(p0: float, p1: float, alpha: float, beta: float) -> tuple[float, float]:
    """勝率の検定で、判定が出るまでの取引数の目安。（期待どおりのとき、悪くなったとき）。"""
    upper, lower = wald_bounds(alpha, beta)
    win, loss = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    step0 = p0 * win + (1 - p0) * loss   # 負
    step1 = p1 * win + (1 - p1) * loss   # 正
    return ((1 - alpha) * lower + alpha * upper) / step0, (beta * lower + (1 - beta) * upper) / step1
