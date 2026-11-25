"""Exact solution of the basic model by dynamic programming (a validation oracle).

For independent win/loss trades of fixed dollar size, the pair
``(high-water mark, drawdown from it)`` is a Markov chain on a lattice.  This
module propagates the exact probability mass through that chain, giving
P(target before breach) and the full distribution of the trade on which each
happens with no sampling error.

It is deliberately independent of the Monte Carlo kernel so the two can check
each other (see the unit tests and the "exact" column of the report).  It
covers the end-of-trade trailing drawdown and the static drawdown; richer
rules and trade models are handled by simulation only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from prop_monte_carlo.config import SimulationConfig


@dataclass
class ExactStageResult:
    """Cumulative exact probabilities; index ``t`` = "within the first t trades"."""

    pass_by: np.ndarray
    fail_by: np.ndarray

    @property
    def p_pass(self) -> float:
        """P(target reached before breach) within the computed number of trades."""
        return float(self.pass_by[-1])

    @property
    def p_fail(self) -> float:
        return float(self.fail_by[-1])

    @property
    def p_unresolved(self) -> float:
        return max(0.0, 1.0 - self.p_pass - self.p_fail)

    def pass_within(self, n_trades: int) -> float:
        return float(self.pass_by[min(max(n_trades, 0), self.pass_by.size - 1)])

    def fail_within(self, n_trades: int) -> float:
        return float(self.fail_by[min(max(n_trades, 0), self.fail_by.size - 1)])

    def mean_trades_to_pass(self) -> float:
        """Expected trade count of a pass, conditional on passing."""
        mass = np.diff(self.pass_by)
        total = mass.sum()
        return float((mass * np.arange(1, self.pass_by.size)).sum() / total) if total > 0 else float("nan")

    def median_trades_to_pass(self) -> float:
        if self.p_pass <= 0:
            return float("nan")
        return float(np.searchsorted(self.pass_by, 0.5 * self.p_pass, side="left"))


def _to_cents(value: float) -> int:
    return int(round(value * 100))


def exact_stage_distribution(win_rate: float, win_amount: float, loss_amount: float, profit_target: float,
                             drawdown_amount: float, max_trades: int, *, trailing: bool = True,
                             breach_inclusive: bool = True, max_states: int = 4_000_000) -> ExactStageResult:
    """Exact pass / fail probabilities for i.i.d. trades of ``+win_amount`` / ``-loss_amount``.

    ``trailing=True`` uses the end-of-trade trailing drawdown, ``False`` the
    static one.  Raises ``ValueError`` if the dollar amounts do not share a
    coarse enough common unit for the lattice to stay below ``max_states``.
    """
    p, q = float(win_rate), 1.0 - float(win_rate)
    win_c, loss_c = _to_cents(win_amount), _to_cents(loss_amount)
    if win_c <= 0 or loss_c <= 0:
        raise ValueError("win_amount and loss_amount must be at least one cent")
    unit = math.gcd(win_c, loss_c)
    w, l = win_c // unit, loss_c // unit
    target = math.ceil(_to_cents(profit_target) / unit)             # pass when equity ticks >= target
    dd_c = _to_cents(drawdown_amount)
    limit = math.ceil(dd_c / unit) if breach_inclusive else dd_c // unit + 1   # fail when drawdown ticks >= limit
    pass_by = np.zeros(max_trades + 1)
    fail_by = np.zeros(max_trades + 1)
    if target <= 0:
        pass_by[:] = 1.0
        return ExactStageResult(pass_by, fail_by)
    if (target * limit if trailing else target + limit) > max_states:
        raise ValueError("lattice too fine for the exact solver; use the Monte Carlo engine")

    passed = failed = 0.0
    if trailing:
        mass = np.zeros((target, limit))      # mass[h, d]: high-water mark h ticks above start, drawdown d
        mass[0, 0] = 1.0
        for t in range(1, max_trades + 1):
            new = np.zeros_like(mass)
            # loss: drawdown deepens by l ticks
            if l < limit:
                new[:, l:] += q * mass[:, :limit - l]
            failed += q * mass[:, max(limit - l, 0):].sum()
            # win below the high-water mark: drawdown shrinks by w ticks
            if w < limit:
                new[:, :limit - w] += p * mass[:, w:]
            # win that makes a new high: the high-water mark (and so the threshold) rises
            for d in range(min(w, limit)):
                rise = w - d
                cut = max(target - rise, 0)
                passed += p * mass[cut:, d].sum()
                if cut > 0:
                    new[rise:, 0] += p * mass[:cut, d]
            mass = new
            pass_by[t], fail_by[t] = passed, failed
            if mass.sum() < 1e-15:
                pass_by[t:], fail_by[t:] = passed, failed
                break
    else:
        size = target + limit - 1             # equity ticks from -(limit - 1) to target - 1
        mass = np.zeros(size)
        mass[limit - 1] = 1.0
        for t in range(1, max_trades + 1):
            new = np.zeros_like(mass)
            if l < size:
                new[:size - l] += q * mass[l:]
            failed += q * mass[:min(l, size)].sum()
            if w < size:
                new[w:] += p * mass[:size - w]
            passed += p * mass[max(size - w, 0):].sum()
            mass = new
            pass_by[t], fail_by[t] = passed, failed
            if mass.sum() < 1e-15:
                pass_by[t:], fail_by[t:] = passed, failed
                break
    return ExactStageResult(pass_by, fail_by)


def exact_for_stage(config: SimulationConfig, stage_index: int = 0,
                    max_trades: Optional[int] = None) -> Optional[ExactStageResult]:
    """Exact result for one stage played on a fresh account, or ``None`` if the
    stage uses features outside the lattice model (lock level, end-of-day or
    intraday trailing, unrealised monitoring)."""
    stage = config.stages[stage_index]
    dd = config.stage_drawdown(stage)
    if dd.mode not in ("static", "trailing_eot") or dd.lock_offset is not None or dd.needs_intratrade:
        return None
    risk = config.stage_risk(stage)
    try:
        return exact_stage_distribution(
            config.strategy.win_rate, config.strategy.reward_risk_ratio * risk, risk, stage.profit_target,
            dd.amount, max_trades if max_trades is not None else config.max_trades_per_stage,
            trailing=dd.mode == "trailing_eot", breach_inclusive=dd.breach_inclusive)
    except ValueError:
        return None
