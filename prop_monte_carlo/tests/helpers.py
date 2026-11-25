"""Shared helpers for the test-suite (plain functions, no fixtures)."""
from __future__ import annotations

import numpy as np

from prop_monte_carlo.config import DrawdownConfig, SimulationConfig, StageConfig, StrategyConfig
from prop_monte_carlo.models import Outcome
from prop_monte_carlo.risk import IntratradeModel
from prop_monte_carlo.simulator import MonteCarloEngine
from prop_monte_carlo.strategy import ScriptedTradeGenerator, TradeGenerator

START = 50_000.0
DD = 2_000.0


def make_config(*, account: float = START, dd: float = DD, win_rate: float = 0.75, rr: float = 0.60,
                risk: float = 250, tpd: float = 1.5, days: float = 20, stages=(), n: int = 1_000,
                seed: int = 42, mode: str = "trailing_eot", inclusive: bool = True, lock=None,
                max_trades=None, **extra) -> SimulationConfig:
    """A small, quiet configuration; every argument can be overridden."""
    extra.setdefault("show_progress", False)
    extra.setdefault("max_trades_per_stage", 500)
    extra.setdefault("continuous_max_trades", 200)
    return SimulationConfig(
        account_size=account,
        drawdown=DrawdownConfig(amount=dd, mode=mode, breach_inclusive=inclusive, lock_offset=lock),
        strategy=StrategyConfig(win_rate=win_rate, reward_risk_ratio=rr, risk_per_trade=risk,
                                trades_per_day=tpd, trading_days=days, maximum_number_of_trades=max_trades),
        stages=tuple(stages), n_simulations=n, random_seed=seed, **extra)


def stage(name: str, target: float, **kw) -> StageConfig:
    return StageConfig(name=name, profit_target=target, **kw)


def scripted_engine(sequence, config: SimulationConfig | None = None, fill: float = 0.0,
                    **engine_kwargs) -> MonteCarloEngine:
    """Engine whose every path replays ``sequence`` (R-multiples); risk defaults to $500 per R."""
    cfg = config or make_config(risk=500, win_rate=0.5, rr=1.0)
    return MonteCarloEngine(cfg, generator=ScriptedTradeGenerator(sequence, fill=fill), **engine_kwargs)


class MatrixGenerator(TradeGenerator):
    """Path ``i`` replays row ``i`` of a pre-drawn matrix (its last column repeats afterwards).

    The per-path state survives the kernel's compaction and the simulator's
    stage-to-stage filtering, which is exactly what the tests need to check.
    """

    def __init__(self, matrix) -> None:
        self.matrix = np.atleast_2d(np.asarray(matrix, dtype=np.float64))

    def init_state(self, n_paths, rng):
        return {"row": np.arange(n_paths), "col": np.zeros(n_paths, dtype=np.int64)}

    def sample(self, state, rng, n):
        col = np.minimum(state["col"], self.matrix.shape[1] - 1)
        out = self.matrix[state["row"], col]
        state["col"] = state["col"] + 1
        return out


class FixedMarks(IntratradeModel):
    """Every trade shows the same unrealised marks (in R) before it closes."""

    def __init__(self, marks) -> None:
        self.marks = np.asarray(marks, dtype=np.float64)

    def checkpoints(self, trade_r, rng):
        return np.tile(self.marks, (trade_r.size, 1))


def reference_walk(r_row, *, start: float, risk: float, dd: float, target_offset: float | None,
                   max_trades: int, inclusive: bool = True):
    """Plain per-path Python loop implementing the end-of-trade trailing rule from the spec.

    Returns ``(outcome, trades, final_equity, peak_equity, max_drawdown)``.
    """
    equity = hwm = peak = start
    max_dd = 0.0
    for t in range(1, max_trades + 1):
        equity += r_row[t - 1] * risk
        hwm = max(hwm, equity)
        threshold = hwm - dd
        breach = equity <= threshold + 1e-6 if inclusive else equity < threshold - 1e-6
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        if breach:
            return Outcome.BREACH, t, equity, peak, max_dd
        if target_offset is not None and equity >= start + target_offset - 1e-6:
            return Outcome.TARGET, t, equity, peak, max_dd
    return Outcome.UNRESOLVED, max_trades, equity, peak, max_dd
