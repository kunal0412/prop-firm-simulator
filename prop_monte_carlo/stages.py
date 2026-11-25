"""Stage definitions, stage-to-stage transitions and the trade/day calendar.

A journey is an ordered list of stages.  :func:`resolve_stages` merges each
stage's optional overrides with the account-level defaults, and
:func:`entry_state` says in what state a path starts a stage given how it left
the previous one.  The simulator runs the stages strictly in sequence for each
simulated trader, so later stages are only ever played by paths that really
passed the earlier ones.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np

from prop_monte_carlo.config import ConfigError, DrawdownConfig, SimulationConfig
from prop_monte_carlo.risk import DrawdownRule, build_drawdown_rule

ArrayOrFloat = Union[float, np.ndarray]


@dataclass(frozen=True)
class ResolvedStage:
    """A stage with every rule filled in."""

    index: int
    name: str
    profit_target: float
    start_balance: float       # nominal balance of the account this stage runs on
    transition: str            # "reset" (fresh account) or "carry" (same account continues)
    drawdown: DrawdownConfig
    rule: DrawdownRule
    risk_per_trade: float
    horizon_trades: int        # time limit used for the "within horizon" statistics
    min_trading_days: int


@dataclass
class StageEntry:
    """State in which a set of paths begins a stage."""

    start_equity: ArrayOrFloat
    start_hwm: ArrayOrFloat    # drawdown rule's high-water mark
    baseline: ArrayOrFloat     # equity level the profit target is measured from
    base_balance: float        # reference balance for a static threshold / lock level


def resolve_stages(config: SimulationConfig) -> list[ResolvedStage]:
    """Fill in defaults for every stage of ``config``."""
    resolved: list[ResolvedStage] = []
    for index, stage in enumerate(config.stages):
        if stage.transition == "carry":
            if stage.start_balance is not None:
                raise ConfigError(f"stage {stage.name!r}: start_balance cannot be set on a 'carry' stage "
                                  "(the account balance carries over)")
            start_balance = resolved[-1].start_balance
        else:
            start_balance = float(stage.start_balance if stage.start_balance is not None else config.account_size)
        drawdown = config.stage_drawdown(stage)
        if drawdown.amount >= start_balance:
            raise ConfigError(f"stage {stage.name!r}: drawdown amount must be smaller than the start balance")
        horizon = stage.max_trades if stage.max_trades is not None else config.strategy.horizon_trades
        resolved.append(ResolvedStage(
            index=index, name=stage.name, profit_target=float(stage.profit_target),
            start_balance=start_balance, transition=stage.transition, drawdown=drawdown,
            rule=build_drawdown_rule(drawdown), risk_per_trade=config.stage_risk(stage),
            horizon_trades=int(horizon), min_trading_days=stage.min_trading_days))
    return resolved


def entry_state(stage: ResolvedStage, prev_final_equity: Optional[np.ndarray] = None,
                prev_final_hwm: Optional[np.ndarray] = None) -> StageEntry:
    """State at the start of ``stage`` for the paths that passed the previous stage.

    ``reset``: a brand-new account at the stage's start balance with a fresh
    threshold.  ``carry``: equity and high-water mark continue, and the target
    is measured from the equity at which the previous stage was passed.
    """
    if stage.transition == "reset" or prev_final_equity is None:
        balance = stage.start_balance
        return StageEntry(start_equity=balance, start_hwm=balance, baseline=balance, base_balance=balance)
    if prev_final_hwm is None:
        raise ConfigError("carry transition needs the previous high-water mark")
    return StageEntry(start_equity=prev_final_equity, start_hwm=prev_final_hwm,
                      baseline=prev_final_equity, base_balance=stage.start_balance)


# --------------------------------------------------------------------------- calendar
def trading_days_for(trades: ArrayOrFloat, trades_per_day: float) -> np.ndarray:
    """Trading days needed to take ``trades`` trades at ``trades_per_day``.

    Trade ``i`` (1-based) happens on day ``ceil(i / trades_per_day)``, so at
    1.5 trades/day the days hold 1, 2, 1, 2, ... trades and 30 trades take
    exactly 20 days.
    """
    return np.ceil(np.asarray(trades, dtype=np.float64) / trades_per_day - 1e-9).clip(min=0.0)


def end_of_day_flags(max_trades: int, trades_per_day: float) -> np.ndarray:
    """Boolean array ``f`` where ``f[t]`` is True if trade ``t`` is the last of its day (index 0 unused)."""
    day = trading_days_for(np.arange(0, max_trades + 2), trades_per_day)
    flags = np.zeros(max_trades + 1, dtype=bool)
    flags[1:] = day[1:max_trades + 1] != day[2:max_trades + 2]
    return flags
