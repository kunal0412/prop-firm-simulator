"""Result containers shared by the simulator, analytics and visualisation layers.

These classes only hold data.  All per-path results are stored in compact
NumPy dtypes so that multi-million-path runs stay memory-friendly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import numpy as np

#: Dollar tolerance used for every threshold / target comparison so that
#: "exactly at the threshold" is decided deterministically despite float noise.
EPSILON = 1e-6


class Outcome(IntEnum):
    """Terminal state of a simulated path inside one segment / stage."""

    NOT_ENTERED = -1   # the path never reached this stage
    UNRESOLVED = 0     # neither target nor breach before the trade cap
    TARGET = 1         # profit target (or top level) reached first
    BREACH = 2         # drawdown threshold breached first


@dataclass
class SegmentResult:
    """Raw output of one kernel call (one stage, or one continuous run), per path."""

    outcome: np.ndarray           # int8  (n,)
    n_trades: np.ndarray          # int32 (n,)  trades taken until the path stopped
    final_equity: np.ndarray      # float64 (n,)
    peak_equity: np.ndarray       # float64 (n,) highest closed-trade equity
    max_drawdown: np.ndarray      # float64 (n,) largest peak-to-trough fall in dollars
    final_hwm: np.ndarray         # float64 (n,) drawdown rule's high-water mark at the end
    first_hit: np.ndarray         # int32 (n_levels, n) trade index of first touch, -1 = never
    gen_state: dict[str, np.ndarray] = field(default_factory=dict)
    snap_equity: Optional[np.ndarray] = None     # state after ``snapshot_at`` trades
    snap_peak: Optional[np.ndarray] = None
    snap_max_drawdown: Optional[np.ndarray] = None
    history: Optional["PathHistory"] = None


@dataclass
class JourneyResult:
    """Mode A: every simulated trader's walk through the sequential stages.

    Arrays are shaped ``(n_stages, n_simulations)``.  A path that never
    entered a stage has ``outcome == Outcome.NOT_ENTERED`` there.
    """

    stage_names: tuple[str, ...]
    profit_targets: tuple[float, ...]
    start_balances: tuple[float, ...]      # nominal balance of each stage's account
    transitions: tuple[str, ...]
    outcome: np.ndarray        # int8
    trades: np.ndarray         # int32
    final_equity: np.ndarray   # float32
    peak_equity: np.ndarray    # float32
    max_drawdown: np.ndarray   # float32
    start_equity: np.ndarray   # float32 equity at which the path entered the stage

    @property
    def n_stages(self) -> int:
        return len(self.stage_names)

    @property
    def n_simulations(self) -> int:
        return int(self.outcome.shape[1])

    @classmethod
    def allocate(cls, n: int, stage_names, profit_targets, start_balances, transitions) -> "JourneyResult":
        s = len(stage_names)
        nan = lambda: np.full((s, n), np.nan, dtype=np.float32)  # noqa: E731
        return cls(
            stage_names=tuple(stage_names), profit_targets=tuple(profit_targets),
            start_balances=tuple(start_balances), transitions=tuple(transitions),
            outcome=np.full((s, n), Outcome.NOT_ENTERED, dtype=np.int8),
            trades=np.zeros((s, n), dtype=np.int32),
            final_equity=nan(), peak_equity=nan(), max_drawdown=nan(), start_equity=nan())

    def entered(self, stage: int) -> np.ndarray:
        return self.outcome[stage] != Outcome.NOT_ENTERED

    def passed(self, stage: int) -> np.ndarray:
        return self.outcome[stage] == Outcome.TARGET

    def failed(self, stage: int) -> np.ndarray:
        return self.outcome[stage] == Outcome.BREACH

    def completed(self) -> np.ndarray:
        """True for paths that passed every stage."""
        if self.n_stages == 0:
            return np.zeros(self.n_simulations, dtype=bool)
        return self.passed(self.n_stages - 1)


@dataclass
class ContinuousResult:
    """Mode B: one account allowed to run, with first-touch times of each multiple."""

    account_size: float
    multiples: tuple[float, ...]
    horizon_trades: int
    max_trades: int
    outcome: np.ndarray            # int8  (n,) state when the simulation of the path stopped
    lifetime_trades: np.ndarray    # int32 (n,)
    first_hit: np.ndarray          # int32 (n_multiples, n), -1 = never touched before the breach
    final_equity: np.ndarray       # float32 (n,)
    peak_equity: np.ndarray        # float32 (n,) lifetime peak
    max_drawdown: np.ndarray       # float32 (n,) lifetime max drawdown
    horizon_equity: np.ndarray     # float32 (n,) equity after ``horizon_trades`` (frozen at a breach)
    horizon_peak: np.ndarray       # float32 (n,)
    horizon_max_drawdown: np.ndarray  # float32 (n,)

    @property
    def n_simulations(self) -> int:
        return int(self.outcome.shape[0])

    def breached_within(self, n_trades: Optional[int] = None) -> np.ndarray:
        """Paths whose account breached (within ``n_trades`` if given)."""
        hit = self.outcome == Outcome.BREACH
        return hit if n_trades is None else hit & (self.lifetime_trades <= n_trades)

    def reached(self, level: int, n_trades: Optional[int] = None) -> np.ndarray:
        """Paths that touched multiple ``level`` before any breach (within ``n_trades`` if given)."""
        fh = self.first_hit[level]
        return fh >= 0 if n_trades is None else (fh >= 0) & (fh <= n_trades)


@dataclass
class PathHistory:
    """Full trade-by-trade history of a small traced batch (for sample paths and charts).

    Arrays are shaped ``(max_trades + 1, n_paths)``; row 0 is the starting
    state and values after a path has stopped are ``NaN``.
    """

    equity: np.ndarray
    peak: np.ndarray          # drawdown rule's high-water mark
    threshold: np.ndarray
    trade_r: np.ndarray       # R-multiple of each trade (row 0 is NaN)
    n_trades: np.ndarray      # int32 (n_paths,)
    outcome: np.ndarray       # int8  (n_paths,)
    start_balance: float
    target_equity: Optional[float] = None
    label: str = ""

    @property
    def n_paths(self) -> int:
        return int(self.equity.shape[1])


@dataclass
class SamplePath:
    """One illustrative path, ready to print or plot."""

    label: str
    description: str
    outcome: Outcome
    trade_number: np.ndarray
    equity: np.ndarray
    peak_equity: np.ndarray
    trailing_threshold: np.ndarray
    drawdown: np.ndarray        # peak equity - equity, in dollars
    trade_result: np.ndarray    # dollar P&L of each trade (0 for the starting row)
    trade_r: np.ndarray         # R-multiple of each trade (0 for the starting row)
    cumulative_r: np.ndarray
    start_balance: float
    target_equity: Optional[float] = None

    def rows(self) -> list[tuple]:
        """Rows of (trade, equity, peak, threshold, drawdown, result, cumulative R)."""
        return [
            (int(self.trade_number[i]), float(self.equity[i]), float(self.peak_equity[i]),
             float(self.trailing_threshold[i]), float(self.drawdown[i]),
             float(self.trade_result[i]), float(self.cumulative_r[i]))
            for i in range(len(self.trade_number))
        ]
