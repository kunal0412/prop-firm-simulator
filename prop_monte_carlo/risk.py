"""Drawdown rules and intratrade (unrealised P&L) models.

A :class:`DrawdownRule` owns the whole definition of "when does the account
fail".  The engine keeps one high-water mark (``hwm``) per path and asks the
rule three questions after every trade:

* ``on_close``   - does the closed-trade equity move the high-water mark?
* ``threshold``  - where is the liquidation level for this high-water mark?
* ``breached``   - is this equity at / below that level?

Because the threshold is recomputed from the running high-water mark of each
individual path, the drawdown is path dependent by construction.  To add a new
prop-firm variant, subclass :class:`DrawdownRule` and register it in
:func:`build_drawdown_rule`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from prop_monte_carlo.config import ConfigError, DrawdownConfig, IntratradeConfig, StrategyConfig
from prop_monte_carlo.models import EPSILON


# =========================================================================== drawdown rules
class DrawdownRule(ABC):
    """Base class: threshold = high-water mark - amount, optionally locked."""

    #: False for rules whose high-water mark never moves (lets the engine skip work).
    trails: bool = True
    name: str = "drawdown"

    def __init__(self, amount: float, lock_offset: Optional[float] = None,
                 breach_inclusive: bool = True, monitor_unrealized: bool = False) -> None:
        if not amount > 0:
            raise ConfigError("drawdown amount must be > 0")
        self.amount = float(amount)
        self.lock_offset = None if lock_offset is None else float(lock_offset)
        self.breach_inclusive = bool(breach_inclusive)
        self.monitor_unrealized = bool(monitor_unrealized)

    # -- high-water mark -----------------------------------------------------
    @abstractmethod
    def on_close(self, hwm: np.ndarray, equity: np.ndarray, end_of_day: bool) -> np.ndarray:
        """Return the high-water mark after a trade closes at ``equity``."""

    def on_unrealized(self, hwm: np.ndarray, unrealized_equity: np.ndarray) -> np.ndarray:
        """Return the high-water mark after an unrealised mark inside a trade."""
        return hwm

    # -- threshold and breach ------------------------------------------------
    def threshold(self, hwm: np.ndarray, base_balance: float) -> np.ndarray:
        """Liquidation level for the given high-water mark."""
        level = hwm - self.amount
        if self.lock_offset is not None:
            level = np.minimum(level, base_balance + self.lock_offset)
        return level

    def breached(self, equity: np.ndarray, threshold: np.ndarray) -> np.ndarray:
        """True where the account has failed."""
        if self.breach_inclusive:
            return equity <= threshold + EPSILON
        return equity < threshold - EPSILON

    @property
    def uses_intratrade(self) -> bool:
        return self.monitor_unrealized

    def describe(self) -> str:
        lock = "" if self.lock_offset is None else f", locks at start {self.lock_offset:+,.0f}"
        touch = "touch = fail" if self.breach_inclusive else "fail only below"
        return f"{self.name} ${self.amount:,.0f} ({touch}{lock})"


class StaticDrawdown(DrawdownRule):
    """Fixed loss limit: the threshold never moves from ``start - amount``."""

    trails = False
    name = "static drawdown"

    def on_close(self, hwm: np.ndarray, equity: np.ndarray, end_of_day: bool) -> np.ndarray:
        return hwm


class TrailingEndOfTrade(DrawdownRule):
    """Trails the highest closed-trade equity (the basic mode)."""

    name = "trailing drawdown (end of trade)"

    def on_close(self, hwm: np.ndarray, equity: np.ndarray, end_of_day: bool) -> np.ndarray:
        return np.maximum(hwm, equity)


class TrailingEndOfDay(DrawdownRule):
    """Trails the highest end-of-day equity; intraday highs do not move it."""

    name = "trailing drawdown (end of day)"

    def on_close(self, hwm: np.ndarray, equity: np.ndarray, end_of_day: bool) -> np.ndarray:
        return np.maximum(hwm, equity) if end_of_day else hwm


class TrailingIntraday(DrawdownRule):
    """Trails the highest equity including unrealised peaks inside a trade."""

    name = "trailing drawdown (intraday / unrealised)"

    def __init__(self, amount: float, lock_offset: Optional[float] = None,
                 breach_inclusive: bool = True, monitor_unrealized: bool = True) -> None:
        super().__init__(amount, lock_offset, breach_inclusive, monitor_unrealized=True)

    def on_close(self, hwm: np.ndarray, equity: np.ndarray, end_of_day: bool) -> np.ndarray:
        return np.maximum(hwm, equity)

    def on_unrealized(self, hwm: np.ndarray, unrealized_equity: np.ndarray) -> np.ndarray:
        return np.maximum(hwm, unrealized_equity)


_RULES = {
    "static": StaticDrawdown,
    "trailing_eot": TrailingEndOfTrade,
    "trailing_eod": TrailingEndOfDay,
    "trailing_intraday": TrailingIntraday,
}


def build_drawdown_rule(config: DrawdownConfig) -> DrawdownRule:
    """Instantiate the rule described by a :class:`DrawdownConfig`."""
    return _RULES[config.mode](config.amount, config.lock_offset, config.breach_inclusive,
                               config.needs_intratrade)


@dataclass
class PathEvaluation:
    """Result of walking one explicit equity path through a drawdown rule."""

    peak: np.ndarray            # high-water mark after each point
    threshold: np.ndarray       # liquidation level after each point
    drawdown: np.ndarray        # peak - equity
    breached: bool
    breach_index: Optional[int]  # index of the first breaching point, if any


def evaluate_equity_path(equity_path: Sequence[float], rule: DrawdownRule,
                         start_balance: Optional[float] = None,
                         end_of_day: Optional[Sequence[bool]] = None) -> PathEvaluation:
    """Apply ``rule`` to a known sequence of closed-trade equity values.

    ``equity_path[0]`` is the starting balance.  Useful for checking a rule by
    hand and used heavily by the unit tests.  Values are reported for every
    point even after the first breach; ``breach_index`` marks where the
    account actually ended.
    """
    path = np.asarray(equity_path, dtype=np.float64)
    if path.ndim != 1 or path.size == 0:
        raise ConfigError("equity_path must be a non-empty 1-D sequence")
    base = float(path[0] if start_balance is None else start_balance)
    flags = [True] * path.size if end_of_day is None else list(end_of_day)
    if len(flags) != path.size:
        raise ConfigError("end_of_day must have one flag per equity point")
    hwm = np.array([base])
    peaks, thresholds = np.empty(path.size), np.empty(path.size)
    breach_index: Optional[int] = None
    for i, value in enumerate(path):
        point = np.array([value])
        if i > 0:
            hwm = rule.on_close(hwm, point, bool(flags[i]))
        level = rule.threshold(hwm, base)
        peaks[i], thresholds[i] = hwm[0], level[0]
        if i > 0 and breach_index is None and bool(rule.breached(point, level)[0]):
            breach_index = i
    return PathEvaluation(peak=peaks, threshold=thresholds, drawdown=peaks - path,
                          breached=breach_index is not None, breach_index=breach_index)


# =========================================================================== intratrade models
class IntratradeModel(ABC):
    """Unrealised P&L marks inside a trade, in R-multiples.

    ``checkpoints`` returns an ``(n, k)`` array with the unrealised result at
    ``k`` successive moments *before* the close.  The engine applies each mark
    in order (moving an intraday-trailing threshold and testing for a breach)
    and then applies the closed result itself.  Replace this class to plug in
    empirical MFE / MAE data or tick-level paths.
    """

    @abstractmethod
    def checkpoints(self, trade_r: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return unrealised marks for trades whose closed results are ``trade_r``."""

    def describe(self) -> str:
        return type(self).__name__


def _polyline_marks(extreme: np.ndarray, trade_r: np.ndarray, steps: int) -> np.ndarray:
    """Marks along the path 0 -> extreme -> close, excluding the close itself."""
    k = steps - 1
    if k <= 0:
        return np.empty((trade_r.size, 0))
    n1 = (k + 1) // 2
    n2 = k - n1
    first = extreme[:, None] * (np.arange(1, n1 + 1) / n1)[None, :]
    if n2 == 0:
        return first
    frac = (np.arange(1, n2 + 1) / (n2 + 1))[None, :]
    second = extreme[:, None] + (trade_r - extreme)[:, None] * frac
    return np.concatenate([first, second], axis=1)


def _sample_fraction(kind: str, params: Sequence[float], n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw fractions in [0, 1] of the available excursion room."""
    if kind == "beta":
        a, b = (params[0], params[1]) if len(params) >= 2 else (1.0, 3.0)
        return rng.beta(a, b, n)
    if kind == "uniform":
        lo, hi = (params[0], params[1]) if len(params) >= 2 else (0.0, 1.0)
        return rng.uniform(lo, hi, n).clip(0.0, 1.0)
    if kind == "exponential":
        mean = params[0] if len(params) >= 1 else 0.25
        return np.minimum(rng.exponential(mean, n), 1.0)
    if kind == "constant":
        return np.full(n, float(np.clip(params[0] if len(params) >= 1 else 0.25, 0.0, 1.0)))
    raise ConfigError(f"unknown excursion distribution {kind!r}")


class ExcursionIntratradeModel(IntratradeModel):
    """Parametric MFE / MAE model.

    * A winning trade first dips by its MAE, then runs to its closed profit.
    * A losing (or scratch) trade first pops by its MFE, then falls to its
      closed loss.

    MAE is drawn as a fraction of ``maximum_unrealized_loss`` (the stop) and
    MFE as a fraction of ``maximum_unrealized_profit`` (the take-profit).  The
    path between the marks is piecewise linear, so its extremes are exactly
    the marks: any ``intratrade_steps >= 2`` gives the same breach results and
    larger values only add intermediate marks.
    """

    def __init__(self, maximum_unrealized_profit: float, maximum_unrealized_loss: float = 1.0,
                 mfe_distribution: str = "beta", mfe_params: Sequence[float] = (1.0, 3.0),
                 mae_distribution: str = "beta", mae_params: Sequence[float] = (1.0, 3.0),
                 intratrade_steps: int = 3) -> None:
        if maximum_unrealized_profit < 0 or maximum_unrealized_loss < 0:
            raise ConfigError("maximum unrealised profit / loss must be >= 0")
        self.max_profit = float(maximum_unrealized_profit)
        self.max_loss = float(maximum_unrealized_loss)
        self.mfe_distribution, self.mfe_params = mfe_distribution, tuple(mfe_params)
        self.mae_distribution, self.mae_params = mae_distribution, tuple(mae_params)
        self.steps = int(intratrade_steps)

    def checkpoints(self, trade_r: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = trade_r.size
        mfe = _sample_fraction(self.mfe_distribution, self.mfe_params, n, rng) * self.max_profit
        mae = _sample_fraction(self.mae_distribution, self.mae_params, n, rng) * self.max_loss
        extreme = np.where(trade_r > 0, -mae, mfe)
        return _polyline_marks(extreme, trade_r, self.steps)

    def describe(self) -> str:
        return (f"excursion model (loser MFE ~ {self.mfe_distribution}{self.mfe_params} x {self.max_profit:g}R, "
                f"winner MAE ~ {self.mae_distribution}{self.mae_params} x {self.max_loss:g}R)")


class BridgeIntratradeModel(IntratradeModel):
    """Random-walk bridge from 0 to the closed result with ``intratrade_steps`` marks.

    The unrealised path is clipped to ``[-maximum_unrealized_loss,
    +maximum_unrealized_profit]`` so it never trades through the stop or the
    target before the close.
    """

    def __init__(self, intratrade_steps: int, volatility_r: float,
                 maximum_unrealized_profit: float, maximum_unrealized_loss: float = 1.0) -> None:
        if intratrade_steps < 1:
            raise ConfigError("intratrade_steps must be >= 1")
        self.steps, self.volatility_r = int(intratrade_steps), float(volatility_r)
        self.max_profit, self.max_loss = float(maximum_unrealized_profit), float(maximum_unrealized_loss)

    def checkpoints(self, trade_r: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, steps = trade_r.size, self.steps
        if steps <= 1:
            return np.empty((n, 0))
        walk = np.cumsum(rng.standard_normal((n, steps)) * (self.volatility_r / np.sqrt(steps)), axis=1)
        t = (np.arange(1, steps + 1) / steps)[None, :]
        path = t * trade_r[:, None] + walk - t * walk[:, -1:]
        return np.clip(path[:, :-1], -self.max_loss, self.max_profit)

    def describe(self) -> str:
        return f"bridge model ({self.steps} marks per trade, volatility {self.volatility_r:g}R)"


class EmpiricalIntratradeModel(IntratradeModel):
    """Bootstrap excursions from real trade data.

    ``winner_mae_r``: adverse excursion of your winning trades (positive R).
    ``loser_mfe_r``:  favourable excursion of your losing trades (positive R).
    """

    def __init__(self, winner_mae_r: Sequence[float], loser_mfe_r: Sequence[float], intratrade_steps: int = 3) -> None:
        self.winner_mae = np.abs(np.asarray(winner_mae_r, dtype=np.float64))
        self.loser_mfe = np.abs(np.asarray(loser_mfe_r, dtype=np.float64))
        if self.winner_mae.size == 0 or self.loser_mfe.size == 0:
            raise ConfigError("winner_mae_r and loser_mfe_r must not be empty")
        self.steps = int(intratrade_steps)

    def checkpoints(self, trade_r: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = trade_r.size
        mae = self.winner_mae[rng.integers(0, self.winner_mae.size, n)]
        mfe = self.loser_mfe[rng.integers(0, self.loser_mfe.size, n)]
        extreme = np.where(trade_r > 0, -mae, mfe)
        return _polyline_marks(extreme, trade_r, self.steps)

    def describe(self) -> str:
        return f"empirical excursions ({self.winner_mae.size} winner MAEs, {self.loser_mfe.size} loser MFEs)"


def build_intratrade_model(config: Optional[IntratradeConfig], strategy: StrategyConfig) -> IntratradeModel:
    """Create the intratrade model for a config (defaults are used when ``config`` is None)."""
    cfg = config or IntratradeConfig()
    max_profit = strategy.reward_risk_ratio if cfg.maximum_unrealized_profit is None else cfg.maximum_unrealized_profit
    if cfg.model == "bridge":
        return BridgeIntratradeModel(cfg.intratrade_steps, cfg.bridge_volatility_r, max_profit,
                                     cfg.maximum_unrealized_loss)
    return ExcursionIntratradeModel(max_profit, cfg.maximum_unrealized_loss, cfg.mfe_distribution,
                                    cfg.mfe_params, cfg.mae_distribution, cfg.mae_params, cfg.intratrade_steps)
