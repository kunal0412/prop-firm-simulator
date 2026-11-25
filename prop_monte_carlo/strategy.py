"""Trade-outcome models and position sizing.

The simulator never assumes binary win/loss trades.  It only asks a
:class:`TradeGenerator` for the next R-multiple of every active path and a
:class:`PositionSizer` for the dollars risked.  Swap either one to model
streaks, regimes, changing win rates, variable R:R, empirical trade samples or
dynamic sizing without touching the engine.

Generator contract
------------------
``init_state(n, rng)`` returns a dict of per-path NumPy arrays (possibly
empty).  ``sample(state, rng, n)`` returns ``n`` R-multiples and may update the
arrays in ``state``.  The engine filters those arrays whenever paths stop, so
every array in the dict must have one entry per path along axis 0.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

import numpy as np

from prop_monte_carlo.config import ConfigError, StrategyConfig

State = dict[str, np.ndarray]


class TradeGenerator(ABC):
    """Source of trade results expressed in R-multiples (loss = -1R)."""

    def init_state(self, n_paths: int, rng: np.random.Generator) -> State:
        """Per-path state at the start of a trader's journey (stateless by default)."""
        return {}

    @abstractmethod
    def sample(self, state: State, rng: np.random.Generator, n: int) -> np.ndarray:
        """Return the next R-multiple for each of the ``n`` active paths."""

    def expected_r(self) -> Optional[float]:
        """Long-run expected R per trade, when known in closed form."""
        return None

    def loss_probability(self) -> Optional[float]:
        """Per-trade loss probability if trades are i.i.d., else ``None``."""
        return None

    def describe(self) -> str:
        return type(self).__name__


def _check_probability(value: float, name: str) -> float:
    if not (isinstance(value, (int, float)) and 0.0 <= value <= 1.0):
        raise ConfigError(f"{name} must be within [0, 1], got {value!r}")
    return float(value)


def _check_reward(value: float) -> float:
    if not (isinstance(value, (int, float)) and value > 0 and np.isfinite(value)):
        raise ConfigError(f"reward_r must be > 0, got {value!r}")
    return float(value)


class BernoulliTradeGenerator(TradeGenerator):
    """Independent trades: ``+reward_r`` with probability ``win_rate``, else ``-1``."""

    def __init__(self, win_rate: float, reward_r: float) -> None:
        self.win_rate = _check_probability(win_rate, "win_rate")
        self.reward_r = _check_reward(reward_r)
        self._p = np.float32(self.win_rate)

    def sample(self, state: State, rng: np.random.Generator, n: int) -> np.ndarray:
        wins = rng.random(n, dtype=np.float32) < self._p
        return np.where(wins, self.reward_r, -1.0)

    def expected_r(self) -> float:
        return self.win_rate * self.reward_r - (1.0 - self.win_rate)

    def loss_probability(self) -> float:
        return 1.0 - self.win_rate

    def describe(self) -> str:
        return f"i.i.d. Bernoulli (win rate {self.win_rate:.1%}, win +{self.reward_r:g}R, loss -1R)"


class DiscreteTradeGenerator(TradeGenerator):
    """Independent draws from any finite set of R outcomes (partials, scratches, runners)."""

    def __init__(self, outcomes_r: Sequence[float], probabilities: Sequence[float]) -> None:
        self.outcomes = np.asarray(outcomes_r, dtype=np.float64)
        probs = np.asarray(probabilities, dtype=np.float64)
        if self.outcomes.ndim != 1 or self.outcomes.size == 0 or self.outcomes.shape != probs.shape:
            raise ConfigError("outcomes_r and probabilities must be non-empty and the same length")
        if np.any(probs < 0) or not np.isclose(probs.sum(), 1.0):
            raise ConfigError("probabilities must be non-negative and sum to 1")
        self.probabilities = probs
        self._cum = np.cumsum(probs)
        self._cum[-1] = 1.0

    def sample(self, state: State, rng: np.random.Generator, n: int) -> np.ndarray:
        pick = np.searchsorted(self._cum, rng.random(n), side="right")
        return self.outcomes[np.minimum(pick, self.outcomes.size - 1)]

    def expected_r(self) -> float:
        return float(self.outcomes @ self.probabilities)

    def loss_probability(self) -> float:
        return float(self.probabilities[self.outcomes < 0].sum())

    def describe(self) -> str:
        return f"i.i.d. discrete R distribution with {self.outcomes.size} outcomes"


class MarkovTradeGenerator(TradeGenerator):
    """Two-state Markov chain: the win probability depends on the previous trade.

    Models autocorrelation and winning / losing streaks.
    """

    def __init__(self, p_win_after_win: float, p_win_after_loss: float, reward_r: float,
                 initial_win_rate: Optional[float] = None) -> None:
        self.p_ww = _check_probability(p_win_after_win, "p_win_after_win")
        self.p_lw = _check_probability(p_win_after_loss, "p_win_after_loss")
        self.reward_r = _check_reward(reward_r)
        denom = 1.0 - self.p_ww + self.p_lw
        self.stationary_win_rate = self.p_lw / denom if denom > 0 else 1.0
        self.initial_win_rate = (self.stationary_win_rate if initial_win_rate is None
                                 else _check_probability(initial_win_rate, "initial_win_rate"))

    @classmethod
    def from_autocorrelation(cls, win_rate: float, autocorrelation: float, reward_r: float) -> "MarkovTradeGenerator":
        """Build the chain with long-run ``win_rate`` and lag-1 ``autocorrelation`` of outcomes."""
        p_ww = win_rate + autocorrelation * (1.0 - win_rate)
        p_lw = win_rate * (1.0 - autocorrelation)
        return cls(p_ww, p_lw, reward_r, initial_win_rate=win_rate)

    def init_state(self, n_paths: int, rng: np.random.Generator) -> State:
        return {"prev": np.full(n_paths, -1, dtype=np.int8)}  # -1 = no previous trade

    def sample(self, state: State, rng: np.random.Generator, n: int) -> np.ndarray:
        prev = state["prev"]
        p = np.where(prev == 1, self.p_ww, np.where(prev == 0, self.p_lw, self.initial_win_rate))
        wins = rng.random(n) < p
        state["prev"] = wins.astype(np.int8)
        return np.where(wins, self.reward_r, -1.0)

    def expected_r(self) -> float:
        return self.stationary_win_rate * self.reward_r - (1.0 - self.stationary_win_rate)

    def describe(self) -> str:
        return (f"Markov streak model (P(win|win)={self.p_ww:.1%}, P(win|loss)={self.p_lw:.1%}, "
                f"long-run win rate {self.stationary_win_rate:.1%})")


class RegimeSwitchingTradeGenerator(TradeGenerator):
    """Hidden market regimes, each with its own win rate and reward.

    ``regimes`` is a sequence of ``(win_rate, reward_r)`` pairs and
    ``transition_matrix[i][j]`` is the probability of moving from regime ``i``
    to regime ``j`` after each trade.
    """

    def __init__(self, regimes: Sequence[tuple[float, float]], transition_matrix: Sequence[Sequence[float]],
                 initial_probabilities: Optional[Sequence[float]] = None) -> None:
        self.win_rates = np.array([_check_probability(w, "regime win_rate") for w, _ in regimes])
        self.rewards = np.array([_check_reward(r) for _, r in regimes])
        k = self.win_rates.size
        self.transition = np.asarray(transition_matrix, dtype=np.float64)
        if k == 0 or self.transition.shape != (k, k):
            raise ConfigError("transition_matrix must be square with one row per regime")
        if np.any(self.transition < 0) or not np.allclose(self.transition.sum(axis=1), 1.0):
            raise ConfigError("each row of transition_matrix must be non-negative and sum to 1")
        self._cum = np.cumsum(self.transition, axis=1)
        if initial_probabilities is None:
            dist = np.full(k, 1.0 / k)
            for _ in range(10_000):  # power iteration to the stationary distribution
                dist = dist @ self.transition
            self.initial = dist / dist.sum()
        else:
            self.initial = np.asarray(initial_probabilities, dtype=np.float64)
            if self.initial.shape != (k,) or not np.isclose(self.initial.sum(), 1.0):
                raise ConfigError("initial_probabilities must have one entry per regime and sum to 1")

    def init_state(self, n_paths: int, rng: np.random.Generator) -> State:
        return {"regime": rng.choice(self.win_rates.size, size=n_paths, p=self.initial).astype(np.int8)}

    def sample(self, state: State, rng: np.random.Generator, n: int) -> np.ndarray:
        regime = state["regime"]
        wins = rng.random(n) < self.win_rates[regime]
        result = np.where(wins, self.rewards[regime], -1.0)
        nxt = (rng.random(n)[:, None] > self._cum[regime]).sum(axis=1)
        state["regime"] = np.minimum(nxt, self.win_rates.size - 1).astype(np.int8)
        return result

    def expected_r(self) -> float:
        per_regime = self.win_rates * self.rewards - (1.0 - self.win_rates)
        return float(per_regime @ self.initial)

    def describe(self) -> str:
        return f"regime-switching model with {self.win_rates.size} regimes"


class ScheduledWinRateGenerator(TradeGenerator):
    """Win rate that changes with the trader's trade count (edge decay, learning curve).

    ``win_rates[i]`` applies to trade ``i``; the last value persists afterwards.
    """

    def __init__(self, win_rates: Sequence[float], reward_r: float) -> None:
        self.win_rates = np.array([_check_probability(w, "win_rate") for w in win_rates])
        if self.win_rates.size == 0:
            raise ConfigError("win_rates must not be empty")
        self.reward_r = _check_reward(reward_r)

    def init_state(self, n_paths: int, rng: np.random.Generator) -> State:
        return {"pos": np.zeros(n_paths, dtype=np.int64)}

    def sample(self, state: State, rng: np.random.Generator, n: int) -> np.ndarray:
        pos = state["pos"]
        p = self.win_rates[np.minimum(pos, self.win_rates.size - 1)]
        state["pos"] = pos + 1
        return np.where(rng.random(n) < p, self.reward_r, -1.0)

    def describe(self) -> str:
        return f"scheduled win rate ({self.win_rates[0]:.1%} -> {self.win_rates[-1]:.1%})"


class EmpiricalTradeGenerator(TradeGenerator):
    """Bootstrap from your own trade history (R-multiples).

    ``block_length > 1`` resamples consecutive runs of trades (circular block
    bootstrap), which preserves the streakiness present in the sample.
    """

    def __init__(self, r_multiples: Sequence[float], block_length: int = 1) -> None:
        self.data = np.asarray(r_multiples, dtype=np.float64)
        if self.data.ndim != 1 or self.data.size == 0 or not np.all(np.isfinite(self.data)):
            raise ConfigError("r_multiples must be a non-empty 1-D sequence of finite numbers")
        if not (isinstance(block_length, int) and block_length >= 1):
            raise ConfigError("block_length must be an integer >= 1")
        self.block_length = block_length

    def init_state(self, n_paths: int, rng: np.random.Generator) -> State:
        if self.block_length == 1:
            return {}
        return {"pos": np.zeros(n_paths, dtype=np.int64), "left": np.zeros(n_paths, dtype=np.int64)}

    def sample(self, state: State, rng: np.random.Generator, n: int) -> np.ndarray:
        size = self.data.size
        if self.block_length == 1:
            return self.data[rng.integers(0, size, n)]
        pos, left = state["pos"], state["left"]
        restart = left == 0
        pos = np.where(restart, rng.integers(0, size, n), pos)
        left = np.where(restart, self.block_length, left)
        result = self.data[pos % size]
        state["pos"], state["left"] = pos + 1, left - 1
        return result

    def expected_r(self) -> float:
        return float(self.data.mean())

    def loss_probability(self) -> Optional[float]:
        return float((self.data < 0).mean()) if self.block_length == 1 else None

    def describe(self) -> str:
        return f"empirical bootstrap of {self.data.size} trades (block length {self.block_length})"


class ScriptedTradeGenerator(TradeGenerator):
    """Every path receives the same fixed sequence of R-multiples.

    Used for deterministic tests and for replaying a specific sequence.  After
    the script ends it either repeats (``cycle=True``) or returns ``fill``.
    """

    def __init__(self, sequence: Sequence[float], cycle: bool = False, fill: float = 0.0) -> None:
        self.sequence = np.asarray(sequence, dtype=np.float64)
        if self.sequence.ndim != 1:
            raise ConfigError("sequence must be 1-D")
        self.cycle, self.fill = cycle, float(fill)

    def init_state(self, n_paths: int, rng: np.random.Generator) -> State:
        return {"pos": np.zeros(n_paths, dtype=np.int64)}

    def sample(self, state: State, rng: np.random.Generator, n: int) -> np.ndarray:
        pos = state["pos"]
        size = self.sequence.size
        state["pos"] = pos + 1
        if size == 0:
            return np.full(n, self.fill)
        if self.cycle:
            return self.sequence[pos % size]
        return np.where(pos < size, self.sequence[np.minimum(pos, size - 1)], self.fill)

    def describe(self) -> str:
        return f"scripted sequence of {self.sequence.size} trades"


# --------------------------------------------------------------------------- sizing
class PositionSizer(ABC):
    """Dollars risked on the next trade (the value of 1R), per path."""

    @abstractmethod
    def risk(self, equity: np.ndarray, threshold: np.ndarray) -> float | np.ndarray:
        """Return a scalar or a per-path array of dollar risk."""

    def describe(self) -> str:
        return type(self).__name__


class FixedRiskSizer(PositionSizer):
    """The same dollar risk on every trade."""

    def __init__(self, risk_per_trade: float) -> None:
        if not risk_per_trade > 0:
            raise ConfigError("risk_per_trade must be > 0")
        self.risk_per_trade = float(risk_per_trade)

    def risk(self, equity: np.ndarray, threshold: np.ndarray) -> float:
        return self.risk_per_trade

    def describe(self) -> str:
        return f"fixed ${self.risk_per_trade:,.0f} risk per trade"


class BufferFractionSizer(PositionSizer):
    """Risk a fraction of the remaining cushion (equity minus the drawdown threshold)."""

    def __init__(self, fraction: float, min_risk: float = 0.0, max_risk: float = float("inf")) -> None:
        if not 0 < fraction <= 1:
            raise ConfigError("fraction must be within (0, 1]")
        if min_risk < 0 or max_risk < min_risk:
            raise ConfigError("need 0 <= min_risk <= max_risk")
        self.fraction, self.min_risk, self.max_risk = float(fraction), float(min_risk), float(max_risk)

    def risk(self, equity: np.ndarray, threshold: np.ndarray) -> np.ndarray:
        return np.clip(self.fraction * (equity - threshold), self.min_risk, self.max_risk)

    def describe(self) -> str:
        return f"{self.fraction:.0%} of the remaining drawdown cushion per trade"


class EquityFractionSizer(PositionSizer):
    """Risk a fixed fraction of current equity (classic fixed-fractional sizing)."""

    def __init__(self, fraction: float) -> None:
        if not 0 < fraction <= 1:
            raise ConfigError("fraction must be within (0, 1]")
        self.fraction = float(fraction)

    def risk(self, equity: np.ndarray, threshold: np.ndarray) -> np.ndarray:
        return self.fraction * equity

    def describe(self) -> str:
        return f"{self.fraction:.2%} of equity per trade"


def build_generator(strategy: StrategyConfig) -> BernoulliTradeGenerator:
    """Default trade model for a :class:`StrategyConfig`: independent Bernoulli trades."""
    return BernoulliTradeGenerator(strategy.win_rate, strategy.reward_risk_ratio)
