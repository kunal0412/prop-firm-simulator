"""Configuration dataclasses and input validation.

Everything the engine needs is described by a :class:`SimulationConfig`.  All
dataclasses are frozen: build a variant with :func:`with_overrides` (used by
the sensitivity sweeps) instead of mutating one in place.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional

DRAWDOWN_MODES = ("static", "trailing_eot", "trailing_eod", "trailing_intraday")
STAGE_TRANSITIONS = ("reset", "carry")
EXCURSION_DISTRIBUTIONS = ("beta", "uniform", "exponential", "constant")
INTRATRADE_MODELS = ("excursion", "bridge")


class ConfigError(ValueError):
    """Raised when a configuration value is missing, malformed or inconsistent."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class StrategyConfig:
    """Trading-strategy inputs expressed in R-multiples.

    A loss is ``-1R`` and a win is ``+reward_risk_ratio * R`` where
    ``R = risk_per_trade`` dollars.  "Reward:risk 1:0.60" means
    ``reward_risk_ratio = 0.60``.
    """

    win_rate: float
    reward_risk_ratio: float
    risk_per_trade: float
    trades_per_day: float = 1.5
    trading_days: int = 20
    maximum_number_of_trades: Optional[int] = None

    def __post_init__(self) -> None:
        _require(_is_number(self.win_rate) and 0.0 <= self.win_rate <= 1.0,
                 f"win_rate must be within [0, 1], got {self.win_rate!r}")
        _require(_is_number(self.reward_risk_ratio) and self.reward_risk_ratio > 0,
                 f"reward_risk_ratio must be > 0, got {self.reward_risk_ratio!r}")
        _require(_is_number(self.risk_per_trade) and self.risk_per_trade > 0,
                 f"risk_per_trade must be > 0, got {self.risk_per_trade!r}")
        _require(_is_number(self.trades_per_day) and self.trades_per_day > 0,
                 f"trades_per_day must be > 0, got {self.trades_per_day!r}")
        _require(_is_number(self.trading_days) and self.trading_days >= 0,
                 f"trading_days must be >= 0, got {self.trading_days!r}")
        if self.maximum_number_of_trades is not None:
            _require(_is_int(self.maximum_number_of_trades) and self.maximum_number_of_trades >= 0,
                     "maximum_number_of_trades must be a non-negative integer or None, "
                     f"got {self.maximum_number_of_trades!r}")

    @property
    def win_amount(self) -> float:
        """Dollar profit of a winning trade."""
        return self.reward_risk_ratio * self.risk_per_trade

    @property
    def loss_amount(self) -> float:
        """Dollar loss of a losing trade (positive number)."""
        return self.risk_per_trade

    @property
    def expected_r(self) -> float:
        """Expected R per trade = WR * reward_R + (1 - WR) * (-1)."""
        return self.win_rate * self.reward_risk_ratio - (1.0 - self.win_rate)

    @property
    def expected_pnl_per_trade(self) -> float:
        return self.expected_r * self.risk_per_trade

    @property
    def breakeven_win_rate(self) -> float:
        """Win rate at which expectancy is zero = 1 / (1 + reward_R)."""
        return 1.0 / (1.0 + self.reward_risk_ratio)

    @property
    def horizon_trades(self) -> int:
        """Trades available in the planning horizon.

        ``floor(trades_per_day * trading_days)``, further capped by
        ``maximum_number_of_trades`` when that is given.
        """
        by_time = int(math.floor(self.trades_per_day * self.trading_days + 1e-9))
        if self.maximum_number_of_trades is None:
            return by_time
        return min(by_time, self.maximum_number_of_trades)

    @property
    def expected_pnl_over_horizon(self) -> float:
        """Naive expectation: EV per trade x trades in the horizon (ignores the drawdown)."""
        return self.expected_pnl_per_trade * self.horizon_trades


@dataclass(frozen=True)
class DrawdownConfig:
    """Loss-limit rule.

    mode
        ``static``            threshold fixed at ``start - amount``.
        ``trailing_eot``      trails the highest *closed-trade* equity (default).
        ``trailing_eod``      trails the highest *end-of-day* equity.
        ``trailing_intraday`` trails the highest equity including *unrealised*
                              peaks inside a trade (needs an intratrade model).
    lock_offset
        If set, the threshold stops rising once it reaches
        ``start_balance + lock_offset`` (0 = locks at breakeven).  ``None``
        means it trails forever.
    breach_inclusive
        ``True``  -> the account fails when equity <= threshold (touch = fail).
        ``False`` -> the account fails only when equity <  threshold.
    monitor_unrealized
        Check the threshold against unrealised equity inside each trade.
        ``None`` = automatic (on for ``trailing_intraday``, off otherwise).
    """

    amount: float
    mode: str = "trailing_eot"
    lock_offset: Optional[float] = None
    breach_inclusive: bool = True
    monitor_unrealized: Optional[bool] = None

    def __post_init__(self) -> None:
        _require(_is_number(self.amount) and self.amount > 0,
                 f"drawdown amount must be > 0, got {self.amount!r}")
        _require(self.mode in DRAWDOWN_MODES,
                 f"drawdown mode must be one of {DRAWDOWN_MODES}, got {self.mode!r}")
        if self.lock_offset is not None:
            _require(_is_number(self.lock_offset) and self.lock_offset >= -self.amount,
                     "lock_offset must be >= -amount (the lock level cannot sit below the "
                     f"initial threshold), got {self.lock_offset!r}")
        _require(isinstance(self.breach_inclusive, bool), "breach_inclusive must be a bool")
        _require(self.monitor_unrealized is None or isinstance(self.monitor_unrealized, bool),
                 "monitor_unrealized must be a bool or None")

    @property
    def needs_intratrade(self) -> bool:
        """True when the rule looks inside trades (unrealised equity)."""
        if self.monitor_unrealized is None:
            return self.mode == "trailing_intraday"
        return self.monitor_unrealized or self.mode == "trailing_intraday"


@dataclass(frozen=True)
class IntratradeConfig:
    """Simplified model of unrealised P&L inside a trade (all values in R).

    ``excursion`` model: a winner dips by MAE before reaching its target, a
    loser first pops by MFE before being stopped.  MAE / MFE are drawn as a
    fraction of the available room from the named distribution.
    ``bridge`` model: a random-walk bridge from 0 to the trade result with
    ``intratrade_steps`` marks and volatility ``bridge_volatility_r``.
    """

    model: str = "excursion"
    intratrade_steps: int = 3
    mfe_distribution: str = "beta"
    mfe_params: tuple[float, ...] = (1.0, 3.0)
    mae_distribution: str = "beta"
    mae_params: tuple[float, ...] = (1.0, 3.0)
    maximum_unrealized_profit: Optional[float] = None  # None -> the take-profit (reward R)
    maximum_unrealized_loss: float = 1.0               # the stop, in R
    bridge_volatility_r: float = 0.5

    def __post_init__(self) -> None:
        _require(self.model in INTRATRADE_MODELS,
                 f"intratrade model must be one of {INTRATRADE_MODELS}, got {self.model!r}")
        _require(_is_int(self.intratrade_steps) and self.intratrade_steps >= 1,
                 "intratrade_steps must be an integer >= 1")
        for name in ("mfe_distribution", "mae_distribution"):
            _require(getattr(self, name) in EXCURSION_DISTRIBUTIONS,
                     f"{name} must be one of {EXCURSION_DISTRIBUTIONS}")
        if self.maximum_unrealized_profit is not None:
            _require(_is_number(self.maximum_unrealized_profit) and self.maximum_unrealized_profit >= 0,
                     "maximum_unrealized_profit must be >= 0")
        _require(_is_number(self.maximum_unrealized_loss) and self.maximum_unrealized_loss >= 0,
                 "maximum_unrealized_loss must be >= 0")
        _require(_is_number(self.bridge_volatility_r) and self.bridge_volatility_r >= 0,
                 "bridge_volatility_r must be >= 0")


@dataclass(frozen=True)
class StageConfig:
    """One sequential stage of a prop-firm journey.

    Any field left as ``None`` inherits the account-level default.
    ``transition`` says how this stage starts relative to the previous one:
    ``reset`` = a fresh account (new balance, new trailing threshold),
    ``carry`` = the same account keeps running and the target is measured from
    the equity at which the previous stage was passed.
    """

    name: str
    profit_target: float
    start_balance: Optional[float] = None
    drawdown: Optional[DrawdownConfig] = None
    risk_per_trade: Optional[float] = None
    max_trades: Optional[int] = None
    min_trading_days: int = 0
    transition: str = "reset"

    def __post_init__(self) -> None:
        _require(isinstance(self.name, str) and self.name.strip() != "", "stage name must be a non-empty string")
        _require(_is_number(self.profit_target), f"stage {self.name!r}: profit_target must be a finite number")
        if self.start_balance is not None:
            _require(_is_number(self.start_balance) and self.start_balance > 0,
                     f"stage {self.name!r}: start_balance must be > 0")
        if self.risk_per_trade is not None:
            _require(_is_number(self.risk_per_trade) and self.risk_per_trade > 0,
                     f"stage {self.name!r}: risk_per_trade must be > 0")
        if self.max_trades is not None:
            _require(_is_int(self.max_trades) and self.max_trades >= 0,
                     f"stage {self.name!r}: max_trades must be a non-negative integer")
        _require(_is_int(self.min_trading_days) and self.min_trading_days >= 0,
                 f"stage {self.name!r}: min_trading_days must be a non-negative integer")
        _require(self.transition in STAGE_TRANSITIONS,
                 f"stage {self.name!r}: transition must be one of {STAGE_TRANSITIONS}")


@dataclass(frozen=True)
class EconomicsConfig:
    """Money assumptions used only by the economic analysis.

    The defaults are neutral placeholders (no fee, 100% split): replace them
    with your firm's numbers.  ``payout_amount=None`` uses the last stage's
    profit target.
    """

    challenge_fee: float = 0.0
    payout_amount: Optional[float] = None
    profit_split: float = 1.0

    def __post_init__(self) -> None:
        _require(_is_number(self.challenge_fee) and self.challenge_fee >= 0, "challenge_fee must be >= 0")
        if self.payout_amount is not None:
            _require(_is_number(self.payout_amount) and self.payout_amount >= 0, "payout_amount must be >= 0")
        _require(_is_number(self.profit_split) and 0 <= self.profit_split <= 1, "profit_split must be within [0, 1]")


@dataclass(frozen=True)
class SimulationConfig:
    """Complete description of one simulation study."""

    account_size: float
    drawdown: DrawdownConfig
    strategy: StrategyConfig
    stages: tuple[StageConfig, ...] = ()
    profit_multiples: tuple[float, ...] = (1.02, 1.05, 1.10, 1.20, 1.50, 2.00)
    n_simulations: int = 100_000
    random_seed: Optional[int] = 42
    batch_size: int = 100_000
    max_trades_per_stage: int = 10_000
    continuous_max_trades: int = 20_000
    intratrade: Optional[IntratradeConfig] = None
    economics: EconomicsConfig = EconomicsConfig()
    show_progress: bool = True

    def __post_init__(self) -> None:
        _require(_is_number(self.account_size) and self.account_size > 0, "account_size must be > 0")
        _require(isinstance(self.drawdown, DrawdownConfig), "drawdown must be a DrawdownConfig")
        _require(isinstance(self.strategy, StrategyConfig), "strategy must be a StrategyConfig")
        object.__setattr__(self, "stages", tuple(self.stages))
        for stage in self.stages:
            _require(isinstance(stage, StageConfig), "stages must contain StageConfig objects")
        names = [s.name for s in self.stages]
        _require(len(names) == len(set(names)), f"stage names must be unique, got {names}")
        if self.stages:
            _require(self.stages[0].transition == "reset", "the first stage must use transition='reset'")
        multiples = tuple(sorted({float(m) for m in self.profit_multiples}))
        for m in multiples:
            _require(math.isfinite(m) and m > 0, f"profit multiples must be > 0, got {m!r}")
        object.__setattr__(self, "profit_multiples", multiples)
        _require(_is_int(self.n_simulations) and self.n_simulations >= 1, "n_simulations must be an integer >= 1")
        _require(self.random_seed is None or (_is_int(self.random_seed) and self.random_seed >= 0),
                 "random_seed must be a non-negative integer or None")
        _require(_is_int(self.batch_size) and self.batch_size >= 1, "batch_size must be an integer >= 1")
        _require(_is_int(self.max_trades_per_stage) and self.max_trades_per_stage >= 0,
                 "max_trades_per_stage must be a non-negative integer")
        _require(_is_int(self.continuous_max_trades) and self.continuous_max_trades >= 0,
                 "continuous_max_trades must be a non-negative integer")
        _require(self.drawdown.amount < self.account_size, "drawdown amount must be smaller than account_size")

    # ------------------------------------------------------------------ helpers
    def stage_drawdown(self, stage: StageConfig) -> DrawdownConfig:
        return stage.drawdown if stage.drawdown is not None else self.drawdown

    def stage_risk(self, stage: StageConfig) -> float:
        return stage.risk_per_trade if stage.risk_per_trade is not None else self.strategy.risk_per_trade

    def warnings(self) -> list[str]:
        """Non-fatal observations about the inputs (shown at the top of the report)."""
        notes: list[str] = []
        s, dd = self.strategy, self.drawdown
        ratio = s.risk_per_trade / dd.amount
        if ratio >= 1.0:
            notes.append(f"risk_per_trade (${s.risk_per_trade:,.0f}) >= trailing drawdown (${dd.amount:,.0f}): "
                         "a single loss ends the account.")
        elif ratio >= 0.5:
            notes.append(f"risk_per_trade is {ratio:.0%} of the trailing drawdown: "
                         f"{math.ceil(1 / ratio)} net losses from a peak end the account.")
        if s.expected_r <= 0:
            notes.append(f"Expectancy is {s.expected_r:+.3f}R (win rate {s.win_rate:.1%} vs breakeven "
                         f"{s.breakeven_win_rate:.1%}): targets are reached only by variance.")
        for stage in self.stages:
            best_case = s.horizon_trades * self.stage_risk(stage) * s.reward_risk_ratio
            if stage.profit_target > best_case + 1e-9:
                notes.append(f"{stage.name}: +${stage.profit_target:,.0f} cannot be reached within the "
                             f"{s.horizon_trades}-trade horizon even with every trade a winner "
                             f"(best case +${best_case:,.0f}).")
        return notes

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SimulationConfig":
        """Build a config from a flat, user-friendly mapping (see example_config.json)."""
        d = {str(k).lower(): v for k, v in data.items()}
        dd_amount = d.get("initial_trailing_drawdown", d.get("trailing_drawdown", d.get("trailing_dd")))
        _require(dd_amount is not None, "missing 'initial_trailing_drawdown'")
        for key in ("account_size", "win_rate", "risk_per_trade"):
            _require(key in d, f"missing {key!r}")
        rr = d.get("reward_risk_ratio", d.get("rr"))
        _require(rr is not None, "missing 'reward_risk_ratio'")
        dd_extra = dict(d.get("drawdown") or {})
        drawdown = DrawdownConfig(amount=dd_amount, **dd_extra)
        strategy = StrategyConfig(
            win_rate=d["win_rate"], reward_risk_ratio=rr, risk_per_trade=d["risk_per_trade"],
            trades_per_day=d.get("trades_per_day", 1.5), trading_days=d.get("trading_days", 20),
            maximum_number_of_trades=d.get("maximum_number_of_trades"))
        stages = []
        for raw in d.get("stages") or []:
            item = dict(raw)
            if isinstance(item.get("drawdown"), Mapping):
                item["drawdown"] = DrawdownConfig(**item["drawdown"])
            stages.append(StageConfig(**item))
        intratrade = d.get("intratrade")
        if isinstance(intratrade, Mapping):
            item = dict(intratrade)
            for key in ("mfe_params", "mae_params"):
                if key in item:
                    item[key] = tuple(item[key])
            intratrade = IntratradeConfig(**item)
        optional = {k: d[k] for k in ("batch_size", "max_trades_per_stage", "continuous_max_trades",
                                      "show_progress") if k in d}
        if "profit_multiples" in d:
            optional["profit_multiples"] = tuple(d["profit_multiples"])
        return cls(
            account_size=d["account_size"], drawdown=drawdown, strategy=strategy, stages=tuple(stages),
            n_simulations=d.get("number_of_simulations", d.get("n_simulations", 100_000)),
            random_seed=d.get("random_seed", 42), intratrade=intratrade,
            economics=EconomicsConfig(**(d.get("economics") or {})), **optional)


def load_config(path: str | Path) -> SimulationConfig:
    """Load a :class:`SimulationConfig` from a JSON file."""
    with open(path, "r", encoding="utf-8") as handle:
        return SimulationConfig.from_dict(json.load(handle))


_STRATEGY_FIELDS = {"win_rate", "reward_risk_ratio", "risk_per_trade", "trades_per_day",
                    "trading_days", "maximum_number_of_trades"}
_TOP_FIELDS = {"account_size", "n_simulations", "random_seed", "batch_size", "max_trades_per_stage",
               "continuous_max_trades", "show_progress", "profit_multiples", "stages", "intratrade", "economics"}


def with_overrides(config: SimulationConfig, **overrides: Any) -> SimulationConfig:
    """Return a copy of ``config`` with selected parameters replaced.

    Accepts strategy fields (``win_rate``, ``reward_risk_ratio``,
    ``risk_per_trade``, ``trades_per_day``, ``trading_days``,
    ``maximum_number_of_trades``), ``trailing_drawdown`` / ``drawdown_mode``
    and top-level fields such as ``n_simulations`` or ``random_seed``.
    """
    strategy_kw = {k: v for k, v in overrides.items() if k in _STRATEGY_FIELDS}
    top_kw = {k: v for k, v in overrides.items() if k in _TOP_FIELDS}
    dd_kw: dict[str, Any] = {}
    if "trailing_drawdown" in overrides:
        dd_kw["amount"] = overrides["trailing_drawdown"]
    if "drawdown_mode" in overrides:
        dd_kw["mode"] = overrides["drawdown_mode"]
    unknown = set(overrides) - _STRATEGY_FIELDS - _TOP_FIELDS - {"trailing_drawdown", "drawdown_mode"}
    _require(not unknown, f"unknown override(s): {sorted(unknown)}")
    if strategy_kw:
        top_kw["strategy"] = replace(config.strategy, **strategy_kw)
    if dd_kw:
        top_kw["drawdown"] = replace(config.drawdown, **dd_kw)
    return replace(config, **top_kw)


def example_config(n_simulations: int = 100_000, random_seed: Optional[int] = 42) -> SimulationConfig:
    """The 50K example: $2,000 trailing DD, 75% win rate, 1:0.60, $250 risk."""
    return SimulationConfig(
        account_size=50_000,
        drawdown=DrawdownConfig(amount=2_000, mode="trailing_eot"),
        strategy=StrategyConfig(win_rate=0.75, reward_risk_ratio=0.60, risk_per_trade=250,
                                trades_per_day=1.5, trading_days=20, maximum_number_of_trades=30),
        stages=(
            StageConfig(name="Step 1", profit_target=3_000),
            StageConfig(name="Step 2", profit_target=2_000),
            StageConfig(name="First Payout", profit_target=500),
        ),
        profit_multiples=(1.02, 1.05, 1.10, 1.20, 1.50, 2.00),
        n_simulations=n_simulations,
        random_seed=random_seed,
    )
