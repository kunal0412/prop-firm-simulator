"""Parameter sweeps, scenario comparison and simple optimisers.

Every sweep cell is a full (smaller) simulation of the journey plus a
horizon-length run of the plain account, summarised as a :class:`CellResult`.
All cells of a sweep share the same seed (common random numbers), which makes
differences between neighbouring cells much less noisy than their absolute
levels.

Sweepable parameters: ``win_rate``, ``reward_risk_ratio``, ``risk_per_trade``,
``trailing_drawdown``, ``trades_per_day``, ``trading_days``,
``maximum_number_of_trades``, ``account_size`` and the convenience parameter
``trades_per_month`` (sets the horizon to exactly that many trades).
"""
from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from prop_monte_carlo.analytics import continuous_statistics, journey_economics, journey_statistics
from prop_monte_carlo.config import SimulationConfig, with_overrides
from prop_monte_carlo.models import JourneyResult
from prop_monte_carlo.simulator import MonteCarloEngine, ProgressPrinter

NAN = float("nan")
#: Parameters that only move the reporting horizon: the simulated journey can be reused.
HORIZON_PARAMETERS = {"trades_per_month", "trading_days", "maximum_number_of_trades"}


@dataclass
class CellResult:
    """Metrics of one parameter combination."""

    params: dict[str, Any]
    expected_r: float
    expected_pnl_per_trade: float
    p_pass_stage1: float            # first stage, no time limit
    p_pass_stage1_within: float     # first stage inside its horizon
    p_complete: float               # all stages, no time limit
    p_complete_within: float        # every stage inside its own horizon
    p_fail: float                   # journey ends in a drawdown breach
    p_breach_horizon: float         # plain account breaches inside the horizon
    expected_final_profit: float    # plain account, mean P&L after the horizon (drawdown stop included)
    median_trades_stage1: float
    median_trades_journey: float
    days_per_attempt: float
    accounts_per_payout: float
    net_per_attempt: float
    net_per_day: float              # survival-adjusted return: expected net per trading day of attempts

    def as_row(self) -> dict[str, Any]:
        row = dict(self.params)
        row.update({k: v for k, v in asdict(self).items() if k != "params"})
        return row


METRICS = tuple(f.name for f in fields(CellResult) if f.name != "params")


def apply_parameters(config: SimulationConfig, **params: Any) -> SimulationConfig:
    """Return ``config`` with sweep parameters applied (understands ``trades_per_month``)."""
    params = dict(params)
    if "trades_per_month" in params:
        trades = int(params.pop("trades_per_month"))
        tpd = params.get("trades_per_day", config.strategy.trades_per_day)
        params["maximum_number_of_trades"] = trades
        params["trading_days"] = int(math.ceil(trades / tpd - 1e-9))
    return with_overrides(config, **params)


def _summarise(config: SimulationConfig, engine: MonteCarloEngine, journey: Optional[JourneyResult],
               params: Mapping[str, Any], n: int, exact: bool) -> CellResult:
    strategy = config.strategy
    horizon = strategy.horizon_trades
    account = engine.run_continuous(multiples=(), horizon_trades=horizon, max_trades=horizon, n_simulations=n)
    acc = continuous_statistics(account, config)
    if journey is not None and config.stages:
        js = journey_statistics(journey, config, include_exact=exact)
        eco = journey_economics(js, config)
        first = js.stages[0]
        stage_part = dict(
            p_pass_stage1=first.p_pass, p_pass_stage1_within=first.p_pass_within, p_complete=js.p_complete,
            p_complete_within=js.p_complete_stage_horizons, p_fail=js.p_fail,
            median_trades_stage1=first.trades_to_pass.median, median_trades_journey=js.total_trades.median,
            days_per_attempt=js.days_per_attempt, accounts_per_payout=js.accounts_per_payout,
            net_per_attempt=eco.net_per_attempt, net_per_day=eco.net_per_day)
    else:
        stage_part = {name: NAN for name in (
            "p_pass_stage1", "p_pass_stage1_within", "p_complete", "p_complete_within", "p_fail",
            "median_trades_stage1", "median_trades_journey", "days_per_attempt", "accounts_per_payout",
            "net_per_attempt", "net_per_day")}
    return CellResult(params=dict(params), expected_r=strategy.expected_r,
                      expected_pnl_per_trade=strategy.expected_pnl_per_trade,
                      p_breach_horizon=acc.p_breach_within, expected_final_profit=acc.summary.final_pnl.mean,
                      **stage_part)


def evaluate(config: SimulationConfig, n_simulations: Optional[int] = None, params: Optional[Mapping[str, Any]] = None,
             engine_factory: Optional[Callable[[SimulationConfig], MonteCarloEngine]] = None) -> CellResult:
    """Simulate one configuration and return its :class:`CellResult`.

    ``engine_factory`` lets a sweep use a custom trade model / sizer:
    ``lambda cfg: MonteCarloEngine(cfg, generator=...)``.
    """
    n = int(n_simulations or config.n_simulations)
    cfg = with_overrides(config, n_simulations=n, show_progress=False)
    engine = engine_factory(cfg) if engine_factory else MonteCarloEngine(cfg)
    journey = engine.run_stages() if cfg.stages else None
    return _summarise(cfg, engine, journey, params or {}, n, exact=False)


@dataclass
class SweepResult:
    """A 2-D grid of :class:`CellResult` (rows = ``y_values``, columns = ``x_values``)."""

    x_name: str
    x_values: tuple
    y_name: str
    y_values: tuple
    cells: list[list[CellResult]]
    n_simulations: int

    def grid(self, metric: str) -> np.ndarray:
        """Matrix of one metric, shape ``(len(y_values), len(x_values))``."""
        if metric not in METRICS:
            raise KeyError(f"unknown metric {metric!r}; choose from {METRICS}")
        return np.array([[getattr(c, metric) for c in row] for row in self.cells], dtype=float)

    def rows(self) -> list[dict[str, Any]]:
        return [cell.as_row() for row in self.cells for cell in row]

    def best(self, metric: str) -> CellResult:
        """Cell with the highest value of ``metric`` (NaNs ignored)."""
        flat = [c for row in self.cells for c in row if not math.isnan(getattr(c, metric))]
        return max(flat, key=lambda c: getattr(c, metric))

    def to_csv(self, path: str | Path) -> None:
        write_rows_csv(self.rows(), path)


def write_rows_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    """Write a list of dict rows to a CSV file."""
    if not rows:
        return
    names: list[str] = []
    for row in rows:
        names += [k for k in row if k not in names]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def sweep_2d(config: SimulationConfig, x_name: str, x_values: Sequence, y_name: str, y_values: Sequence,
             n_simulations: int = 20_000, show_progress: bool = True,
             engine_factory: Optional[Callable[[SimulationConfig], MonteCarloEngine]] = None) -> SweepResult:
    """Evaluate every combination of two parameters."""
    cache: dict[tuple, tuple[MonteCarloEngine, Optional[JourneyResult]]] = {}
    progress = ProgressPrinter(f"Sweep {y_name} x {x_name}", len(x_values) * len(y_values), show_progress, unit="cells")
    cells: list[list[CellResult]] = []
    done = 0
    for y in y_values:
        row = []
        for x in x_values:
            params = {x_name: x, y_name: y}
            cfg = with_overrides(apply_parameters(config, **params), n_simulations=int(n_simulations),
                                 show_progress=False)
            key = tuple(sorted((k, v) for k, v in params.items() if k not in HORIZON_PARAMETERS))
            if key not in cache:   # the journey does not depend on horizon-only parameters
                engine = engine_factory(cfg) if engine_factory else MonteCarloEngine(cfg)
                cache[key] = (engine, engine.run_stages() if cfg.stages else None)
            journey = cache[key][1]
            engine = engine_factory(cfg) if engine_factory else MonteCarloEngine(cfg)
            row.append(_summarise(cfg, engine, journey, params, int(n_simulations), exact=False))
            done += 1
            progress.update(done)
        cells.append(row)
    progress.close()
    return SweepResult(x_name, tuple(x_values), y_name, tuple(y_values), cells, int(n_simulations))


def sweep_1d(config: SimulationConfig, name: str, values: Sequence, n_simulations: int = 20_000,
             engine_factory: Optional[Callable[[SimulationConfig], MonteCarloEngine]] = None) -> list[CellResult]:
    """Evaluate one parameter over a list of values."""
    return [evaluate(apply_parameters(config, **{name: v}), n_simulations, {name: v}, engine_factory)
            for v in values]


def compare_scenarios(config: SimulationConfig, scenarios: Mapping[str, Mapping[str, Any]],
                      n_simulations: int = 50_000) -> dict[str, CellResult]:
    """Evaluate named what-if scenarios, e.g. ``{"WR 70%": {"win_rate": 0.70}, ...}``."""
    return {label: evaluate(apply_parameters(config, **overrides), n_simulations, dict(overrides))
            for label, overrides in scenarios.items()}


@dataclass
class OptimisationResult:
    objective: str
    constraint: Optional[str]
    best: Optional[CellResult]       # None when no candidate satisfies the constraint
    candidates: list[CellResult]
    feasible: list[bool]


def optimize_parameter(config: SimulationConfig, name: str, values: Sequence, objective: str = "p_complete",
                       constraint_metric: Optional[str] = None, constraint_max: Optional[float] = None,
                       n_simulations: int = 20_000) -> OptimisationResult:
    """Pick the value of one parameter that maximises ``objective``.

    An optional constraint keeps only candidates with
    ``constraint_metric <= constraint_max`` (for example ``p_fail <= 0.10``).

    Examples
    --------
    Risk per trade that maximises the chance of the first payout inside the horizon::

        optimize_parameter(cfg, "risk_per_trade", [100, 150, 200, 250, 300, 400, 500],
                           objective="p_complete_within")

    Risk per trade with the best expected net per day while failing at most 10% of the time::

        optimize_parameter(cfg, "risk_per_trade", [...], objective="net_per_day",
                           constraint_metric="p_fail", constraint_max=0.10)
    """
    if objective not in METRICS:
        raise KeyError(f"unknown objective {objective!r}; choose from {METRICS}")
    candidates = sweep_1d(config, name, values, n_simulations)
    feasible = [True] * len(candidates)
    if constraint_metric is not None and constraint_max is not None:
        feasible = [getattr(c, constraint_metric) <= constraint_max for c in candidates]
    pool = [c for c, ok in zip(candidates, feasible) if ok and not math.isnan(getattr(c, objective))]
    best = max(pool, key=lambda c: getattr(c, objective)) if pool else None
    label = None if constraint_metric is None else f"{constraint_metric} <= {constraint_max}"
    return OptimisationResult(objective, label, best, candidates, feasible)
