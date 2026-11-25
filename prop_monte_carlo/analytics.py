"""Statistics computed from simulation results (no simulation, no printing, no plotting).

Two families of probabilities are reported everywhere and must not be mixed up:

* **no time limit** - the path is followed until it either reaches the target
  or breaches the drawdown (up to the engine's trade cap);
* **within horizon** - the same event must also happen inside the planning
  horizon (``trades_per_day x trading_days`` trades).

Because the simulator records the trade on which every event happens, both are
read from the same simulated paths.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from prop_monte_carlo.config import SimulationConfig
from prop_monte_carlo.exact import ExactStageResult, exact_for_stage
from prop_monte_carlo.models import ContinuousResult, JourneyResult, Outcome
from prop_monte_carlo.stages import ResolvedStage, resolve_stages, trading_days_for

NAN = float("nan")


# --------------------------------------------------------------------------- building blocks
@dataclass
class Distribution:
    """Five-number-style summary of a sample."""

    n: int = 0
    mean: float = NAN
    median: float = NAN
    p5: float = NAN
    p25: float = NAN
    p75: float = NAN
    p95: float = NAN
    minimum: float = NAN
    maximum: float = NAN


def describe(values: np.ndarray) -> Distribution:
    """Summarise a 1-D sample (returns NaNs for an empty sample)."""
    x = np.asarray(values)
    x = x[np.isfinite(x)] if x.dtype.kind == "f" else x
    if x.size == 0:
        return Distribution()
    p5, p25, p50, p75, p95 = np.percentile(x, [5, 25, 50, 75, 95])
    return Distribution(n=int(x.size), mean=float(x.mean(dtype=np.float64)), median=float(p50), p5=float(p5),
                        p25=float(p25), p75=float(p75), p95=float(p95), minimum=float(x.min()),
                        maximum=float(x.max()))


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (NAN, NAN)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else NAN


@dataclass
class StrategyMetrics:
    win_rate: float
    reward_r: float
    risk_per_trade: float
    win_amount: float
    loss_amount: float
    expected_r: float
    expected_pnl_per_trade: float
    breakeven_win_rate: float
    horizon_trades: int
    horizon_days: float
    expected_pnl_over_horizon: float


def strategy_metrics(config: SimulationConfig) -> StrategyMetrics:
    """Closed-form expectancy figures of the strategy (no path dependence)."""
    s = config.strategy
    return StrategyMetrics(
        win_rate=s.win_rate, reward_r=s.reward_risk_ratio, risk_per_trade=s.risk_per_trade,
        win_amount=s.win_amount, loss_amount=s.loss_amount, expected_r=s.expected_r,
        expected_pnl_per_trade=s.expected_pnl_per_trade, breakeven_win_rate=s.breakeven_win_rate,
        horizon_trades=s.horizon_trades, horizon_days=float(s.trading_days),
        expected_pnl_over_horizon=s.expected_pnl_over_horizon)


@dataclass
class RunSummary:
    """The standard statistics block for one simulated run (a stage or an account)."""

    label: str
    total: int
    successful: int
    failed: int
    p_success: float
    p_failure: float
    p_dd_breach: float
    p_target: float
    p_never_target_in_horizon: float
    final_equity: Distribution
    final_pnl: Distribution
    peak_equity: Distribution
    max_drawdown: Distribution
    trades_to_target: Distribution
    days_to_target: Distribution


# --------------------------------------------------------------------------- mode A
@dataclass
class StageStatistics:
    name: str
    profit_target: float
    start_balance: float
    drawdown_amount: float
    risk_per_trade: float
    horizon_trades: int
    horizon_days: float
    entered: int
    passed: int
    failed: int
    unresolved: int
    p_enter: float                 # share of all simulations that reached this stage
    p_pass: float                  # conditional on entering, no time limit
    p_fail: float
    p_unresolved: float
    p_pass_ci: tuple[float, float]
    p_pass_within: float           # conditional on entering, target hit inside the stage horizon
    p_fail_within: float
    p_open_within: float           # neither passed nor failed when the horizon ends
    trades_to_pass: Distribution
    days_to_pass: Distribution
    trades_to_fail: Distribution
    summary: RunSummary
    exact_p_pass: Optional[float] = None
    exact_p_pass_within: Optional[float] = None


@dataclass
class JourneyStatistics:
    n_simulations: int
    stages: list[StageStatistics]
    p_complete: float                      # all stages passed, no time limit
    p_complete_ci: tuple[float, float]
    p_complete_stage_horizons: float       # every stage passed inside its own horizon
    p_complete_total_horizon: float        # whole journey inside one horizon
    p_fail: float                          # breached somewhere along the journey
    p_unresolved: float
    p_fail_at_stage: list[float]           # unconditional share failing at each stage
    total_trades: Distribution             # among completed journeys
    total_days: Distribution
    trades_per_attempt: float              # mean over all attempts (pass or fail)
    days_per_attempt: float
    accounts_per_payout: float             # 1 / p_complete


def _stage_days(trades: np.ndarray, stage: ResolvedStage, trades_per_day: float, passed: bool) -> np.ndarray:
    days = trading_days_for(trades, trades_per_day)
    return np.maximum(days, stage.min_trading_days) if passed else days


def journey_statistics(result: JourneyResult, config: SimulationConfig, include_exact: bool = True) -> JourneyStatistics:
    """Stage-by-stage and whole-journey statistics for a Mode A run.

    ``include_exact`` attaches the exact lattice solution to each stage.  It is
    only valid for the default trade model (independent win/loss trades of
    fixed size); pass ``False`` when a custom generator or sizer was used.
    """
    stages = resolve_stages(config)
    n = result.n_simulations
    tpd = config.strategy.trades_per_day
    all_within = np.ones(n, dtype=bool)
    total_days_all = np.zeros(n)
    stats: list[StageStatistics] = []
    for k, stage in enumerate(stages):
        entered, passed, failed = result.entered(k), result.passed(k), result.failed(k)
        n_ent, n_pass, n_fail = int(entered.sum()), int(passed.sum()), int(failed.sum())
        trades = result.trades[k]
        h = stage.horizon_trades
        pass_in = passed & (trades <= h)
        fail_in = failed & (trades <= h)
        all_within &= pass_in
        t_pass, t_fail = trades[passed], trades[failed]
        d_pass = _stage_days(t_pass, stage, tpd, passed=True)
        total_days_all += np.where(entered, np.where(passed, _stage_days(trades, stage, tpd, True),
                                                     trading_days_for(trades, tpd)), 0.0)
        final = result.final_equity[k][entered]
        start = result.start_equity[k][entered]
        summary = RunSummary(
            label=stage.name, total=n_ent, successful=n_pass, failed=n_fail,
            p_success=_ratio(n_pass, n_ent), p_failure=_ratio(n_fail, n_ent), p_dd_breach=_ratio(n_fail, n_ent),
            p_target=_ratio(n_pass, n_ent), p_never_target_in_horizon=1.0 - _ratio(pass_in.sum(), n_ent),
            final_equity=describe(final), final_pnl=describe(final - start),
            peak_equity=describe(result.peak_equity[k][entered]),
            max_drawdown=describe(result.max_drawdown[k][entered]),
            trades_to_target=describe(t_pass), days_to_target=describe(d_pass))
        exact: Optional[ExactStageResult] = None
        if include_exact and stage.transition == "reset":
            exact = exact_for_stage(config, k)
        stats.append(StageStatistics(
            name=stage.name, profit_target=stage.profit_target, start_balance=stage.start_balance,
            drawdown_amount=stage.drawdown.amount, risk_per_trade=stage.risk_per_trade, horizon_trades=h,
            horizon_days=float(trading_days_for(h, tpd)), entered=n_ent, passed=n_pass, failed=n_fail,
            unresolved=n_ent - n_pass - n_fail, p_enter=_ratio(n_ent, n), p_pass=_ratio(n_pass, n_ent),
            p_fail=_ratio(n_fail, n_ent), p_unresolved=_ratio(n_ent - n_pass - n_fail, n_ent),
            p_pass_ci=wilson_interval(n_pass, n_ent), p_pass_within=_ratio(pass_in.sum(), n_ent),
            p_fail_within=_ratio(fail_in.sum(), n_ent),
            p_open_within=1.0 - _ratio(pass_in.sum() + fail_in.sum(), n_ent),
            trades_to_pass=describe(t_pass), days_to_pass=describe(d_pass), trades_to_fail=describe(t_fail),
            summary=summary,
            exact_p_pass=None if exact is None else exact.p_pass,
            exact_p_pass_within=None if exact is None else exact.pass_within(h)))

    completed = result.completed()
    n_done = int(completed.sum())
    total_trades_all = result.trades.sum(axis=0, dtype=np.int64)
    any_fail = (result.outcome == Outcome.BREACH).any(axis=0) if stages else np.zeros(n, dtype=bool)
    within_total = completed & (total_trades_all <= config.strategy.horizon_trades)
    p_complete = _ratio(n_done, n) if stages else NAN
    return JourneyStatistics(
        n_simulations=n, stages=stats, p_complete=p_complete, p_complete_ci=wilson_interval(n_done, n),
        p_complete_stage_horizons=_ratio((all_within & completed).sum(), n) if stages else NAN,
        p_complete_total_horizon=_ratio(within_total.sum(), n) if stages else NAN,
        p_fail=_ratio(any_fail.sum(), n), p_unresolved=_ratio(n - n_done - any_fail.sum(), n) if stages else NAN,
        p_fail_at_stage=[_ratio(result.failed(k).sum(), n) for k in range(len(stages))],
        total_trades=describe(total_trades_all[completed]), total_days=describe(total_days_all[completed]),
        trades_per_attempt=float(total_trades_all.mean()) if n else NAN,
        days_per_attempt=float(total_days_all.mean()) if n else NAN,
        accounts_per_payout=(1.0 / p_complete) if stages and p_complete > 0 else float("inf"))


# --------------------------------------------------------------------------- mode B
@dataclass
class MultipleStatistics:
    multiple: float
    target_equity: float
    p_reach: float              # before any breach, no time limit (up to the trade cap)
    p_reach_ci: tuple[float, float]
    p_reach_within: float       # ... and inside the reporting horizon
    trades: Distribution
    days: Distribution


@dataclass
class ContinuousStatistics:
    n_simulations: int
    horizon_trades: int
    max_trades: int
    multiples: list[MultipleStatistics]
    p_breach_within: float
    p_breach: float             # within the trade cap
    p_unresolved: float         # still running at the cap without reaching the top multiple
    lifetime_trades: Distribution
    summary: RunSummary         # the account after ``horizon_trades`` trades


def continuous_statistics(result: ContinuousResult, config: SimulationConfig) -> ContinuousStatistics:
    """Statistics for a Mode B run: multiples reached and the account at the horizon."""
    n = result.n_simulations
    tpd = config.strategy.trades_per_day
    h = result.horizon_trades
    multiples = []
    for i, m in enumerate(result.multiples):
        reached = result.reached(i)
        hits = result.first_hit[i][reached]
        multiples.append(MultipleStatistics(
            multiple=m, target_equity=m * result.account_size, p_reach=_ratio(reached.sum(), n),
            p_reach_ci=wilson_interval(int(reached.sum()), n),
            p_reach_within=_ratio(result.reached(i, h).sum(), n),
            trades=describe(hits), days=describe(trading_days_for(hits, tpd))))
    breach_h = result.breached_within(h)
    survived = int(n - breach_h.sum())
    first_target = result.reached(0, h) if result.multiples else np.zeros(n, dtype=bool)
    first_hits = result.first_hit[0][first_target] if result.multiples else np.empty(0)
    summary = RunSummary(
        label=f"Continuous account after {h} trades", total=n, successful=survived, failed=int(breach_h.sum()),
        p_success=_ratio(survived, n), p_failure=_ratio(breach_h.sum(), n), p_dd_breach=_ratio(breach_h.sum(), n),
        p_target=_ratio(first_target.sum(), n), p_never_target_in_horizon=1.0 - _ratio(first_target.sum(), n),
        final_equity=describe(result.horizon_equity),
        final_pnl=describe(result.horizon_equity.astype(np.float64) - result.account_size),
        peak_equity=describe(result.horizon_peak), max_drawdown=describe(result.horizon_max_drawdown),
        trades_to_target=describe(first_hits), days_to_target=describe(trading_days_for(first_hits, tpd)))
    return ContinuousStatistics(
        n_simulations=n, horizon_trades=h, max_trades=result.max_trades, multiples=multiples,
        p_breach_within=_ratio(breach_h.sum(), n), p_breach=_ratio(result.breached_within().sum(), n),
        p_unresolved=_ratio((result.outcome == Outcome.UNRESOLVED).sum(), n),
        lifetime_trades=describe(result.lifetime_trades), summary=summary)


# --------------------------------------------------------------------------- losing streaks
@dataclass
class StreakStatistics:
    horizon_trades: int
    n_paths: int
    mean_longest: float
    median_longest: float
    longest_observed: int
    probabilities: dict[int, float] = field(default_factory=dict)   # P(streak >= k)
    analytic: dict[int, float] = field(default_factory=dict)        # exact value for i.i.d. trades


def analytic_streak_probability(p_loss: float, streak: int, n_trades: int) -> float:
    """P(at least one run of ``streak`` consecutive losses in ``n_trades`` i.i.d. trades)."""
    if streak <= 0:
        return 1.0
    if n_trades < streak:
        return 0.0
    state = np.zeros(streak)          # state[j] = P(no qualifying run yet, current losing run = j)
    state[0] = 1.0
    for _ in range(n_trades):
        new = np.zeros(streak)
        new[0] = (1.0 - p_loss) * state.sum()
        new[1:] = p_loss * state[:-1]
        state = new
    return float(1.0 - state.sum())


def streak_statistics(streaks: dict[int, np.ndarray], thresholds: Sequence[int] = (3, 5, 7, 10),
                      loss_probability: Optional[float] = None) -> list[StreakStatistics]:
    """Summarise the output of :meth:`MonteCarloEngine.losing_streaks`."""
    out = []
    for horizon in sorted(streaks):
        longest = streaks[horizon]
        stat = StreakStatistics(
            horizon_trades=horizon, n_paths=int(longest.size),
            mean_longest=float(longest.mean()) if longest.size else NAN,
            median_longest=float(np.median(longest)) if longest.size else NAN,
            longest_observed=int(longest.max()) if longest.size else 0)
        for k in thresholds:
            stat.probabilities[k] = float((longest >= k).mean()) if longest.size else NAN
            if loss_probability is not None:
                stat.analytic[k] = analytic_streak_probability(loss_probability, k, horizon)
        out.append(stat)
    return out


# --------------------------------------------------------------------------- economics
@dataclass
class JourneyEconomics:
    payout_value: float            # cash received on a completed journey (after the split)
    challenge_fee: float
    p_complete: float
    accounts_per_payout: float     # expected attempts needed for one payout
    cost_per_payout: float         # expected fees spent per payout
    net_per_attempt: float         # expected profit of one attempt
    days_per_attempt: float
    net_per_day: float             # long-run profit rate when attempts are repeated back to back


def journey_economics(stats: JourneyStatistics, config: SimulationConfig,
                      p_complete: Optional[float] = None) -> JourneyEconomics:
    """Translate a completion probability into expected money per attempt and per day.

    ``p_complete`` defaults to the no-time-limit completion probability; pass a
    horizon-limited value to cost the journey under a deadline.
    """
    eco = config.economics
    last_target = config.stages[-1].profit_target if config.stages else 0.0
    payout = (eco.payout_amount if eco.payout_amount is not None else last_target) * eco.profit_split
    p = stats.p_complete if p_complete is None else p_complete
    net = p * payout - eco.challenge_fee
    days = stats.days_per_attempt
    return JourneyEconomics(
        payout_value=payout, challenge_fee=eco.challenge_fee, p_complete=p,
        accounts_per_payout=(1.0 / p) if p > 0 else float("inf"),
        cost_per_payout=(eco.challenge_fee / p) if p > 0 else float("inf"),
        net_per_attempt=net, days_per_attempt=days, net_per_day=_ratio(net, days))
