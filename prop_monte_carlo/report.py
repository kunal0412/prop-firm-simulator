"""Plain-text reporting.  Pure formatting: takes statistics objects, returns strings."""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from prop_monte_carlo.analytics import (ContinuousStatistics, Distribution, JourneyEconomics, JourneyStatistics,
                                        RunSummary, StageStatistics, StrategyMetrics, StreakStatistics)
from prop_monte_carlo.config import SimulationConfig
from prop_monte_carlo.models import SamplePath

WIDTH = 78
RULE = "=" * WIDTH
THIN = "-" * WIDTH


def pct(value: Optional[float], digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def money(value: Optional[float], signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if math.isinf(value):
        return "inf"
    sign = "-" if value < 0 else ("+" if signed else "")
    return f"{sign}${abs(value):,.0f}"


def num(value: Optional[float], digits: int = 0) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    if math.isinf(value):
        return "inf"
    return f"{value:,.{digits}f}"


def _header(title: str) -> list[str]:
    return ["", title, THIN]


def _row(label: str, *cells: str, label_width: int = 34, cell_width: int = 20) -> str:
    return f"  {label:<{label_width}}" + "".join(f"{c:>{cell_width}}" for c in cells)


def format_strategy(metrics: StrategyMetrics, config: SimulationConfig) -> str:
    s = config.strategy
    lines = _header("STRATEGY")
    lines += [
        _row("Win Rate:", pct(metrics.win_rate, 1)),
        _row("Reward/Risk:", f"1:{metrics.reward_r:.2f}"),
        _row("Risk/Trade:", money(metrics.risk_per_trade)),
        _row("Win / Loss per trade:", f"{money(metrics.win_amount, True)} / {money(-metrics.loss_amount)}"),
        _row("Expected Value:", f"{metrics.expected_r:+.2f}R"),
        _row("Expected P&L/Trade:", money(metrics.expected_pnl_per_trade, True)),
        _row("Breakeven WR:", pct(metrics.breakeven_win_rate, 1)),
        _row("Horizon:", f"{s.trading_days:g} days x {s.trades_per_day:g}/day = {metrics.horizon_trades} trades"),
        _row("Expected P&L over horizon:", f"{money(metrics.expected_pnl_over_horizon, True)} (ignores drawdown)"),
    ]
    return "\n".join(lines)


def _spread(d: Distribution, digits: int = 0) -> str:
    return (f"median {num(d.median, digits)}, mean {num(d.mean, 1)}, "
            f"5th-95th pct {num(d.p5, digits)}-{num(d.p95, digits)}")


def format_stage(stage: StageStatistics, first: bool) -> str:
    cond = "" if first else f"  [given the previous stage was passed; n = {stage.entered:,}]"
    lines = _header(f"{stage.name.upper()}{cond}")
    limit = f"Within {num(stage.horizon_days)} days ({stage.horizon_trades} trades)"
    lines += [
        _row("Target:", money(stage.profit_target, True), cell_width=28),
        _row("Account / drawdown / risk:", f"{money(stage.start_balance)} / {money(stage.drawdown_amount)}"
             f" / {money(stage.risk_per_trade)}", cell_width=30),
        _row("", "No time limit", limit, cell_width=28),
        _row("Probability of Passing:", pct(stage.p_pass), pct(stage.p_pass_within), cell_width=28),
        _row("Probability of Failing:", pct(stage.p_fail), pct(stage.p_fail_within), cell_width=28),
        _row("Unresolved / still open:", pct(stage.p_unresolved), pct(stage.p_open_within), cell_width=28),
    ]
    if stage.exact_p_pass is not None:
        lines.append(_row("Exact pass probability (check):", pct(stage.exact_p_pass),
                          pct(stage.exact_p_pass_within), cell_width=28))
    lo, hi = stage.p_pass_ci
    lines += [
        _row("95% CI for passing:", f"{pct(lo)} to {pct(hi)}", cell_width=28),
        _row("Median Trades:", num(stage.trades_to_pass.median), cell_width=28),
        _row("Median Days:", num(stage.days_to_pass.median), cell_width=28),
        f"  Trades to pass: {_spread(stage.trades_to_pass)}",
        f"  Days to pass:   {_spread(stage.days_to_pass)}",
    ]
    return "\n".join(lines)


def format_journey(stats: JourneyStatistics) -> str:
    lines = _header("OVERALL")
    lo, hi = stats.p_complete_ci
    lines += [
        "  Probability of completing all stages:",
        _row("  no time limit", pct(stats.p_complete), f"   (95% CI {pct(lo)} to {pct(hi)})", cell_width=14),
        _row("  every stage inside its horizon", pct(stats.p_complete_stage_horizons), cell_width=14),
        _row("  whole journey inside one horizon", pct(stats.p_complete_total_horizon), cell_width=14),
        _row("Probability of failing somewhere:", pct(stats.p_fail), cell_width=14),
    ]
    for stage, p in zip(stats.stages, stats.p_fail_at_stage):
        lines.append(_row(f"  breached during {stage.name}", pct(p), cell_width=14))
    lines += [
        _row("Unresolved at the trade cap:", pct(stats.p_unresolved), cell_width=14),
        f"  Trades per completed journey: {_spread(stats.total_trades)}",
        f"  Days per completed journey:   {_spread(stats.total_days)}",
        _row("Accounts needed per payout:", num(stats.accounts_per_payout, 2), cell_width=14),
    ]
    return "\n".join(lines)


def format_continuous(stats: ContinuousStatistics, account_size: float) -> str:
    lines = _header("CONTINUOUS ACCOUNT  (one account, no stages)")
    head = f"  {'Probability of reaching':<28}{'before DD':>12}{'within ' + str(stats.horizon_trades) + ' trades':>18}" \
           f"{'median trades':>15}{'median days':>13}"
    lines.append(head)
    for m in stats.multiples:
        gain = m.multiple - 1.0
        label = f"{gain:+.0%} ({money(m.target_equity)}):"
        lines.append(f"  {label:<28}{pct(m.p_reach):>12}{pct(m.p_reach_within):>18}"
                     f"{num(m.trades.median):>15}{num(m.days.median):>13}")
    lines += [
        _row(f"DD breach within {stats.horizon_trades} trades:", pct(stats.p_breach_within), cell_width=14),
        _row("DD breach before the top multiple:", pct(stats.p_breach), cell_width=14),
        _row("Still running at the trade cap:", pct(stats.p_unresolved), cell_width=14),
        "  'before DD' = touched before any breach, with no time limit.",
    ]
    return "\n".join(lines)


def format_run_summary(summary: RunSummary, title: Optional[str] = None,
                       success_word: str = "success") -> str:
    lines = _header(title or f"RUN STATISTICS - {summary.label}")
    e, p, d = summary.final_equity, summary.peak_equity, summary.max_drawdown
    lines += [
        _row("Total simulations:", f"{summary.total:,}"),
        _row(f"Successful ({success_word}):", f"{summary.successful:,}"),
        _row("Failed (DD breach):", f"{summary.failed:,}"),
        _row("Probability of success:", pct(summary.p_success)),
        _row("Probability of failure:", pct(summary.p_failure)),
        _row("Probability of trailing DD breach:", pct(summary.p_dd_breach)),
        _row("Probability of reaching target:", pct(summary.p_target)),
        _row("Never reached target in horizon:", pct(summary.p_never_target_in_horizon)),
        _row("Expected final equity:", money(e.mean)),
        _row("Median final equity:", money(e.median)),
        _row("25th / 75th pct final equity:", f"{money(e.p25)} / {money(e.p75)}"),
        _row("5th / 95th pct final equity:", f"{money(e.p5)} / {money(e.p95)}"),
        _row("Expected final P&L:", money(summary.final_pnl.mean, True)),
        _row("Median / average peak equity:", f"{money(p.median)} / {money(p.mean)}"),
        _row("95th pct peak equity:", money(p.p95)),
        _row("Average / median max drawdown:", f"{money(d.mean)} / {money(d.median)}"),
        _row("95th pct max drawdown:", money(d.p95)),
        _row("Maximum observed drawdown:", money(d.maximum)),
        _row("Median / average trades to target:",
             f"{num(summary.trades_to_target.median)} / {num(summary.trades_to_target.mean, 1)}"),
        _row("Median / average days to target:",
             f"{num(summary.days_to_target.median)} / {num(summary.days_to_target.mean, 1)}"),
    ]
    return "\n".join(lines)


def format_streaks(streaks: Sequence[StreakStatistics]) -> str:
    lines = _header("LOSING STREAKS  (the strategy alone, before any account rule)")
    if not streaks:
        return "\n".join(lines + ["  n/a"])
    keys = sorted(streaks[0].probabilities)
    lines.append(f"  {'Trades':>7}{'avg longest':>13}{'longest seen':>14}"
                 + "".join(f"{'P(' + str(k) + '+ in a row)':>18}" for k in keys))
    for s in streaks:
        lines.append(f"  {s.horizon_trades:>7}{num(s.mean_longest, 2):>13}{s.longest_observed:>14}"
                     + "".join(f"{pct(s.probabilities[k]):>18}" for k in keys))
        if s.analytic:
            lines.append(f"  {'':>7}{'exact:':>27}" + "".join(f"{pct(s.analytic[k]):>18}" for k in keys))
    return "\n".join(lines)


def format_expectancy_vs_path_risk(metrics: StrategyMetrics, journey: Optional[JourneyStatistics],
                                   continuous: Optional[ContinuousStatistics]) -> str:
    lines = _header("EXPECTED VALUE  vs  PROBABILITY OF SUCCESS UNDER PATH-DEPENDENT RISK")
    lines.append(f"  Expected value says: {metrics.expected_r:+.2f}R = {money(metrics.expected_pnl_per_trade, True)} per trade, "
                 f"{money(metrics.expected_pnl_over_horizon, True)} over {metrics.horizon_trades} trades.")
    if continuous is not None:
        lines.append(f"  The account actually averages {money(continuous.summary.final_pnl.mean, True)} after "
                     f"{continuous.horizon_trades} trades, because {pct(continuous.p_breach_within)} of accounts are "
                     "stopped out by the trailing drawdown first.")
        lines.append(f"  Left running, {pct(continuous.p_breach)} of accounts eventually breach before the top "
                     "multiple even though every trade has the same edge.")
    if journey is not None and journey.stages:
        first = journey.stages[0]
        sign = "positive" if metrics.expected_r > 0 else "non-positive"
        lines.append(f"  {first.name}: expectancy is {sign}, yet {pct(first.p_fail)} of attempts breach before the target "
                     f"and only {pct(first.p_pass_within)} pass inside the {first.horizon_trades}-trade horizon.")
        lines.append(f"  Whole journey: {pct(journey.p_fail)} of traders fail somewhere; {pct(journey.p_complete)} "
                     "complete it with no time limit.")
    lines.append("  Expectancy is an average over all sequences; passing depends on the order of wins and")
    lines.append("  losses relative to a threshold that ratchets up behind every new equity high.")
    return "\n".join(lines)


def format_economics(eco: JourneyEconomics, label: str = "no time limit") -> str:
    lines = _header(f"ECONOMICS  ({label}; set challenge_fee / payout_amount / profit_split to your firm's numbers)")
    lines += [
        _row("Payout value on completion:", money(eco.payout_value)),
        _row("Challenge fee per attempt:", money(eco.challenge_fee)),
        _row("Completion probability:", pct(eco.p_complete)),
        _row("Accounts needed per payout:", num(eco.accounts_per_payout, 2)),
        _row("Fees spent per payout:", money(eco.cost_per_payout)),
        _row("Expected net per attempt:", money(eco.net_per_attempt, True)),
        _row("Average days per attempt:", num(eco.days_per_attempt, 1)),
        _row("Expected net per trading day:", money(eco.net_per_day, True)),
    ]
    return "\n".join(lines)


def format_sample_path(path: SamplePath, max_rows: Optional[int] = 24) -> str:
    """Trade-by-trade table of one sample path (head and tail if longer than ``max_rows``)."""
    lines = ["", f"{path.label.upper()} - {path.description}"]
    lines.append(f"  {'trade':>5}{'equity':>11}{'peak':>11}{'threshold':>11}{'drawdown':>10}{'result':>9}{'cum R':>8}")
    rows = path.rows()
    show = list(range(len(rows)))
    if max_rows is not None and len(rows) > max_rows:
        head = max_rows * 2 // 3
        show = list(range(head)) + [-1] + list(range(len(rows) - (max_rows - head), len(rows)))
    for i in show:
        if i == -1:
            lines.append(f"  {'...':>5}")
            continue
        t, eq, pk, th, dd, res, cum = rows[i]
        result = "" if t == 0 else f"{res:+,.0f}"
        lines.append(f"  {t:>5}{eq:>11,.0f}{pk:>11,.0f}{th:>11,.0f}{dd:>10,.0f}{result:>9}{cum:>+8.2f}")
    return "\n".join(lines)


def format_grid(title: str, row_label: str, row_values: Sequence, col_label: str, col_values: Sequence,
                grid: np.ndarray, cell: str = "pct") -> str:
    """Text rendering of a 2-D sweep (rows x columns)."""
    fmt = (lambda v: pct(v, 1)) if cell == "pct" else (lambda v: money(v, True)) if cell == "money" else (lambda v: num(v, 0))
    lines = ["", title, f"  rows: {row_label}   columns: {col_label}"]
    lines.append(f"  {'':>10}" + "".join(f"{str(c):>10}" for c in col_values))
    for r, values in zip(row_values, np.asarray(grid)):
        lines.append(f"  {str(r):>10}" + "".join(f"{fmt(float(v)):>10}" for v in values))
    return "\n".join(lines)


def build_report(config: SimulationConfig, metrics: StrategyMetrics, journey: Optional[JourneyStatistics],
                 continuous: Optional[ContinuousStatistics], streaks: Sequence[StreakStatistics] = (),
                 economics: Sequence[tuple[str, JourneyEconomics]] = (), trade_model: str = "",
                 drawdown_rule: str = "", elapsed_seconds: Optional[float] = None) -> str:
    """Assemble the full text report."""
    lines = [RULE, " PROP-FIRM MONTE CARLO REPORT", RULE]
    lines.append(f"  Simulations: {config.n_simulations:,}    Seed: {config.random_seed}"
                 + (f"    Run time: {elapsed_seconds:.1f}s" if elapsed_seconds is not None else ""))
    lines.append(f"  Account: {money(config.account_size)}    Drawdown rule: {drawdown_rule}")
    if trade_model:
        lines.append(f"  Trade model: {trade_model}")
    notes = config.warnings()
    if notes:
        lines += _header("NOTES ON THE INPUTS")
        lines += [f"  ! {note}" for note in notes]
    parts = ["\n".join(lines), format_strategy(metrics, config)]
    if journey is not None and journey.stages:
        parts += [format_stage(stage, first=(i == 0)) for i, stage in enumerate(journey.stages)]
        parts.append(format_journey(journey))
    if continuous is not None:
        parts.append(format_continuous(continuous, config.account_size))
        parts.append(format_run_summary(
            continuous.summary, f"ACCOUNT AFTER {continuous.horizon_trades} TRADES  (target = first multiple)",
            success_word="no breach"))
    if journey is not None and journey.stages:
        parts.append(format_run_summary(journey.stages[0].summary,
                                        f"RUN STATISTICS - {journey.stages[0].name} played to a result",
                                        success_word="target hit"))
    if streaks:
        parts.append(format_streaks(streaks))
    parts.append(format_expectancy_vs_path_risk(metrics, journey, continuous))
    for label, eco in economics:
        parts.append(format_economics(eco, label))
    return "\n".join(parts) + "\n"
