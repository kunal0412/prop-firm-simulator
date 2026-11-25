"""Command-line entry point.

    python -m prop_monte_carlo.main                         # the 50K example, 100,000 simulations
    python -m prop_monte_carlo.main --config my_firm.json   # your own parameters
    python -m prop_monte_carlo.main --simulations 1000000 --seed 7 --no-sweeps
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

import numpy as np

from prop_monte_carlo import report as rpt
from prop_monte_carlo import visualization as viz
from prop_monte_carlo.analytics import (continuous_statistics, journey_economics, journey_statistics,
                                        streak_statistics, strategy_metrics)
from prop_monte_carlo.config import SimulationConfig, example_config, load_config, with_overrides
from prop_monte_carlo.paths import select_sample_paths
from prop_monte_carlo.sensitivity import (compare_scenarios, optimize_parameter, sweep_2d, write_rows_csv)
from prop_monte_carlo.simulator import MonteCarloEngine

DEFAULT_WIN_RATES = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
DEFAULT_RRS = (0.40, 0.50, 0.60, 0.75, 1.00, 1.25, 1.50)
DEFAULT_RISKS = (100, 150, 200, 250, 300, 400, 500)
DEFAULT_TRADES_PER_MONTH = (15, 20, 30, 40, 60, 80)


def economic_questions(config: SimulationConfig, n: int) -> str:
    """Answer the 'economic / prop-firm' questions with small sweeps around the base case."""
    s = config.strategy
    lines = ["", "ECONOMIC / PROP-FIRM QUESTIONS", "-" * rpt.WIDTH]
    if not config.stages:
        return "\n".join(lines + ["  (no stages configured)"])

    risk_values = [r for r in DEFAULT_RISKS]
    opt = optimize_parameter(config, "risk_per_trade", risk_values, "p_complete_within", n_simulations=n)
    lines.append(f"  1. Risk per trade that maximises P(finish all stages inside their horizons):")
    for c in opt.candidates:
        lines.append(f"       ${c.params['risk_per_trade']:>4,.0f}: complete {rpt.pct(c.p_complete_within, 1):>7} in horizon, "
                     f"{rpt.pct(c.p_complete, 1):>7} no limit, fail {rpt.pct(c.p_fail, 1):>7}")
    lines.append(f"     -> best: ${opt.best.params['risk_per_trade']:,.0f}" if opt.best else "     -> none")

    opt2 = optimize_parameter(config, "risk_per_trade", risk_values, "net_per_day", "p_fail", 0.10, n)
    ok = [c for c, f in zip(opt2.candidates, opt2.feasible) if f]
    lines.append("  2. Risk per trade with the best expected payout per day while P(fail) <= 10%:")
    if opt2.best:
        b = opt2.best
        lines.append(f"     -> ${b.params['risk_per_trade']:,.0f} (fail {rpt.pct(b.p_fail, 1)}, "
                     f"net/day {rpt.money(b.net_per_day, True)}); {len(ok)} of {len(risk_values)} candidates qualify")
    else:
        lines.append("     -> no tested risk level keeps the failure probability within 10%")

    base = max(1, min(n, 50_000))
    comp = compare_scenarios(config, {
        "base": {},
        "win rate 70%": {"win_rate": 0.70}, "win rate 75%": {"win_rate": 0.75},
        "R:R 1:0.60": {"reward_risk_ratio": 0.60}, "R:R 1:0.80": {"reward_risk_ratio": 0.80},
        "1 trade/day": {"trades_per_day": 1.0}, "2 trades/day": {"trades_per_day": 2.0},
    }, base)
    a, b = comp["win rate 70%"], comp["win rate 75%"]
    lines.append(f"  3. Win rate 70% -> 75%: P(complete) {rpt.pct(a.p_complete, 1)} -> {rpt.pct(b.p_complete, 1)} "
                 f"({(b.p_complete - a.p_complete) * 100:+.1f} pts); inside horizon "
                 f"{rpt.pct(a.p_complete_within, 1)} -> {rpt.pct(b.p_complete_within, 1)}")
    a, b = comp["R:R 1:0.60"], comp["R:R 1:0.80"]
    lines.append(f"  4. R:R 1:0.60 -> 1:0.80: P(complete) {rpt.pct(a.p_complete, 1)} -> {rpt.pct(b.p_complete, 1)} "
                 f"({(b.p_complete - a.p_complete) * 100:+.1f} pts); inside horizon "
                 f"{rpt.pct(a.p_complete_within, 1)} -> {rpt.pct(b.p_complete_within, 1)}")
    a, b = comp["1 trade/day"], comp["2 trades/day"]
    lines.append(f"  5. 1 vs 2 trades/day (same {s.trading_days:g} days): P(complete inside horizon) "
                 f"{rpt.pct(a.p_complete_within, 1)} vs {rpt.pct(b.p_complete_within, 1)}; "
                 f"P(fail) {rpt.pct(a.p_fail, 1)} vs {rpt.pct(b.p_fail, 1)}; "
                 f"days per attempt {a.days_per_attempt:.1f} vs {b.days_per_attempt:.1f}")
    c = comp["base"]
    lines.append(f"  6. Challenge accounts per successful payout (base case): {c.accounts_per_payout:.2f}")
    lines.append(f"  7. Expectancy is {c.expected_r:+.2f}R yet {rpt.pct(c.p_fail, 1)} of full journeys end in a "
                 f"drawdown breach and {rpt.pct(c.p_breach_horizon, 2)} of plain accounts breach inside the horizon.")

    grid = sweep_2d(config, "win_rate", (0.65, 0.70, 0.75, 0.80), "risk_per_trade", (150, 250, 400),
                    n_simulations=base, show_progress=False)
    cell = grid.best("net_per_day")
    lines.append("  8. Best survival-adjusted return (net per day) over win rate x risk grid: "
                 f"WR {cell.params['win_rate']:.0%}, risk ${cell.params['risk_per_trade']:,.0f} "
                 f"-> {rpt.money(cell.net_per_day, True)}/day, P(complete) {rpt.pct(cell.p_complete, 1)}")
    return "\n".join(lines)


def run_sweeps(config: SimulationConfig, out_dir: Path, n: int, plots: bool, quiet: bool) -> list[str]:
    """Run the four standard heatmap sweeps and the drawdown sweeps; return text blocks."""
    specs = [
        ("win_rate", DEFAULT_WIN_RATES, "reward_risk_ratio", DEFAULT_RRS, "p_complete", "heatmap_winrate_x_rr"),
        ("win_rate", DEFAULT_WIN_RATES, "risk_per_trade", DEFAULT_RISKS, "p_complete", "heatmap_risk_x_winrate"),
        ("reward_risk_ratio", DEFAULT_RRS, "risk_per_trade", DEFAULT_RISKS, "p_complete", "heatmap_risk_x_rr"),
        ("trades_per_month", DEFAULT_TRADES_PER_MONTH, "risk_per_trade", DEFAULT_RISKS, "p_complete_within",
         "heatmap_trades_x_risk"),
    ]
    blocks, all_rows = [], []
    for x_name, xs, y_name, ys, metric, stem in specs:
        sweep = sweep_2d(config, x_name, xs, y_name, ys, n_simulations=n, show_progress=not quiet)
        metrics = [metric] if metric == "p_complete_within" else [metric, "p_complete_within"]
        for m in metrics:
            blocks.append(rpt.format_grid(f"{viz._label(m)}  [{y_name} x {x_name}]", y_name, ys, x_name, xs,
                                          sweep.grid(m)))
        all_rows += [dict(sweep=stem, **row) for row in sweep.rows()]
        if plots:
            viz.save_figure(viz.plot_heatmap(sweep, metric), out_dir / f"{stem}_pass.png")
            if metric != "p_complete_within":
                viz.save_figure(viz.plot_heatmap(sweep, "p_complete_within"), out_dir / f"{stem}_pass_in_horizon.png")
            viz.save_figure(viz.plot_heatmap(sweep, "p_breach_horizon"), out_dir / f"{stem}_dd.png")
    drawdowns = (1_000, 1_500, 2_000, 2_500, 3_000, 4_000)
    sweep = sweep_2d(config, "trailing_drawdown", drawdowns, "risk_per_trade", DEFAULT_RISKS, n_simulations=n,
                     show_progress=not quiet)
    blocks.append(rpt.format_grid("P(complete all stages)  [risk_per_trade x trailing_drawdown]", "risk_per_trade",
                                  DEFAULT_RISKS, "trailing_drawdown", drawdowns, sweep.grid("p_complete")))
    all_rows += [dict(sweep="heatmap_drawdown_x_risk", **row) for row in sweep.rows()]
    if plots:
        viz.save_figure(viz.plot_heatmap(sweep, "p_complete"), out_dir / "heatmap_drawdown_x_risk_pass.png")
        viz.save_figure(viz.plot_heatmap(sweep, "p_fail"), out_dir / "heatmap_drawdown_x_risk_fail.png")
    write_rows_csv(all_rows, out_dir / "sensitivity_results.csv")
    return blocks


def run(config: SimulationConfig, out_dir: str | Path = "output", plots: bool = True, sweeps: bool = True,
        sweep_simulations: int = 20_000, show_paths: bool = True, quiet: bool = False,
        economics_section: bool = True) -> str:
    """Run the full study and write the report (and charts) into ``out_dir``. Returns the report text."""
    start = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if plots:
        matplotlib.use("Agg")
    cfg = with_overrides(config, show_progress=not quiet and config.show_progress)
    engine = MonteCarloEngine(cfg)
    metrics = strategy_metrics(cfg)

    journey = jstats = None
    if cfg.stages:
        journey = engine.run_stages()
        jstats = journey_statistics(journey, cfg, include_exact=engine.custom_sizer is None and
                                    type(engine.generator).__name__ == "BernoulliTradeGenerator")
    cont = engine.run_continuous()
    cstats = continuous_statistics(cont, cfg)

    horizon = cfg.strategy.horizon_trades
    loss_p = engine.generator.loss_probability()
    streak_horizons = sorted({horizon, 100, 250})
    streaks = streak_statistics(engine.losing_streaks(streak_horizons), (3, 5, 7, 10), loss_p)

    economics = []
    if jstats is not None:
        economics.append(("no time limit", journey_economics(jstats, cfg)))
        economics.append(("every stage inside its horizon",
                          journey_economics(jstats, cfg, p_complete=jstats.p_complete_stage_horizons)))

    text = rpt.build_report(cfg, metrics, jstats, cstats, streaks, economics, trade_model=engine.generator.describe(),
                            drawdown_rule=engine.account_rule.describe(),
                            elapsed_seconds=time.perf_counter() - start)

    sample_sections = []
    if cfg.stages:
        history = engine.trace_stage(0)
        stage_label = f"{cfg.stages[0].name} attempts"
    else:
        history = engine.trace_continuous(horizon)
        stage_label = "Account"
    paths = select_sample_paths(history)
    if show_paths:
        sample_sections = [rpt.format_sample_path(p) for p in paths]
        text += "\n" + "\n".join(["", f"SAMPLE PATHS ({stage_label}; threshold = peak - drawdown)", "-" * rpt.WIDTH]
                                  + sample_sections) + "\n"

    if economics_section:
        text += economic_questions(cfg, sweep_simulations) + "\n"
    if sweeps:
        text += "\nSENSITIVITY SWEEPS\n" + "-" * rpt.WIDTH + "\n"
        text += "\n".join(run_sweeps(cfg, out, sweep_simulations, plots, quiet)) + "\n"

    if plots:
        viz.save_figure(viz.plot_final_pnl(cont), out / "01_final_pnl.png")
        viz.save_figure(viz.plot_max_drawdown(cont, cfg.drawdown.amount), out / "02_max_drawdown.png")
        viz.save_figure(viz.plot_peak_equity(cont), out / "04_peak_equity.png")
        viz.save_figure(viz.plot_multiples(cstats), out / "09_multiples.png")
        viz.save_figure(viz.plot_sample_paths(paths), out / "05_sample_paths.png")
        viz.save_figure(viz.plot_pass_fail_paths(history), out / "06_pass_fail_paths.png")
        if journey is not None:
            viz.save_figure(viz.plot_trades_to_target(journey, cfg), out / "03_trades_to_target.png")
            viz.save_figure(viz.plot_pass_probability_over_time(journey, cfg), out / "10_resolution_over_time.png")
    (out / "report.txt").write_text(text, encoding="utf-8")
    return text


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="prop_monte_carlo", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="JSON configuration file (default: the built-in 50K example)")
    p.add_argument("--simulations", "-n", type=int, help="number of simulated traders")
    p.add_argument("--seed", type=int, help="random seed (default 42)")
    p.add_argument("--output-dir", "-o", default="output", help="where to write report.txt, charts and CSVs")
    p.add_argument("--no-plots", action="store_true", help="skip matplotlib charts")
    p.add_argument("--no-sweeps", action="store_true", help="skip the parameter sweeps and heatmaps")
    p.add_argument("--sweep-simulations", type=int, default=20_000, help="simulations per sweep cell")
    p.add_argument("--no-paths", action="store_true", help="do not print sample-path tables")
    p.add_argument("--no-economics", action="store_true", help="skip the economic what-if section (it runs small sweeps)")
    p.add_argument("--quiet", "-q", action="store_true", help="no progress indicator")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config) if args.config else example_config()
    overrides = {}
    if args.simulations is not None:
        overrides["n_simulations"] = args.simulations
    if args.seed is not None:
        overrides["random_seed"] = args.seed
    if overrides:
        config = with_overrides(config, **overrides)
    text = run(config, args.output_dir, plots=not args.no_plots, sweeps=not args.no_sweeps,
               sweep_simulations=args.sweep_simulations, show_paths=not args.no_paths, quiet=args.quiet,
               economics_section=not args.no_economics)
    print(text)
    print(f"Saved report and charts to {Path(args.output_dir).resolve()}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
