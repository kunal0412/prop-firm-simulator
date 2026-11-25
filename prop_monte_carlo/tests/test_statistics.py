"""Statistics, streak maths, economics, sample paths, sweeps and the end-to-end report."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from prop_monte_carlo import report as rpt
from prop_monte_carlo.analytics import (analytic_streak_probability, continuous_statistics, describe,
                                        journey_economics, journey_statistics, streak_statistics,
                                        strategy_metrics, wilson_interval)
from prop_monte_carlo.config import EconomicsConfig, example_config, with_overrides
from prop_monte_carlo.exact import exact_stage_distribution
from prop_monte_carlo.models import Outcome
from prop_monte_carlo.paths import select_sample_paths
from prop_monte_carlo.sensitivity import (METRICS, apply_parameters, compare_scenarios, optimize_parameter,
                                          sweep_2d, write_rows_csv)
from prop_monte_carlo.simulator import MonteCarloEngine

from .helpers import make_config, stage

N = 20_000


@pytest.fixture(scope="module")
def example():
    cfg = with_overrides(example_config(), n_simulations=N, show_progress=False, max_trades_per_stage=3_000)
    engine = MonteCarloEngine(cfg)
    journey = engine.run_stages()
    cont = engine.run_continuous()
    return cfg, engine, journey, journey_statistics(journey, cfg), cont, continuous_statistics(cont, cfg)


# --------------------------------------------------------------------------- building blocks
def test_describe_a_known_sample():
    d = describe(np.arange(1, 101))
    assert (d.n, d.minimum, d.maximum) == (100, 1, 100)
    assert d.mean == pytest.approx(50.5) and d.median == pytest.approx(50.5)
    assert (d.p5, d.p25, d.p75, d.p95) == pytest.approx((5.95, 25.75, 75.25, 95.05))


def test_describe_skips_nans_and_handles_an_empty_sample():
    assert describe(np.array([1.0, np.nan, 3.0])).mean == 2.0
    empty = describe(np.array([]))
    assert empty.n == 0 and np.isnan(empty.median)


def test_wilson_interval_properties():
    lo, hi = wilson_interval(50, 100)
    assert 0 <= lo < 0.5 < hi <= 1
    lo0, hi0 = wilson_interval(0, 100)
    assert lo0 == 0 and 0.03 < hi0 < 0.04
    assert wilson_interval(500, 1_000)[1] - wilson_interval(500, 1_000)[0] < hi - lo
    assert all(np.isnan(wilson_interval(0, 0)))


def test_strategy_metrics_report_the_example_expectancy():
    m = strategy_metrics(example_config())
    assert m.expected_r == pytest.approx(0.20) and m.expected_pnl_per_trade == pytest.approx(50)
    assert m.breakeven_win_rate == pytest.approx(0.625) and m.expected_pnl_over_horizon == pytest.approx(1_500)
    assert (m.win_amount, m.loss_amount, m.horizon_trades) == (pytest.approx(150), 250, 30)


# --------------------------------------------------------------------------- losing streaks
def test_analytic_streak_probability_small_cases():
    assert analytic_streak_probability(0.5, 2, 3) == pytest.approx(3 / 8)       # LLL, LLW, WLL
    assert analytic_streak_probability(0.5, 4, 3) == 0.0
    assert analytic_streak_probability(0.3, 0, 5) == 1.0
    assert analytic_streak_probability(1.0, 3, 3) == pytest.approx(1.0)
    assert analytic_streak_probability(0.0, 1, 50) == pytest.approx(0.0)


def test_analytic_streak_probability_matches_brute_force():
    p, n, k = 0.3, 10, 3
    total = 0.0
    for seq in itertools.product((0, 1), repeat=n):                  # 1 = loss
        run = best = 0
        for x in seq:
            run = run + 1 if x else 0
            best = max(best, run)
        if best >= k:
            total += np.prod([p if x else 1 - p for x in seq])
    assert analytic_streak_probability(p, k, n) == pytest.approx(total)


def test_simulated_streaks_agree_with_the_exact_probability(example):
    cfg, engine, *_ = example
    streaks = engine.losing_streaks([30, 100], n_paths=60_000)
    stats = streak_statistics(streaks, (3, 5, 7, 10), loss_probability=0.25)
    for s in stats:
        for k in (3, 5, 7, 10):
            assert abs(s.probabilities[k] - s.analytic[k]) < 0.01
    assert stats[1].probabilities[3] > stats[0].probabilities[3]     # longer horizon, more streaks
    assert stats[0].probabilities[3] > stats[0].probabilities[5] > stats[0].probabilities[7]


# --------------------------------------------------------------------------- journey statistics
def test_stage_probabilities_are_consistent(example):
    _, _, _, stats, _, _ = example
    entered = [s.entered for s in stats.stages]
    assert entered[0] == N and entered == sorted(entered, reverse=True)
    for s in stats.stages:
        assert s.p_pass + s.p_fail + s.p_unresolved == pytest.approx(1.0)
        assert s.p_pass_within <= s.p_pass + 1e-12 and s.p_fail_within <= s.p_fail + 1e-12
        assert s.p_pass_within + s.p_fail_within + s.p_open_within == pytest.approx(1.0)
        assert s.p_pass_ci[0] <= s.p_pass <= s.p_pass_ci[1]
    assert stats.p_complete == pytest.approx(np.prod([s.p_pass for s in stats.stages]))
    assert stats.p_complete + stats.p_fail + stats.p_unresolved == pytest.approx(1.0)
    assert sum(stats.p_fail_at_stage) == pytest.approx(stats.p_fail)
    assert stats.accounts_per_payout == pytest.approx(1 / stats.p_complete)


def test_simulation_matches_exact_stage_results(example):
    _, _, _, stats, _, _ = example
    for s in stats.stages:
        assert s.exact_p_pass is not None
        assert abs(s.p_pass - s.exact_p_pass) < 5 * np.sqrt(s.exact_p_pass * (1 - s.exact_p_pass) / s.entered) + 1e-4


def test_positive_expectancy_still_fails_and_rarely_passes_inside_the_horizon(example):
    cfg, _, _, stats, cont, cstats = example
    assert cfg.strategy.expected_r > 0
    assert stats.p_fail > 0.02                                       # the trailing DD ends some profitable-edge runs
    assert stats.stages[0].p_pass_within < 0.15                      # +$3,000 at +$50/trade needs ~60 trades, not 30
    assert cstats.p_breach > cstats.p_breach_within > 0              # breach risk keeps accumulating over time


def test_median_trades_to_target_matches_the_exact_distribution(example):
    cfg, _, _, stats, cont, cstats = example
    exact = exact_stage_distribution(0.75, 150, 250, 3_000, 2_000, 3_000)
    assert abs(stats.stages[0].trades_to_pass.median - exact.median_trades_to_pass()) <= 1.5
    assert abs(stats.stages[0].trades_to_pass.mean - exact.mean_trades_to_pass()) < 1.0
    first = exact_stage_distribution(0.75, 150, 250, 1_000, 2_000, 3_000)
    assert abs(cstats.multiples[0].trades.median - first.median_trades_to_pass()) <= 1.0


# --------------------------------------------------------------------------- continuous account statistics
def test_continuous_statistics_are_monotonic_in_the_multiple(example):
    _, _, _, _, cont, cstats = example
    reach = [m.p_reach for m in cstats.multiples]
    assert reach == sorted(reach, reverse=True)
    for m in cstats.multiples:
        assert m.p_reach_within <= m.p_reach + 1e-12
        assert m.p_reach_ci[0] <= m.p_reach <= m.p_reach_ci[1]
    assert [m.multiple for m in cstats.multiples] == [1.02, 1.05, 1.10, 1.20, 1.50, 2.00]
    assert cstats.multiples[0].target_equity == pytest.approx(51_000)
    assert cstats.multiples[-1].p_reach_within == 0            # +$50,000 cannot happen in 30 trades


def test_account_summary_block(example):
    _, _, _, _, cont, cstats = example
    s = cstats.summary
    assert s.total == N and s.successful + s.failed == N
    assert s.p_success + s.p_failure == pytest.approx(1.0)
    e, p, d = s.final_equity, s.peak_equity, s.max_drawdown
    assert e.p5 <= e.p25 <= e.median <= e.p75 <= e.p95
    assert p.median <= p.p95 and d.p95 <= d.maximum
    assert d.maximum >= 0 and e.mean == pytest.approx(cont.horizon_equity.mean(dtype=np.float64))
    assert (cont.horizon_peak >= cont.horizon_equity - 1e-3).all()
    assert (cont.horizon_max_drawdown >= 0).all()


# --------------------------------------------------------------------------- economics
def test_journey_economics():
    cfg = make_config(stages=[stage("A", 1_000), stage("P", 500)], n=5_000,
                      economics=EconomicsConfig(challenge_fee=100, payout_amount=500, profit_split=0.8))
    stats = journey_statistics(MonteCarloEngine(cfg).run_stages(), cfg, include_exact=False)
    eco = journey_economics(stats, cfg)
    assert eco.payout_value == pytest.approx(400)
    assert eco.accounts_per_payout == pytest.approx(1 / stats.p_complete)
    assert eco.cost_per_payout == pytest.approx(100 / stats.p_complete)
    assert eco.net_per_attempt == pytest.approx(stats.p_complete * 400 - 100)
    assert journey_economics(stats, cfg, p_complete=0.0).accounts_per_payout == float("inf")


# --------------------------------------------------------------------------- sample paths
def test_sample_paths_show_the_trailing_threshold(example):
    cfg, engine, *_ = example
    history = engine.trace_stage(0, n_paths=3_000)
    paths = {p.label: p for p in select_sample_paths(history)}
    assert set(paths) == {"Best path", "Median path", "Worst surviving path", "Typical failed path"}
    best, failed, worst = paths["Best path"], paths["Typical failed path"], paths["Worst surviving path"]
    assert best.outcome == Outcome.TARGET
    passed = history.n_trades[history.outcome == Outcome.TARGET]
    assert best.trade_number[-1] == passed.min()
    assert failed.outcome == Outcome.BREACH and failed.equity[-1] <= failed.trailing_threshold[-1]
    assert worst.outcome != Outcome.BREACH and (worst.equity - worst.trailing_threshold).min() > 0
    for p in paths.values():
        assert np.allclose(p.trailing_threshold, p.peak_equity - 2_000)
        assert np.allclose(p.drawdown, p.peak_equity - p.equity)
        assert np.allclose(p.cumulative_r, np.cumsum(p.trade_r))
        assert np.allclose(np.diff(p.equity), p.trade_result[1:])
        assert p.trade_result[0] == 0 and len(p.rows()[0]) == 7


# --------------------------------------------------------------------------- sensitivity
def test_apply_parameters_understands_trades_per_month():
    cfg = apply_parameters(example_config(), trades_per_month=40)
    assert cfg.strategy.horizon_trades == 40
    cfg = apply_parameters(example_config(), trades_per_month=20, trades_per_day=2.0)
    assert cfg.strategy.horizon_trades == 20 and cfg.strategy.trades_per_day == 2.0


def test_sweep_2d_grid_shape_monotonicity_and_reproducibility(tmp_path: Path):
    base = with_overrides(example_config(), show_progress=False, max_trades_per_stage=2_000)
    args = (base, "win_rate", (0.65, 0.75, 0.85), "risk_per_trade", (150, 300))
    a = sweep_2d(*args, n_simulations=4_000, show_progress=False)
    b = sweep_2d(*args, n_simulations=4_000, show_progress=False)
    grid = a.grid("p_complete")
    assert grid.shape == (2, 3) and np.array_equal(grid, b.grid("p_complete"))
    assert (np.diff(grid, axis=1) >= 0).all()                      # higher win rate never hurts
    assert (a.grid("p_breach_horizon") >= 0).all() and (a.grid("p_breach_horizon") <= 1).all()
    assert a.best("p_complete").params["win_rate"] == 0.85
    path = tmp_path / "sweep.csv"
    a.to_csv(path)
    header = path.read_text().splitlines()[0].split(",")
    assert {"win_rate", "risk_per_trade", "p_complete", "median_trades_stage1"} <= set(header)
    assert len(path.read_text().splitlines()) == 1 + 6
    with pytest.raises(KeyError):
        a.grid("not_a_metric")


def test_horizon_sweeps_reuse_the_same_journey(tmp_path: Path):
    base = with_overrides(example_config(), show_progress=False, max_trades_per_stage=2_000)
    s = sweep_2d(base, "trades_per_month", (20, 40, 80), "risk_per_trade", (250,), n_simulations=3_000,
                 show_progress=False)
    within = s.grid("p_complete_within")[0]
    assert within[0] <= within[1] <= within[2]
    assert np.allclose(s.grid("p_complete")[0], s.grid("p_complete")[0, 0])   # no-limit probability unchanged
    write_rows_csv([], tmp_path / "none.csv")                                   # empty input is a no-op


def test_scenarios_and_optimiser():
    base = with_overrides(example_config(), show_progress=False, max_trades_per_stage=2_000)
    out = compare_scenarios(base, {"wr70": {"win_rate": 0.70}, "wr80": {"win_rate": 0.80}}, 4_000)
    assert out["wr80"].p_complete > out["wr70"].p_complete
    opt = optimize_parameter(base, "risk_per_trade", (100, 250, 500), "p_complete_within", n_simulations=3_000)
    assert opt.best is not None and opt.best.p_complete_within == max(c.p_complete_within for c in opt.candidates)
    none = optimize_parameter(base, "risk_per_trade", (100, 250), "net_per_day", "p_fail", -1.0, 1_000)
    assert none.best is None and not any(none.feasible)
    with pytest.raises(KeyError):
        optimize_parameter(base, "risk_per_trade", (100,), "nonsense")
    assert "p_complete" in METRICS


# --------------------------------------------------------------------------- report text
def test_report_contains_every_requested_section(example):
    cfg, engine, journey, jstats, cont, cstats = example
    streaks = streak_statistics(engine.losing_streaks([30], n_paths=2_000), (3, 5, 7, 10), 0.25)
    text = rpt.build_report(cfg, strategy_metrics(cfg), jstats, cstats, streaks,
                            [("no time limit", journey_economics(jstats, cfg))],
                            trade_model=engine.generator.describe(), drawdown_rule=engine.account_rule.describe())
    for needle in ("STRATEGY", "Win Rate:", "75.0%", "1:0.60", "$250", "Expected Value:", "+0.20R", "+$50",
                   "Breakeven WR:", "62.5%", "STEP 1", "STEP 2", "FIRST PAYOUT", "Probability of Passing:",
                   "Probability of Failing:", "Median Trades:", "Median Days:", "OVERALL",
                   "Probability of completing all stages", "CONTINUOUS ACCOUNT", "+2% ($51,000)",
                   "+100% ($100,000)", "LOSING STREAKS", "EXPECTED VALUE", "Median final equity",
                   "95th pct max drawdown", "Exact pass probability"):
        assert needle in text, needle
    assert "12M" not in text


def test_inputs_that_cannot_work_produce_warnings():
    cfg = make_config(win_rate=0.5, rr=0.6, risk=1_500, stages=[stage("Big", 90_000)])
    notes = " ".join(cfg.warnings())
    assert "Expectancy is -" in notes and "cannot be reached" in notes and "net losses" in notes
