"""Strategy maths, vectorised kernel vs a naive reference, edge cases and reproducibility."""
import itertools

import numpy as np
import pytest

from prop_monte_carlo.config import ConfigError, DrawdownConfig, StageConfig, StrategyConfig
from prop_monte_carlo.exact import exact_stage_distribution
from prop_monte_carlo.kernel import run_segment
from prop_monte_carlo.models import Outcome
from prop_monte_carlo.risk import build_drawdown_rule
from prop_monte_carlo.simulator import MonteCarloEngine
from prop_monte_carlo.strategy import (BernoulliTradeGenerator, BufferFractionSizer, DiscreteTradeGenerator,
                                       EmpiricalTradeGenerator, FixedRiskSizer, MarkovTradeGenerator,
                                       RegimeSwitchingTradeGenerator, ScheduledWinRateGenerator,
                                       ScriptedTradeGenerator)

from .helpers import MatrixGenerator, make_config, reference_walk, scripted_engine, stage


# --------------------------------------------------------------------------- win / loss and expectancy
def test_win_and_loss_pnl_from_r_multiples():
    s = StrategyConfig(win_rate=0.75, reward_risk_ratio=0.60, risk_per_trade=250)
    assert s.win_amount == pytest.approx(150)
    assert s.loss_amount == 250


def test_expectancy_formulas_for_the_example():
    s = StrategyConfig(win_rate=0.75, reward_risk_ratio=0.60, risk_per_trade=250,
                       trades_per_day=1.5, trading_days=20)
    assert s.expected_r == pytest.approx(0.20)
    assert s.expected_pnl_per_trade == pytest.approx(50)
    assert s.breakeven_win_rate == pytest.approx(0.625)
    assert s.horizon_trades == 30
    assert s.expected_pnl_over_horizon == pytest.approx(1_500)


@pytest.mark.parametrize("rr, breakeven", [(0.4, 1 / 1.4), (0.6, 0.625), (1.0, 0.5), (2.0, 1 / 3)])
def test_breakeven_win_rate_for_rr_below_equal_and_above_one(rr, breakeven):
    s = StrategyConfig(win_rate=breakeven, reward_risk_ratio=rr, risk_per_trade=100)
    assert s.breakeven_win_rate == pytest.approx(breakeven)
    assert s.expected_r == pytest.approx(0.0, abs=1e-12)        # zero expectancy exactly at breakeven


def test_horizon_is_capped_by_the_maximum_number_of_trades():
    kw = dict(win_rate=0.7, reward_risk_ratio=0.6, risk_per_trade=100, trades_per_day=1.5, trading_days=20)
    assert StrategyConfig(**kw, maximum_number_of_trades=20).horizon_trades == 20
    assert StrategyConfig(**kw, maximum_number_of_trades=50).horizon_trades == 30
    assert StrategyConfig(**{**kw, "trading_days": 0}).horizon_trades == 0


# --------------------------------------------------------------------------- generators
def test_bernoulli_generator_values_and_frequency():
    gen, rng = BernoulliTradeGenerator(0.75, 0.6), np.random.default_rng(0)
    r = gen.sample({}, rng, 200_000)
    assert set(np.unique(r)) == {-1.0, 0.6}
    assert (r > 0).mean() == pytest.approx(0.75, abs=0.005)
    assert gen.expected_r() == pytest.approx(0.2)


def test_generator_extremes_win_rate_zero_and_one():
    rng = np.random.default_rng(0)
    assert np.all(BernoulliTradeGenerator(0.0, 0.6).sample({}, rng, 1_000) == -1.0)
    assert np.all(BernoulliTradeGenerator(1.0, 0.6).sample({}, rng, 1_000) == 0.6)


def test_alternative_generators_follow_the_contract():
    rng = np.random.default_rng(3)
    markov = MarkovTradeGenerator.from_autocorrelation(0.6, 0.3, 1.0)
    assert markov.stationary_win_rate == pytest.approx(0.6)
    state = markov.init_state(50_000, rng)
    seq = np.array([markov.sample(state, rng, 50_000) > 0 for _ in range(40)])
    assert seq.mean() == pytest.approx(0.6, abs=0.01)
    assert np.corrcoef(seq[:-1].ravel(), seq[1:].ravel())[0, 1] == pytest.approx(0.3, abs=0.02)

    regime = RegimeSwitchingTradeGenerator([(0.8, 0.5), (0.4, 1.0)], [[0.9, 0.1], [0.2, 0.8]])
    state = regime.init_state(1_000, rng)
    assert regime.sample(state, rng, 1_000).shape == (1_000,)
    assert np.isfinite(regime.expected_r())

    sched = ScheduledWinRateGenerator([1.0, 0.0], 1.0)
    state = sched.init_state(10, rng)
    assert np.all(sched.sample(state, rng, 10) == 1.0) and np.all(sched.sample(state, rng, 10) == -1.0)

    emp = EmpiricalTradeGenerator([-1, -1, 2.0], block_length=2)
    state = emp.init_state(100, rng)
    assert set(np.unique(emp.sample(state, rng, 100))) <= {-1.0, 2.0}

    disc = DiscreteTradeGenerator([-1, 0, 2], [0.5, 0.2, 0.3])
    assert disc.expected_r() == pytest.approx(0.1) and disc.loss_probability() == pytest.approx(0.5)


def test_generators_validate_their_inputs():
    with pytest.raises(ConfigError):
        BernoulliTradeGenerator(1.2, 0.6)
    with pytest.raises(ConfigError):
        BernoulliTradeGenerator(0.5, 0.0)
    with pytest.raises(ConfigError):
        DiscreteTradeGenerator([-1, 1], [0.7, 0.7])
    with pytest.raises(ConfigError):
        EmpiricalTradeGenerator([])


# --------------------------------------------------------------------------- profit target and ordering
def stage_run(sequence, target, **cfg_kw):
    cfg = make_config(risk=500, win_rate=0.5, rr=1.0, stages=[stage("S", target)], n=1,
                      max_trades_per_stage=50, **cfg_kw)
    return MonteCarloEngine(cfg, generator=ScriptedTradeGenerator(sequence)).run_stages()


def test_target_detected_when_equity_equals_the_target_exactly():
    r = stage_run([1, 1, 1, 1], 1_500)
    assert r.outcome[0, 0] == Outcome.TARGET and r.trades[0, 0] == 3
    assert r.final_equity[0, 0] == 51_500


def test_target_before_failure():
    r = stage_run([1, 1, -1, -1, -1, -1, -1, -1], 1_000)
    assert r.outcome[0, 0] == Outcome.TARGET and r.trades[0, 0] == 2


def test_failure_before_target():
    r = stage_run([-1, -1, -1, -1, 1, 1, 1, 1], 1_000)
    assert r.outcome[0, 0] == Outcome.BREACH and r.trades[0, 0] == 4


def test_target_already_reached_passes_with_zero_trades():
    for target in (0, -250):
        r = stage_run([-1, -1], target)
        assert r.outcome[0, 0] == Outcome.TARGET and r.trades[0, 0] == 0
        assert r.final_equity[0, 0] == 50_000


def test_unresolved_when_neither_target_nor_breach_happens():
    r = stage_run([0.0], 1_000)                      # flat equity forever; capped at max_trades_per_stage
    assert r.outcome[0, 0] == Outcome.UNRESOLVED and r.trades[0, 0] == 50


# --------------------------------------------------------------------------- edge cases
def test_win_rate_zero_always_fails_after_exactly_eight_losses():
    cfg = make_config(win_rate=0.0, stages=[stage("S", 3_000)], n=500)
    r = MonteCarloEngine(cfg).run_stages()
    assert np.all(r.outcome[0] == Outcome.BREACH) and np.all(r.trades[0] == 8)


def test_win_rate_one_always_passes_in_exactly_twenty_trades():
    cfg = make_config(win_rate=1.0, stages=[stage("S", 3_000)], n=500)
    r = MonteCarloEngine(cfg).run_stages()
    assert np.all(r.outcome[0] == Outcome.TARGET) and np.all(r.trades[0] == 20)


def test_risk_larger_than_the_drawdown_means_one_loss_ends_the_account():
    cfg = make_config(risk=3_000, win_rate=0.0, stages=[stage("S", 3_000)], n=100)
    assert any("single loss" in w for w in cfg.warnings())
    r = MonteCarloEngine(cfg).run_stages()
    assert np.all(r.outcome[0] == Outcome.BREACH) and np.all(r.trades[0] == 1)


def test_risk_just_below_the_drawdown_survives_one_loss_but_not_two():
    cfg = make_config(risk=1_999, win_rate=0.0, stages=[stage("S", 3_000)], n=100)
    r = MonteCarloEngine(cfg).run_stages()
    assert np.all(r.trades[0] == 2)                  # 48,001 survives, 46,002 does not


@pytest.mark.parametrize("rr", [0.5, 1.0, 1.5])
def test_runs_for_rr_below_equal_and_above_one(rr):
    cfg = make_config(rr=rr, win_rate=0.7, stages=[stage("S", 1_000)], n=2_000)
    r = MonteCarloEngine(cfg).run_stages()
    assert (r.outcome[0] != Outcome.UNRESOLVED).all()


def test_zero_trading_days_gives_a_zero_trade_horizon_without_errors():
    cfg = make_config(days=0, stages=[stage("S", 1_000)], n=200, continuous_max_trades=60)
    assert cfg.strategy.horizon_trades == 0
    engine = MonteCarloEngine(cfg)
    stage_result = engine.run_stages()
    cont = engine.run_continuous()
    assert stage_result.n_simulations == 200 and cont.n_simulations == 200
    assert cont.reached(0, 0).sum() == 0 and cont.breached_within(0).sum() == 0
    assert engine.losing_streaks([0])[0].max() == 0


def test_zero_trades_in_the_trade_cap_leaves_everything_unresolved():
    cfg = make_config(stages=[stage("S", 1_000)], n=20, max_trades_per_stage=0)
    r = MonteCarloEngine(cfg).run_stages()
    assert np.all(r.outcome[0] == Outcome.UNRESOLVED) and np.all(r.trades[0] == 0)


def test_long_losing_streaks_are_detected_in_the_raw_trade_stream():
    engine = scripted_engine([1, -1, -1, -1, -1, -1, 1, -1, -1])
    longest = engine.losing_streaks([9], n_paths=3)[9]
    assert longest.tolist() == [5, 5, 5]


# --------------------------------------------------------------------------- the vectorised kernel
def test_kernel_matches_a_naive_per_path_loop():
    """Random trades, targets, breaches and compaction: every statistic must match exactly."""
    rng = np.random.default_rng(2024)
    n, horizon = 4_000, 150
    matrix = np.where(rng.random((n, horizon)) < 0.72, 0.6, -1.0)
    cfg = make_config(risk=250, stages=[stage("S", 1_500)], n=n, max_trades_per_stage=horizon, batch_size=n)
    got = MonteCarloEngine(cfg, generator=MatrixGenerator(matrix)).run_stages()
    for i in range(n):
        ref = reference_walk(matrix[i], start=50_000, risk=250, dd=2_000, target_offset=1_500, max_trades=horizon)
        assert got.outcome[0, i] == ref[0], i
        assert got.trades[0, i] == ref[1], i
        assert got.final_equity[0, i] == pytest.approx(ref[2]), i
        assert got.peak_equity[0, i] == pytest.approx(ref[3]), i
        assert got.max_drawdown[0, i] == pytest.approx(ref[4]), i


def test_kernel_matches_the_reference_when_touching_is_allowed():
    rng = np.random.default_rng(5)
    n, horizon = 1_500, 100
    matrix = np.where(rng.random((n, horizon)) < 0.7, 1.0, -1.0)
    cfg = make_config(risk=500, stages=[stage("S", 2_000)], n=n, max_trades_per_stage=horizon,
                      batch_size=n, inclusive=False)
    got = MonteCarloEngine(cfg, generator=MatrixGenerator(matrix)).run_stages()
    for i in range(n):
        ref = reference_walk(matrix[i], start=50_000, risk=500, dd=2_000, target_offset=2_000,
                             max_trades=horizon, inclusive=False)
        assert (got.outcome[0, i], got.trades[0, i]) == (ref[0], ref[1])


def brute_force(p, win, loss, target, dd, n_trades, trailing=True):
    """Enumerate every win/loss sequence: cumulative P(pass by t) and P(fail by t)."""
    passed, failed = np.zeros(n_trades + 1), np.zeros(n_trades + 1)

    def walk(t, equity, hwm, prob):
        if t == n_trades:
            return
        for won in (True, False):
            q = prob * (p if won else 1 - p)
            e = equity + (win if won else -loss)
            h = max(hwm, e) if trailing else hwm
            if e <= h - dd:
                failed[t + 1:] += q
            elif e >= target:
                passed[t + 1:] += q
            else:
                walk(t + 1, e, h, q)

    walk(0, 0.0, 0.0, 1.0)
    return passed, failed


@pytest.mark.parametrize("trailing", [True, False])
def test_exact_solver_matches_brute_force_enumeration(trailing):
    res = exact_stage_distribution(0.65, 150, 250, 600, 1_000, 13, trailing=trailing)
    passed, failed = brute_force(0.65, 150, 250, 600, 1_000, 13, trailing=trailing)
    assert np.allclose(res.pass_by, passed, atol=1e-12)
    assert np.allclose(res.fail_by, failed, atol=1e-12)


def test_monte_carlo_agrees_with_the_exact_solution():
    cfg = make_config(stages=[stage("S", 3_000)], n=80_000, max_trades_per_stage=2_000)
    r = MonteCarloEngine(cfg).run_stages()
    exact = exact_stage_distribution(0.75, 150, 250, 3_000, 2_000, 2_000)
    p_hat = (r.outcome[0] == Outcome.TARGET).mean()
    se = np.sqrt(exact.p_pass * (1 - exact.p_pass) / 80_000)
    assert abs(p_hat - exact.p_pass) < 4 * se
    within = ((r.outcome[0] == Outcome.TARGET) & (r.trades[0] <= 30)).mean()
    assert abs(within - exact.pass_within(30)) < 4 * np.sqrt(exact.pass_within(30) * 0.95 / 80_000)


# --------------------------------------------------------------------------- continuous mode
def test_continuous_first_hit_times_of_each_multiple():
    cfg = make_config(risk=500, win_rate=0.5, rr=1.0, n=3, days=7, tpd=1.5, continuous_max_trades=40)
    engine = scripted_engine([1] * 12, cfg)
    res = engine.run_continuous(multiples=(1.02, 1.05, 1.10), horizon_trades=10)
    # +$1,000 = 2 trades, +$2,500 = 5 trades, +$5,000 = 10 trades
    assert res.first_hit[:, 0].tolist() == [2, 5, 10]
    assert res.horizon_equity[0] == pytest.approx(55_000)
    assert np.all(res.reached(2, 10))


def test_continuous_mode_freezes_the_horizon_state_at_a_breach():
    cfg = make_config(risk=500, win_rate=0.5, rr=1.0, n=2, days=7, continuous_max_trades=40)
    engine = scripted_engine([1, -5, 1, 1], cfg)
    res = engine.run_continuous(multiples=(1.02,), horizon_trades=10)
    assert res.outcome[0] == Outcome.BREACH and res.lifetime_trades[0] == 2
    assert res.horizon_equity[0] == pytest.approx(48_000)   # 50,500 - 2,500 = 48,000 -> breach
    assert res.first_hit[0, 0] == -1                        # 51,000 was never touched


def test_a_multiple_touched_before_the_breach_counts_even_if_the_account_later_fails():
    cfg = make_config(risk=500, win_rate=0.5, rr=1.0, n=1, continuous_max_trades=40)
    engine = scripted_engine([1, 1, -1, -1, -1, -1, -1, -1], cfg)
    res = engine.run_continuous(multiples=(1.02,), horizon_trades=8)
    assert res.first_hit[0, 0] == 2 and res.outcome[0] == Outcome.BREACH


# --------------------------------------------------------------------------- reproducibility
def run_example(seed, n=4_000, **kw):
    cfg = make_config(stages=[stage("S1", 3_000), stage("S2", 2_000)], n=n, seed=seed, **kw)
    return MonteCarloEngine(cfg).run_stages()


def test_same_seed_gives_identical_results():
    a, b = run_example(42), run_example(42)
    assert np.array_equal(a.outcome, b.outcome) and np.array_equal(a.trades, b.trades)
    assert np.array_equal(a.final_equity, b.final_equity, equal_nan=True)


def test_different_seeds_give_different_results():
    a, b = run_example(42), run_example(43)
    assert not np.array_equal(a.trades, b.trades)


def test_no_seed_is_not_reproducible():
    a, b = run_example(None), run_example(None)
    assert not np.array_equal(a.trades, b.trades)


def test_uneven_batches_are_reproducible_and_complete():
    a = run_example(7, n=2_500, batch_size=1_000)
    b = run_example(7, n=2_500, batch_size=1_000)
    assert a.n_simulations == 2_500 and np.array_equal(a.trades, b.trades)
    assert (a.outcome[0] != Outcome.NOT_ENTERED).all()


def test_continuous_mode_is_reproducible():
    cfg = make_config(n=3_000, seed=11)
    a, b = MonteCarloEngine(cfg).run_continuous(), MonteCarloEngine(cfg).run_continuous()
    assert np.array_equal(a.first_hit, b.first_hit) and np.array_equal(a.horizon_equity, b.horizon_equity)


# --------------------------------------------------------------------------- position sizing hook
def test_buffer_fraction_sizer_shrinks_risk_near_the_threshold():
    sizer = BufferFractionSizer(0.1, min_risk=10, max_risk=500)
    risk = sizer.risk(np.array([50_000.0, 48_100.0, 48_000.0]), np.array([48_000.0] * 3))
    assert risk.tolist() == [200.0, 10.0, 10.0]


def test_a_level_touched_on_the_same_trade_as_a_breach_does_not_count_as_reached():
    """Breach takes priority.  Needs a contrived state (high-water mark far above equity) to occur."""
    gen = ScriptedTradeGenerator([6.0])                       # +$3,000 at $500 per R
    res = run_segment(
        n_paths=1, start_equity=50_000, start_hwm=55_000, base_balance=50_000, baseline=50_000,
        level_offsets=[2_000], rule=build_drawdown_rule(DrawdownConfig(2_000)), generator=gen,
        gen_state=gen.init_state(1, None), sizer=FixedRiskSizer(500), max_trades=3, trades_per_day=1.5,
        rng=np.random.default_rng(0))
    assert res.final_equity[0] == 53_000                       # at the 53,000 threshold and above the 52,000 level
    assert res.outcome[0] == Outcome.BREACH and res.first_hit[0, 0] == -1
