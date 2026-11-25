"""Sequential stages: transitions, conditional probabilities, calendars and validation."""
import numpy as np
import pytest

from prop_monte_carlo.analytics import journey_statistics
from prop_monte_carlo.config import ConfigError, DrawdownConfig, StageConfig
from prop_monte_carlo.exact import exact_for_stage
from prop_monte_carlo.models import Outcome
from prop_monte_carlo.simulator import MonteCarloEngine
from prop_monte_carlo.stages import entry_state, end_of_day_flags, resolve_stages, trading_days_for
from prop_monte_carlo.strategy import ScriptedTradeGenerator

from .helpers import MatrixGenerator, make_config, scripted_engine, stage


def two_stage_cfg(**kw):
    return make_config(risk=500, win_rate=0.5, rr=1.0, n=kw.pop("n", 3), max_trades_per_stage=50,
                       stages=[stage("A", 1_000), stage("B", 500, **kw.pop("b", {}))], **kw)


# --------------------------------------------------------------------------- resolution and validation
def test_stage_defaults_and_overrides_are_resolved():
    cfg = make_config(stages=[
        stage("S1", 3_000),
        stage("S2", 100, start_balance=100_000, drawdown=DrawdownConfig(3_000, mode="static"),
              risk_per_trade=1_000, max_trades=12, min_trading_days=4),
    ])
    s1, s2 = resolve_stages(cfg)
    assert (s1.start_balance, s1.drawdown.amount, s1.risk_per_trade) == (50_000, 2_000, 250)
    assert s1.horizon_trades == 30 and s1.transition == "reset"
    assert (s2.start_balance, s2.drawdown.amount, s2.risk_per_trade) == (100_000, 3_000, 1_000)
    assert s2.horizon_trades == 12 and s2.min_trading_days == 4 and not s2.rule.trails


def test_carry_stage_inherits_the_balance_and_forbids_its_own():
    cfg = make_config(stages=[stage("A", 1_000), stage("B", 500, transition="carry")])
    assert resolve_stages(cfg)[1].start_balance == 50_000
    bad = make_config(stages=[stage("A", 1_000), stage("B", 500, transition="carry", start_balance=60_000)])
    with pytest.raises(ConfigError):
        resolve_stages(bad)


def test_invalid_stage_definitions_are_rejected():
    with pytest.raises(ConfigError):
        make_config(stages=[stage("A", 1_000), stage("A", 500)])           # duplicate names
    with pytest.raises(ConfigError):
        make_config(stages=[stage("A", 1_000, transition="carry")])        # first stage cannot carry
    with pytest.raises(ConfigError):
        stage("", 100)
    with pytest.raises(ConfigError):
        stage("A", 100, transition="sideways")
    with pytest.raises(ConfigError):
        stage("A", 100, risk_per_trade=-5)
    with pytest.raises(ConfigError):
        resolve_stages(make_config(stages=[stage("A", 100, drawdown=DrawdownConfig(60_000))]))


def test_entry_state_reset_versus_carry():
    cfg = make_config(stages=[stage("A", 1_000), stage("B", 500, transition="carry")])
    a, b = resolve_stages(cfg)
    fresh = entry_state(a)
    assert (fresh.start_equity, fresh.start_hwm, fresh.baseline) == (50_000, 50_000, 50_000)
    carried = entry_state(b, np.array([51_000.0]), np.array([51_000.0]))
    assert carried.baseline[0] == 51_000 and carried.start_hwm[0] == 51_000 and carried.base_balance == 50_000
    # a "reset" stage ignores the previous account even if one is supplied
    reset_b = entry_state(resolve_stages(two_stage_cfg())[1], np.array([51_000.0]), np.array([51_000.0]))
    assert reset_b.start_equity == 50_000


# --------------------------------------------------------------------------- sequential simulation
def test_stage_transition_reset_starts_a_fresh_account_and_continues_the_trade_stream():
    res = MonteCarloEngine(two_stage_cfg(), generator=ScriptedTradeGenerator([1] * 50)).run_stages()
    assert res.trades[0].tolist() == [2, 2, 2] and res.trades[1].tolist() == [1, 1, 1]
    assert res.start_equity[1].tolist() == [50_000] * 3          # fresh account
    assert res.final_equity[0].tolist() == [51_000] * 3 and res.final_equity[1].tolist() == [50_500] * 3
    assert res.completed().all()


def test_stage_transition_carry_keeps_the_account_and_measures_the_target_from_it():
    cfg = two_stage_cfg(b={"transition": "carry"})
    res = MonteCarloEngine(cfg, generator=ScriptedTradeGenerator([1] * 50)).run_stages()
    assert res.start_equity[1].tolist() == [51_000] * 3
    assert res.final_equity[1].tolist() == [51_500] * 3          # +500 from 51,000, not from 50,000
    assert res.trades[1].tolist() == [1, 1, 1]


def test_static_threshold_stays_put_across_a_carried_stage_but_not_a_reset_one():
    seq = [1, 1] + [-1] * 20
    kw = dict(risk=500, win_rate=0.5, rr=1.0, n=1, mode="static", max_trades_per_stage=50)
    carried = make_config(stages=[stage("A", 1_000), stage("B", 100_000, transition="carry")], **kw)
    reset = make_config(stages=[stage("A", 1_000), stage("B", 100_000)], **kw)
    r_carry = MonteCarloEngine(carried, generator=ScriptedTradeGenerator(seq)).run_stages()
    r_reset = MonteCarloEngine(reset, generator=ScriptedTradeGenerator(seq)).run_stages()
    assert r_carry.trades[1, 0] == 6 and r_carry.final_equity[1, 0] == 48_000     # 51,000 -> 48,000
    assert r_reset.trades[1, 0] == 4 and r_reset.final_equity[1, 0] == 48_000     # 50,000 -> 48,000


def mixed_journey():
    """Path 0 passes A and B, path 1 fails A, path 2 passes A then fails B."""
    matrix = [[1] * 10,
              [-1] * 10,
              [1, 1, -1, -1, -1, -1, -1, -1, -1, -1]]
    cfg = two_stage_cfg(n=3)
    return cfg, MonteCarloEngine(cfg, generator=MatrixGenerator(matrix)).run_stages()


def test_failed_paths_never_enter_later_stages():
    _, res = mixed_journey()
    assert res.outcome[0].tolist() == [Outcome.TARGET, Outcome.BREACH, Outcome.TARGET]
    assert res.outcome[1].tolist() == [Outcome.TARGET, Outcome.NOT_ENTERED, Outcome.BREACH]
    assert res.trades[0].tolist() == [2, 4, 2]
    assert res.trades[1].tolist() == [1, 0, 4]
    assert res.completed().tolist() == [True, False, False]


def test_conditional_stage_probabilities_are_not_independent_products_of_the_unconditional_ones():
    cfg, res = mixed_journey()
    stats = journey_statistics(res, cfg, include_exact=False)
    a, b = stats.stages
    assert (a.entered, a.passed, a.failed) == (3, 2, 1)
    assert (b.entered, b.passed, b.failed) == (2, 1, 1)
    assert a.p_pass == pytest.approx(2 / 3) and a.p_fail == pytest.approx(1 / 3)
    assert b.p_pass == pytest.approx(1 / 2)                       # P(pass B | passed A)
    assert b.p_fail == pytest.approx(1 / 2)
    assert b.p_enter == pytest.approx(2 / 3)
    assert stats.p_complete == pytest.approx(a.p_pass * b.p_pass) == pytest.approx(1 / 3)
    assert stats.p_fail_at_stage == pytest.approx([1 / 3, 1 / 3])
    assert stats.p_fail == pytest.approx(2 / 3)
    assert stats.accounts_per_payout == pytest.approx(3.0)


def test_complete_failure_in_step_one_leaves_later_stages_empty():
    cfg = two_stage_cfg(n=50)
    res = MonteCarloEngine(cfg, generator=ScriptedTradeGenerator([-1] * 50)).run_stages()
    stats = journey_statistics(res, cfg, include_exact=False)
    assert stats.p_complete == 0 and stats.stages[1].entered == 0
    assert np.isnan(stats.stages[1].p_pass)


def test_sequential_completion_matches_the_product_of_exact_stage_probabilities_for_reset_stages():
    cfg = make_config(stages=[stage("S1", 3_000), stage("S2", 2_000), stage("P", 500)], n=120_000,
                      max_trades_per_stage=3_000)
    res = MonteCarloEngine(cfg).run_stages()
    stats = journey_statistics(res, cfg, include_exact=True)
    product = np.prod([s.exact_p_pass for s in stats.stages])
    se = np.sqrt(product * (1 - product) / 120_000)
    assert abs(stats.p_complete - product) < 4 * se
    for s in stats.stages:                     # each stage's MC probability sits on the exact value
        assert abs(s.p_pass - s.exact_p_pass) < 4 * np.sqrt(s.p_pass * (1 - s.p_pass) / s.entered) + 1e-4


def test_exact_solver_declines_stages_it_cannot_model():
    assert exact_for_stage(make_config(stages=[stage("S", 1_000)]), 0) is not None
    assert exact_for_stage(make_config(stages=[stage("S", 1_000)], lock=0.0), 0) is None
    assert exact_for_stage(make_config(stages=[stage("S", 1_000)], mode="trailing_eod"), 0) is None


# --------------------------------------------------------------------------- calendar
def test_trades_per_day_calendar():
    assert trading_days_for(np.array([0, 1, 2, 3, 4, 5, 6]), 1.5).tolist() == [0, 1, 2, 2, 3, 4, 4]
    assert trading_days_for(30, 1.5).item() == 20           # 1.5 trades/day x 20 days = 30 trades
    assert trading_days_for(np.array([1, 2, 3]), 1.0).tolist() == [1, 2, 3]
    assert trading_days_for(np.array([3, 4, 5]), 2.0).tolist() == [2, 2, 3]


def test_end_of_day_flags_follow_the_calendar():
    flags = end_of_day_flags(6, 1.5)
    assert flags[1:].tolist() == [True, False, True, True, False, True]   # days hold 1,2,1,2 trades


def test_minimum_trading_days_floor_applies_to_days_to_pass():
    cfg = make_config(risk=500, win_rate=0.5, rr=1.0, n=4, stages=[stage("A", 500, min_trading_days=5)])
    res = MonteCarloEngine(cfg, generator=ScriptedTradeGenerator([1] * 5)).run_stages()
    stats = journey_statistics(res, cfg, include_exact=False)
    assert stats.stages[0].trades_to_pass.median == 1
    assert stats.stages[0].days_to_pass.median == 5


def test_per_stage_horizon_changes_the_within_horizon_probabilities():
    cfg = make_config(risk=500, win_rate=0.5, rr=1.0, n=4, stages=[stage("A", 2_500, max_trades=4)])
    res = MonteCarloEngine(cfg, generator=ScriptedTradeGenerator([1] * 10)).run_stages()   # passes on trade 5
    stats = journey_statistics(res, cfg, include_exact=False).stages[0]
    assert stats.p_pass == 1.0 and stats.p_pass_within == 0.0 and stats.horizon_trades == 4
