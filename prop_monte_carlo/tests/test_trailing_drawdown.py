"""Trailing drawdown: threshold arithmetic, breach detection, path dependence and variants."""
import numpy as np
import pytest

from prop_monte_carlo.config import ConfigError, DrawdownConfig, StageConfig
from prop_monte_carlo.models import Outcome
from prop_monte_carlo.risk import (StaticDrawdown, TrailingEndOfDay, TrailingEndOfTrade, TrailingIntraday,
                                   build_drawdown_rule, evaluate_equity_path)
from prop_monte_carlo.simulator import MonteCarloEngine
from prop_monte_carlo.strategy import ScriptedTradeGenerator

from .helpers import DD, START, FixedMarks, make_config, scripted_engine


def rule(mode="trailing_eot", **kw):
    return build_drawdown_rule(DrawdownConfig(amount=DD, mode=mode, **kw))


# --------------------------------------------------------------------------- the spec's own examples
def test_spec_example_threshold_ratchets_up():
    """50,000 -> 50,500 -> 51,500: threshold 48,000 -> 48,500 -> 49,500."""
    ev = evaluate_equity_path([50_000, 50_500, 51_500], rule())
    assert ev.threshold.tolist() == [48_000, 48_500, 49_500]
    assert ev.peak.tolist() == [50_000, 50_500, 51_500]
    assert not ev.breached


def test_spec_example_fall_from_peak_breaches():
    """51,500 -> 49,400 breaches the 49,500 threshold."""
    ev = evaluate_equity_path([50_000, 50_500, 51_500, 49_400], rule())
    assert ev.breached and ev.breach_index == 3
    assert ev.threshold[-1] == 49_500


def test_deterministic_path_from_the_brief():
    """50,000 / 50,500 / 51,000 / 50,000 / 49,000 with a $2,000 trail."""
    path = [50_000, 50_500, 51_000, 50_000, 49_000]
    ev = evaluate_equity_path(path, rule())
    assert ev.threshold.tolist() == [48_000, 48_500, 49_000, 49_000, 49_000]
    assert ev.peak.tolist() == [50_000, 50_500, 51_000, 51_000, 51_000]
    assert ev.drawdown.tolist() == [0, 0, 0, 1_000, 2_000]
    assert ev.breached and ev.breach_index == 4          # 49,000 touches the 49,000 threshold


def test_same_path_survives_when_touching_is_allowed():
    path = [50_000, 50_500, 51_000, 50_000, 49_000]
    ev = evaluate_equity_path(path, rule(breach_inclusive=False))
    assert not ev.breached                               # 49,000 is not *below* 49,000
    ev = evaluate_equity_path(path + [48_999], rule(breach_inclusive=False))
    assert ev.breached and ev.breach_index == 5


# --------------------------------------------------------------------------- breach boundaries
@pytest.mark.parametrize("equity, inclusive, expected", [
    (48_000.00, True, True),      # exactly equal to the threshold
    (48_000.01, True, False),     # slightly above
    (47_999.99, True, True),      # slightly below
    (48_000.00, False, False),
    (48_000.01, False, False),
    (47_999.99, False, True),
])
def test_breach_detection_at_the_boundary(equity, inclusive, expected):
    r = rule(breach_inclusive=inclusive)
    thr = r.threshold(np.array([START]), START)
    assert thr[0] == 48_000
    assert bool(r.breached(np.array([equity]), thr)[0]) is expected


# --------------------------------------------------------------------------- peak / threshold properties
def test_peak_equity_never_decreases_and_tracks_the_running_max():
    rng = np.random.default_rng(1)
    path = START + np.cumsum(rng.choice([150.0, -250.0], size=300, p=[0.75, 0.25]))
    path = np.concatenate([[START], path])
    ev = evaluate_equity_path(path, rule(breach_inclusive=False))
    assert np.all(np.diff(ev.peak) >= 0)
    assert np.allclose(ev.peak, np.maximum.accumulate(path))
    assert np.all(np.diff(ev.threshold) >= 0)
    assert np.allclose(ev.threshold, ev.peak - DD)


def test_threshold_is_path_dependent_not_a_function_of_equity():
    """Two paths with the same closing equity have different thresholds."""
    a = evaluate_equity_path([50_000, 50_500], rule())
    b = evaluate_equity_path([50_000, 52_000, 50_500], rule())
    assert a.threshold[-1] == 48_500
    assert b.threshold[-1] == 50_000
    assert not a.breached and not b.breached             # 50,500 > 50,000, but only just


def test_same_closing_equity_fails_only_on_the_path_with_the_higher_peak():
    a = evaluate_equity_path([50_000, 50_500, 49_900], rule())
    b = evaluate_equity_path([50_000, 52_500, 49_900], rule())
    assert not a.breached
    assert b.breached and b.breach_index == 2


def test_not_a_fixed_percentage_of_the_starting_balance():
    """If the threshold were start - DD, the 51,500 -> 49,400 fall would be harmless."""
    assert 49_400 > START - DD
    assert evaluate_equity_path([50_000, 51_500, 49_400], rule()).breached


def test_static_drawdown_never_moves():
    ev = evaluate_equity_path([50_000, 52_000, 54_000, 49_000], rule("static"))
    assert ev.threshold.tolist() == [48_000] * 4
    assert not ev.breached
    assert evaluate_equity_path([50_000, 54_000, 48_000], rule("static")).breached


def test_lock_level_stops_the_trail():
    """lock_offset=0: the threshold stops rising once it reaches the starting balance."""
    ev = evaluate_equity_path([50_000, 51_000, 53_000, 55_000, 50_500], rule(lock_offset=0.0))
    assert ev.threshold.tolist() == [48_000, 49_000, 50_000, 50_000, 50_000]
    assert not ev.breached
    assert evaluate_equity_path([50_000, 55_000, 50_000], rule(lock_offset=0.0)).breached


def test_end_of_day_rule_ignores_intraday_highs():
    path = [50_000, 51_000, 50_200]
    flags = [True, False, True]
    eod = evaluate_equity_path(path, rule("trailing_eod"), end_of_day=flags)
    eot = evaluate_equity_path(path, rule("trailing_eot"), end_of_day=flags)
    assert eod.threshold.tolist() == [48_000, 48_000, 48_200]
    assert eot.threshold.tolist() == [48_000, 49_000, 49_000]


def test_intraday_rule_moves_on_unrealised_equity():
    intraday, eot = rule("trailing_intraday"), rule("trailing_eot")
    hwm = np.array([50_000.0])
    assert intraday.on_unrealized(hwm, np.array([50_800.0]))[0] == 50_800
    assert intraday.on_unrealized(hwm, np.array([49_000.0]))[0] == 50_000
    assert eot.on_unrealized(hwm, np.array([50_800.0]))[0] == 50_000
    assert isinstance(intraday, TrailingIntraday) and intraday.uses_intratrade
    assert isinstance(eot, TrailingEndOfTrade) and not eot.uses_intratrade
    assert isinstance(rule("trailing_eod"), TrailingEndOfDay)
    assert isinstance(rule("static"), StaticDrawdown) and not rule("static").trails


def test_invalid_drawdown_configs_are_rejected():
    with pytest.raises(ConfigError):
        DrawdownConfig(amount=0)
    with pytest.raises(ConfigError):
        DrawdownConfig(amount=-5)
    with pytest.raises(ConfigError):
        DrawdownConfig(amount=1_000, mode="sideways")
    with pytest.raises(ConfigError):
        DrawdownConfig(amount=1_000, lock_offset=-1_500)


# --------------------------------------------------------------------------- the same rule inside the engine
def trace(engine, n_trades):
    h = engine.trace_continuous(n_trades, n_paths=1)
    return h, h.equity[:, 0], h.peak[:, 0], h.threshold[:, 0]


def test_engine_reproduces_the_brief_path_exactly():
    # risk $500: +1R, +1R, -2R, -2R  ->  50,000 / 50,500 / 51,000 / 50,000 / 49,000
    engine = scripted_engine([1, 1, -2, -2])
    h, eq, peak, thr = trace(engine, 4)
    assert eq.tolist() == [50_000, 50_500, 51_000, 50_000, 49_000]
    assert peak.tolist() == [50_000, 50_500, 51_000, 51_000, 51_000]
    assert thr.tolist() == [48_000, 48_500, 49_000, 49_000, 49_000]
    assert h.outcome[0] == Outcome.BREACH and h.n_trades[0] == 4


def test_engine_survives_the_same_path_when_touch_is_allowed():
    engine = scripted_engine([1, 1, -2, -2], make_config(risk=500, win_rate=0.5, rr=1.0, inclusive=False))
    h, eq, _, _ = trace(engine, 4)
    assert eq[-1] == 49_000
    assert h.outcome[0] == Outcome.UNRESOLVED


def test_engine_fails_on_the_51500_to_49400_fall():
    engine = scripted_engine([15, -21], make_config(risk=100, win_rate=0.5, rr=1.0))
    h, eq, _, thr = trace(engine, 2)
    assert eq.tolist() == [50_000, 51_500, 49_400]
    assert thr[-1] == 49_500
    assert h.outcome[0] == Outcome.BREACH and h.n_trades[0] == 2


def test_eight_losses_of_250_hit_the_initial_threshold_exactly():
    engine = scripted_engine([-1] * 20, make_config(risk=250, win_rate=0.0, rr=0.6))
    h, eq, _, _ = trace(engine, 20)
    assert h.n_trades[0] == 8 and eq[8] == 48_000 and h.outcome[0] == Outcome.BREACH
    engine = scripted_engine([-1] * 20, make_config(risk=250, win_rate=0.0, rr=0.6, inclusive=False))
    h, eq, _, _ = trace(engine, 20)
    assert h.n_trades[0] == 9 and eq[9] == 47_750          # only the ninth loss is strictly below


def test_equity_slightly_above_the_threshold_survives():
    engine = scripted_engine([-19.9999], make_config(risk=100, win_rate=0.5, rr=1.0))
    h, eq, _, thr = trace(engine, 1)
    assert eq[1] == pytest.approx(48_000.01) and thr[1] == 48_000
    assert h.outcome[0] == Outcome.UNRESOLVED


def test_target_on_the_trade_that_moves_the_threshold_is_a_pass_not_a_breach():
    cfg = make_config(risk=500, win_rate=0.5, rr=1.0, stages=[StageConfig("S", 1_000)], n=1)
    result = MonteCarloEngine(cfg, generator=ScriptedTradeGenerator([1, 1])).run_stages()
    assert result.outcome[0, 0] == Outcome.TARGET and result.trades[0, 0] == 2
    assert result.final_equity[0, 0] == 51_000 and result.peak_equity[0, 0] == 51_000


# --------------------------------------------------------------------------- intraday (advanced) mode
def intraday_engine(sequence, marks, mode="trailing_intraday", dd=1_000):
    cfg = make_config(risk=500, win_rate=0.5, rr=1.0, dd=dd, mode=mode)
    return MonteCarloEngine(cfg, generator=ScriptedTradeGenerator(sequence), intratrade_model=FixedMarks(marks))


def test_unrealised_peak_raises_the_threshold_and_a_normal_loss_now_fails():
    # +1R open profit first, then the trade closes at -1R.
    h = intraday_engine([-1], [1.0]).trace_continuous(1, n_paths=1)
    assert h.threshold[1, 0] == 49_500          # raised by the 50,500 unrealised peak
    assert h.equity[1, 0] == 49_500
    assert h.outcome[0] == Outcome.BREACH       # touches the raised threshold
    eot = intraday_engine([-1], [1.0], mode="trailing_eot").trace_continuous(1, n_paths=1)
    assert eot.threshold[1, 0] == 49_000 and eot.outcome[0] == Outcome.UNRESOLVED


def test_unrealised_loss_can_liquidate_a_trade_that_would_have_closed_as_a_winner():
    h = intraday_engine([1], [-2.5]).trace_continuous(1, n_paths=1)
    assert h.outcome[0] == Outcome.BREACH
    assert h.equity[1, 0] == 49_000             # closed out at the threshold, not at +500


def test_closed_trade_rule_ignores_unrealised_marks():
    h = intraday_engine([1], [-2.5], mode="trailing_eot").trace_continuous(1, n_paths=1)
    assert h.outcome[0] == Outcome.UNRESOLVED and h.equity[1, 0] == 50_500
