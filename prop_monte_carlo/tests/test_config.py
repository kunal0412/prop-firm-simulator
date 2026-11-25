"""Configuration loading and input validation."""
import json
import math
from pathlib import Path

import pytest

from prop_monte_carlo.config import (ConfigError, DrawdownConfig, SimulationConfig, StageConfig, StrategyConfig,
                                     example_config, load_config, with_overrides)

PKG = Path(__file__).resolve().parent.parent
GOOD = dict(win_rate=0.75, reward_risk_ratio=0.6, risk_per_trade=250)


def test_example_json_matches_the_python_example():
    assert load_config(PKG / "example_config.json") == example_config()


def test_intraday_example_json_loads():
    cfg = load_config(PKG / "example_config_intraday.json")
    assert cfg.drawdown.mode == "trailing_intraday" and cfg.drawdown.needs_intratrade
    assert cfg.intratrade is not None and cfg.intratrade.maximum_unrealized_profit == 0.6


def test_from_dict_accepts_aliases_and_defaults():
    cfg = SimulationConfig.from_dict({"account_size": 100_000, "trailing_dd": 4_000, "win_rate": 0.6,
                                      "rr": 1.0, "risk_per_trade": 500, "n_simulations": 10})
    assert cfg.drawdown.amount == 4_000 and cfg.strategy.reward_risk_ratio == 1.0 and cfg.n_simulations == 10
    assert cfg.stages == () and cfg.random_seed == 42


@pytest.mark.parametrize("missing", ["account_size", "initial_trailing_drawdown", "win_rate",
                                     "reward_risk_ratio", "risk_per_trade"])
def test_from_dict_names_the_missing_field(missing):
    data = json.loads((PKG / "example_config.json").read_text())
    data.pop(missing)
    with pytest.raises(ConfigError, match=missing.split("_")[0]):
        SimulationConfig.from_dict(data)


@pytest.mark.parametrize("field, bad", [
    ("win_rate", -0.01), ("win_rate", 1.01), ("win_rate", float("nan")), ("win_rate", "0.5"), ("win_rate", True),
    ("reward_risk_ratio", 0), ("reward_risk_ratio", -1), ("reward_risk_ratio", math.inf),
    ("risk_per_trade", 0), ("risk_per_trade", -250),
    ("trades_per_day", 0), ("trading_days", -1), ("maximum_number_of_trades", -1),
    ("maximum_number_of_trades", 2.5),
])
def test_strategy_inputs_are_validated(field, bad):
    with pytest.raises(ConfigError):
        StrategyConfig(**{**GOOD, field: bad})


def test_boundary_values_are_accepted():
    StrategyConfig(**{**GOOD, "win_rate": 0.0})
    StrategyConfig(**{**GOOD, "win_rate": 1.0})
    StrategyConfig(**GOOD, trading_days=0, maximum_number_of_trades=0)


def build(**kw):
    base = dict(account_size=50_000, drawdown=DrawdownConfig(2_000), strategy=StrategyConfig(**GOOD))
    base.update(kw)
    return SimulationConfig(**base)


@pytest.mark.parametrize("field, bad", [
    ("account_size", 0), ("account_size", -5), ("account_size", 1_500),       # drawdown >= account
    ("n_simulations", 0), ("n_simulations", 1.5), ("random_seed", -1), ("random_seed", 1.5),
    ("batch_size", 0), ("max_trades_per_stage", -1), ("continuous_max_trades", -1),
    ("profit_multiples", (1.1, 0)), ("profit_multiples", (-1.0,)),
])
def test_simulation_inputs_are_validated(field, bad):
    with pytest.raises(ConfigError):
        build(**{field: bad})


def test_wrong_object_types_are_rejected():
    with pytest.raises(ConfigError):
        build(drawdown=2_000)
    with pytest.raises(ConfigError):
        build(stages=("Step 1",))


def test_profit_multiples_are_sorted_and_deduplicated():
    assert build(profit_multiples=(2.0, 1.1, 1.1, 1.5)).profit_multiples == (1.1, 1.5, 2.0)


def test_with_overrides_returns_a_modified_copy():
    base = example_config()
    new = with_overrides(base, win_rate=0.8, trailing_drawdown=2_500, drawdown_mode="static", n_simulations=7)
    assert (new.strategy.win_rate, new.drawdown.amount, new.drawdown.mode, new.n_simulations) == (0.8, 2_500, "static", 7)
    assert (base.strategy.win_rate, base.drawdown.amount, base.drawdown.mode) == (0.75, 2_000, "trailing_eot")
    with pytest.raises(ConfigError):
        with_overrides(base, not_a_parameter=1)
    with pytest.raises(ConfigError):
        with_overrides(base, win_rate=1.5)


def test_stage_configs_are_immutable():
    stage = StageConfig("A", 100)
    with pytest.raises(Exception):
        stage.profit_target = 5
