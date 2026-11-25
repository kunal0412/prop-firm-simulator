"""Smoke tests: every chart renders and the command-line program runs end to end."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from prop_monte_carlo import visualization as viz  # noqa: E402
from prop_monte_carlo.analytics import continuous_statistics  # noqa: E402
from prop_monte_carlo.config import example_config, load_config, with_overrides  # noqa: E402
from prop_monte_carlo.main import main  # noqa: E402
from prop_monte_carlo.paths import select_sample_paths  # noqa: E402
from prop_monte_carlo.sensitivity import sweep_2d  # noqa: E402
from prop_monte_carlo.simulator import MonteCarloEngine  # noqa: E402

PKG = Path(__file__).resolve().parent.parent


def test_every_chart_renders(tmp_path):
    cfg = with_overrides(example_config(), n_simulations=3_000, show_progress=False, max_trades_per_stage=2_000)
    engine = MonteCarloEngine(cfg)
    journey, cont = engine.run_stages(), engine.run_continuous()
    history = engine.trace_stage(0, n_paths=1_500)
    sweep = sweep_2d(cfg, "win_rate", (0.7, 0.8), "reward_risk_ratio", (0.5, 0.6), n_simulations=1_000,
                     show_progress=False)
    figures = {
        "pnl": viz.plot_final_pnl(cont),
        "dd": viz.plot_max_drawdown(cont, 2_000),
        "peak": viz.plot_peak_equity(cont),
        "trades": viz.plot_trades_to_target(journey, cfg),
        "time": viz.plot_pass_probability_over_time(journey, cfg),
        "multiples": viz.plot_multiples(continuous_statistics(cont, cfg)),
        "samples": viz.plot_sample_paths(select_sample_paths(history)),
        "passfail": viz.plot_pass_fail_paths(history),
        "heat_pass": viz.plot_heatmap(sweep, "p_complete"),
        "heat_dd": viz.plot_heatmap(sweep, "p_breach_horizon"),
        "heat_money": viz.plot_heatmap(sweep, "expected_final_profit"),
    }
    for name, fig in figures.items():
        out = viz.save_figure(fig, tmp_path / f"{name}.png")
        assert out.stat().st_size > 5_000, name
    plt.close("all")


def test_command_line_runs_end_to_end(tmp_path, capsys):
    out = tmp_path / "results"
    code = main(["-n", "1500", "--sweep-simulations", "300", "-q", "-o", str(out)])
    assert code == 0
    report = (out / "report.txt").read_text()
    for needle in ("PROP-FIRM MONTE CARLO REPORT", "STEP 1", "CONTINUOUS ACCOUNT", "SAMPLE PATHS",
                   "ECONOMIC / PROP-FIRM QUESTIONS", "SENSITIVITY SWEEPS"):
        assert needle in report
    names = {p.name for p in out.iterdir()}
    assert {"01_final_pnl.png", "05_sample_paths.png", "heatmap_winrate_x_rr_pass.png",
            "heatmap_winrate_x_rr_dd.png", "sensitivity_results.csv"} <= names
    plt.close("all")
    assert "PROP-FIRM MONTE CARLO REPORT" in capsys.readouterr().out


def test_command_line_with_a_json_config_and_a_fixed_seed(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    args = ["--config", str(PKG / "example_config.json"), "-n", "1000", "--seed", "7", "--no-plots",
            "--no-sweeps", "--no-paths", "-q", "--sweep-simulations", "200"]
    assert main(args + ["-o", str(a)]) == 0 and main(args + ["-o", str(b)]) == 0
    strip = lambda text: "\n".join(line for line in text.splitlines() if "Run time" not in line)  # noqa: E731
    assert strip((a / "report.txt").read_text()) == strip((b / "report.txt").read_text())
    assert not list(a.glob("*.png"))


def test_intraday_example_config_runs():
    cfg = with_overrides(load_config(PKG / "example_config_intraday.json"), n_simulations=3_000,
                         show_progress=False, max_trades_per_stage=2_000, continuous_max_trades=300)
    engine = MonteCarloEngine(cfg)
    assert engine.intratrade_model is not None
    basic = MonteCarloEngine(with_overrides(cfg, drawdown_mode="trailing_eot"))
    cont_intraday, cont_basic = engine.run_continuous(horizon_trades=30), basic.run_continuous(horizon_trades=30)
    # tracking unrealised peaks can only make the threshold tighter, so breaches are at least as common
    assert cont_intraday.breached_within(30).mean() >= cont_basic.breached_within(30).mean()
    assert engine.run_stages().n_simulations == 3_000
