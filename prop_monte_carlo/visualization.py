"""Matplotlib charts (matplotlib only; colours come from the active style, none are hard-coded).

Every function builds and returns a ``Figure``; nothing is shown or saved
unless you call :func:`save_figure` (or ``fig.show()``).  Series are told apart
by the style's colour cycle plus line style, so the charts follow whatever
matplotlib style sheet is active.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from prop_monte_carlo.analytics import ContinuousStatistics
from prop_monte_carlo.config import SimulationConfig
from prop_monte_carlo.models import ContinuousResult, JourneyResult, Outcome, PathHistory, SamplePath
from prop_monte_carlo.sensitivity import SweepResult

_DOLLARS = FuncFormatter(lambda v, _: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}")
_LABELS = {
    "win_rate": "Win rate", "reward_risk_ratio": "Reward:risk (reward per 1 risked)",
    "risk_per_trade": "Risk per trade ($)", "trades_per_month": "Trades available",
    "trailing_drawdown": "Trailing drawdown ($)", "trades_per_day": "Trades per day",
    "trading_days": "Trading days", "p_complete": "P(complete all stages), no time limit",
    "p_complete_within": "P(complete all stages), every stage inside its horizon",
    "p_pass_stage1": "P(pass first stage), no time limit",
    "p_pass_stage1_within": "P(pass first stage) inside the horizon",
    "p_fail": "P(drawdown breach somewhere in the journey)",
    "p_breach_horizon": "P(account breaches inside the horizon)",
    "expected_final_profit": "Expected account P&L after the horizon ($)",
    "median_trades_journey": "Median trades to complete the journey",
    "net_per_day": "Expected net per trading day ($)",
}


def _signed(value: float) -> str:
    return f"{'-' if value < 0 else '+'}${abs(value):,.0f}"


def _label(name: str) -> str:
    return _LABELS.get(name, name.replace("_", " "))


def _tick(name: str, value) -> str:
    if name == "win_rate":
        return f"{value:.0%}"
    if name == "reward_risk_ratio":
        return f"{value:.2f}"
    if name in ("risk_per_trade", "trailing_drawdown"):
        return f"${value:,.0f}"
    return f"{value:g}"


def _finish(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _distribution(ax, values: np.ndarray, max_bars: int = 90) -> None:
    """Share-of-paths chart: exact bars when few distinct values, otherwise a histogram."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return
    unique, counts = np.unique(values, return_counts=True)
    if unique.size <= max_bars:
        heavy = unique[counts >= 0.002 * values.size]   # ignore rare tail values when judging the spacing
        base = heavy if heavy.size > 1 else unique
        if base.size > 1:
            steps, step_counts = np.unique(np.round(np.diff(base), 6), return_counts=True)
            gap = float(steps[np.argmax(step_counts)])   # dominant lattice spacing
        else:
            gap = 1.0
        ax.bar(unique, counts / values.size, width=0.85 * gap)
    else:
        weights = np.full(values.size, 1.0 / values.size)
        ax.hist(values, bins=60, weights=weights)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))


def _mark(ax, value: float, text: str, style: str) -> None:
    ax.axvline(value, linestyle=style, linewidth=1.2, color=plt.rcParams["text.color"], alpha=0.7, label=text)


def save_figure(fig: Figure, path: str | Path, dpi: int = 130) -> Path:
    """Save and close a figure; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- distributions
def plot_final_pnl(result: ContinuousResult) -> Figure:
    """1. Distribution of the account's P&L after the horizon (frozen at a breach)."""
    pnl = result.horizon_equity.astype(np.float64) - result.account_size
    fig, ax = plt.subplots(figsize=(9, 4.8))
    _distribution(ax, pnl)
    _mark(ax, float(pnl.mean()), f"mean {_signed(pnl.mean())}", "--")
    _mark(ax, float(np.median(pnl)), f"median {_signed(np.median(pnl))}", ":")
    ax.xaxis.set_major_formatter(_DOLLARS)
    ax.legend(frameon=False)
    _finish(ax, f"Final P&L after {result.horizon_trades} trades (account stops at a breach)",
            "P&L", "Share of simulations")
    return fig


def plot_max_drawdown(result: ContinuousResult, drawdown_limit: Optional[float] = None) -> Figure:
    """2. Distribution of the largest peak-to-trough fall inside the horizon."""
    dd = result.horizon_max_drawdown.astype(np.float64)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    _distribution(ax, dd)
    _mark(ax, float(np.percentile(dd, 95)), f"95th percentile ${np.percentile(dd, 95):,.0f}", ":")
    if drawdown_limit is not None:
        _mark(ax, drawdown_limit, f"trailing drawdown limit ${drawdown_limit:,.0f}", "--")
    ax.xaxis.set_major_formatter(_DOLLARS)
    ax.legend(frameon=True, framealpha=0.85, loc="upper center")
    _finish(ax, f"Maximum drawdown within {result.horizon_trades} trades", "Largest fall from a peak",
            "Share of simulations")
    return fig


def plot_peak_equity(result: ContinuousResult) -> Figure:
    """4. Distribution of the highest equity reached inside the horizon."""
    peak = result.horizon_peak.astype(np.float64)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    _distribution(ax, peak)
    _mark(ax, float(np.median(peak)), f"median ${np.median(peak):,.0f}", ":")
    ax.xaxis.set_major_formatter(_DOLLARS)
    ax.legend(frameon=False)
    _finish(ax, f"Peak equity within {result.horizon_trades} trades", "Highest closed-trade equity",
            "Share of simulations")
    return fig


def plot_trades_to_target(result: JourneyResult, config: SimulationConfig) -> Figure:
    """3. Distribution of trades needed to pass each stage (one panel per stage)."""
    n = max(result.n_stages, 1)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.6), squeeze=False)
    horizon = config.strategy.horizon_trades
    for k, ax in enumerate(axes[0][: result.n_stages]):
        trades = result.trades[k][result.passed(k)]
        _distribution(ax, trades)
        if trades.size:
            _mark(ax, float(np.median(trades)), f"median {np.median(trades):.0f}", ":")
        _mark(ax, horizon, f"horizon {horizon} trades", "--")
        ax.legend(frameon=False, fontsize=8)
        _finish(ax, f"{result.stage_names[k]}: trades to reach {result.profit_targets[k]:+,.0f}",
                "Trades until the target", "Share of passing paths")
    fig.tight_layout()
    return fig


def plot_pass_probability_over_time(result: JourneyResult, config: SimulationConfig, max_trades: Optional[int] = None) -> Figure:
    """Cumulative chance of having passed / failed each stage as trades accumulate."""
    n = max(result.n_stages, 1)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.6), squeeze=False, sharey=True)
    horizon = config.strategy.horizon_trades
    for k, ax in enumerate(axes[0][: result.n_stages]):
        entered = int(result.entered(k).sum())
        if entered == 0:
            continue
        t_pass = np.sort(result.trades[k][result.passed(k)])
        t_fail = np.sort(result.trades[k][result.failed(k)])
        limit = max_trades or int(np.percentile(result.trades[k][result.entered(k)], 99.5)) + 1
        grid = np.arange(0, limit + 1)
        ax.plot(grid, np.searchsorted(t_pass, grid, side="right") / entered, linewidth=2, label="passed")
        ax.plot(grid, np.searchsorted(t_fail, grid, side="right") / entered, linewidth=2, linestyle="--",
                label="failed (drawdown breach)")
        _mark(ax, horizon, f"horizon {horizon} trades", ":")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.legend(frameon=False, fontsize=8, loc="center right")
        _finish(ax, f"{result.stage_names[k]}: resolved by trade N", "Trades taken", "Share of attempts")
    fig.tight_layout()
    return fig


def plot_multiples(stats: ContinuousStatistics) -> Figure:
    """Chance of touching each account multiple before a breach."""
    labels = [f"{m.multiple:.2f}x" for m in stats.multiples]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    a = ax.bar(x - 0.2, [m.p_reach for m in stats.multiples], width=0.38, label="before any breach, no time limit")
    b = ax.bar(x + 0.2, [m.p_reach_within for m in stats.multiples], width=0.38,
               label=f"within {stats.horizon_trades} trades")
    ax.bar_label(a, fmt=lambda v: f"{v:.1%}", fontsize=8, padding=2)
    ax.bar_label(b, fmt=lambda v: f"{v:.1%}", fontsize=8, padding=2)
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, loc="upper right")
    _finish(ax, "Continuous account: probability of reaching each multiple", "Account multiple", "Probability")
    return fig


# --------------------------------------------------------------------------- paths
def plot_sample_paths(paths: Sequence[SamplePath]) -> Figure:
    """5. Equity, high-water mark and trailing threshold for each sample path."""
    n = len(paths)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols)) if n else 1
    fig, axes = plt.subplots(rows, cols, figsize=(7.2 * cols, 4.2 * rows), squeeze=False)
    for ax, path in zip(axes.ravel(), paths):
        t = path.trade_number
        ax.plot(t, path.equity, linewidth=1.8, marker="o", markersize=2.5, label="equity")
        ax.plot(t, path.peak_equity, linewidth=1.0, linestyle=":", label="peak equity")
        ax.step(t, path.trailing_threshold, where="post", linewidth=1.4, linestyle="--", label="trailing threshold")
        if path.target_equity is not None:
            ax.axhline(path.target_equity, linewidth=1.0, linestyle="-.", color=plt.rcParams["text.color"],
                       alpha=0.6, label="profit target")
        if path.outcome == Outcome.BREACH:
            ax.plot(t[-1], path.equity[-1], marker="X", markersize=11, linestyle="none", label="breach")
        ax.yaxis.set_major_formatter(_DOLLARS)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(frameon=True, framealpha=0.85, fontsize=8, loc="best")
        _finish(ax, f"{path.label}\n{path.description}", "Trade number", "Equity")
        ax.title.set_fontsize(10)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def plot_pass_fail_paths(history: PathHistory, max_lines: int = 120) -> Figure:
    """6. Many simulated equity curves, passes against failures."""
    fig, ax = plt.subplots(figsize=(10, 5.4))
    groups = (("C0", history.outcome == Outcome.TARGET, "passed"),
              ("C1", history.outcome == Outcome.BREACH, "failed (drawdown breach)"))
    handles = []
    for colour, mask, name in groups:
        chosen = np.flatnonzero(mask)[:max_lines]
        for i in chosen:
            length = int(history.n_trades[i]) + 1
            ax.plot(np.arange(length), history.equity[:length, i], color=colour, linewidth=0.7, alpha=0.3)
        share = mask.mean() if mask.size else 0.0
        handles.append(Line2D([], [], color=colour, linewidth=2, label=f"{name}: {share:.1%} of traced paths"))
    ink = plt.rcParams["text.color"]
    ax.axhline(history.start_balance, linewidth=0.8, color=ink, alpha=0.5)
    if history.target_equity is not None:
        ax.axhline(history.target_equity, linewidth=1.0, linestyle="-.", color=ink, alpha=0.7)
        handles.append(Line2D([], [], color=ink, linestyle="-.", label="profit target"))
    ax.yaxis.set_major_formatter(_DOLLARS)
    ax.legend(handles=handles, frameon=False)
    _finish(ax, f"{history.label}: passing and failing paths (up to {max_lines} of each)", "Trade number", "Equity")
    return fig


# --------------------------------------------------------------------------- heatmaps
def plot_heatmap(sweep: SweepResult, metric: str = "p_complete", title: Optional[str] = None) -> Figure:
    """7 / 8. Heatmap of one sweep metric (probabilities are annotated as percentages)."""
    grid = sweep.grid(metric)
    is_prob = metric.startswith("p_")
    fig, ax = plt.subplots(figsize=(1.6 + 1.05 * len(sweep.x_values), 1.6 + 0.62 * len(sweep.y_values)))
    if metric in ("p_breach_horizon", "p_fail"):      # small probabilities: stretch the scale
        top = float(np.nanmax(grid)) if np.isfinite(grid).any() else 1.0
        kwargs = {"vmin": 0.0, "vmax": max(top, 0.02)}
    else:
        kwargs = {"vmin": 0.0, "vmax": 1.0} if is_prob else {}
    image = ax.imshow(grid, origin="lower", aspect="auto", **kwargs)
    ax.set_xticks(range(len(sweep.x_values)), [_tick(sweep.x_name, v) for v in sweep.x_values])
    ax.set_yticks(range(len(sweep.y_values)), [_tick(sweep.y_name, v) for v in sweep.y_values])
    box = dict(boxstyle="round,pad=0.18", facecolor=plt.rcParams["axes.facecolor"], edgecolor="none", alpha=0.78)
    for (iy, ix), value in np.ndenumerate(grid):
        if np.isfinite(value):
            text = f"{value:.0%}" if is_prob else f"{value:,.0f}"
            ax.text(ix, iy, text, ha="center", va="center", fontsize=8, bbox=box)
    bar = fig.colorbar(image, ax=ax, pad=0.02)
    if is_prob:
        bar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel(_label(sweep.x_name))
    ax.set_ylabel(_label(sweep.y_name))
    ax.set_title(title or f"{_label(metric)}\n({sweep.n_simulations:,} simulations per cell)", fontsize=10)
    fig.tight_layout()
    return fig
