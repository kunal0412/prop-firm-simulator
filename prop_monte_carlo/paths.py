"""Selection of illustrative sample paths from a traced batch.

Four paths are picked so the interaction between the strategy and the
trailing threshold can be read off a table or a chart:

* **Best path**            - fastest pass (stage run) or highest final equity.
* **Median path**          - final equity and length closest to the middle.
* **Worst surviving path** - never breached, but came closest to the threshold.
* **Typical failed path**  - breached after the median number of trades.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from prop_monte_carlo.models import Outcome, PathHistory, SamplePath


def build_sample_path(history: PathHistory, index: int, label: str, description: str) -> SamplePath:
    """Extract path ``index`` of a traced batch as a :class:`SamplePath`."""
    length = int(history.n_trades[index]) + 1
    equity = history.equity[:length, index].copy()
    threshold = history.threshold[:length, index].copy()
    trade_r = np.nan_to_num(history.trade_r[:length, index], nan=0.0)
    peak = np.maximum.accumulate(equity)
    result = np.diff(equity, prepend=equity[0])
    return SamplePath(
        label=label, description=description, outcome=Outcome(int(history.outcome[index])),
        trade_number=np.arange(length), equity=equity, peak_equity=peak, trailing_threshold=threshold,
        drawdown=peak - equity, trade_result=result, trade_r=trade_r, cumulative_r=np.cumsum(trade_r),
        start_balance=history.start_balance, target_equity=history.target_equity)


def _closest(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(values - target)))


def select_sample_paths(history: PathHistory) -> list[SamplePath]:
    """Pick the best, median, worst-surviving and typical-failed paths."""
    n = history.n_paths
    if n == 0:
        return []
    cols = np.arange(n)
    trades = history.n_trades.astype(np.int64)
    final = history.equity[trades, cols]
    with np.errstate(invalid="ignore"):
        buffer = np.where(np.isnan(history.equity), np.inf, history.equity - history.threshold)
    min_buffer = buffer.min(axis=0)
    breached = history.outcome == Outcome.BREACH
    passed = history.outcome == Outcome.TARGET
    survivors = np.flatnonzero(~breached)
    chosen: list[SamplePath] = []

    # Best path
    if history.target_equity is not None and passed.any():
        pool = np.flatnonzero(passed)
        best = int(pool[np.lexsort((-final[pool], trades[pool]))[0]])
        text = f"fastest pass: target reached in {trades[best]} trades"
    else:
        best = int(np.lexsort((trades, -final))[0])
        text = f"highest final equity: ${final[best]:,.0f}"
    chosen.append(build_sample_path(history, best, "Best path", text))

    # Median path: among the 10% of paths closest to the median final equity,
    # take the one whose length is closest to that group's median length.
    order = np.argsort(np.abs(final - np.median(final)), kind="stable")
    group = order[: max(1, n // 10)]
    median = int(group[_closest(trades[group].astype(float), float(np.median(trades[group])))])
    chosen.append(build_sample_path(
        history, median, "Median path",
        f"typical outcome: final equity ${final[median]:,.0f} after {trades[median]} trades"))

    # Worst surviving path
    if survivors.size:
        worst = int(survivors[np.argmin(min_buffer[survivors])])
        chosen.append(build_sample_path(
            history, worst, "Worst surviving path",
            f"survived after coming within ${min_buffer[worst]:,.0f} of the threshold"))

    # Typical failed path
    failed = np.flatnonzero(breached)
    if failed.size:
        typical = int(failed[_closest(trades[failed].astype(float), float(np.median(trades[failed])))])
        chosen.append(build_sample_path(
            history, typical, "Typical failed path",
            f"breached the trailing threshold on trade {trades[typical]} (median failure)"))
    return chosen


def find_path(paths: list[SamplePath], label: str) -> Optional[SamplePath]:
    """Return the sample path with the given label, if present."""
    for path in paths:
        if path.label == label:
            return path
    return None
