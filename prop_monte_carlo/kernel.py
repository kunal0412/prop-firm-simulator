"""Vectorised simulation kernel.

:func:`run_segment` advances a whole batch of independent accounts one trade
at a time.  The Python loop runs over *trade steps*; every operation inside it
is a NumPy operation over all active paths.  Paths stop individually (breach,
target, or trade cap) and stopped paths are filtered out of the working arrays
once enough have accumulated, so long-lived paths do not pay for dead ones.

State kept per active path
    equity       closed-trade account equity
    hwm          the drawdown rule's high-water mark  (path dependent)
    thr          liquidation threshold derived from ``hwm``
    peak_eq      highest closed equity (for reporting)
    max_dd       largest peak-to-trough fall in dollars (for reporting)
    next_level   next profit level still to be touched
"""
from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np

from prop_monte_carlo.models import EPSILON, Outcome, PathHistory, SegmentResult
from prop_monte_carlo.risk import DrawdownRule, IntratradeModel
from prop_monte_carlo.stages import end_of_day_flags
from prop_monte_carlo.strategy import PositionSizer, TradeGenerator

ArrayOrFloat = Union[float, np.ndarray]


def _column(value: ArrayOrFloat, n: int) -> np.ndarray:
    """Return a fresh float64 array of length ``n`` from a scalar or an array."""
    if isinstance(value, np.ndarray):
        if value.shape != (n,):
            raise ValueError(f"expected an array of shape ({n},), got {value.shape}")
        return value.astype(np.float64, copy=True)
    return np.full(n, float(value), dtype=np.float64)


class _HistoryRecorder:
    """Stores per-trade state for a small traced batch, growing on demand."""

    _FIELDS = ("equity", "peak", "threshold", "trade_r")

    def __init__(self, n: int, max_trades: int, equity: np.ndarray, hwm: np.ndarray, thr: np.ndarray) -> None:
        self.max_rows = max_trades + 1
        rows = min(self.max_rows, 256)
        for name in self._FIELDS:
            setattr(self, name, np.full((rows, n), np.nan))
        self.equity[0], self.peak[0], self.threshold[0] = equity, hwm, thr
        self.used = 1

    def record(self, t: int, alive: np.ndarray, equity: np.ndarray, hwm: np.ndarray,
               thr: np.ndarray, trade_r: np.ndarray) -> None:
        rows = self.equity.shape[0]
        if t >= rows:
            new_rows = min(max(t + 1, 2 * rows), self.max_rows)
            for name in self._FIELDS:
                old = getattr(self, name)
                grown = np.full((new_rows, old.shape[1]), np.nan)
                grown[:rows] = old
                setattr(self, name, grown)
        self.equity[t] = np.where(alive, equity, np.nan)
        self.peak[t] = np.where(alive, hwm, np.nan)
        self.threshold[t] = np.where(alive, thr, np.nan)
        self.trade_r[t] = np.where(alive, trade_r, np.nan)
        self.used = t + 1

    def build(self, n_trades: np.ndarray, outcome: np.ndarray, start_balance: float) -> PathHistory:
        u = self.used
        return PathHistory(equity=self.equity[:u], peak=self.peak[:u], threshold=self.threshold[:u],
                           trade_r=self.trade_r[:u], n_trades=n_trades, outcome=outcome,
                           start_balance=start_balance)


def run_segment(
    *,
    n_paths: int,
    start_equity: ArrayOrFloat,
    start_hwm: ArrayOrFloat,
    base_balance: float,
    baseline: ArrayOrFloat,
    level_offsets: Sequence[float],
    rule: DrawdownRule,
    generator: TradeGenerator,
    gen_state: dict[str, np.ndarray],
    sizer: PositionSizer,
    max_trades: int,
    trades_per_day: float,
    rng: np.random.Generator,
    intratrade: Optional[IntratradeModel] = None,
    stop_at_top_from: int = 0,
    snapshot_at: Optional[int] = None,
    record_history: bool = False,
    compaction_ratio: float = 0.7,
) -> SegmentResult:
    """Simulate ``n_paths`` accounts until each breaches, reaches the top level or hits the cap.

    Parameters
    ----------
    start_equity, start_hwm
        Opening equity and drawdown high-water mark (scalar or one per path).
    base_balance
        Nominal account balance; reference for a static threshold / lock level.
    baseline, level_offsets
        Profit levels are ``baseline + level_offsets`` (ascending).  The first
        trade at which each level is touched is recorded; a path stops when the
        highest level is touched.  An empty list means "no target".
    stop_at_top_from
        A path that has touched the top level is only stopped once this many
        trades have been taken (used by the continuous mode so that every
        account is observed for the full reporting horizon).
    snapshot_at
        If given, equity / peak / max drawdown after this many trades are
        returned as ``snap_*`` (paths that stopped earlier keep their final
        values).
    record_history
        Keep the full trade-by-trade history (small traced batches only).
    """
    n = int(n_paths)
    offsets = np.asarray(level_offsets, dtype=np.float64).ravel()
    if offsets.size > 1 and np.any(np.diff(offsets) < 0):
        raise ValueError("level_offsets must be in ascending order")
    n_levels = offsets.size
    offsets_ext = np.append(offsets, np.inf)

    equity = _column(start_equity, n)
    hwm = _column(start_hwm, n)
    base_is_array = isinstance(baseline, np.ndarray)
    base = _column(baseline, n) if base_is_array else float(baseline)
    thr = rule.threshold(hwm, base_balance)
    peak_eq = equity.copy()
    max_dd = np.zeros(n)
    state = dict(gen_state)

    out_outcome = np.full(n, Outcome.UNRESOLVED, dtype=np.int8)
    out_trades = np.zeros(n, dtype=np.int32)
    out_equity, out_peak, out_maxdd, out_hwm = (np.empty(n) for _ in range(4))
    first_hit = np.full((n_levels, n), -1, dtype=np.int32)
    out_state = {key: np.empty_like(values) for key, values in state.items()}
    snap_equity = snap_peak = snap_maxdd = None
    if snapshot_at is not None:
        snap_equity, snap_peak, snap_maxdd = (np.full(n, np.nan) for _ in range(3))
    recorder = _HistoryRecorder(n, max_trades, equity, hwm, thr) if record_history else None

    idx: Optional[np.ndarray] = None          # working position -> original path (None = identity)
    alive = np.ones(n, dtype=bool)
    n_alive = n
    n_hit = np.zeros(n, dtype=np.int64)
    next_level = (base + offsets_ext[0]) if base_is_array else np.full(n, base + offsets_ext[0])
    at_top = np.zeros(n, dtype=bool)

    def advance(local: np.ndarray, t: int) -> None:
        """Record level touches at trade ``t`` for working positions ``local``."""
        while local.size:
            original = local if idx is None else idx[local]
            first_hit[n_hit[local], original] = t
            n_hit[local] += 1
            origin = base[local] if base_is_array else base
            next_level[local] = origin + offsets_ext[n_hit[local]]
            at_top[local] = n_hit[local] == n_levels
            local = local[equity[local] >= next_level[local] - EPSILON]

    def finish(local: np.ndarray, t: int, outcome) -> None:
        """Write the final results of working positions ``local``."""
        original = local if idx is None else idx[local]
        out_outcome[original] = outcome
        out_trades[original] = t
        out_equity[original] = equity[local]
        out_peak[original] = peak_eq[local]
        out_maxdd[original] = max_dd[local]
        out_hwm[original] = hwm[local]
        for key, values in state.items():
            out_state[key][original] = values[local]

    # ---- trade 0: targets that are already met --------------------------------
    if n_levels:
        met = np.flatnonzero(equity >= next_level - EPSILON)
        if met.size:
            advance(met, 0)
        if stop_at_top_from <= 0 and at_top.any():
            done0 = np.flatnonzero(at_top)
            finish(done0, 0, Outcome.TARGET)
            alive[done0] = False
            n_alive -= done0.size

    eod = end_of_day_flags(max_trades, trades_per_day)
    look_inside = intratrade is not None and rule.uses_intratrade
    trades_done = 0

    for t in range(1, max_trades + 1):
        if n_alive == 0:
            break
        m = equity.size
        trade_r = generator.sample(state, rng, m)
        risk = sizer.risk(equity, thr)

        # ---- unrealised marks inside the trade (advanced mode) ----------------
        liquidated = None
        if look_inside:
            marks = intratrade.checkpoints(trade_r, rng)
            for k in range(marks.shape[1]):
                unrealized = equity + marks[:, k] * risk
                hwm = rule.on_unrealized(hwm, unrealized)
                thr = rule.threshold(hwm, base_balance)
                hit = rule.breached(unrealized, thr)
                if liquidated is not None:
                    hit &= ~liquidated
                if hit.any():
                    if liquidated is None:
                        liquidated = np.zeros(m, dtype=bool)
                        exit_equity = np.empty(m)
                    exit_equity[hit] = thr[hit]      # stopped out at the threshold
                    liquidated |= hit

        # ---- the trade closes -------------------------------------------------
        equity += trade_r * risk
        if liquidated is not None:
            equity[liquidated] = exit_equity[liquidated]
        hwm = rule.on_close(hwm, equity, bool(eod[t]))
        if rule.trails:
            thr = rule.threshold(hwm, base_balance)
        breach = rule.breached(equity, thr)
        if liquidated is not None:
            breach |= liquidated

        np.maximum(peak_eq, equity, out=peak_eq)
        np.maximum(max_dd, peak_eq - equity, out=max_dd)

        # ---- profit levels ------------------------------------------------------
        if n_levels:
            cross = equity >= next_level - EPSILON
            cross &= alive
            cross &= ~breach
            if cross.any():
                advance(np.flatnonzero(cross), t)

        if recorder is not None:
            recorder.record(t, alive, equity, hwm, thr, trade_r)

        # ---- stop finished paths ----------------------------------------------
        done = breach & alive
        if n_levels and t >= stop_at_top_from:
            done |= at_top & alive
        trades_done = t
        if done.any():
            local = np.flatnonzero(done)
            finish(local, t, np.where(breach[local], Outcome.BREACH, Outcome.TARGET))
            alive[local] = False
            n_alive -= local.size
            if n_alive and recorder is None and n_alive <= compaction_ratio * m:
                keep = alive
                idx = np.flatnonzero(keep) if idx is None else idx[keep]
                equity, hwm, thr, peak_eq, max_dd = equity[keep], hwm[keep], thr[keep], peak_eq[keep], max_dd[keep]
                next_level, n_hit, at_top = next_level[keep], n_hit[keep], at_top[keep]
                if base_is_array:
                    base = base[keep]
                for key in state:
                    state[key] = state[key][keep]
                alive = np.ones(n_alive, dtype=bool)

        if snapshot_at is not None and t == snapshot_at and n_alive:
            local = np.flatnonzero(alive)
            original = local if idx is None else idx[local]
            snap_equity[original] = equity[local]
            snap_peak[original] = peak_eq[local]
            snap_maxdd[original] = max_dd[local]

    # ---- paths still running at the cap ---------------------------------------
    if n_alive:
        rest = np.flatnonzero(alive)
        finish(rest, trades_done, np.where(at_top[rest], Outcome.TARGET, Outcome.UNRESOLVED))

    if snapshot_at is not None:
        missing = np.isnan(snap_equity)
        snap_equity[missing] = out_equity[missing]
        snap_peak[missing] = out_peak[missing]
        snap_maxdd[missing] = out_maxdd[missing]

    history = recorder.build(out_trades, out_outcome, float(base_balance)) if recorder is not None else None
    return SegmentResult(
        outcome=out_outcome, n_trades=out_trades, final_equity=out_equity, peak_equity=out_peak,
        max_drawdown=out_maxdd, final_hwm=out_hwm, first_hit=first_hit, gen_state=out_state,
        snap_equity=snap_equity, snap_peak=snap_peak, snap_max_drawdown=snap_maxdd, history=history)
