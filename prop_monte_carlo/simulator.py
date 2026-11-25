"""Monte Carlo engine: batching, seeding, progress and the two simulation modes.

Mode A (:meth:`MonteCarloEngine.run_stages`)
    Each simulated trader plays the stages in order.  A path enters a stage
    only if it actually passed the previous one, and its trade stream (and any
    streak / regime state) continues across stages.

Mode B (:meth:`MonteCarloEngine.run_continuous`)
    One account runs until it breaches or reaches the highest profit multiple,
    recording the first trade at which every multiple is touched.

Reproducibility: every batch gets its own generator derived from
``(random_seed, stream, batch_index)``, so results are identical for the same
seed, number of simulations and batch size.
"""
from __future__ import annotations

import sys
import time
from typing import Optional, Sequence

import numpy as np

from prop_monte_carlo.config import SimulationConfig
from prop_monte_carlo.kernel import run_segment
from prop_monte_carlo.models import ContinuousResult, JourneyResult, Outcome, PathHistory
from prop_monte_carlo.risk import IntratradeModel, build_drawdown_rule, build_intratrade_model
from prop_monte_carlo.stages import ResolvedStage, entry_state, resolve_stages
from prop_monte_carlo.strategy import FixedRiskSizer, PositionSizer, TradeGenerator, build_generator

_STREAM_STAGES, _STREAM_CONTINUOUS, _STREAM_TRACE, _STREAM_STREAKS = 0, 1, 2, 3


class ProgressPrinter:
    """Minimal single-line progress indicator written to stderr."""

    def __init__(self, label: str, total: int, enabled: bool = True, unit: str = "paths") -> None:
        self.label, self.total, self.unit = label, max(int(total), 1), unit
        self.enabled = enabled and self.total > 1
        self.start = time.perf_counter()

    def update(self, done: int) -> None:
        if not self.enabled:
            return
        elapsed = time.perf_counter() - self.start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - done) / rate if rate > 0 else 0.0
        sys.stderr.write(f"\r{self.label}: {done:,}/{self.total:,} paths "
                         f"({done / self.total:5.1%})  {rate:,.0f} paths/s  ETA {eta:4.0f}s ")
        sys.stderr.flush()

    def close(self) -> None:
        if self.enabled:
            sys.stderr.write("\n")
            sys.stderr.flush()


class MonteCarloEngine:
    """Runs the simulations described by a :class:`SimulationConfig`.

    Parameters
    ----------
    config
        The study to run.
    generator
        Custom :class:`TradeGenerator` (default: i.i.d. Bernoulli from the config).
    sizer
        Custom :class:`PositionSizer` applied to every stage (default: fixed
        dollar risk, honouring per-stage ``risk_per_trade`` overrides).
    intratrade_model
        Custom :class:`IntratradeModel` for rules that look inside trades.
    """

    def __init__(self, config: SimulationConfig, generator: Optional[TradeGenerator] = None,
                 sizer: Optional[PositionSizer] = None,
                 intratrade_model: Optional[IntratradeModel] = None) -> None:
        self.config = config
        self.generator = generator if generator is not None else build_generator(config.strategy)
        self.custom_sizer = sizer
        self.stages: list[ResolvedStage] = resolve_stages(config)
        self.account_rule = build_drawdown_rule(config.drawdown)
        needs_inside = self.account_rule.uses_intratrade or any(s.rule.uses_intratrade for s in self.stages)
        if intratrade_model is not None:
            self.intratrade_model: Optional[IntratradeModel] = intratrade_model
        elif needs_inside:
            self.intratrade_model = build_intratrade_model(config.intratrade, config.strategy)
        else:
            self.intratrade_model = None
        self.entropy = (config.random_seed if config.random_seed is not None
                        else int(np.random.SeedSequence().entropy))

    # ------------------------------------------------------------------ plumbing
    def _rng(self, stream: int, batch: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence(self.entropy, spawn_key=(stream, batch)))

    def _batch_sizes(self, n: int) -> list[int]:
        size = self.config.batch_size
        return [min(size, n - lo) for lo in range(0, n, size)]

    def _sizer(self, risk_per_trade: float) -> PositionSizer:
        return self.custom_sizer if self.custom_sizer is not None else FixedRiskSizer(risk_per_trade)

    def _inside(self, rule) -> Optional[IntratradeModel]:
        return self.intratrade_model if rule.uses_intratrade else None

    # ------------------------------------------------------------------ mode A
    def run_stages(self, n_simulations: Optional[int] = None) -> JourneyResult:
        """Mode A: simulate every trader through the sequential stages."""
        cfg = self.config
        n = int(n_simulations if n_simulations is not None else cfg.n_simulations)
        stages = self.stages
        result = JourneyResult.allocate(
            n, [s.name for s in stages], [s.profit_target for s in stages],
            [s.start_balance for s in stages], [s.transition for s in stages])
        progress = ProgressPrinter("Stage mode", n, cfg.show_progress)
        lo = 0
        for batch, size in enumerate(self._batch_sizes(n)):
            rng = self._rng(_STREAM_STAGES, batch)
            active = np.arange(size)                       # paths still in the journey
            state = self.generator.init_state(size, rng)
            prev_equity = prev_hwm = None
            for k, stage in enumerate(stages):
                if active.size == 0:
                    break
                entry = entry_state(stage, prev_equity, prev_hwm)
                seg = run_segment(
                    n_paths=active.size, start_equity=entry.start_equity, start_hwm=entry.start_hwm,
                    base_balance=entry.base_balance, baseline=entry.baseline,
                    level_offsets=[stage.profit_target], rule=stage.rule, generator=self.generator,
                    gen_state=state, sizer=self._sizer(stage.risk_per_trade),
                    max_trades=cfg.max_trades_per_stage, trades_per_day=cfg.strategy.trades_per_day,
                    rng=rng, intratrade=self._inside(stage.rule))
                cols = lo + active
                result.outcome[k, cols] = seg.outcome
                result.trades[k, cols] = seg.n_trades
                result.final_equity[k, cols] = seg.final_equity
                result.peak_equity[k, cols] = seg.peak_equity
                result.max_drawdown[k, cols] = seg.max_drawdown
                result.start_equity[k, cols] = entry.start_equity
                passed = seg.outcome == Outcome.TARGET
                active = active[passed]
                state = {key: values[passed] for key, values in seg.gen_state.items()}
                prev_equity, prev_hwm = seg.final_equity[passed], seg.final_hwm[passed]
            lo += size
            progress.update(lo)
        progress.close()
        return result

    # ------------------------------------------------------------------ mode B
    def run_continuous(self, multiples: Optional[Sequence[float]] = None,
                       horizon_trades: Optional[int] = None, max_trades: Optional[int] = None,
                       n_simulations: Optional[int] = None) -> ContinuousResult:
        """Mode B: one account, first-touch times of each profit multiple.

        ``horizon_trades`` is the reporting horizon (equity, peak and drawdown
        are captured after that many trades).  ``max_trades`` caps how long a
        surviving account keeps running in search of the higher multiples.
        """
        cfg = self.config
        n = int(n_simulations if n_simulations is not None else cfg.n_simulations)
        mults = tuple(sorted(float(m) for m in (multiples if multiples is not None else cfg.profit_multiples)))
        horizon = int(horizon_trades if horizon_trades is not None else cfg.strategy.horizon_trades)
        cap = max(int(max_trades if max_trades is not None else cfg.continuous_max_trades), horizon)
        balance = float(cfg.account_size)
        offsets = [(m - 1.0) * balance for m in mults]
        f32 = lambda: np.empty(n, dtype=np.float32)  # noqa: E731
        result = ContinuousResult(
            account_size=balance, multiples=mults, horizon_trades=horizon, max_trades=cap,
            outcome=np.empty(n, dtype=np.int8), lifetime_trades=np.empty(n, dtype=np.int32),
            first_hit=np.empty((len(mults), n), dtype=np.int32), final_equity=f32(), peak_equity=f32(),
            max_drawdown=f32(), horizon_equity=f32(), horizon_peak=f32(), horizon_max_drawdown=f32())
        progress = ProgressPrinter("Continuous mode", n, cfg.show_progress)
        lo = 0
        for batch, size in enumerate(self._batch_sizes(n)):
            rng = self._rng(_STREAM_CONTINUOUS, batch)
            seg = run_segment(
                n_paths=size, start_equity=balance, start_hwm=balance, base_balance=balance,
                baseline=balance, level_offsets=offsets, rule=self.account_rule,
                generator=self.generator, gen_state=self.generator.init_state(size, rng),
                sizer=self._sizer(cfg.strategy.risk_per_trade), max_trades=cap,
                trades_per_day=cfg.strategy.trades_per_day, rng=rng,
                intratrade=self._inside(self.account_rule), stop_at_top_from=horizon, snapshot_at=horizon)
            sl = slice(lo, lo + size)
            result.outcome[sl] = seg.outcome
            result.lifetime_trades[sl] = seg.n_trades
            result.first_hit[:, sl] = seg.first_hit
            result.final_equity[sl] = seg.final_equity
            result.peak_equity[sl] = seg.peak_equity
            result.max_drawdown[sl] = seg.max_drawdown
            result.horizon_equity[sl] = seg.snap_equity
            result.horizon_peak[sl] = seg.snap_peak
            result.horizon_max_drawdown[sl] = seg.snap_max_drawdown
            lo += size
            progress.update(lo)
        progress.close()
        return result

    # ------------------------------------------------------------------ traced paths
    def trace_stage(self, stage_index: int = 0, n_paths: int = 4_000, max_trades: int = 1_000) -> PathHistory:
        """Full trade-by-trade history of ``n_paths`` fresh attempts at one stage."""
        stage = self.stages[stage_index]
        rng = self._rng(_STREAM_TRACE, stage_index)
        balance = stage.start_balance
        seg = run_segment(
            n_paths=n_paths, start_equity=balance, start_hwm=balance, base_balance=balance,
            baseline=balance, level_offsets=[stage.profit_target], rule=stage.rule,
            generator=self.generator, gen_state=self.generator.init_state(n_paths, rng),
            sizer=self._sizer(stage.risk_per_trade), max_trades=min(max_trades, self.config.max_trades_per_stage),
            trades_per_day=self.config.strategy.trades_per_day, rng=rng,
            intratrade=self._inside(stage.rule), record_history=True)
        history = seg.history
        history.target_equity = balance + stage.profit_target
        history.label = stage.name
        return history

    def trace_continuous(self, n_trades: int, n_paths: int = 4_000) -> PathHistory:
        """Full history of ``n_paths`` accounts run for ``n_trades`` with no target."""
        cfg = self.config
        rng = self._rng(_STREAM_TRACE, 10_000)
        balance = float(cfg.account_size)
        seg = run_segment(
            n_paths=n_paths, start_equity=balance, start_hwm=balance, base_balance=balance,
            baseline=balance, level_offsets=[], rule=self.account_rule, generator=self.generator,
            gen_state=self.generator.init_state(n_paths, rng), sizer=self._sizer(cfg.strategy.risk_per_trade),
            max_trades=int(n_trades), trades_per_day=cfg.strategy.trades_per_day, rng=rng,
            intratrade=self._inside(self.account_rule), record_history=True)
        history = seg.history
        history.label = f"Continuous account, {n_trades} trades"
        return history

    # ------------------------------------------------------------------ raw strategy stream
    def losing_streaks(self, horizons: Sequence[int], n_paths: Optional[int] = None) -> dict[int, np.ndarray]:
        """Longest losing streak of the raw trade stream after each horizon.

        This looks at the strategy alone (no account, no drawdown), so it shows
        the streak risk the strategy carries regardless of when an account
        would have been stopped.  Returns ``{horizon: max streak per path}``.
        """
        n = int(n_paths if n_paths is not None else min(self.config.n_simulations, 200_000))
        wanted = sorted({int(h) for h in horizons if int(h) >= 0})
        out = {h: np.zeros(n, dtype=np.int16) for h in wanted}
        lo = 0
        for batch, size in enumerate(self._batch_sizes(n)):
            rng = self._rng(_STREAM_STREAKS, batch)
            state = self.generator.init_state(size, rng)
            current = np.zeros(size, dtype=np.int16)
            longest = np.zeros(size, dtype=np.int16)
            for t in range(1, (wanted[-1] if wanted else 0) + 1):
                loss = self.generator.sample(state, rng, size) < 0
                current = np.where(loss, current + 1, 0).astype(np.int16)
                np.maximum(longest, current, out=longest)
                if t in out:
                    out[t][lo:lo + size] = longest
            lo += size
        return out


def simulate_journey(config: SimulationConfig, **engine_kwargs) -> JourneyResult:
    """Convenience wrapper: run Mode A for ``config``."""
    return MonteCarloEngine(config, **engine_kwargs).run_stages()


def simulate_continuous(config: SimulationConfig, **engine_kwargs) -> ContinuousResult:
    """Convenience wrapper: run Mode B for ``config``."""
    return MonteCarloEngine(config, **engine_kwargs).run_continuous()
