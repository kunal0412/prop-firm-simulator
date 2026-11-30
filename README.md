# Prop Firm Simulator

[![tests](https://github.com/kunal0412/prop-firm-simulator/actions/workflows/tests.yml/badge.svg)](https://github.com/kunal0412/prop-firm-simulator/actions/workflows/tests.yml)

**What is the real probability of passing a prop-firm challenge and reaching the first payout?**
A vectorised Monte Carlo engine that simulates up to millions of accounts under a firm's actual rules (profit
targets per stage, a trailing drawdown that ratchets up behind every equity high), checked against an exact
dynamic-programming solution. 149 tests.

**The headline finding for a typical setup** ($50k account, $2k trailing drawdown, 75% win rate at 1:0.6 reward/risk,
$250 risk, 1.5 trades a day): the edge is real (+0.20R a trade) and the drawdown rarely kills the account, with
96.7% of accounts eventually completing all three stages. But only **2.1%** do it within the 20-day windows,
because +$3,000 at +$50 a trade needs about 60 trades. **The binding constraint is time, not drawdown.**

| | No time limit | Inside 20 days (30 trades) |
|---|---|---|
| Pass Step 1 (+$3,000) | 98.17% | 5.75% |
| Complete all stages | 96.67% | 2.12% |

The exact lattice solver agrees with the simulation to within 0.02 percentage points on every stage.

![sample paths](prop_monte_carlo/example_output/05_sample_paths.png)

**What makes it more than a coin-flip simulator**
- Path-dependent trailing drawdown (end-of-trade, end-of-day, intraday on unrealised P&L, lock levels, static).
- Sequential stages simulated per account, so conditional pass rates are measured, not multiplied.
- Exact dynamic-programming oracle for the basic model; brute-force enumeration checks the oracle; the vectorised
  kernel is checked trade-for-trade against a plain Python loop; the suite was mutation-tested.
- Swappable trade models: independent, Markov streaks, regime switching, decaying edge, bootstrapped real trades.
- Sensitivity heatmaps and the economic questions: accounts needed per payout, expected net per day, the risk per
  trade that maximises the chance of a payout.

---

## prop_monte_carlo: technical documentation

A vectorised Monte Carlo engine that answers one question: **given a strategy (win rate, reward:risk,
risk per trade, trade frequency) and a prop firm's rules (profit targets, trailing drawdown), what is the
probability of actually getting through the challenge and reaching the first payout?**

It simulates up to millions of independent traders, tracks the trailing drawdown *path by path*, and reports
pass / fail probabilities, time to target, drawdown and equity distributions, sensitivity heatmaps and
sample equity curves.  It is built to be reused: the strategy, the drawdown rule, the stage structure,
the intratrade model and the position sizing are all swappable.

Python 3.11+, NumPy and Matplotlib only (no seaborn).

---------------------------------------------------------------------------------------------------

## 1. Quick start

Run everything from the folder that **contains** the `prop_monte_carlo/` directory.

```bash
pip install -r prop_monte_carlo/requirements.txt

# The 50K example (100,000 simulations, seed 42) -> report + charts + CSV in ./output
python -m prop_monte_carlo.main

# Your own numbers, a million simulations, a different seed
python -m prop_monte_carlo.main --config prop_monte_carlo/example_config.json --simulations 1000000 --seed 7

# Advanced mode: the trailing drawdown also follows unrealised profit inside each trade
python -m prop_monte_carlo.main --config prop_monte_carlo/example_config_intraday.json

# Unit tests
python -m pytest prop_monte_carlo/tests -q
```

| CLI flag | Meaning |
|---|---|
| `--config FILE` | JSON configuration (default: the built-in 50K example) |
| `-n`, `--simulations N` | number of simulated traders (overrides the config) |
| `--seed N` | random seed (overrides the config) |
| `-o`, `--output-dir DIR` | where `report.txt`, the PNG charts and `sensitivity_results.csv` are written |
| `--no-plots`, `--no-sweeps`, `--no-paths`, `--no-economics` | skip charts / heatmap sweeps / sample-path tables / the what-if section |
| `--sweep-simulations N` | simulations per heatmap cell (default 20,000) |
| `-q` | no progress indicator |

---------------------------------------------------------------------------------------------------

## 2. What the example says

For `ACCOUNT_SIZE = 50,000`, `TRAILING_DD = 2,000`, `WIN_RATE = 0.75`, `RR = 0.60`, `RISK = 250`,
1.5 trades/day x 20 days, stages +3,000 / +2,000 / +500 (100,000 simulations, seed 42):

| | No time limit | Inside 20 days (30 trades) |
|---|---|---|
| Pass Step 1 (+3,000) | 98.17% | 5.75% |
| Pass Step 2 (+2,000), given Step 1 | 98.79% | 39.42% |
| Pass First Payout (+500), given Step 2 | 99.67% | 94.72% |
| **Complete all stages** | **96.67%** | **2.12%** (every stage inside its own horizon) |
| Fail somewhere | 3.33% | - |

Exact lattice solver agrees with the simulation to within 0.02 percentage points on every stage.
Left running, 26.1% of accounts breach before reaching 2.0x (P(reach 2.0x) = 73.9%).

**Binding constraint is time, not drawdown:** the edge is real (+0.20R) but small per trade, so reaching +3,000
takes a median of 55 trades (37 days) against a 30-trade horizon.

Two numbers are reported side by side everywhere, and they answer different questions:

* **No time limit** - what the strategy and the trailing drawdown alone do to you.
* **Within the horizon** - the same event must also happen inside `trades_per_day x trading_days` trades.

Expected value and probability of success are **not** the same thing.  The strategy has +0.20R of edge per
trade, yet (a) it cannot finish a +$3,000 stage inside 30 trades more than ~6% of the time, because +$3,000 at
+$50 per trade needs about 60 trades, and (b) a trailing drawdown that ratchets up behind every equity high ends
a profitable-edge run whenever losses cluster.  The report prints both, together with the exact answer for
the basic model so you can see the simulation is not off.

---------------------------------------------------------------------------------------------------

## 3. Project layout

```
prop_monte_carlo/
    __init__.py
    config.py          dataclasses, validation, JSON loading, with_overrides(), the built-in example
    models.py          result containers (SegmentResult, JourneyResult, ContinuousResult, PathHistory, SamplePath)
    strategy.py        TradeGenerator abstraction + Bernoulli / Discrete / Markov / Regime / Scheduled /
                       Empirical / Scripted generators; PositionSizer abstraction + sizers
    risk.py            DrawdownRule variants (static, trailing end-of-trade / end-of-day / intraday, lock level)
                       and the intratrade MFE / MAE models (excursion, bridge, empirical)
    stages.py          sequential stage resolution, reset / carry transitions, trade -> trading-day calendar
    kernel.py          the vectorised simulation kernel (one call = one stage or one continuous account)
    simulator.py       MonteCarloEngine: batching, seeding, progress, Mode A (stages) and Mode B (continuous)
    exact.py           exact dynamic-programming solution of the basic model (validation oracle)
    analytics.py       every statistic (pure functions on result objects - no printing, no plotting)
    paths.py           picks the best / median / worst-surviving / typical-failed sample paths
    report.py          plain-text report formatting
    visualization.py   matplotlib charts
    sensitivity.py     2-D / 1-D sweeps, named scenarios, optimisers, CSV export
    main.py            command-line program
    example_config.json            the 50K example
    example_config_intraday.json   the same with the intraday trailing drawdown + MFE/MAE model
    example_output/    a real run (report.txt, charts, CSV)
    tests/             test_simulator.py, test_trailing_drawdown.py, test_stages.py, test_statistics.py,
                       test_config.py, test_outputs.py, helpers.py
    README.md
    requirements.txt
```

---------------------------------------------------------------------------------------------------

## 4. The mathematical model

**Trades.**  Every trade result is an R-multiple.  In the basic model trades are independent:

```
R = +b   with probability p          (b = reward_risk_ratio, p = win_rate)
R = -1   with probability 1 - p
```

With `$ρ` risked per trade the dollar result is `ρ·R` (a loss is -$250 and a win is +$150 for ρ = 250, b = 0.60).

```
Expected R              E[R] = p·b - (1 - p)
Expected $ per trade    ρ · E[R]
Breakeven win rate      p* = 1 / (1 + b)           (E[R] = 0 exactly at p*)
Expected P&L, N trades  N · ρ · E[R]                (ignores the drawdown)
```

For the example: E[R] = 0.75·0.6 - 0.25 = **+0.20R = +$50**, p* = 1/1.6 = **62.5%**.

**Equity, high-water mark and the trailing threshold (path dependent).**  After trade `t`

```
E_t = E_{t-1} + ρ · R_t                      closed-trade equity            (E_0 = account size)
H_t = max(H_{t-1}, E_t)                      high-water mark (peak equity)  (H_0 = E_0)
T_t = H_t - D                                trailing threshold             (D = trailing drawdown)
```

The account fails at the first `t` with `E_t <= T_t`.  `T_t` is a function of the **whole history** through
`H_t`, not of the starting balance: the same equity of $50,500 has a threshold of $48,500 on one path and
$50,000 on a path that once touched $52,000.  Neither `E_t` nor `H_t` alone is a Markov process, but the pair is,
and that pair is what the kernel carries for every simulated trader.  Equivalently, the drawdown `H_t - E_t` is
a random walk reflected at 0 and absorbed at `D`.

Worked example (the brief's): start $50,000, D = $2,000 -> threshold $48,000.  Equity $50,500 -> $48,500.
Equity $51,500 -> $49,500.  A fall from $51,500 to $49,400 breaches $49,500 and the account fails.

**Stages.**  Stage `k` has a profit target `G_k`.  It ends at the first of

* **pass:**  `E_t >= (stage start equity) + G_k`  (and no breach on that trade)
* **fail:**  `E_t <= T_t`
* **unresolved:** the trade cap (`max_trades_per_stage`, default 10,000) is reached - practically never with positive edge.

Stages are simulated **sequentially per trader**: a path enters stage `k+1` only if it actually passed stage `k`,
and its trade stream continues (so any streak / regime state carries across the stage boundary).  Reported are

```
P(pass k | entered k)   P(fail k | entered k)   P(complete) = Π_k P(pass k | passed all earlier stages)
```

Probabilities are never multiplied as if stages were independent unless that is what the simulation shows.
(For `reset` stages and i.i.d. trades the stages *are* statistically independent - the tests confirm that the
product of the exact stage probabilities matches the sequential simulation - but that is a result, not an input,
and it stops being true for carried accounts, lock levels, regimes or streaks.)

**Time.**  Trade `i` takes place on day `ceil(i / trades_per_day)`: at 1.5 trades/day the days hold 1, 2, 1, 2, ...
trades, and 30 trades take exactly 20 days.  The planning horizon is `min(floor(trades_per_day x trading_days),
maximum_number_of_trades)`.  A stage's "days to target" is the day of its last trade (floored at
`min_trading_days` if set).

**Left running, a trailing drawdown always wins eventually.**  With no lock level, every new equity high starts a
fresh excursion that can end in a breach, so for any positive edge the chance of *ever* breaching tends to 1 as the
horizon grows.  What matters is whether the target arrives first - this is why "probability of reaching +100% before
the drawdown" is 74% for the example and not 100%.

**Exact check.**  For independent win/loss trades the pair (high-water mark, drawdown) lives on a lattice (cents
divided by the gcd of the win and loss amounts).  `exact.py` pushes the exact probability mass through it, giving
P(pass), P(fail) and the distribution of the trade on which each happens, with no sampling error.  The report prints
it as "Exact pass probability (check)"; a unit test also checks it against brute-force enumeration of every
win/loss sequence.

---------------------------------------------------------------------------------------------------

## 5. Assumptions (read these before trusting a number)

1. **Fixed R-multiples.**  A loss is exactly -1R and a win exactly +bR: no slippage, partial exits, gaps,
   commissions or spread.  Relax with `DiscreteTradeGenerator` / `EmpiricalTradeGenerator`.
2. **Independent trades** by default.  Streaks, autocorrelation, regimes, decaying edge and bootstrapped real
   trades are available as generators (section 6).
3. **Fixed dollar risk** per trade, whatever the equity or the remaining cushion.  Other sizing rules plug in
   through `PositionSizer`.
4. **Breach rule:** a breach happens when equity is at or below the threshold ("touch = fail", the strict reading
   of the spec).  Set `"breach_inclusive": false` for "fail only when strictly below".
5. **Closed-trade equity** drives the high-water mark in the basic mode.  Intraday trailing is the advanced mode.
6. **A stage starts a fresh account** (balance and threshold reset) by default - the way multi-step challenges and a
   funded account are normally set up.  `"transition": "carry"` makes a stage continue the previous account instead.
   With the plain trailing rule the two are statistically identical, because a stage is always passed on a new equity
   high; they differ for static drawdowns and lock levels.
7. **Each stage starts on a fresh trading day**, so day counts restart at the first trade of a stage.
8. **"First Payout"** is modelled as one more profit-target stage.  Payout schedules, profit splits beyond a flat
   percentage, scaling plans, daily loss limits, consistency rules and minimum-profitable-days rules are **not**
   modelled (`min_trading_days` only affects the day count).
8. **Intratrade model** (advanced mode) is a deliberately simple parametric MFE / MAE model: a winner dips by its
   MAE before reaching target, a loser pops by its MFE before being stopped, and a path that touches the threshold
   is liquidated *at the threshold*.  Replace it with real excursion data using `EmpiricalIntratradeModel`.
9. **Economics** use only the three numbers in the `economics` block (fee per attempt, payout value, profit split).
   They default to fee 0 and payout = the last stage's target: **replace them with your firm's numbers** before
   reading anything into the "net per day" figures.
10. Random numbers come from NumPy's `Generator` (PCG64).  A seed reproduces a run exactly for the same NumPy
    version, number of simulations and `batch_size`.

---------------------------------------------------------------------------------------------------

## 6. Changing parameters

### 6.1 JSON configuration

Edit a copy of `example_config.json`:

```json
{
  "account_size": 50000,
  "initial_trailing_drawdown": 2000,
  "win_rate": 0.75,
  "reward_risk_ratio": 0.60,
  "risk_per_trade": 250,
  "trades_per_day": 1.5,
  "trading_days": 20,
  "maximum_number_of_trades": 30,
  "number_of_simulations": 100000,
  "random_seed": 42,
  "drawdown": {"mode": "trailing_eot", "breach_inclusive": true, "lock_offset": null},
  "stages": [
    {"name": "Step 1",       "profit_target": 3000},
    {"name": "Step 2",       "profit_target": 2000},
    {"name": "First Payout", "profit_target": 500}
  ],
  "profit_multiples": [1.02, 1.05, 1.10, 1.20, 1.50, 2.00],
  "economics": {"challenge_fee": 0, "payout_amount": null, "profit_split": 1.0}
}
```

| Field | Meaning |
|---|---|
| `account_size` | starting balance |
| `initial_trailing_drawdown` | the trailing drawdown amount `D` |
| `win_rate`, `reward_risk_ratio`, `risk_per_trade` | the strategy (`reward_risk_ratio` 0.60 means 1:0.60) |
| `trades_per_day`, `trading_days`, `maximum_number_of_trades` | the horizon: `min(floor(tpd x days), max trades)` |
| `number_of_simulations`, `random_seed`, `batch_size` | run size, reproducibility, memory per batch (default 100,000) |
| `drawdown.mode` | `trailing_eot` (default), `trailing_eod`, `trailing_intraday`, `static` |
| `drawdown.lock_offset` | stop trailing once the threshold reaches `start + lock_offset` (0 = locks at breakeven) |
| `drawdown.breach_inclusive` | `true`: touching the threshold fails; `false`: only strictly below |
| `stages[]` | `name`, `profit_target`, and optional `start_balance`, `drawdown {...}`, `risk_per_trade`, `max_trades` (this stage's horizon), `min_trading_days`, `transition` (`reset` / `carry`) |
| `profit_multiples` | account multiples for the continuous mode (1.10 = +10%) |
| `intratrade` | MFE / MAE parameters used by `trailing_intraday` (see `example_config_intraday.json`) |
| `max_trades_per_stage`, `continuous_max_trades` | safety caps on how long one path may run (defaults 10,000 / 20,000) |
| `economics` | `challenge_fee`, `payout_amount` (null = last stage's target), `profit_split` |

Every value is validated; a bad input raises `ConfigError` naming the field.

### 6.2 Python API

```python
from prop_monte_carlo.config import example_config, with_overrides
from prop_monte_carlo.simulator import MonteCarloEngine
from prop_monte_carlo.analytics import journey_statistics, continuous_statistics

cfg = with_overrides(example_config(), n_simulations=200_000, win_rate=0.72, risk_per_trade=300)
engine = MonteCarloEngine(cfg)

stats = journey_statistics(engine.run_stages(), cfg)           # Mode A: sequential stages
step1 = stats.stages[0]
print(step1.p_pass, step1.p_pass_within, step1.trades_to_pass.median, stats.p_complete)

cont = continuous_statistics(engine.run_continuous(), cfg)     # Mode B: one account, multiples
print([(m.multiple, round(m.p_reach, 4)) for m in cont.multiples])
```

Run Mode B for a different number of trades with `engine.run_continuous(horizon_trades=250)` (or set
`maximum_number_of_trades` in the config), and with other multiples via `multiples=(1.1, 1.3, 3.0)`.

### 6.3 Other drawdown rules

```python
from prop_monte_carlo.config import DrawdownConfig
DrawdownConfig(amount=2000, mode="trailing_eot")                  # trails closed-trade equity (default)
DrawdownConfig(amount=2000, mode="trailing_eod")                  # trails the end-of-day high only
DrawdownConfig(amount=2000, mode="trailing_intraday")             # unrealised peaks move the threshold
DrawdownConfig(amount=2000, mode="trailing_eot", lock_offset=0)   # trails until the threshold hits the start balance
DrawdownConfig(amount=2000, mode="static")                        # fixed at start - 2,000
DrawdownConfig(amount=2000, breach_inclusive=False)               # fail only when strictly below
```

A new firm variant is a subclass of `risk.DrawdownRule` with `on_close()` (how the high-water mark moves after a
closed trade) and, if needed, `on_unrealized()` / `threshold()`; register it in `build_drawdown_rule()`.

### 6.4 Other trade models and position sizing

```python
from prop_monte_carlo.strategy import (MarkovTradeGenerator, EmpiricalTradeGenerator, RegimeSwitchingTradeGenerator,
                                       ScheduledWinRateGenerator, BufferFractionSizer)

# streaks: lag-1 autocorrelation of outcomes
gen = MarkovTradeGenerator.from_autocorrelation(win_rate=0.75, autocorrelation=0.15, reward_r=0.60)
# your own trade history in R, resampled in blocks of 3 to keep streakiness
gen = EmpiricalTradeGenerator(my_r_multiples, block_length=3)
# two market regimes: (win rate, reward R) each, with a transition matrix
gen = RegimeSwitchingTradeGenerator([(0.82, 0.5), (0.55, 0.9)], [[0.95, 0.05], [0.10, 0.90]])

engine = MonteCarloEngine(cfg, generator=gen)                               # custom trade model
engine = MonteCarloEngine(cfg, generator=gen, sizer=BufferFractionSizer(0.10, min_risk=50, max_risk=300))
stats = journey_statistics(engine.run_stages(), cfg, include_exact=False)   # the exact check only covers the basic model
```

To write your own, subclass `strategy.TradeGenerator`: implement `sample(state, rng, n)` returning `n` R-multiples
(and `init_state()` if it needs per-path memory such as the previous result).  The engine never assumes binary
outcomes, so variable reward, variable R:R and partial exits are just different return values.

### 6.5 Intratrade (unrealised P&L) model

`trailing_intraday` needs an `IntratradeModel`.  The default is `ExcursionIntratradeModel`, configured from the
`intratrade` block (`intratrade_steps`, `mfe_distribution` / `mfe_params`, `mae_distribution` / `mae_params`,
`maximum_unrealized_profit`, `maximum_unrealized_loss`).  To use real excursion data:

```python
from prop_monte_carlo.risk import EmpiricalIntratradeModel
model = EmpiricalIntratradeModel(winner_mae_r=[0.1, 0.35, 0.2], loser_mfe_r=[0.05, 0.4, 0.15])
from prop_monte_carlo.config import with_overrides
cfg_intraday = with_overrides(cfg, drawdown_mode="trailing_intraday")
engine = MonteCarloEngine(cfg_intraday, intratrade_model=model)
```

Any subclass of `risk.IntratradeModel` works: it only has to return, for each trade, a few unrealised marks (in R)
that occur before the trade closes.

### 6.6 Parameter sweeps and the economic questions

```python
from prop_monte_carlo.sensitivity import sweep_2d, sweep_1d, compare_scenarios, optimize_parameter
from prop_monte_carlo import visualization as viz

grid = sweep_2d(cfg, "win_rate", [0.60, 0.65, 0.70, 0.75, 0.80, 0.85],
                     "reward_risk_ratio", [0.40, 0.50, 0.60, 0.75, 1.00, 1.25, 1.50], n_simulations=50_000)
grid.grid("p_complete")                                    # numpy matrix, rows = R:R, columns = win rate
viz.save_figure(viz.plot_heatmap(grid, "p_complete"), "winrate_x_rr.png")
grid.to_csv("winrate_x_rr.csv")                            # every metric for every cell
```

Sweepable parameters: `win_rate`, `reward_risk_ratio`, `risk_per_trade`, `trailing_drawdown`, `trades_per_day`,
`trading_days`, `maximum_number_of_trades`, `account_size` and `trades_per_month` (= the horizon in trades).
Metrics per cell: `p_pass_stage1`, `p_pass_stage1_within`, `p_complete`, `p_complete_within`, `p_fail`,
`p_breach_horizon`, `expected_final_profit`, `median_trades_stage1`, `median_trades_journey`, `accounts_per_payout`,
`net_per_attempt`, `net_per_day` and a few more (`sensitivity.METRICS`).

| Question | Call |
|---|---|
| Risk per trade that maximises the chance of the first payout? | `optimize_parameter(cfg, "risk_per_trade", [100,150,200,250,300,400,500], "p_complete_within")` |
| Best expected payout per day with failure probability <= 10%? | `optimize_parameter(cfg, "risk_per_trade", [...], "net_per_day", "p_fail", 0.10)` |
| 70% -> 75% win rate? 1:0.6 -> 1:0.8 R:R? 1 vs 2 trades/day? | `compare_scenarios(cfg, {"WR70": {"win_rate": .70}, "WR75": {"win_rate": .75}, ...})` |
| Challenge accounts per successful payout? | `journey_statistics(...).accounts_per_payout` (= 1 / P(complete)) |
| Positive expectancy but still fails? | `stats.p_fail`, and the "EXPECTED VALUE vs PROBABILITY OF SUCCESS" block of the report |
| Best survival-adjusted combination of WR, R:R, risk? | `sweep_2d(...).best("net_per_day")` (or any metric) |

The report already answers all of these for the base case (section "ECONOMIC / PROP-FIRM QUESTIONS").
`net_per_day` is *expected net profit per trading day of attempts* = (P(complete) x payout - fee) / average days per
attempt - meaningful only with your real `economics` inputs.

---------------------------------------------------------------------------------------------------

## 7. Output files

| File | Content |
|---|---|
| `report.txt` | the full text report (also printed to the console) |
| `01_final_pnl.png` | distribution of the account's P&L after the horizon |
| `02_max_drawdown.png` | distribution of the maximum drawdown (with the limit marked) |
| `03_trades_to_target.png` | trades needed to pass each stage |
| `04_peak_equity.png` | distribution of peak equity |
| `05_sample_paths.png` | best / median / worst-surviving / typical-failed path with peak and trailing threshold |
| `06_pass_fail_paths.png` | many simulated equity curves, passes against failures |
| `09_multiples.png` | probability of reaching each account multiple |
| `10_resolution_over_time.png` | cumulative share of attempts passed / failed by trade N |
| `heatmap_*_pass.png`, `heatmap_*_pass_in_horizon.png`, `heatmap_*_dd.png`, `heatmap_drawdown_x_risk_*.png` | pass-probability and drawdown-probability heatmaps for win rate x R:R, risk x win rate, risk x R:R, trades/month x risk, drawdown x risk |
| `sensitivity_results.csv` | every metric of every sweep cell |

The sample-path tables in `report.txt` list, for each path, the trade number, equity, peak equity, trailing
threshold, drawdown, trade result and cumulative R.

---------------------------------------------------------------------------------------------------

## 8. Example output

From `example_output/report.txt` (the 50K example, 100,000 simulations, seed 42):

```
STRATEGY
------------------------------------------------------------------------------
  Win Rate:                                        75.0%
  Reward/Risk:                                    1:0.60
  Risk/Trade:                                       $250
  Win / Loss per trade:                    +$150 / -$250
  Expected Value:                                 +0.20R
  Expected P&L/Trade:                               +$50
  Breakeven WR:                                    62.5%
  Horizon:                          20 days x 1.5/day = 30 trades
  Expected P&L over horizon:        +$1,500 (ignores drawdown)

STEP 1
------------------------------------------------------------------------------
  Target:                                                +$3,000
  Account / drawdown / risk:               $50,000 / $2,000 / $250
                                                   No time limit  Within 20 days (30 trades)
  Probability of Passing:                                 98.17%                       5.75%
  Probability of Failing:                                  1.83%                       0.34%
  Unresolved / still open:                                 0.00%                      93.91%
  Exact pass probability (check):                         98.16%                       5.74%
  95% CI for passing:                           98.09% to 98.25%
  Median Trades:                                              55
  Median Days:                                                37
  Trades to pass: median 55, mean 59.6, 5th-95th pct 28-108
  Days to pass:   median 37, mean 40.1, 5th-95th pct 19-72

STEP 2  [given the previous stage was passed; n = 98,171]
------------------------------------------------------------------------------
  Target:                                                +$2,000
  Account / drawdown / risk:               $50,000 / $2,000 / $250
                                                   No time limit  Within 20 days (30 trades)
  Probability of Passing:                                 98.79%                      39.42%
  Probability of Failing:                                  1.21%                       0.37%
  Unresolved / still open:                                 0.00%                      60.22%
  Exact pass probability (check):                         98.76%                      39.25%
  95% CI for passing:                           98.72% to 98.86%
  Median Trades:                                              35
  Median Days:                                                24
  Trades to pass: median 35, mean 40.0, 5th-95th pct 16-80
  Days to pass:   median 24, mean 27.0, 5th-95th pct 11-54

FIRST PAYOUT  [given the previous stage was passed; n = 96,988]
------------------------------------------------------------------------------
  Target:                                                  +$500
  Account / drawdown / risk:               $50,000 / $2,000 / $250
                                                   No time limit  Within 20 days (30 trades)
  Probability of Passing:                                 99.67%                      94.72%
  Probability of Failing:                                  0.33%                       0.18%
  Unresolved / still open:                                 0.00%                       5.10%
  Exact pass probability (check):                         99.66%                      94.69%
  95% CI for passing:                           99.63% to 99.71%
  Median Trades:                                               6
  Median Days:                                                 4
  Trades to pass: median 6, mean 10.8, 5th-95th pct 4-30
  Days to pass:   median 4, mean 7.5, 5th-95th pct 3-20

OVERALL
------------------------------------------------------------------------------
  Probability of completing all stages:
    no time limit                           96.67%   (95% CI 96.56% to 96.78%)
    every stage inside its horizon           2.12%
    whole journey inside one horizon         0.00%
  Probability of failing somewhere:          3.33%
    breached during Step 1                   1.83%
    breached during Step 2                   1.18%
    breached during First Payout             0.32%
  Unresolved at the trade cap:               0.00%
  Trades per completed journey: median 105, mean 110.4, 5th-95th pct 64-174
  Days per completed journey:   median 71, mean 74.5, 5th-95th pct 44-117
  Accounts needed per payout:                 1.03

CONTINUOUS ACCOUNT  (one account, no stages)
------------------------------------------------------------------------------
  Probability of reaching        before DD  within 30 trades  median trades  median days
  +2% ($51,000):                    99.38%            80.75%             15           10
  +5% ($52,500):                    98.46%            21.48%             46           31
  +10% ($55,000):                   96.92%             0.00%             92           62
  +20% ($60,000):                   93.97%             0.00%            192          128
  +50% ($75,000):                   85.89%             0.00%            484          323
  +100% ($100,000):                 73.90%             0.00%            974          650
  DD breach within 30 trades:                0.34%
  DD breach before the top multiple:        26.10%
  Still running at the trade cap:            0.00%
  'before DD' = touched before any breach, with no time limit.
```

The full report additionally contains the run statistics blocks, losing-streak table, economics, four sample paths,
the economic what-if answers and the sensitivity grids.

---------------------------------------------------------------------------------------------------

## 9. Performance

Measured on a 2-core cloud container (no tuning):

| Simulations | Core run (stages + continuous) | Peak memory |
|---|---|---|
| 100,000 | 3.5 s (48 s including sweeps and all charts) | - |
| 1,000,000 | 34.6 s | 242 MB |
| 5,000,000 | 164.9 s | 820 MB |

The Python loop runs over trade *steps*, never over individual accounts; every operation inside it is a NumPy
operation on all still-alive paths, and finished paths are compacted away so long runs do not pay for dead ones.
Work is done in batches of `batch_size` simulations, so working memory is bounded by the batch (a few tens of MB);
the stored results are compact (int8 / int32 / float32) - roughly 120 bytes per simulated trader for a 3-stage
journey plus the continuous account.  A progress line is printed to stderr (`-q` silences it).

---------------------------------------------------------------------------------------------------

## 10. Tests

```bash
python -m pytest prop_monte_carlo/tests -q
```

149 tests, about 35 seconds.  The suite passes on Python 3.11 and 3.13.  They cover trailing-threshold arithmetic (including the brief's 50,000 / 50,500 / 51,000 /
50,000 / 49,000 path and the 51,500 -> 49,400 fall), breach detection exactly at / just above / just below the
threshold, peak updates, win / loss P&L, profit-target detection (including a target reached on the trade that moves
the threshold), stage transitions and conditional probabilities, failure-before-target and target-before-failure,
R:R expectancy, every edge case in the brief, reproducibility with a fixed seed, and the statistics.

Correctness is also checked against independent oracles: the vectorised kernel must match a plain per-path Python loop
trade for trade on thousands of random paths; the exact lattice solver must match brute-force enumeration of every
win/loss sequence; and the simulation must agree with the exact solution within sampling error.  The suite was
mutation-checked: deliberately breaking the trailing rule, the touch-equals-fail rule, the breach-priority rule, the
compaction bookkeeping and the stage-gating each makes tests fail.

---------------------------------------------------------------------------------------------------

## 11. Known limitations

* The exact solver and its "check" lines cover the basic model only (independent fixed-size trades, end-of-trade or
  static drawdown, no lock level).  Everything else is simulation.
* The streak table describes the **strategy's raw trade stream** (before any account rule), which is the quantity you
  can compare with your own trade log.  It is not conditioned on the account still being alive.
* Prop-firm rule sets differ in details this engine does not model (daily loss limits, consistency rules, minimum
  trading days for the *target*, news restrictions, scaling).  The drawdown / target / stage core is the part that
  is generic; check your firm's exact wording of how its trailing drawdown moves (closed equity, end of day or intraday)
  and pick the matching mode.
* The simplified intratrade model is an assumption, not data.  If your firm trails on unrealised P&L, its results
  deserve to be rerun with your real MFE / MAE statistics.
