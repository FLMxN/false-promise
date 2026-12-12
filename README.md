<div align="center">

<img src="assets/false-promise.svg" alt="False Promise logo" style="width:35%; height:auto;">

# False Promise

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=for-the-badge&logo=opensourceinitiative&logoColor=cdd6f4" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/Rust-2024-orange?style=for-the-badge&logo=rust&logoColor=white" alt="Rust Version">
  <img src="https://img.shields.io/badge/Julia-1.13-9558B2?style=for-the-badge&logo=julia&logoColor=white" alt="Julia Version">
  <img src="https://img.shields.io/badge/status-rolling-pink?style=for-the-badge" alt="Rolling">
  <a href="https://github.com/FLMxN/false-promise/stargazers"><img src="https://img.shields.io/github/stars/FLMxN/false-promise?style=for-the-badge&logo=github&logoColor=cdd6f4&label=stars&labelColor=181825&color=f9e2af" alt="GitHub Stars"></a>
</p>

Open-source quantitative finance research tool for NASDAQ via Yahoo Finance data, powered by Rust and Julia.

> "The odds are with us. *Or are they*?" — ***Oracle, Dota 2***

</div>

> [!WARNING]
> False Promise is experimental research software, not a trading system or financial advice. Market data may be incomplete, and model outputs are, in essence, unvalidated estimates. Manage your money mindfully.

## Table of contents

- [Overview](#overview)
  - [Pipeline at a glance](#pipeline-at-a-glance)
- [Project layout](#project-layout)
- [Requirements](#requirements)
  - [Rust](#rust)
  - [Julia](#julia)
  - [Install Julia packages](#install-julia-packages)
  - [Configure Julia path](#configure-julia-path)
- [Quick start](#quick-start)
  - [Run predictions](#run-predictions)
  - [Logging](#logging)
  - [Demo agent](#demo-agent)
    - [Backtest](#backtest)
    - [Walk-forward](#walk-forward)
    - [Walk-forward guard](#walk-forward-guard)
    - [Ether mode (checkpoint on the finest candles)](#ether-mode-checkpoint-on-the-finest-candles)
    - [Strategy mode (finest candles)](#strategy-mode-finest-candles)
    - [Live dashboard](#live-dashboard)
- [How it works](#how-it-works)
- [Market data](#market-data)
  - [Ticker classification](#ticker-classification)
  - [Completed candles](#completed-candles)
- [Features and target](#features-and-target)
  - [Feature set](#feature-set)
  - [Prediction target](#prediction-target)
- [Model and inference](#model-and-inference)
  - [Training and feature scaling](#training-and-feature-scaling)
  - [Symbolic-regression search](#symbolic-regression-search)
  - [Position signal](#position-signal)
  - [Reported diagnostics](#reported-diagnostics)
- [Checkpoints and output](#checkpoints-and-output)
  - [Model cache](#model-cache)
  - [Market passport](#market-passport)
- [Tests](#tests)
- [License](#license)

## Overview

False Promise is an experimental **market-research pipeline**. It fetches completed candles from Yahoo Finance, prepares a volatility-scaled dataset, and uses Julia's symbolic-regression engine to search for a candidate equation. Rust evaluates that equation against the latest completed candle and reports a bounded position signal with research diagnostics.

### Pipeline at a glance

| Stage | Component | Responsibility |
|---|---|---|
| **1 · Data** | Yahoo Finance | Supplies quotes and historical candles |
| **2 · Features** | Rust | Validates candles and builds the training dataset |
| **3 · Search** | Julia | Searches for a symbolic equation and calculates model metrics |
| **4 · Inference** | Rust | Evaluates the equation and reports the latest prediction |

Rust and Julia communicate using JSON over standard input and output:

```text
Yahoo Finance → Rust data pipeline → Julia symbolic regression
                         ↑                    ↓
                   prediction ← equation and model metrics
```

The Julia entry point is [`src/engine.jl`](src/engine.jl). It uses [`src/mathtools.jl`](src/mathtools.jl) and [`src/chaintools.jl`](src/chaintools.jl); the Rust application and market-passport renderer live in [`src/main.rs`](src/main.rs) and [`src/graph.rs`](src/graph.rs).

## Project layout

- [`src/lib.rs`](src/lib.rs) — shared pipeline: data fetching, feature engineering, checkpoint validation, and inference context.
- [`src/main.rs`](src/main.rs) — command-line pipeline that discovers a model and writes a market passport.
- [`src/bin/agent.rs`](src/bin/agent.rs) — demo agent that trades a frozen checkpoint on a simulated account.
- [`src/paper.rs`](src/paper.rs) — paper-trading state, settlement, and cost-gate math.
- [`src/dashboard.rs`](src/dashboard.rs) — local HTTP dashboard for the demo agent.
- [`src/engine.jl`](src/engine.jl) — Julia model discovery and in-/out-of-sample metrics.
- [`src/mathtools.jl`](src/mathtools.jl) and [`src/chaintools.jl`](src/chaintools.jl) — feature scaling, search configuration, scoring, and input validation.
- [`src/diff.rs`](src/diff.rs) — local equation gradients.
- [`src/graph.rs`](src/graph.rs) — PNG market-passport rendering.
- `checkpoints/` — cached model results, created as the app runs.
- `graphs/` — generated market passports, created as the app runs.
- `demo/` — simulated accounts, trades, and equity curves, created by the demo agent.

## Requirements

| Requirement | Details |
|---|---|
| **Rust** | Rust and Cargo with support for the 2024 edition |
| **Julia** | `julia` on `PATH`, or the executable configured with `JULIA_PATH` |
| **Julia packages** | `JSON3`, `SymbolicRegression`, `LoopVectorization`, and `ConstructionBase` |
| **Network** | Internet access for Yahoo Finance quotes and candle history |

### Rust

The Rust project uses edition **2024**. Cargo resolves and builds its dependencies on the first run.

### Julia

Julia runs the symbolic-regression engine. Install its packages in the Julia environment that the application will use.

### Install Julia packages

Run this in Julia:

```julia
using Pkg
Pkg.add(["JSON3", "SymbolicRegression", "LoopVectorization", "ConstructionBase"])
```

### Configure Julia path

If Julia is not on `PATH`, set `JULIA_PATH` to its executable. In PowerShell:

```powershell
$env:JULIA_PATH = "C:\path\to\julia.exe"
```

On macOS or Linux, set the environment variable in your shell:

```bash
export JULIA_PATH=/path/to/julia
```

## Quick start

### Run predictions

From the repository root, pass one or more Yahoo Finance ticker symbols:

```bash
cargo run -- AAPL
cargo run -- BTC-USD ETH-USD
cargo run -- ES=F EURUSD=X ^GSPC
```

The first run compiles the Rust application. Tickers are processed in the order supplied.

### Logging

Pass `--debug` to enable debug-level application logs:

```bash
cargo run -- --debug AAPL
```

Alternatively, set the Rust log filter directly. In PowerShell:

```powershell
$env:RUST_LOG = "debug"
cargo run -- AAPL
```

On macOS or Linux:

```bash
RUST_LOG=debug cargo run -- AAPL
```

> [!NOTE]
> A ticker is skipped if it has fewer than **50 valid training samples** or the latest completed candle does not have a valid feature vector.

### Demo agent

The normal pipeline discovers a model and caches it in `checkpoints/<ticker>.json`. The demo agent freezes that checkpoint and trades it on a simulated account, cycle after cycle, every time a new candle completes:

```bash
cargo run -- AAPL                       # 1. discover (or refresh) the model
cargo run --bin agent -- AAPL           # 2. trade the frozen model with demo money
cargo run --bin agent -- --once NVDA    # single cycle, useful for cron-style runs
```

On Windows the wrapper does both steps and refreshes the model when it is missing:

```powershell
./scripts/demo.ps1 -Ticker AAPL
./scripts/demo.ps1 -Ticker NQ=F -Balance 25000 -Refresh
```

| Option | Default | Meaning |
|---|---|---|
| `--model <file>` | `checkpoints/<TICKER>.json` | Checkpoint to trade |
| `--balance <usd>` | `10000` | Starting balance of a new demo account |
| `--poll <secs>` | candle interval ÷ 6 | History refresh period (checks for a new completed candle) |
| `--tick <secs>` | `60` | Live price poll for mark-to-market between candles |
| `--cycles <n>` | forever (`0`) | Number of polling cycles before stopping |
| `--cost <rate>` | `0.0005` | Turnover cost per unit of position |
| `--serve <port>` | off | Live dashboard on `http://127.0.0.1:<port>` |
| `--replay <days>` | off | Backtest the last N days instead of trading live |
| `--walkforward <days>` | off | Split history into day windows and replay each |
| `--guard <days>` | off | Trade only while the walk-forward median stays positive |
| `--guard-windows <n>` | `3` | How many latest windows the guard looks at |
| `--strategy <spec>` | off | Trade 1-minute candles with a classic rule instead of a model |
| `--ether` / `ether` | off | Trade the checkpoint model on 1-minute candles |
| `--ether-retrain` | off | Retrain on 1-minute candles before trading |
| `--ether-iterations <n>` | `400` | Symbolic-regression budget for `--ether-retrain` |
| `--once` | off | One cycle and exit |
| `--reset` | off | Drop the saved demo account |
| `--report` | off | Print the saved account and exit |

Each cycle fetches completed candles through the same Rust code the normal pipeline uses, rebuilds the 11 features, evaluates the frozen equation, and applies the same cost gate as the Julia search: a new position is only taken when the forecast incremental return exceeds `0.05%` per unit of turnover. The model is never retrained behind your back.

Signals stay on the training candle, but execution does not wait for the next close. Two cadences run side by side:

- `--poll` decides how often the **history** is refreshed; a new candle is only acted on when one actually closed.
- `--tick` polls the **live price** in between, re-marks equity and drawdown, and is the price used for fills. A position change therefore happens right after the signal, and the next settlement only counts the return from the fill price to the candle close.

Both requests are bounded by timeouts, so a stalled Yahoo response cannot freeze the loop; the dashboard shows a yellow status dot once an account stops updating.

#### Backtest

`--replay <days>` feeds the last N days of completed candles through the same frozen model and the same cost-gated decision the live agent uses. Nothing touches the saved account:

```bash
cargo run --bin agent -- --replay 7 NQ=F
cargo run --bin agent -- --replay 30 --cost 0.001 --serve 8080 AAPL
```

```text
── NQ=F replay · 7.0d · cost 0.050% ────────────────
  bars      461 (7.0 days, 2026-12-04T21:45:00Z → 2026-12-11T21:45:00Z)
  equity    $10000.00 → $10103.61 (+1.04%)
  sharpe    1.83 (annualized, like INS/OOS)
  max dd    3.11%
  trades    8 · fees $34.92 · exposure 97% · final position +1.000
```

The annualization matches `aperiods` in `src/mathtools.jl`, so the replay Sharpe is directly comparable with the checkpoint's INS/OOS values. Trades land in `demo/<ticker>/replay/trades.csv`, the equity curve in `demo/<ticker>/replay/equity.csv`. With `--serve` the result is published to the dashboard as a `· replay` account, so the candles, the curve and the trade tape can be inspected without touching the live state.

#### Walk-forward

A single replay window is one sample, so `--walkforward <days>` splits the whole available history into non-overlapping day-sized windows and replays each from the starting balance:

```bash
cargo run --bin agent -- --walkforward 7 NQ=F
```

```text
── NQ=F walk-forward · window 7.0d · cost 0.050% ────────────────
  window                     bars      pnl    sharpe   max dd  trades
  11-16T09:00 → 11-23T08:45   460   +0.42%      0.71    5.57%      22
  11-23T09:00 → 11-30T08:45   315   +3.82%      6.86    3.74%      11
  11-30T09:00 → 12-07T08:45   460   -1.02%     -1.92    3.83%       5
  12-07T09:00 → 12-11T21:45   420   -0.08%      0.02    3.11%       7
  windows 4 · profitable 2/4 · median +0.42% · mean +0.78% · mean sharpe 1.42 · worst dd 5.57% · trades 45
```

Windows follow calendar days, so weekend and holiday gaps produce shorter windows; the Sharpe average only counts windows with at least 100 bars. Per-window rows land in `demo/<ticker>/walkforward.csv`; `--serve` additionally publishes the full-period replay to the dashboard.

#### Walk-forward guard

`--guard <days>` makes the live agent check itself: on every history refresh it splits the samples into day-sized windows, replays them with the same cost gate, and looks at the median return of the last `--guard-windows` (default 3). If that median is not positive, the agent stops taking new positions and flattens the current one:

```text
NQ=F: walk-forward guard blocked · median -0.08% · 3 windows · out-of-sample
```

The guard prefers the out-of-sample tail (samples recorded after the checkpoint's last training bar) and only falls back to the full history — logging `· includes training data` — when that tail is too short to fill the window count. A single replay window is one sample, so this is the cheapest way to keep the agent from trading a model whose edge just died. The verdict is shown as a badge on the dashboard model card and as a line in the agent tape; changes are logged once, not every cycle.

```bash
cargo run --bin agent -- --serve 8080 --guard 7 --guard-windows 3 NQ=F
```

#### Ether mode (checkpoint on the finest candles)

The keyword `ether` (or `--ether`) trades the **frozen checkpoint** on the **smallest interval Yahoo offers — 1-minute candles over 5 days**. Nothing is retrained: the agent loads `checkpoints/<ticker>.json` and starts exactly like a normal run, only the market data changes:

```bash
cargo run --bin agent -- ether BTC-USD
cargo run --bin agent -- --ether --serve 8080 BTC-USD
```

A checkpoint exists first (`cargo run -- BTC-USD`), and its equation, feature bounds and `tanh` calibration are applied to the 1-minute features as-is. Because 1-minute volatility is roughly an order of magnitude smaller than on the training interval, ether mode defaults `--cost` to `0.00001` (0.1 bp) unless you pass one explicitly; with `--cost 0` the account trades on the sign of every forecast, which is handy for watching the mechanics. Accounts live in `demo/<ticker>/ether/`, `--poll` defaults to 60 s, and `--replay`/`--walkforward`/`--strategy` are rejected. The dashboard adds a `1m candles` badge to the model card.

`--ether-retrain` opts back into fitting the model from scratch on the 1-minute window fetched at the first refresh: the 11 features and target are rebuilt, Julia runs with an explicit 1-minute annualization (`periods_per_year × minutes per training bar`), and the resulting equation is written to `demo/<ticker>/ether/model.json`. The search budget comes from `--ether-iterations` (default 400, roughly five minutes; the full 1500 takes ~20 minutes on 6000 samples). This mode does not need a checkpoint. Like a normal run, an existing account keeps the model stored in its `state.json`; pass `--reset` to start over from the checkpoint.

#### Strategy mode (finest candles)

The agent can skip the symbolic model entirely and trade the **smallest interval Yahoo offers — 1-minute candles over 5 days** — with a classic rule:

```bash
cargo run --bin agent -- --strategy sma:20:50 --serve 8080 NQ=F
cargo run --bin agent -- --strategy rsi:14:30:70 --once AAPL
cargo run --bin agent -- --strategy breakout:20 --once BTC-USD
```

| Spec | Rule |
|---|---|
| `sma:<fast>:<slow>` | Long while SMA(fast) ≥ SMA(slow), short otherwise |
| `rsi:<period>:<low>:<high>` | Long below `low`, short above `high`, otherwise keep the current position |
| `breakout:<period>` | Donchian: long above the previous N highs, short below the previous N lows |

Strategy mode needs no checkpoint: `--strategy` fetches 1-minute candles through the same `fetch_candles` path, derives a target position from the closed series, and feeds it through the same paper account, costs and dashboard. `--replay`, `--walkforward` and `--guard` are model-only and rejected in this mode. Accounts live in `demo/<ticker>/strategy/`, and switching the spec resets that account instead of mixing rules. The dashboard labels the card `STRATEGY`, shows the rule instead of an equation, and adds a `classic rules · 1m` badge.

#### Live dashboard

Pass `--serve <port>` to get a local dashboard in the browser — the same dark passport palette, refreshed every two seconds:

```bash
cargo run --bin agent -- --serve 8080 AAPL
./scripts/demo.ps1 -Ticker AAPL -Serve 8080
```

It shows completed candles with volume, a bar tape, the account value and equity curve, the position gauge (candidate vs. applied position, so the cost gate is visible), the frozen equation with INS/OOS Sharpe badges, and the agent tape of recent decisions. The page polls `/api/state`; the server binds `127.0.0.1` only, so nothing is exposed to the network.

The Position panel also has a **leverage selector x1–x10**. It multiplies the model signal into an exposure: `exposure = signal × leverage`, so `signal = +0.4` at x5 is a 200% long position. The gauge keeps showing the signal in `[-1, +1]`; the `exposure` readout shows the levered position. Changing leverage immediately rescales the open position at the latest price (turnover is charged at the configured `--cost`), saves the choice in `state.json`, and logs the resize in the agent tape. Replay accounts keep the selector disabled.

Account state lives in `demo/<ticker>/`:

- `state.json` — model snapshot, equity, position, peak equity, fees, counters.
- `trades.csv` — one row per executed rebalance.
- `equity.csv` — one row per completed candle.

> [!NOTE]
> The demo agent is a simulation, not a broker integration. It cannot place real orders, and it skips cycles while Yahoo Finance still reports an unfinished candle.

## How it works

For each ticker, the pipeline:

1. Fetches the latest quote and candle history using `yfinance-rs`.
2. Keeps completed candles, sorts and deduplicates them, and rejects invalid OHLCV data.
3. Builds 11 features and pairs each feature row with the following candle's volatility-scaled return.
4. Reuses a valid checkpoint when available; otherwise, sends the dataset to Julia for symbolic regression.
5. Scales the latest feature vector with the model's training bounds, evaluates the discovered equation, and reports the prediction, position, and diagnostics.

## Market data

### Ticker classification

The asset type is inferred from the ticker symbol. It determines the requested Yahoo Finance history range and candle interval:

| Asset type | Symbol pattern | History requested | Candle interval |
|---|---|---:|---:|
| Futures | Contains `=F` | 1 month | 15 minutes |
| Currency | Contains `=X` | 3 months | 30 minutes |
| Crypto | Ends in `-USD` or `-USDT` | 6 months | 1 hour |
| Index | Contains `^` | 2 years | 4 hours |
| Stock | Any other symbol | 1 year | 1 hour |

### Completed candles

Only candles whose full interval has elapsed are included. Invalid OHLCV candles break the feature and target sequence; data is not bridged across invalid records.

## Features and target

### Feature set

For each candle with sufficient history, Rust calculates **11 features**, grouped below by the kind of market information they describe:

**Price action · Features 1–5**

| # | Feature | Description |
|---:|---|---|
| 1 | Close-to-open return | `(close - open) / open` |
| 2 | Opening gap | `(open - previous close) / previous close` |
| 3 | High-low range | `(high - low) / close` |
| 4 | Upper wick | `(high - max(open, close)) / close` |
| 5 | Lower wick | `(min(open, close) - low) / close` |

**Volume and short-term behavior · Features 6–8**

| # | Feature | Description |
|---:|---|---|
| 6 | Relative volume | Volume divided by the mean of up to the preceding 20 candles |

When the average volume is zero or unavailable — common on crypto 1-minute candles — the relative-volume feature falls back to `1.0` instead of dropping the candle, so the rest of the feature vector stays usable.
| 7 | Five-candle mean return | Mean of the latest five close-to-close returns |
| 8 | Five-candle volatility | Population standard deviation of those five returns |

**Market context · Features 9–11**

| # | Feature | Description |
|---:|---|---|
| 9 | Distance from 50-candle mean | `close / mean(close, 50) - 1` |
| 10 | Distance from 200-candle mean | `close / mean(close, 200) - 1` |
| 11 | Time of day | UTC hour encoded as `sin(2π × hour / 24)` |

Rows with invalid prices, volume, or derived values are discarded.

### Prediction target

For a feature row at candle *t*, the target is the **next candle's close-to-close return**, scaled by the five-candle volatility measured at *t*:

```text
target_return(t+1)        = (close(t+1) - close(t)) / close(t)
target_scaled_return(t+1) = target_return(t+1) / volatility(t)
```

## Model and inference

### Training and feature scaling

Julia uses the first **80%** of samples for symbolic-regression search and reserves the remainder for out-of-sample evaluation. Each feature is scaled to `[-1, 1]` using its **1st and 99th percentile** training bounds.

### Symbolic-regression search

The search configuration is defined in [`src/mathtools.jl`](src/mathtools.jl):

| Setting | Value |
|---|---|
| Iteration budget | 800 |
| Parallelism | Multithreading |
| Maximum expression size | 12 |
| Maximum expression depth | 5 |
| Binary operators | `+`, `-`, `*` |
| Unary operators | `sqrt`, `cbrt`, `tanh` |

### Position signal

The model centers and scales predictions using their in-sample median and scaled median absolute deviation. A **hyperbolic tangent** maps the resulting value to a bounded position signal:

```text
position = tanh((prediction - prediction_median) / prediction_scale)
```

During candidate scoring, Julia estimates each next-candle return as
`prediction × current_volatility`. It applies a proposed position change only
when its forecast incremental return exceeds the turnover cost (`0.05%` per
unit); otherwise it retains the previous position. The accepted position path
is scored against realized returns with turnover costs included, so decisions
use the model forecast rather than future returns.

### Reported diagnostics

The console report includes:

- **Equation** — the expression selected by symbolic regression.
- **Prediction** — the scaled model output and estimated raw return.
- **Sharpe metrics** — in-sample and out-of-sample results.
- **Local gradient** — the equation's local sensitivity to each scaled feature.

These are exploratory diagnostics, not validated forecasts or recommendations.

## Output and cache

### Market passport

For each successful prediction, the app writes a **1920 × 1080 PNG** market passport to `graphs/<ticker>_passport.png`. It contains:

![NQ=F passport](assets/NQ_F_passport.png)

- Recent completed candles.
- Position and return estimates.
- In-sample and out-of-sample Sharpe metrics.
- The discovered equation.
- The local feature gradient.

Example of CLI output for **NQ=F** as per **25.10.2026, 13:11**:

```text
[2026-10-25T10:11:16Z INFO  false-promise] Model result: token=NQ=F status=accepted samples=1348 reason=None
[2026-10-25T10:11:16Z INFO  false-promise] ###########################################################################################
[2026-10-25T10:11:16Z INFO  false-promise] Equation: (x9 * (x3 * (x4 * x3))) * (x4 * cbrt(x3))
[2026-10-25T10:11:16Z INFO  false-promise] Prediction for NQ=F: position=-0.9982, scaled_return=-0.2207, raw_return=-0.0002
[2026-10-25T10:11:16Z INFO  false-promise] ###########################################################################################
[2026-10-25T10:11:16Z INFO  false-promise] Overfitted: NO
[2026-10-25T10:11:16Z INFO  false-promise] [INS] Sharpe: 13.9817; deannualized: 0.0918
[2026-10-25T10:11:16Z INFO  false-promise] [OOS] Sharpe: 12.3538; deannualized: 0.0811
[2026-10-25T10:11:16Z INFO  false-promise] ###########################################################################################
[2026-10-25T10:11:16Z INFO  false-promise] Gradient (∂f/∂x_scaled): [0.0, 0.0, 0.0, 0.221, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0]
[2026-10-25T10:11:16Z INFO  false-promise] Leading variable: x9 (82%); determination: mid
[2026-10-25T10:11:16Z INFO  false-promise] ###########################################################################################
[2026-10-25T10:11:17Z INFO  false-promise] Passport saved to graphs\NQ_F_passport.png
[2026-10-25T10:11:17Z INFO  false-promise] Pipeline complete
```

> **Generated files:** `checkpoints/`, `graphs/`, `outputs/`, `demo/`, and Rust `target/` contents are ignored by Git.

### Model cache

Model checkpoints are stored in `checkpoints/<ticker>.json`. A cached result is reused only when its model version, accepted status, feature bounds, prediction calibration, history timestamps, and target history match the current dataset. If any of those checks fail, Julia runs again and Rust writes a replacement checkpoint.

## Tests

Run the Rust unit tests from the repository root:

```bash
cargo test
```

## License

Apache-2.0. See [`LICENSE`](LICENSE).
