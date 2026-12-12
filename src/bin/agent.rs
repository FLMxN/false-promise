use chrono::Utc;
use log::{debug, info, warn};
use quant::dashboard::{AccountView, BarView, Hub, LogView, PointView, serve};
use quant::paper::{COST_RATE, Decision, ModelSnapshot, PaperState, decide};
use quant::strategy::Strategy;
use quant::{Checkpoint, asset_interval_duration, asset_type, fetch, fetch_candles, fetch_price};
use std::{
    error::Error,
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};
use yfinance_rs::{Interval, Range};

const USAGE: &str = "\
False Promise demo agent — trades a frozen checkpoint with simulated money.

Usage:
  cargo run --bin agent -- [OPTIONS] <TICKER>...

Options:
  --model <FILE>     checkpoint to trade (default: checkpoints/<TICKER>.json)
  --balance <USD>    starting balance for a new demo account (default: 10000)
  --poll <SECONDS>   history refresh period (default: candle interval / 6)
  --tick <SECONDS>   live price / mark-to-market period (default: 60)
  --cycles <N>       stop after N cycles (0 = run forever)
  --cost <RATE>      turnover cost per unit of position (default: 0.0005)
  --serve <PORT>     live dashboard on http://127.0.0.1:<PORT>
  --replay <DAYS>    backtest the last DAYS of history instead of trading live
  --walkforward <D>  split the history into D-day windows and replay each one
  --guard <DAYS>     trade only if the walk-forward median of recent windows > 0
  --guard-windows <N>  how many latest windows the guard inspects (default 3)
  --strategy <SPEC>  trade 1-minute candles with a classic rule instead of a model
                     (sma:<fast>:<slow>, rsi:<period>:<low>:<high>, breakout:<period>)
  --ether            trade the checkpoint model on 1-minute candles (keyword: ether)
  --ether-retrain    retrain the model on 1-minute candles before trading
  --ether-iterations <N>  symbolic-regression budget for --ether-retrain (default 400)
  --once             run a single cycle and exit
  --reset            drop the saved demo account and start over
  --report           print the saved demo account and exit
  -h, --help         show this help

Workflow:
  cargo run -- AAPL                    # discover a model (normal pipeline)
  cargo run --bin agent -- AAPL        # trade that model with demo money

Account files live in demo/<TICKER>/: state.json, trades.csv, equity.csv.";

#[derive(Debug, Clone)]
struct Options {
    tickers: Vec<String>,
    model: Option<PathBuf>,
    balance: f64,
    poll: Option<u64>,
    tick: u64,
    cycles: Option<u64>,
    cost: f64,
    serve: Option<u16>,
    replay: Option<f64>,
    walkforward: Option<f64>,
    guard: Option<f64>,
    guard_windows: usize,
    strategy: Option<Strategy>,
    ether: bool,
    ether_retrain: bool,
    ether_iterations: usize,
    once: bool,
    reset: bool,
    report: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            tickers: Vec::new(),
            model: None,
            balance: 10_000.0,
            poll: None,
            tick: 60,
            cycles: None,
            cost: COST_RATE,
            serve: None,
            replay: None,
            walkforward: None,
            guard: None,
            guard_windows: 3,
            strategy: None,
            ether: false,
            ether_retrain: false,
            ether_iterations: 400,
            once: false,
            reset: false,
            report: false,
        }
    }
}

fn parse_args(args: impl Iterator<Item = String>) -> Result<Options, String> {
    let mut options = Options::default();
    let mut cost_explicit = false;
    let mut iterations_explicit = false;
    let mut args = args;
    while let Some(arg) = args.next() {
        let mut value = |name: &str| -> Result<String, String> {
            args.next()
                .ok_or_else(|| format!("{name} requires a value"))
        };
        match arg.as_str() {
            "-h" | "--help" => return Err(USAGE.into()),
            "--model" => options.model = Some(PathBuf::from(value("--model")?)),
            "--balance" => {
                options.balance = value("--balance")?
                    .parse()
                    .map_err(|e| format!("invalid --balance: {e}"))?
            }
            "--poll" => {
                options.poll = Some(
                    value("--poll")?
                        .parse()
                        .map_err(|e| format!("invalid --poll: {e}"))?,
                )
            }
            "--tick" => {
                options.tick = value("--tick")?
                    .parse()
                    .map_err(|e| format!("invalid --tick: {e}"))?
            }
            "--cycles" => {
                options.cycles = Some(
                    value("--cycles")?
                        .parse()
                        .map_err(|e| format!("invalid --cycles: {e}"))?,
                )
            }
            "--cost" => {
                options.cost = value("--cost")?
                    .parse()
                    .map_err(|e| format!("invalid --cost: {e}"))?;
                cost_explicit = true;
            }
            "--serve" => {
                options.serve = Some(
                    value("--serve")?
                        .parse()
                        .map_err(|e| format!("invalid --serve: {e}"))?,
                )
            }
            "--replay" => {
                let days: f64 = value("--replay")?
                    .parse()
                    .map_err(|e| format!("invalid --replay: {e}"))?;
                if !(days.is_finite() && days > 0.0) {
                    return Err("--replay must be a positive number of days".into());
                }
                options.replay = Some(days);
            }
            "--walkforward" => {
                let days: f64 = value("--walkforward")?
                    .parse()
                    .map_err(|e| format!("invalid --walkforward: {e}"))?;
                if !(days.is_finite() && days > 0.0) {
                    return Err("--walkforward must be a positive window in days".into());
                }
                options.walkforward = Some(days);
            }
            "--guard" => {
                let days: f64 = value("--guard")?
                    .parse()
                    .map_err(|e| format!("invalid --guard: {e}"))?;
                if !(days.is_finite() && days > 0.0) {
                    return Err("--guard must be a positive window in days".into());
                }
                options.guard = Some(days);
            }
            "--guard-windows" => {
                let windows: usize = value("--guard-windows")?
                    .parse()
                    .map_err(|e| format!("invalid --guard-windows: {e}"))?;
                if windows == 0 {
                    return Err("--guard-windows must be at least 1".into());
                }
                options.guard_windows = windows;
            }
            "--strategy" => {
                options.strategy = Some(Strategy::parse(&value("--strategy")?)?);
            }
            "--ether" => options.ether = true,
            "ether" if !options.ether => options.ether = true,
            "--ether-retrain" => options.ether_retrain = true,
            "--ether-iterations" => {
                let iterations: usize = value("--ether-iterations")?
                    .parse()
                    .map_err(|e| format!("invalid --ether-iterations: {e}"))?;
                if iterations == 0 {
                    return Err("--ether-iterations must be at least 1".into());
                }
                options.ether_iterations = iterations;
                iterations_explicit = true;
            }
            "--once" => options.once = true,
            "--reset" => options.reset = true,
            "--report" => options.report = true,
            "--debug" => {}
            other if other.starts_with('-') => return Err(format!("unknown option {other}")),
            other => options.tickers.push(other.to_string()),
        }
    }
    if options.balance <= 0.0 {
        return Err("--balance must be positive".into());
    }
    if options.replay.is_some() && options.walkforward.is_some() {
        return Err("use either --replay or --walkforward, not both".into());
    }
    if options.strategy.is_some() && (options.replay.is_some() || options.walkforward.is_some()) {
        return Err("--strategy runs live only; drop --replay/--walkforward".into());
    }
    if options.strategy.is_some() && options.guard.is_some() {
        return Err("--guard validates model checkpoints; drop it in strategy mode".into());
    }
    if options.strategy.is_some() && options.ether {
        return Err(
            "--ether trades the checkpoint model; combine it with --strategy only by dropping one"
                .into(),
        );
    }
    if options.ether && (options.replay.is_some() || options.walkforward.is_some()) {
        return Err("--ether runs live on 1-minute candles; drop --replay/--walkforward".into());
    }
    if options.ether_retrain && !options.ether {
        return Err("--ether-retrain requires --ether".into());
    }
    if iterations_explicit && !options.ether_retrain {
        return Err("--ether-iterations only applies with --ether-retrain".into());
    }
    if options.ether && !cost_explicit {
        // One-minute volatility is roughly an order of magnitude smaller than on
        // the training bars, so the default 5 bp gate would never open.
        options.cost = 0.00001;
    }
    Ok(options)
}

fn safe_name(ticker: &str) -> String {
    ticker
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn now_iso() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

fn bar_iso(ts: i64) -> String {
    chrono::DateTime::<Utc>::from_timestamp(ts, 0)
        .map(|d| d.to_rfc3339_opts(chrono::SecondsFormat::Secs, true))
        .unwrap_or_else(|| ts.to_string())
}

fn append_csv(path: &Path, header: &str, row: &str) -> std::io::Result<()> {
    let needs_header = !path.exists() || fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    if needs_header {
        writeln!(file, "{header}")?;
    }
    writeln!(file, "{row}")?;
    Ok(())
}

struct Runner {
    ticker: String,
    dir: PathBuf,
    state: PaperState,
    cost: f64,
    strategy: Option<Strategy>,
    ether: bool,
    ether_retrain: bool,
    ether_iterations: usize,
    ether_trained: bool,
    bars: Vec<BarView>,
    curve: Vec<PointView>,
    log: Vec<LogView>,
    decision: Option<Decision>,
    live_price: Option<f64>,
    next_history: tokio::time::Instant,
    tick_timeout: Duration,
    history_timeout: Duration,
    stale_after: u64,
    guard_days: Option<f64>,
    guard_windows: usize,
    guard: Option<quant::paper::GuardVerdict>,
}

impl Runner {
    fn open(ticker: &str, options: &Options) -> Result<Self, Box<dyn Error>> {
        let base = PathBuf::from("demo").join(safe_name(ticker));
        let dir = match (&options.strategy, options.ether) {
            (Some(_), _) => base.join("strategy"),
            (None, true) => base.join("ether"),
            (None, false) => base,
        };
        fs::create_dir_all(&dir)?;
        let state_path = dir.join("state.json");
        if options.reset && state_path.exists() {
            warn!("{ticker}: --reset requested, dropping the saved demo account");
            fs::remove_file(&state_path)?;
            for name in ["trades.csv", "equity.csv"] {
                let path = dir.join(name);
                if path.exists() {
                    fs::remove_file(path)?;
                }
            }
        }

        let expected_label = options.strategy.as_ref().map(|strategy| strategy.label());
        let mut state = if state_path.exists() {
            let state: PaperState = serde_json::from_str(&fs::read_to_string(&state_path)?)?;
            if let Some(label) = &expected_label {
                if state.model.equation != *label {
                    warn!(
                        "{ticker}: saved strategy account is {:?}, switching to {label}; starting over",
                        state.model.equation
                    );
                    fs::remove_file(&state_path)?;
                    for name in ["trades.csv", "equity.csv"] {
                        let path = dir.join(name);
                        if path.exists() {
                            fs::remove_file(path)?;
                        }
                    }
                    return Self::open(ticker, options);
                }
            }
            info!(
                "{ticker}: resuming demo account equity={:.2} position={:+.3} trades={} since {}",
                state.equity, state.position, state.trades, state.created_at
            );
            state
        } else {
            let model = match (&options.strategy, options.ether) {
                (Some(strategy), _) => {
                    let label = strategy.label();
                    info!("{ticker}: strategy mode · {label} · 1m candles, no checkpoint involved");
                    strategy_model(&label)
                }
                (None, true) => {
                    if options.ether_retrain {
                        info!(
                            "{ticker}: ether mode · the model will be retrained on 1m/5d at the first refresh"
                        );
                        placeholder_model("ether · pending 1m training")
                    } else {
                        let model = load_model(ticker, options)?;
                        info!(
                            "{ticker}: ether mode · checkpoint {} → {} on 1m candles",
                            model.model_version, model.equation
                        );
                        model
                    }
                }
                (None, false) => {
                    let model = load_model(ticker, options)?;
                    info!(
                        "{ticker}: frozen model {} → {}",
                        model.model_version, model.equation
                    );
                    info!(
                        "{ticker}: trained on {} samples, last bar {}, INS Sharpe {:.4}, OOS Sharpe {:.4}",
                        model.sample_count,
                        bar_iso(model.last_ts),
                        model.ins_sharpe,
                        model.oos_sharpe
                    );
                    model
                }
            };
            info!(
                "{ticker}: new demo account with ${:.2} starting balance",
                options.balance
            );
            PaperState::new(ticker, options.balance, model, &now_iso())
        };

        state.leverage = state.leverage.clamp(1.0, 10.0);
        if state.leverage != 1.0 {
            info!("{ticker}: leverage restored at x{:.0}", state.leverage);
        }

        let curve = load_equity_curve(&dir);
        let live_price = state.live_price;
        Ok(Self {
            ticker: ticker.to_string(),
            dir,
            state,
            cost: options.cost,
            strategy: options.strategy,
            ether: options.ether,
            ether_retrain: options.ether_retrain,
            ether_iterations: options.ether_iterations,
            ether_trained: false,
            bars: Vec::new(),
            curve,
            log: Vec::new(),
            decision: None,
            live_price,
            next_history: tokio::time::Instant::now(),
            tick_timeout: Duration::from_secs(options.tick.clamp(5, 3600).max(20)),
            history_timeout: Duration::from_secs(180),
            stale_after: (options.tick * 3).clamp(30, 900),
            guard_days: options.guard,
            guard_windows: options.guard_windows,
            guard: None,
        })
    }

    fn history_due(&self) -> bool {
        tokio::time::Instant::now() >= self.next_history
    }

    fn schedule_history(&mut self, options: &Options) {
        self.next_history = tokio::time::Instant::now() + poll_period(&self.ticker, options);
    }

    async fn poll_price(&mut self) {
        let price = match tokio::time::timeout(self.tick_timeout, fetch_price(&self.ticker)).await {
            Ok(price) => price,
            Err(_) => {
                debug!(
                    "{}: live price timed out after {}s",
                    self.ticker,
                    self.tick_timeout.as_secs()
                );
                None
            }
        };
        match price {
            Some(price) => {
                self.live_price = Some(price);
                self.state.observe_price(price);
                self.state.updated_at = now_iso();
            }
            None => debug!("{}: live price unavailable this tick", self.ticker),
        }
    }

    fn save(&self) -> Result<(), Box<dyn Error>> {
        let path = self.dir.join("state.json");
        let body = serde_json::to_string_pretty(&self.state)?;
        let tmp = self.dir.join("state.json.tmp");
        fs::write(&tmp, body)?;
        fs::rename(tmp, &path)?;
        Ok(())
    }

    /// Applies a leverage change from the dashboard. The exposure is rescaled
    /// immediately at the latest price and the turnover is charged at `cost`,
    /// so risk changes are never blocked by the signal gate.
    fn set_leverage(&mut self, requested: f64) {
        let requested = requested.clamp(1.0, 10.0);
        let previous_leverage = self.state.leverage.clamp(1.0, 10.0);
        if (requested - previous_leverage).abs() < 1e-9 {
            return;
        }
        let now = now_iso();
        let previous = self.state.position;
        let target = (previous / previous_leverage * requested).clamp(-requested, requested);

        if (target - previous).abs() > 1e-12 {
            let Some(price) = self.state.mark_price() else {
                warn!(
                    "{}: leverage x{previous_leverage:.0} → x{requested:.0} deferred; no price to resize yet",
                    self.ticker
                );
                return;
            };
            self.state.leverage = requested;
            let fee = quant::paper::trade_fee(target - previous, self.state.equity, self.cost);
            let decision = Decision {
                prediction: self
                    .decision
                    .as_ref()
                    .map(|decision| decision.prediction)
                    .unwrap_or(0.0),
                raw_forecast: 0.0,
                candidate: target,
                position: target,
                changed: true,
            };
            self.state.rebalance(&decision, self.cost, price, &now);
            self.decision = Some(decision);
            let row = format!(
                "{},{},{:.4},{:+.4},{:.5},{:.2},{:.2}",
                now,
                self.state.last_bar_ts.unwrap_or(0),
                previous,
                target,
                price,
                self.state.equity,
                fee
            );
            if let Err(error) = append_csv(
                &self.dir.join("trades.csv"),
                "ts_utc,bar_ts,from,to,price,equity,fee",
                &row,
            ) {
                warn!("{}: could not append leverage trade: {error}", self.ticker);
            }
            info!(
                "{}: leverage x{previous_leverage:.0} → x{requested:.0} · fill {:+.3} → {:+.3} at {:.2} · equity ${:.2}",
                self.ticker, previous, target, price, self.state.equity
            );
            self.push_log(
                now.clone(),
                format!(
                    "leverage x{previous_leverage:.0} → x{requested:.0} · fill {previous:+.3} → {target:+.3}"
                ),
            );
        } else {
            self.state.leverage = requested;
            info!(
                "{}: leverage x{previous_leverage:.0} → x{requested:.0} (no exposure to resize)",
                self.ticker
            );
            self.push_log(
                now,
                format!("leverage x{previous_leverage:.0} → x{requested:.0}"),
            );
        }
        if let Err(error) = self.save() {
            warn!("{}: could not save leverage change: {error}", self.ticker);
        }
    }

    fn report(&self) {
        let state = &self.state;
        let mark = state
            .last_close
            .map(|price| state.mark_to_market(price))
            .unwrap_or(state.equity);
        println!("── {} ─────────────────────────────────", self.ticker);
        println!(
            "  {}   {}",
            if self.strategy.is_some() {
                "strategy"
            } else if self.ether {
                "model·1m"
            } else {
                "model   "
            },
            state.model.equation
        );
        println!(
            "  account    ${:.2} → ${:.2} ({:+.2}%)",
            state.starting_balance,
            mark,
            state.pnl_pct(mark)
        );
        println!(
            "  position   {:+.3} (leverage x{:.0}) at close {:.5}",
            state.position,
            state.leverage,
            state.last_close.unwrap_or(f64::NAN)
        );
        println!(
            "  trades     {} (fees ${:.4}), bars seen {}",
            state.trades, state.fees_paid, state.bars_seen
        );
        println!(
            "  drawdown   {:.2}% from peak ${:.2}",
            state.current_drawdown(mark) * 100.0,
            state.peak_equity
        );
        println!("  updated    {}", state.updated_at);
    }

    fn update_guard(&mut self, data: &quant::Dataset) {
        let Some(days) = self.guard_days else {
            self.guard = None;
            return;
        };
        let window_seconds = (days * 86_400.0).round() as i64;
        if window_seconds <= 0 {
            self.guard = None;
            return;
        }
        let model = &self.state.model;
        let windows_from = |start: usize| {
            quant::paper::walkforward(
                model,
                &data.x[start..],
                &data.target_scaled_return[start..],
                &data.target_scales[start..],
                &data.target_timestamps[start..],
                window_seconds,
                self.cost,
                self.state.starting_balance,
                asset_type(&self.ticker),
            )
        };
        let oos_start = quant::paper::oos_start(&data.target_timestamps, model.last_ts);
        let oos_windows = if oos_start < data.x.len() {
            windows_from(oos_start)
        } else {
            Vec::new()
        };
        let (mut verdict, oos) = if oos_windows.len() >= self.guard_windows {
            (
                quant::paper::guard_verdict(&oos_windows, self.guard_windows),
                true,
            )
        } else {
            (
                quant::paper::guard_verdict(&windows_from(0), self.guard_windows),
                false,
            )
        };
        verdict.oos = oos;

        let flipped = self.guard.map(|g| g.ok != verdict.ok).unwrap_or(true);
        if flipped {
            let text = format!(
                "guard {} · median {:+.2}% · {} windows{}",
                if verdict.ok { "ok" } else { "blocked" },
                verdict.median_pnl,
                verdict.windows,
                if verdict.oos {
                    " · out-of-sample"
                } else {
                    " · includes training data"
                }
            );
            info!("{}: walk-forward {}", self.ticker, text);
            self.push_log(now_iso(), text);
        }
        self.guard = Some(verdict);
    }

    /// Ether mode: recompute the training features on the finest candles Yahoo
    /// offers (1 minute over 5 days) and feed them to the frozen equation.
    async fn fetch_fine(&self) -> Result<quant::Dataset, Box<dyn Error>> {
        let (bars, last_price) = match tokio::time::timeout(
            self.history_timeout,
            fetch_candles(&self.ticker, Range::D5, Interval::I1m),
        )
        .await
        {
            Ok(result) => result?,
            Err(_) => {
                return Err(format!(
                    "1m history timed out after {}s",
                    self.history_timeout.as_secs()
                )
                .into());
            }
        };
        let mut dataset = quant::build_dataset(&bars);
        dataset.last_price = last_price;
        debug!(
            "{}: ether dataset {} samples on 1m candles",
            self.ticker,
            dataset.x.len()
        );
        Ok(dataset)
    }

    async fn refresh_history(&mut self) -> Result<(), Box<dyn Error>> {
        if self.strategy.is_some() {
            return self.refresh_strategy().await;
        }
        let data = if self.ether {
            self.fetch_fine().await?
        } else {
            match tokio::time::timeout(self.history_timeout, fetch(&self.ticker)).await {
                Ok(data) => data?,
                Err(_) => {
                    return Err(format!(
                        "history request timed out after {}s",
                        self.history_timeout.as_secs()
                    )
                    .into());
                }
            }
        };
        if let Some(price) = data.last_price {
            self.live_price = Some(price);
            self.state.observe_price(price);
        }
        self.bars = data
            .bars
            .iter()
            .rev()
            .take(160)
            .rev()
            .map(|bar| BarView {
                ts: bar.ts,
                open: bar.open,
                high: bar.high,
                low: bar.low,
                close: bar.close,
                volume: bar.volume,
            })
            .collect();
        if data.x.len() < 50 {
            warn!(
                "{}: insufficient completed history ({} samples); skipping cycle",
                self.ticker,
                data.x.len()
            );
            return Ok(());
        }
        if self.ether && self.ether_retrain {
            self.ensure_ether_model(&data)?;
        }
        let Some(feature_ts) = data.last_features_ts else {
            warn!("{}: no valid feature vector yet", self.ticker);
            return Ok(());
        };
        if feature_ts != data.last_ts {
            debug!(
                "{}: trading the feature bar {} (latest candle {} has no features)",
                self.ticker,
                bar_iso(feature_ts),
                bar_iso(data.last_ts)
            );
        }
        self.update_guard(&data);
        let bar = data
            .bars
            .iter()
            .find(|bar| bar.ts == feature_ts)
            .ok_or("feature bar is missing from the candle list")?;
        let mut decision = decide(
            &self.state.model,
            &data.last_features,
            self.state.position,
            self.cost,
            self.state.leverage,
        )?;
        let model_candidate = decision.candidate;
        if self.guard.is_some_and(|guard| !guard.ok) {
            decision.candidate = 0.0;
            decision.position = 0.0;
            decision.changed = self.state.position.abs() > 1e-9;
        }
        self.decision = Some(decision.clone());
        self.state.updated_at = now_iso();
        debug!(
            "{}: pred {:+.6} raw {:+.3e} model {:+.3} applied {:+.3} gate={} guard={}",
            self.ticker,
            decision.prediction,
            decision.raw_forecast,
            model_candidate,
            decision.position,
            if (model_candidate - self.state.position).abs() > 1e-12 && !decision.changed {
                "hold"
            } else {
                "pass"
            },
            match self.guard {
                Some(guard) if !guard.ok => "blocked",
                Some(_) => "ok",
                None => "off",
            }
        );
        let new_bar = self.state.last_bar_ts.is_none_or(|ts| bar.ts > ts);
        if !new_bar {
            debug!(
                "{}: no newer completed candle than {}",
                self.ticker,
                bar_iso(bar.ts)
            );
            return Ok(());
        }

        if !self.state.settle_to(bar.ts, bar.close) {
            return Ok(());
        }
        let previous = self.state.position;
        let fill = data.last_price.or(self.live_price).unwrap_or(bar.close);
        self.record_bar(
            bar.ts,
            bar.close,
            fill,
            previous,
            &decision,
            &format!(
                "pred {:+.4} raw {:+.5}",
                decision.prediction, decision.raw_forecast
            ),
        )
    }

    /// Strategy mode: derive a target position from the 1-minute candles, then
    /// execute it through the same paper-account engine.
    async fn refresh_strategy(&mut self) -> Result<(), Box<dyn Error>> {
        let strategy = self.strategy.ok_or("strategy missing")?;
        let (bars, last_price) = match tokio::time::timeout(
            self.history_timeout,
            fetch_candles(&self.ticker, Range::D5, Interval::I1m),
        )
        .await
        {
            Ok(result) => result?,
            Err(_) => {
                return Err(format!(
                    "1m history timed out after {}s",
                    self.history_timeout.as_secs()
                )
                .into());
            }
        };
        if let Some(price) = last_price {
            self.live_price = Some(price);
            self.state.observe_price(price);
        }
        self.bars = bars
            .iter()
            .rev()
            .take(160)
            .rev()
            .map(|bar| BarView {
                ts: bar.ts,
                open: bar.open,
                high: bar.high,
                low: bar.low,
                close: bar.close,
                volume: bar.volume,
            })
            .collect();

        let Some(bar) = bars.last().cloned() else {
            warn!("{}: no completed 1-minute candles", self.ticker);
            return Ok(());
        };
        let base_position = self.state.position / self.state.leverage.max(1.0);
        let Some(target) = strategy.target(&bars, base_position) else {
            debug!(
                "{}: {} warming up on {} candles",
                self.ticker,
                strategy.label(),
                bars.len()
            );
            self.state.updated_at = now_iso();
            return Ok(());
        };
        let target =
            (target * self.state.leverage).clamp(-self.state.leverage, self.state.leverage);
        let decision = Decision {
            prediction: target,
            raw_forecast: 0.0,
            candidate: target,
            position: target,
            changed: (target - self.state.position).abs() > 1e-9,
        };
        self.decision = Some(decision.clone());
        self.state.updated_at = now_iso();

        if !self.state.last_bar_ts.is_none_or(|ts| bar.ts > ts) {
            debug!(
                "{}: no newer completed candle than {}",
                self.ticker,
                bar_iso(bar.ts)
            );
            return Ok(());
        }
        if !self.state.settle_to(bar.ts, bar.close) {
            return Ok(());
        }
        let previous = self.state.position;
        let fill = last_price.unwrap_or(bar.close);
        let detail = format!("{} → {:+.2}", strategy.label(), target);
        self.record_bar(bar.ts, bar.close, fill, previous, &decision, &detail)
    }

    /// Ether mode retrains from scratch on the 1-minute window fetched at this
    /// refresh, so every launch uses a model that actually belongs to the fine
    /// candles instead of the checkpoint trained on the coarse interval.
    fn ensure_ether_model(&mut self, data: &quant::Dataset) -> Result<(), Box<dyn Error>> {
        if self.ether_trained {
            return Ok(());
        }
        let asset = asset_type(&self.ticker);
        let annualization = quant::periods_per_year(asset)
            .map(|bars| bars * quant::asset_interval_minutes(&self.ticker));
        info!(
            "{}: ether training on {} samples ({} → {}), annualization {:?}",
            self.ticker,
            data.x.len(),
            bar_iso(data.first_ts),
            bar_iso(data.last_ts),
            annualization.map(|value| value.round())
        );
        let started = std::time::Instant::now();
        let raw = quant::run_julia(
            "info",
            &data.x,
            &data.target_scaled_return,
            &data.target_scales,
            &data.target_timestamps,
            asset,
            annualization,
            Some(self.ether_iterations),
            true,
            &quant::julia_path(),
        )?;
        let payload: quant::Payload = serde_json::from_str(&raw)?;
        let model = ModelSnapshot::from_payload(&payload, data.first_ts, data.last_ts, "ether/1m")?;
        info!(
            "{}: ether model {} · INS {:.2} OOS {:.2} · trained in {:.1}s",
            self.ticker,
            model.equation,
            model.ins_sharpe,
            model.oos_sharpe,
            started.elapsed().as_secs_f64()
        );
        fs::write(
            self.dir.join("model.json"),
            serde_json::to_string_pretty(&model)?,
        )?;
        self.state.model = model;
        self.ether_trained = true;
        self.decision = None;
        self.save()?;
        Ok(())
    }

    /// Applies a decision at `fill`, marks the account at `close`, and writes
    /// the state, CSVs, equity curve and tape. Shared by both modes.
    fn record_bar(
        &mut self,
        bar_ts: i64,
        close: f64,
        fill: f64,
        previous: f64,
        decision: &Decision,
        detail: &str,
    ) -> Result<(), Box<dyn Error>> {
        let now = now_iso();
        self.state.rebalance(decision, self.cost, fill, &now);

        let mark = self.state.mark_to_market(close);
        let action = if decision.changed {
            format!("fill {:+.3} → {:+.3}", previous, self.state.position)
        } else {
            format!("hold {:+.3}", self.state.position)
        };
        info!(
            "{} | {} | close {:.5} | {} | {} | equity ${:.2} ({:+.2}%) dd {:.2}%",
            self.ticker,
            bar_iso(bar_ts),
            close,
            detail,
            action,
            mark,
            self.state.pnl_pct(mark),
            self.state.current_drawdown(mark) * 100.0
        );
        if (decision.candidate - decision.position).abs() > 1e-12 {
            debug!(
                "{}: candidate {:+.3} rejected by cost gate, holding {:+.3}",
                self.ticker, decision.candidate, decision.position
            );
        }

        self.save()?;
        let equity_row = format!(
            "{},{},{:.5},{:.5},{:+.4},{:.2},{:.5}",
            now,
            bar_ts,
            close,
            mark,
            self.state.position,
            self.state.equity,
            self.state.current_drawdown(mark)
        );
        append_csv(
            &self.dir.join("equity.csv"),
            "ts_utc,bar_ts,close,mark,position,equity,drawdown",
            &equity_row,
        )?;
        if decision.changed {
            let fee =
                quant::paper::trade_fee(decision.position - previous, self.state.equity, self.cost);
            let trade_row = format!(
                "{},{},{:.4},{:+.4},{:.5},{:.2},{:.2}",
                now, bar_ts, previous, decision.position, close, self.state.equity, fee
            );
            append_csv(
                &self.dir.join("trades.csv"),
                "ts_utc,bar_ts,from,to,price,equity,fee",
                &trade_row,
            )?;
        }
        self.push_curve(bar_ts, close);
        self.push_log(
            bar_iso(bar_ts),
            format!(
                "close {:.2} · {} · {} · eq ${:.2}",
                close, detail, action, mark
            ),
        );
        Ok(())
    }

    fn push_curve(&mut self, bar_ts: i64, close: f64) {
        let mark = self.state.mark_to_market(close);
        self.curve.push(PointView {
            ts: bar_ts,
            close,
            equity: mark,
            drawdown: self.state.current_drawdown(mark),
            position: self.state.position,
        });
        if self.curve.len() > 2000 {
            let excess = self.curve.len() - 2000;
            self.curve.drain(..excess);
        }
    }

    fn push_log(&mut self, ts: String, text: String) {
        self.log.push(LogView { ts, text });
        if self.log.len() > 40 {
            self.log.remove(0);
        }
    }

    fn note_error(&mut self, message: &str) {
        self.push_log(now_iso(), format!("cycle failed: {message}"));
    }

    fn view(&self) -> AccountView {
        let state = &self.state;
        let mark = state
            .mark_price()
            .map(|price| state.mark_to_market(price))
            .unwrap_or(state.equity);
        let decision = self.decision.as_ref();
        let bar_close = state.bar_close.or(state.last_close).unwrap_or(0.0);
        AccountView {
            ticker: self.ticker.clone(),
            mode: if self.strategy.is_some() {
                "strategy".into()
            } else if self.ether {
                "ether".into()
            } else {
                "live".into()
            },
            updated_at: state.updated_at.clone(),
            equation: state.model.equation.clone(),
            model_version: state.model.model_version.clone(),
            ins_sharpe: state.model.ins_sharpe,
            oos_sharpe: state.model.oos_sharpe,
            replay_sharpe: None,
            guard: self.guard.map(|guard| {
                format!(
                    "{} · median {:+.2}% · {}w",
                    if guard.ok { "ok" } else { "blocked" },
                    guard.median_pnl,
                    guard.windows
                )
            }),
            overfitted: (state.model.ins_sharpe / state.model.oos_sharpe).abs() > 1.44,
            prediction: decision.map(|d| d.prediction).unwrap_or(0.0),
            raw_forecast: decision.map(|d| d.raw_forecast).unwrap_or(0.0),
            candidate: decision.map(|d| d.candidate).unwrap_or(state.position),
            position: state.position,
            signal: state.position / state.leverage.max(1.0),
            leverage: state.leverage,
            starting_balance: state.starting_balance,
            equity: mark,
            mark,
            pnl_pct: state.pnl_pct(mark),
            drawdown: state.current_drawdown(mark),
            peak_equity: state.peak_equity,
            fees: state.fees_paid,
            trades: state.trades,
            bars_seen: state.bars_seen,
            last_close: bar_close,
            bar_close,
            live_price: state.live_price,
            stale_after: self.stale_after,
            last_bar_ts: state.last_bar_ts,
            bars: self.bars.clone(),
            equity_curve: self.curve.clone(),
            log: self.log.clone(),
        }
    }
}

fn load_equity_curve(dir: &Path) -> Vec<PointView> {
    let Ok(text) = fs::read_to_string(dir.join("equity.csv")) else {
        return Vec::new();
    };
    let mut points = Vec::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() != 7 {
            continue;
        }
        let (Ok(ts), Ok(close), Ok(equity), Ok(drawdown), Ok(position)) = (
            fields[1].parse::<i64>(),
            fields[2].parse::<f64>(),
            fields[5].parse::<f64>(),
            fields[6].parse::<f64>(),
            fields[4].parse::<f64>(),
        ) else {
            continue;
        };
        points.push(PointView {
            ts,
            close,
            equity,
            drawdown,
            position,
        });
    }
    if points.len() > 2000 {
        points.drain(..points.len() - 2000);
    }
    points
}

fn load_model(ticker: &str, options: &Options) -> Result<ModelSnapshot, Box<dyn Error>> {
    let model_path = options
        .model
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("checkpoints/{ticker}.json")));
    let raw = fs::read_to_string(&model_path).map_err(|e| {
        format!(
            "{ticker}: cannot read {} ({e}) — run `cargo run -- {ticker}` first",
            model_path.display()
        )
    })?;
    let checkpoint: Checkpoint = serde_json::from_str(&raw)?;
    Ok(ModelSnapshot::from_checkpoint(&checkpoint)?)
}

fn placeholder_model(label: &str) -> ModelSnapshot {
    ModelSnapshot {
        equation: label.to_string(),
        prediction_mean: 0.0,
        prediction_std: 1.0,
        feature_min: vec![0.0; quant::N_FEATS],
        feature_max: vec![1.0; quant::N_FEATS],
        ins_sharpe: 0.0,
        oos_sharpe: 0.0,
        first_ts: 0,
        last_ts: 0,
        sample_count: 0,
        model_version: "strategy".into(),
    }
}

fn strategy_model(label: &str) -> ModelSnapshot {
    placeholder_model(label)
}

async fn run_replay(
    ticker: &str,
    options: &Options,
    days: f64,
) -> Result<AccountView, Box<dyn Error>> {
    let model = load_model(ticker, options)?;
    let data = fetch(ticker).await?;
    let cutoff = data.last_ts - (days * 86_400.0).round() as i64;
    let start = data
        .target_timestamps
        .iter()
        .position(|ts| *ts >= cutoff)
        .unwrap_or(0);
    if data.x.len().saturating_sub(start) < 2 {
        return Err(format!("not enough samples in the last {days} days").into());
    }
    let report = quant::paper::replay(
        &model,
        &data.x[start..],
        &data.target_scaled_return[start..],
        &data.target_scales[start..],
        &data.target_timestamps[start..],
        options.cost,
        options.balance,
        asset_type(ticker),
    );

    println!(
        "── {} replay · {:.1}d · cost {:.3}% ────────────────",
        ticker,
        days,
        options.cost * 100.0
    );
    println!(
        "  bars      {} ({:.1} days, {} → {})",
        report.bars,
        report.days,
        bar_iso(report.first_ts),
        bar_iso(report.last_ts)
    );
    println!(
        "  equity    ${:.2} → ${:.2} ({:+.2}%)",
        report.starting_balance, report.ending_equity, report.pnl_pct
    );
    println!(
        "  sharpe    {:.2} (annualized, like INS/OOS)",
        report.sharpe
    );
    println!("  max dd    {:.2}%", report.max_drawdown * 100.0);
    println!(
        "  trades    {} · fees ${:.2} · exposure {:.0}% · final position {:+.3}",
        report.trades.len(),
        report.fees,
        report.exposure * 100.0,
        report.ending_position
    );

    write_replay(ticker, &report)?;
    Ok(replay_view(ticker, &model, &report, &data))
}

fn write_replay(ticker: &str, report: &quant::paper::ReplayReport) -> std::io::Result<()> {
    let dir = PathBuf::from("demo").join(safe_name(ticker)).join("replay");
    fs::create_dir_all(&dir)?;
    let mut trades = fs::File::create(dir.join("trades.csv"))?;
    writeln!(trades, "ts_utc,bar_ts,from,to,equity")?;
    for trade in &report.trades {
        writeln!(
            trades,
            "{},{},{:+.4},{:+.4},{:.2}",
            bar_iso(trade.ts),
            trade.ts,
            trade.from,
            trade.to,
            trade.equity
        )?;
    }
    let mut equity = fs::File::create(dir.join("equity.csv"))?;
    writeln!(equity, "ts_utc,bar_ts,equity,position")?;
    for (ts, value, position) in &report.curve {
        writeln!(
            equity,
            "{},{},{:.2},{:+.4}",
            bar_iso(*ts),
            ts,
            value,
            position
        )?;
    }
    Ok(())
}

fn replay_view(
    ticker: &str,
    model: &ModelSnapshot,
    report: &quant::paper::ReplayReport,
    data: &quant::Dataset,
) -> AccountView {
    let bars = data
        .bars
        .iter()
        .rev()
        .take(160)
        .rev()
        .map(|bar| BarView {
            ts: bar.ts,
            open: bar.open,
            high: bar.high,
            low: bar.low,
            close: bar.close,
            volume: bar.volume,
        })
        .collect::<Vec<_>>();
    let mut peak = report.starting_balance;
    let curve = report
        .curve
        .iter()
        .map(|(ts, equity, position)| {
            peak = peak.max(*equity);
            PointView {
                ts: *ts,
                close: 0.0,
                equity: *equity,
                drawdown: quant::paper::drawdown(*equity, peak),
                position: *position,
            }
        })
        .collect::<Vec<_>>();
    let log = report
        .trades
        .iter()
        .rev()
        .take(20)
        .map(|trade| LogView {
            ts: bar_iso(trade.ts),
            text: format!(
                "replay fill {:+.3} → {:+.3} · equity ${:.2}",
                trade.from, trade.to, trade.equity
            ),
        })
        .collect();

    AccountView {
        ticker: format!("{ticker} · replay"),
        mode: "replay".into(),
        updated_at: now_iso(),
        equation: model.equation.clone(),
        model_version: model.model_version.clone(),
        ins_sharpe: model.ins_sharpe,
        oos_sharpe: model.oos_sharpe,
        replay_sharpe: Some(report.sharpe),
        guard: None,
        overfitted: (model.ins_sharpe / model.oos_sharpe).abs() > 1.44,
        prediction: report.last_prediction,
        raw_forecast: report.last_raw,
        candidate: report.last_candidate,
        position: report.ending_position,
        signal: report.ending_position,
        leverage: 1.0,
        starting_balance: report.starting_balance,
        equity: report.ending_equity,
        mark: report.ending_equity,
        pnl_pct: report.pnl_pct,
        drawdown: report.max_drawdown,
        peak_equity: report
            .curve
            .iter()
            .map(|(_, equity, _)| *equity)
            .fold(report.starting_balance, f64::max),
        fees: report.fees,
        trades: report.trades.len() as u64,
        bars_seen: report.bars as u64,
        last_close: data.bars.last().map(|bar| bar.close).unwrap_or(0.0),
        bar_close: data.bars.last().map(|bar| bar.close).unwrap_or(0.0),
        live_price: None,
        stale_after: 86400,
        last_bar_ts: data.bars.last().map(|bar| bar.ts),
        bars,
        equity_curve: curve,
        log,
    }
}

async fn run_walkforward(
    ticker: &str,
    options: &Options,
    window_days: f64,
) -> Result<Option<AccountView>, Box<dyn Error>> {
    let model = load_model(ticker, options)?;
    let data = fetch(ticker).await?;
    let window_seconds = (window_days * 86_400.0).round() as i64;
    let windows = quant::paper::walkforward(
        &model,
        &data.x,
        &data.target_scaled_return,
        &data.target_scales,
        &data.target_timestamps,
        window_seconds,
        options.cost,
        options.balance,
        asset_type(ticker),
    );
    if windows.is_empty() {
        return Err("not enough samples for walk-forward".into());
    }

    println!(
        "── {} walk-forward · window {:.1}d · cost {:.3}% ────────────────",
        ticker,
        window_days,
        options.cost * 100.0
    );
    println!("  window                     bars      pnl    sharpe   max dd  trades");
    for window in &windows {
        println!(
            "  {} → {}  {:>4}  {:+6.2}%  {:>8.2}  {:>6.2}%  {:>6}",
            bar_iso(window.first_ts).get(5..16).unwrap_or("?"),
            bar_iso(window.last_ts).get(5..16).unwrap_or("?"),
            window.bars,
            window.pnl_pct,
            window.sharpe,
            window.max_drawdown * 100.0,
            window.trades
        );
    }

    let profitable = windows.iter().filter(|w| w.pnl_pct > 0.0).count();
    let mut pnls: Vec<f64> = windows.iter().map(|w| w.pnl_pct).collect();
    pnls.sort_by(|a, b| a.total_cmp(b));
    let median = pnls[pnls.len() / 2];
    let mean = pnls.iter().sum::<f64>() / pnls.len() as f64;
    let sharpes: Vec<f64> = windows
        .iter()
        .filter(|w| w.bars >= 100)
        .map(|w| w.sharpe)
        .filter(|s| s.is_finite())
        .collect();
    let mean_sharpe = if sharpes.is_empty() {
        f64::NAN
    } else {
        sharpes.iter().sum::<f64>() / sharpes.len() as f64
    };
    let worst_dd = windows
        .iter()
        .map(|w| w.max_drawdown)
        .fold(0.0_f64, f64::max);
    let total_trades: usize = windows.iter().map(|w| w.trades).sum();
    println!(
        "  windows {} · profitable {}/{} · median {:+.2}% · mean {:+.2}% · mean sharpe {:.2} · worst dd {:.2}% · trades {}",
        windows.len(),
        profitable,
        windows.len(),
        median,
        mean,
        mean_sharpe,
        worst_dd * 100.0,
        total_trades
    );

    write_walkforward(ticker, &windows)?;

    if options.serve.is_none() {
        return Ok(None);
    }
    let report = quant::paper::replay(
        &model,
        &data.x,
        &data.target_scaled_return,
        &data.target_scales,
        &data.target_timestamps,
        options.cost,
        options.balance,
        asset_type(ticker),
    );
    Ok(Some(replay_view(ticker, &model, &report, &data)))
}

fn write_walkforward(ticker: &str, windows: &[quant::paper::WalkWindow]) -> std::io::Result<()> {
    let dir = PathBuf::from("demo").join(safe_name(ticker));
    fs::create_dir_all(&dir)?;
    let mut file = fs::File::create(dir.join("walkforward.csv"))?;
    writeln!(
        file,
        "first_ts,last_ts,bars,pnl_pct,sharpe,max_drawdown,trades,fees,ending_equity"
    )?;
    for window in windows {
        writeln!(
            file,
            "{},{},{},{:.4},{:.4},{:.6},{},{:.2},{:.2}",
            window.first_ts,
            window.last_ts,
            window.bars,
            window.pnl_pct,
            window.sharpe,
            window.max_drawdown,
            window.trades,
            window.fees,
            window.ending_equity
        )?;
    }
    Ok(())
}

fn poll_period(ticker: &str, options: &Options) -> Duration {
    if let Some(seconds) = options.poll {
        return Duration::from_secs(seconds.max(1));
    }
    if options.strategy.is_some() || options.ether {
        return Duration::from_secs(60);
    }
    let interval = asset_interval_duration(ticker).num_seconds().max(60);
    Duration::from_secs((interval / 6).clamp(10, 600) as u64)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let debug = std::env::args().any(|arg| arg == "--debug");
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(if debug {
        "debug"
    } else {
        "info"
    }))
    .init();

    let options = match parse_args(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(if message == USAGE { 0 } else { 2 });
        }
    };
    if options.tickers.is_empty() {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }

    if let Some(days) = options.replay {
        let mut views = Vec::new();
        for ticker in &options.tickers {
            match run_replay(ticker, &options, days).await {
                Ok(view) => views.push(view),
                Err(e) => warn!("{ticker}: replay failed: {e}"),
            }
        }
        if views.is_empty() {
            return Err("replay produced no results".into());
        }
        if let Some(port) = options.serve {
            let hub = Hub::new();
            for view in views {
                hub.publish(view);
            }
            serve(port, hub).await?;
        }
        return Ok(());
    }

    if let Some(window_days) = options.walkforward {
        let mut views = Vec::new();
        for ticker in &options.tickers {
            match run_walkforward(ticker, &options, window_days).await {
                Ok(Some(view)) => views.push(view),
                Ok(None) => {}
                Err(e) => warn!("{ticker}: walk-forward failed: {e}"),
            }
        }
        if let Some(port) = options.serve {
            if views.is_empty() {
                return Err("nothing to serve".into());
            }
            let hub = Hub::new();
            for view in views {
                hub.publish(view);
            }
            serve(port, hub).await?;
        }
        return Ok(());
    }

    let mut runners = Vec::new();
    for ticker in &options.tickers {
        match Runner::open(ticker, &options) {
            Ok(runner) => runners.push(runner),
            Err(e) => {
                warn!("{ticker}: {e}");
                if options.once || options.report {
                    return Err(e);
                }
            }
        }
    }
    if runners.is_empty() {
        return Err("no demo accounts could be opened".into());
    }

    if options.report {
        for runner in &runners {
            runner.report();
        }
        return Ok(());
    }

    let hub = Hub::new();
    if let Some(port) = options.serve {
        let server_hub = hub.clone();
        tokio::spawn(async move {
            if let Err(e) = serve(port, server_hub).await {
                warn!("dashboard stopped: {e}");
            }
        });
    }
    for runner in &runners {
        hub.set_leverage(&runner.ticker, runner.state.leverage);
        hub.publish(runner.view());
    }

    let mut cycle: u64 = 0;
    let limit = if options.once {
        Some(1)
    } else {
        options.cycles
    };
    loop {
        cycle += 1;
        for runner in runners.iter_mut() {
            runner.poll_price().await;
            runner.set_leverage(hub.leverage(&runner.ticker));
            if runner.history_due() {
                if let Err(e) = runner.refresh_history().await {
                    warn!("{}: history refresh failed: {e}", runner.ticker);
                    runner.note_error(&e.to_string());
                    if options.once {
                        return Err(e);
                    }
                }
                runner.schedule_history(&options);
            }
            hub.publish(runner.view());
        }
        for runner in runners.iter() {
            let _ = runner.save();
        }

        if limit.is_some_and(|n| n > 0 && cycle >= n) {
            break;
        }

        let tick = Duration::from_secs(options.tick.clamp(5, 3600));
        let now = tokio::time::Instant::now();
        let sleep = runners
            .iter()
            .map(|runner| (runner.next_history - now).max(Duration::from_secs(1)))
            .min()
            .unwrap_or(tick)
            .min(tick);
        info!(
            "cycle {cycle} done; next price tick in {}s (Ctrl+C to stop)",
            sleep.as_secs()
        );
        tokio::time::sleep(sleep).await;
    }
    for runner in &runners {
        runner.report();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args<'a>(values: &'a [&'a str]) -> impl Iterator<Item = String> + 'a {
        values.iter().map(|value| value.to_string())
    }

    #[test]
    fn parses_tickers_and_options() {
        let options = parse_args(args(&[
            "AAPL",
            "BTC-USD",
            "--balance",
            "2500",
            "--poll",
            "30",
            "--tick",
            "15",
            "--once",
        ]))
        .unwrap();
        assert_eq!(options.tickers, vec!["AAPL", "BTC-USD"]);
        assert_eq!(options.balance, 2500.0);
        assert_eq!(options.poll, Some(30));
        assert_eq!(options.tick, 15);
        assert!(options.once);
        assert_eq!(options.cost, COST_RATE);
    }

    #[test]
    fn rejects_unknown_option_and_invalid_balance() {
        assert!(parse_args(args(&["AAPL", "--wat"])).is_err());
        assert!(parse_args(args(&["AAPL", "--balance", "0"])).is_err());
        assert!(parse_args(args(&["AAPL", "--balance", "abc"])).is_err());
    }

    #[test]
    fn model_option_accepts_a_path() {
        let options = parse_args(args(&["NVDA", "--model", "demo/NVDA/model.json"])).unwrap();
        assert_eq!(
            options.model.unwrap().to_string_lossy(),
            "demo/NVDA/model.json"
        );
    }

    #[test]
    fn safe_names_replace_yahoo_symbol_characters() {
        assert_eq!(safe_name("NQ=F"), "NQ_F");
        assert_eq!(safe_name("^GSPC"), "_GSPC");
        assert_eq!(safe_name("BRK-B"), "BRK-B");
        assert_eq!(safe_name("BTC-USD"), "BTC-USD");
    }

    #[test]
    fn ether_uses_the_checkpoint_unless_retrain_is_requested() {
        let options = parse_args(args(&["BTC-USD", "ether"])).unwrap();
        assert!(options.ether);
        assert!(!options.ether_retrain);

        let options = parse_args(args(&["BTC-USD", "--ether", "--ether-retrain"])).unwrap();
        assert!(options.ether_retrain);
        assert_eq!(options.ether_iterations, 400);

        assert!(parse_args(args(&["BTC-USD", "--ether-iterations", "10"])).is_err());
        assert!(parse_args(args(&["BTC-USD", "--ether-retrain"])).is_err());
    }

    #[test]
    fn poll_period_follows_candle_interval() {
        let defaults = Options::default();
        assert_eq!(poll_period("AAPL", &defaults), Duration::from_secs(600));
        assert_eq!(poll_period("ES=F", &defaults), Duration::from_secs(150));
        assert_eq!(poll_period("^GSPC", &defaults), Duration::from_secs(600));
        let explicit = Options {
            poll: Some(5),
            ..Options::default()
        };
        assert_eq!(poll_period("AAPL", &explicit), Duration::from_secs(5));
    }
}
