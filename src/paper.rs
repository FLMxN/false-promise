use serde::{Deserialize, Serialize};

use crate::{Checkpoint, N_FEATS, SCALE_FEATURE_INDEX, build_context, position_for};

pub const COST_RATE: f64 = 0.0005;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelSnapshot {
    pub equation: String,
    pub prediction_mean: f64,
    pub prediction_std: f64,
    pub feature_min: Vec<f64>,
    pub feature_max: Vec<f64>,
    pub ins_sharpe: f64,
    pub oos_sharpe: f64,
    pub first_ts: i64,
    pub last_ts: i64,
    pub sample_count: usize,
    pub model_version: String,
}

impl ModelSnapshot {
    pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self, String> {
        if checkpoint.status != "accepted" {
            return Err(format!(
                "checkpoint status is {:?}, not \"accepted\"; run `cargo run -- <TICKER>` first",
                checkpoint.status
            ));
        }
        if checkpoint.model_version != crate::MODEL_VERSION {
            return Err(format!(
                "checkpoint model version {} does not match {}; retrain with `cargo run -- <TICKER>`",
                checkpoint.model_version,
                crate::MODEL_VERSION
            ));
        }
        let equation = checkpoint
            .equation
            .clone()
            .ok_or("accepted checkpoint without equation")?;
        let prediction_mean = checkpoint
            .prediction_mean
            .filter(|v| v.is_finite())
            .ok_or("checkpoint without finite prediction mean")?;
        let prediction_std = checkpoint
            .prediction_std
            .filter(|v| v.is_finite() && *v > crate::MIN_PREDICTION_STD)
            .ok_or("checkpoint without positive prediction scale")?;
        let feature_min = checkpoint
            .feature_min
            .clone()
            .filter(|v| v.len() == N_FEATS && crate::all_finite(v))
            .ok_or("checkpoint without valid feature minima")?;
        let feature_max = checkpoint
            .feature_max
            .clone()
            .filter(|v| v.len() == N_FEATS && crate::all_finite(v))
            .ok_or("checkpoint without valid feature maxima")?;
        let metrics = checkpoint.metrics.clone().unwrap_or_default();
        Ok(Self {
            equation,
            prediction_mean,
            prediction_std,
            feature_min,
            feature_max,
            ins_sharpe: metrics.ins_sharpe.unwrap_or(0.0),
            oos_sharpe: metrics.oos_sharpe.unwrap_or(0.0),
            first_ts: checkpoint.first_ts,
            last_ts: checkpoint.last_ts,
            sample_count: checkpoint.sample_count,
            model_version: checkpoint.model_version.clone(),
        })
    }

    pub fn from_payload(
        payload: &crate::Payload,
        first_ts: i64,
        last_ts: i64,
        version: &str,
    ) -> Result<Self, String> {
        if payload.status != "ok" && payload.status != "accepted" {
            return Err(format!(
                "training rejected: {}",
                payload.reason.clone().unwrap_or_else(|| "no reason".into())
            ));
        }
        let equation = payload
            .equation
            .clone()
            .ok_or("training produced no equation")?;
        let prediction_mean = payload
            .prediction_mean
            .filter(|v| v.is_finite())
            .ok_or("training produced no finite prediction mean")?;
        let prediction_std = payload
            .prediction_std
            .filter(|v| v.is_finite() && *v > crate::MIN_PREDICTION_STD)
            .ok_or("training produced no positive prediction scale")?;
        let feature_min = payload
            .feature_min
            .clone()
            .filter(|v| v.len() == N_FEATS && crate::all_finite(v))
            .ok_or("training produced invalid feature minima")?;
        let feature_max = payload
            .feature_max
            .clone()
            .filter(|v| v.len() == N_FEATS && crate::all_finite(v))
            .ok_or("training produced invalid feature maxima")?;
        let metrics = payload.metrics.clone().unwrap_or_default();
        Ok(Self {
            equation,
            prediction_mean,
            prediction_std,
            feature_min,
            feature_max,
            ins_sharpe: metrics.ins_sharpe.unwrap_or(0.0),
            oos_sharpe: metrics.oos_sharpe.unwrap_or(0.0),
            first_ts,
            last_ts,
            sample_count: payload.n,
            model_version: version.into(),
        })
    }

    pub fn predict(&self, features: &[f64]) -> Result<f64, String> {
        let ctx = build_context(features, &self.feature_min, &self.feature_max);
        let prediction =
            meval::eval_str_with_context(&self.equation, &ctx).map_err(|e| e.to_string())?;
        if !prediction.is_finite() {
            return Err("equation produced a non-finite value".into());
        }
        Ok(prediction)
    }

    pub fn position(&self, prediction: f64) -> f64 {
        position_for(prediction, self.prediction_mean, self.prediction_std)
    }
}

#[derive(Clone, Debug)]
pub struct Decision {
    pub prediction: f64,
    pub raw_forecast: f64,
    pub candidate: f64,
    pub position: f64,
    pub changed: bool,
}

pub fn decide(
    model: &ModelSnapshot,
    features: &[f64],
    previous_position: f64,
    cost_rate: f64,
    leverage: f64,
) -> Result<Decision, String> {
    if features.len() != N_FEATS {
        return Err(format!(
            "expected {N_FEATS} features, got {}",
            features.len()
        ));
    }
    let leverage = leverage.clamp(1.0, 10.0);
    let prediction = model.predict(features)?;
    let raw_forecast = prediction * features[SCALE_FEATURE_INDEX];
    let candidate = leverage * model.position(prediction);

    // Mirrors Julia's cost_weighted gate: only move when the forecast incremental
    // return covers the turnover cost.
    let change = candidate - previous_position;
    let position = if change * raw_forecast > change.abs() * cost_rate {
        candidate
    } else {
        previous_position
    };

    Ok(Decision {
        prediction,
        raw_forecast,
        candidate,
        position,
        changed: (position - previous_position).abs() > 1e-12,
    })
}

pub fn settle(equity: f64, position: f64, previous_close: f64, close: f64) -> f64 {
    if previous_close <= 0.0 || close <= 0.0 {
        return equity;
    }
    equity * (1.0 + position * (close / previous_close - 1.0))
}

pub fn trade_fee(delta_position: f64, equity: f64, cost_rate: f64) -> f64 {
    delta_position.abs() * equity * cost_rate
}

pub fn drawdown(equity: f64, peak: f64) -> f64 {
    if peak <= 0.0 {
        return 0.0;
    }
    (1.0 - equity / peak).max(0.0)
}

#[derive(Clone, Debug, Serialize)]
pub struct ReplayTrade {
    pub ts: i64,
    pub from: f64,
    pub to: f64,
    pub equity: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ReplayReport {
    pub bars: usize,
    pub first_ts: i64,
    pub last_ts: i64,
    pub days: f64,
    pub starting_balance: f64,
    pub ending_equity: f64,
    pub pnl_pct: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub fees: f64,
    pub exposure: f64,
    pub ending_position: f64,
    pub last_prediction: f64,
    pub last_candidate: f64,
    pub last_raw: f64,
    pub trades: Vec<ReplayTrade>,
    pub curve: Vec<(i64, f64, f64)>,
}

/// Replays historical samples through the same cost-gated decision the live
/// agent uses. `features[i]` is the feature vector at bar `t`, and
/// `scaled_returns[i] * scales[i]` is the raw return from `t` to the next bar.
#[allow(clippy::too_many_arguments)]
pub fn replay(
    model: &ModelSnapshot,
    features: &[Vec<f64>],
    scaled_returns: &[f64],
    scales: &[f64],
    timestamps: &[i64],
    cost_rate: f64,
    starting_balance: f64,
    asset_type: &str,
) -> ReplayReport {
    let n = features
        .len()
        .min(scaled_returns.len())
        .min(scales.len())
        .min(timestamps.len());

    let mut equity = starting_balance;
    let mut peak = starting_balance;
    let mut max_drawdown: f64 = 0.0;
    let mut position = 0.0;
    let mut fees = 0.0;
    let mut trades = Vec::new();
    let mut curve = Vec::with_capacity(n);
    let mut returns = Vec::with_capacity(n);
    let mut exposure = 0usize;
    let mut last_prediction = f64::NAN;
    let mut last_candidate = position;
    let mut last_raw = 0.0;

    for i in 0..n {
        let before = equity;
        if let Ok(prediction) = model.predict(&features[i]) {
            let candidate = model.position(prediction);
            let raw = prediction * scales[i];
            last_prediction = prediction;
            last_candidate = candidate;
            last_raw = raw;
            let change = candidate - position;

            // Same gate as Julia's `cost_weighted` and the live agent.
            if change * raw > change.abs() * cost_rate {
                let fee = trade_fee(change, equity, cost_rate);
                equity -= fee;
                fees += fee;
                trades.push(ReplayTrade {
                    ts: timestamps[i],
                    from: position,
                    to: candidate,
                    equity,
                });
                position = candidate;
            }
        }

        if position.abs() > 1e-12 {
            exposure += 1;
        }

        let raw_return = scaled_returns[i] * scales[i];
        if raw_return.is_finite() {
            equity *= 1.0 + position * raw_return;
            equity = equity.max(0.0);
        }
        peak = peak.max(equity);
        max_drawdown = max_drawdown.max(drawdown(equity, peak));
        if before > 0.0 {
            returns.push(equity / before - 1.0);
        }
        curve.push((timestamps[i], equity, position));
    }

    let sharpe = if returns.len() > 2 {
        let mean = returns.iter().sum::<f64>() / returns.len() as f64;
        let variance =
            returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (returns.len() - 1) as f64;
        let std = variance.sqrt();
        match crate::periods_per_year(asset_type) {
            Some(periods) if std > 0.0 => mean / std * periods.sqrt(),
            _ => f64::NAN,
        }
    } else {
        f64::NAN
    };

    let first_ts = timestamps.first().copied().unwrap_or(0);
    let last_ts = timestamps.last().copied().unwrap_or(0);
    ReplayReport {
        bars: n,
        first_ts,
        last_ts,
        days: (last_ts - first_ts) as f64 / 86_400.0,
        starting_balance,
        ending_equity: equity,
        pnl_pct: if starting_balance > 0.0 {
            (equity / starting_balance - 1.0) * 100.0
        } else {
            0.0
        },
        sharpe,
        max_drawdown,
        fees,
        exposure: if n > 0 {
            exposure as f64 / n as f64
        } else {
            0.0
        },
        ending_position: position,
        last_prediction,
        last_candidate,
        last_raw,
        trades,
        curve,
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct WalkWindow {
    pub first_ts: i64,
    pub last_ts: i64,
    pub bars: usize,
    pub pnl_pct: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    pub trades: usize,
    pub fees: f64,
    pub ending_equity: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct GuardVerdict {
    pub ok: bool,
    pub oos: bool,
    pub windows: usize,
    pub median_pnl: f64,
    pub mean_sharpe: f64,
}

/// Index of the first sample that belongs to the out-of-sample tail, i.e. was
/// recorded after the checkpoint saw its last training bar.
pub fn oos_start(timestamps: &[i64], model_last_ts: i64) -> usize {
    timestamps.partition_point(|ts| *ts <= model_last_ts)
}

/// Verdict for the walk-forward guard: trade only when the median return of the
/// last `last_n` windows is positive.
pub fn guard_verdict(windows: &[WalkWindow], last_n: usize) -> GuardVerdict {
    if windows.is_empty() || last_n == 0 {
        return GuardVerdict {
            ok: false,
            oos: false,
            windows: 0,
            median_pnl: f64::NAN,
            mean_sharpe: f64::NAN,
        };
    }
    let take = last_n.min(windows.len());
    let slice = &windows[windows.len() - take..];
    let mut pnls: Vec<f64> = slice.iter().map(|w| w.pnl_pct).collect();
    pnls.sort_by(|a, b| a.total_cmp(b));
    let median_pnl = pnls[pnls.len() / 2];
    let sharpes: Vec<f64> = slice
        .iter()
        .map(|w| w.sharpe)
        .filter(|s| s.is_finite())
        .collect();
    let mean_sharpe = if sharpes.is_empty() {
        f64::NAN
    } else {
        sharpes.iter().sum::<f64>() / sharpes.len() as f64
    };
    GuardVerdict {
        ok: median_pnl > 0.0,
        oos: false,
        windows: take,
        median_pnl,
        mean_sharpe,
    }
}

/// Splits the samples into consecutive, non-overlapping time windows and
/// replays each one independently from `starting_balance`, so every window's
/// return is directly comparable.
#[allow(clippy::too_many_arguments)]
pub fn walkforward(
    model: &ModelSnapshot,
    features: &[Vec<f64>],
    scaled_returns: &[f64],
    scales: &[f64],
    timestamps: &[i64],
    window_seconds: i64,
    cost_rate: f64,
    starting_balance: f64,
    asset_type: &str,
) -> Vec<WalkWindow> {
    let n = features
        .len()
        .min(scaled_returns.len())
        .min(scales.len())
        .min(timestamps.len());
    if n == 0 || window_seconds <= 0 {
        return Vec::new();
    }

    let mut windows = Vec::new();
    let mut start = 0usize;
    let mut window_start_ts = timestamps[0];
    for i in 0..n {
        if timestamps[i] - window_start_ts >= window_seconds {
            windows.push(replay_window(
                model,
                features,
                scaled_returns,
                scales,
                timestamps,
                start,
                i,
                cost_rate,
                starting_balance,
                asset_type,
            ));
            start = i;
            window_start_ts = timestamps[i];
        }
    }
    if start < n {
        windows.push(replay_window(
            model,
            features,
            scaled_returns,
            scales,
            timestamps,
            start,
            n,
            cost_rate,
            starting_balance,
            asset_type,
        ));
    }
    windows
}

#[allow(clippy::too_many_arguments)]
fn replay_window(
    model: &ModelSnapshot,
    features: &[Vec<f64>],
    scaled_returns: &[f64],
    scales: &[f64],
    timestamps: &[i64],
    start: usize,
    end: usize,
    cost_rate: f64,
    starting_balance: f64,
    asset_type: &str,
) -> WalkWindow {
    let report = replay(
        model,
        &features[start..end],
        &scaled_returns[start..end],
        &scales[start..end],
        &timestamps[start..end],
        cost_rate,
        starting_balance,
        asset_type,
    );
    WalkWindow {
        first_ts: report.first_ts,
        last_ts: report.last_ts,
        bars: report.bars,
        pnl_pct: report.pnl_pct,
        sharpe: report.sharpe,
        max_drawdown: report.max_drawdown,
        trades: report.trades.len(),
        fees: report.fees,
        ending_equity: report.ending_equity,
    }
}

fn unit_leverage() -> f64 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PaperState {
    pub ticker: String,
    pub created_at: String,
    pub updated_at: String,
    pub starting_balance: f64,
    pub equity: f64,
    pub peak_equity: f64,
    /// Exposure as a fraction of equity, already multiplied by `leverage`.
    pub position: f64,
    /// Dashboard leverage multiplier (1..=10) applied to the model signal.
    #[serde(default = "unit_leverage")]
    pub leverage: f64,
    pub last_bar_ts: Option<i64>,
    /// Equity is marked from this price: the last candle close, or the price of
    /// the last fill when a rebalance happened mid-candle.
    pub last_close: Option<f64>,
    /// Close of the latest completed candle, for display.
    #[serde(default)]
    pub bar_close: Option<f64>,
    /// Latest observed market price between candle closes.
    #[serde(default)]
    pub live_price: Option<f64>,
    pub fees_paid: f64,
    pub trades: u64,
    pub bars_seen: u64,
    pub model: ModelSnapshot,
}

impl PaperState {
    pub fn new(ticker: &str, balance: f64, model: ModelSnapshot, now: &str) -> Self {
        Self {
            ticker: ticker.into(),
            created_at: now.into(),
            updated_at: now.into(),
            starting_balance: balance,
            equity: balance,
            peak_equity: balance,
            position: 0.0,
            leverage: 1.0,
            last_bar_ts: None,
            last_close: None,
            bar_close: None,
            live_price: None,
            fees_paid: 0.0,
            trades: 0,
            bars_seen: 0,
            model,
        }
    }

    pub fn is_initialized(&self) -> bool {
        self.last_bar_ts.is_some() && self.last_close.is_some()
    }

    pub fn mark_to_market(&self, price: f64) -> f64 {
        match self.last_close {
            Some(close) if close > 0.0 && price > 0.0 => {
                self.equity * (1.0 + self.position * (price / close - 1.0))
            }
            _ => self.equity,
        }
    }

    /// Marks the account to a completed candle. Returns `false` when the bar is
    /// stale (not newer than the last one seen), so revisions of Yahoo's last
    /// candle cannot rewind the account.
    pub fn settle_to(&mut self, bar_ts: i64, close: f64) -> bool {
        if let Some(previous_ts) = self.last_bar_ts {
            if bar_ts <= previous_ts {
                return false;
            }
        }
        if let Some(previous_close) = self.last_close {
            self.equity = settle(self.equity, self.position, previous_close, close);
        }
        self.last_bar_ts = Some(bar_ts);
        self.last_close = Some(close);
        self.bar_close = Some(close);
        self.bars_seen = self.bars_seen.saturating_add(1);
        self.peak_equity = self.peak_equity.max(self.equity);
        true
    }

    /// Records the latest market price and marks the peak equity against it, so
    /// the dashboard shows the drawdown of open positions, not just of closes.
    pub fn observe_price(&mut self, price: f64) {
        if !price.is_finite() || price <= 0.0 {
            return;
        }
        self.live_price = Some(price);
        let mark = self.mark_to_market(price);
        self.peak_equity = self.peak_equity.max(mark);
    }

    pub fn mark_price(&self) -> Option<f64> {
        self.live_price.or(self.bar_close).or(self.last_close)
    }

    /// Applies the decision at `price`: the position changes immediately and the
    /// equity anchor moves to the fill price, so the next settlement only
    /// captures the return from the fill to the candle close.
    pub fn rebalance(&mut self, decision: &Decision, cost_rate: f64, price: f64, now: &str) {
        if decision.changed {
            let delta = decision.position - self.position;
            let fee = trade_fee(delta, self.equity, cost_rate);
            self.fees_paid += fee;
            self.equity -= fee;
            self.position = decision.position;
            if price.is_finite() && price > 0.0 {
                self.last_close = Some(price);
                self.live_price = Some(price);
            }
            self.trades = self.trades.saturating_add(1);
            self.peak_equity = self.peak_equity.max(self.equity);
        }
        self.updated_at = now.into();
    }

    pub fn pnl_pct(&self, mark: f64) -> f64 {
        if self.starting_balance <= 0.0 {
            return 0.0;
        }
        (mark / self.starting_balance - 1.0) * 100.0
    }

    pub fn current_drawdown(&self, mark: f64) -> f64 {
        drawdown(mark, self.peak_equity.max(mark))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> ModelSnapshot {
        ModelSnapshot {
            equation: "x9 * (x3 * (x4 * x3)) * (x4 * cbrt(x3))".into(),
            prediction_mean: 0.0,
            prediction_std: 0.1,
            feature_min: vec![-1.0; N_FEATS],
            feature_max: vec![1.0; N_FEATS],
            ins_sharpe: 1.0,
            oos_sharpe: 1.0,
            first_ts: 1,
            last_ts: 2,
            sample_count: 100,
            model_version: crate::MODEL_VERSION.into(),
        }
    }

    fn features() -> Vec<f64> {
        let mut values = vec![0.0; N_FEATS];
        values[2] = 0.1;
        values[3] = 0.2;
        values[7] = 0.01;
        values[8] = 0.5;
        values
    }

    #[test]
    fn decision_matches_equation_and_tanh_calibration() {
        let model = model();
        let decision = decide(&model, &features(), 0.0, COST_RATE, 1.0).unwrap();
        let prediction = model.predict(&features()).unwrap();
        assert!((decision.prediction - prediction).abs() < 1e-12);
        assert!((decision.candidate - model.position(prediction)).abs() < 1e-12);
        assert!((decision.raw_forecast - prediction * 0.01).abs() < 1e-15);
    }

    #[test]
    fn cost_gate_holds_position_when_forecast_is_small() {
        let model = ModelSnapshot {
            prediction_mean: 0.0,
            prediction_std: 1.0,
            ..model()
        };
        let mut flat = features();
        flat[8] = 0.0;
        flat[2] = 0.0;
        flat[3] = 0.0;
        let decision = decide(&model, &flat, 0.25, COST_RATE, 1.0).unwrap();
        assert_eq!(decision.position, 0.25);
        assert!(!decision.changed);
    }

    #[test]
    fn leverage_scales_the_target_exposure() {
        let model = model();
        let decision = decide(&model, &features(), 0.0, 0.0, 4.0).unwrap();
        let base = model.position(model.predict(&features()).unwrap());
        assert!((decision.candidate - 4.0 * base).abs() < 1e-12);
    }

    #[test]
    fn settlement_applies_position_weighted_return() {
        assert!((settle(1000.0, 0.5, 100.0, 110.0) - 1050.0).abs() < 1e-9);
        assert!((settle(1000.0, -1.0, 100.0, 90.0) - 1100.0).abs() < 1e-9);
        assert_eq!(settle(1000.0, 1.0, 0.0, 90.0), 1000.0);
    }

    #[test]
    fn rebalance_charges_fee_and_tracks_peak() {
        let now = "2026-12-09T00:00:00Z";
        let mut state = PaperState::new("TEST", 1000.0, model(), now);
        state.settle_to(3600, 100.0);
        let decision = Decision {
            prediction: 1.0,
            raw_forecast: 0.01,
            candidate: 0.8,
            position: 0.8,
            changed: true,
        };
        state.rebalance(&decision, COST_RATE, 100.0, now);
        assert!((state.position - 0.8).abs() < 1e-12);
        assert!((state.equity - (1000.0 - 0.8 * 1000.0 * COST_RATE)).abs() < 1e-9);
        assert_eq!(state.trades, 1);
        assert_eq!(state.last_close, Some(100.0));
    }

    #[test]
    fn mid_candle_fill_moves_the_equity_anchor() {
        let now = "2026-12-09T00:00:00Z";
        let mut state = PaperState::new("TEST", 1000.0, model(), now);
        state.settle_to(3600, 100.0);
        let decision = Decision {
            prediction: 1.0,
            raw_forecast: 0.01,
            candidate: 1.0,
            position: 1.0,
            changed: true,
        };
        state.rebalance(&decision, COST_RATE, 102.0, now);
        assert_eq!(state.last_close, Some(102.0));
        // Next candle closes lower than the fill: settlement starts at 102.
        state.settle_to(7200, 101.0);
        let expected = (1000.0 - 1000.0 * COST_RATE) * (101.0 / 102.0);
        assert!((state.equity - expected).abs() < 1e-9);
        assert_eq!(state.bar_close, Some(101.0));
    }

    #[test]
    fn observed_price_updates_peak_and_mark() {
        let now = "2026-12-09T00:00:00Z";
        let mut state = PaperState::new("TEST", 1000.0, model(), now);
        state.settle_to(3600, 100.0);
        state.position = 1.0;
        state.observe_price(105.0);
        assert_eq!(state.mark_price(), Some(105.0));
        assert!((state.mark_to_market(105.0) - 1050.0).abs() < 1e-9);
        assert!((state.peak_equity - 1050.0).abs() < 1e-9);
        state.observe_price(f64::NAN);
        assert_eq!(state.mark_price(), Some(105.0));
    }

    #[test]
    fn stale_bar_does_not_rewind_the_account() {
        let now = "2026-12-09T00:00:00Z";
        let mut state = PaperState::new("TEST", 1000.0, model(), now);
        assert!(state.settle_to(7200, 100.0));
        state.position = 1.0;
        assert!(!state.settle_to(3600, 90.0));
        assert_eq!(state.last_bar_ts, Some(7200));
        assert_eq!(state.last_close, Some(100.0));
        assert_eq!(state.equity, 1000.0);
        assert_eq!(state.bars_seen, 1);
    }

    #[test]
    fn state_round_trips_through_json() {
        let now = "2026-12-09T00:00:00Z";
        let state = PaperState::new("TEST", 500.0, model(), now);
        let encoded = serde_json::to_string(&state).unwrap();
        let decoded: PaperState = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.equity, 500.0);
        assert_eq!(decoded.model.equation, model().equation);
    }

    #[test]
    fn rejected_checkpoint_is_refused() {
        let checkpoint = Checkpoint {
            model_version: crate::MODEL_VERSION.into(),
            history: vec![],
            status: "rejected".into(),
            equation: None,
            prediction_mean: None,
            prediction_std: None,
            feature_min: None,
            feature_max: None,
            rejection_reason: Some("test".into()),
            first_ts: 0,
            last_ts: 0,
            sample_count: 0,
            metrics: None,
            validation: None,
        };
        assert!(ModelSnapshot::from_checkpoint(&checkpoint).is_err());
    }

    fn replay_model(equation: &str) -> ModelSnapshot {
        ModelSnapshot {
            equation: equation.into(),
            prediction_mean: 0.0,
            prediction_std: 1.0,
            feature_min: vec![-1.0; N_FEATS],
            feature_max: vec![1.0; N_FEATS],
            ins_sharpe: 0.0,
            oos_sharpe: 0.0,
            first_ts: 0,
            last_ts: 0,
            sample_count: 0,
            model_version: "test".into(),
        }
    }

    fn replay_inputs(
        n: usize,
        feature: f64,
        scale: f64,
        ret: f64,
    ) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, Vec<i64>) {
        let features = vec![vec![feature; N_FEATS]; n];
        let scaled = vec![ret / scale; n];
        let scales = vec![scale; n];
        let timestamps = (0..n as i64).map(|i| 1_700_000_000 + i * 900).collect();
        (features, scaled, scales, timestamps)
    }

    #[test]
    fn replay_trades_when_forecast_covers_cost() {
        let (features, scaled, scales, ts) = replay_inputs(10, 0.8, 0.01, 0.001);
        let report = replay(
            &replay_model("x1"),
            &features,
            &scaled,
            &scales,
            &ts,
            0.0,
            1000.0,
            "futures",
        );
        assert_eq!(report.trades.len(), 1);
        assert!((report.ending_position - 0.8f64.tanh()).abs() < 1e-12);
        assert!(report.ending_equity > 1000.0);
        assert_eq!(report.curve.len(), 10);
        assert!(report.exposure > 0.9);
        assert_eq!(report.bars, 10);
    }

    #[test]
    fn replay_holds_flat_when_forecast_is_below_cost() {
        let (features, scaled, scales, ts) = replay_inputs(10, 0.8, 1e-7, 1e-7);
        let report = replay(
            &replay_model("x1"),
            &features,
            &scaled,
            &scales,
            &ts,
            0.0005,
            1000.0,
            "futures",
        );
        assert!(report.trades.is_empty());
        assert_eq!(report.ending_equity, 1000.0);
        assert_eq!(report.exposure, 0.0);
    }

    #[test]
    fn replay_tracks_drawdown_and_days() {
        let n = 6;
        let mut features = vec![vec![0.8; N_FEATS]; n];
        features[0][0] = 0.8;
        let scaled = vec![0.1, -0.2, -0.2, -0.2, 0.1, 0.1];
        let scales = vec![0.01; n];
        let ts: Vec<i64> = (0..n as i64)
            .map(|i| 1_700_000_000 + i * 86_400 / 2)
            .collect();
        let report = replay(
            &replay_model("x1"),
            &features,
            &scaled,
            &scales,
            &ts,
            0.0,
            1000.0,
            "stock",
        );
        assert!(report.max_drawdown > 0.0);
        assert!((report.days - 2.5).abs() < 1e-9);
        assert!(report.sharpe.is_finite());
    }

    #[test]
    fn walkforward_splits_windows_and_reports_independent_returns() {
        let n = 12;
        let features = vec![vec![0.8; N_FEATS]; n];
        let mut returns = vec![0.001; n];
        for value in returns.iter_mut().skip(4).take(4) {
            *value = -0.001;
        }
        let scales = vec![0.01; n];
        let scaled = returns.iter().map(|r| r / 0.01).collect::<Vec<_>>();
        let ts: Vec<i64> = (0..n as i64).map(|i| 1_700_000_000 + i * 900).collect();
        let windows = walkforward(
            &replay_model("x1"),
            &features,
            &scaled,
            &scales,
            &ts,
            3600,
            0.0,
            1000.0,
            "futures",
        );
        assert_eq!(windows.len(), 3);
        assert!(windows.iter().all(|w| w.bars == 4));
        assert!(windows[0].pnl_pct > 0.0);
        assert!(windows[1].pnl_pct < 0.0);
        assert!(windows[2].pnl_pct > 0.0);
        let position = 0.8f64.tanh();
        let expected = 1000.0 * (1.0 - position * 0.001).powi(4);
        assert!((windows[1].ending_equity - expected).abs() < 1e-6);
    }

    fn window(pnl: f64, sharpe: f64) -> WalkWindow {
        WalkWindow {
            first_ts: 0,
            last_ts: 0,
            bars: 100,
            pnl_pct: pnl,
            sharpe,
            max_drawdown: 0.0,
            trades: 0,
            fees: 0.0,
            ending_equity: 0.0,
        }
    }

    #[test]
    fn guard_uses_median_of_the_last_windows() {
        let windows = vec![window(-5.0, -1.0), window(-1.0, -0.5), window(2.0, 1.5)];
        let blocked = guard_verdict(&windows, 3);
        assert!(!blocked.ok);
        assert!((blocked.median_pnl + 1.0).abs() < 1e-12);
        assert_eq!(blocked.windows, 3);

        let allowed = guard_verdict(&windows, 2);
        assert!(allowed.ok);
        assert!((allowed.median_pnl - 2.0).abs() < 1e-12);
        assert_eq!(allowed.windows, 2);

        let empty = guard_verdict(&[], 3);
        assert!(!empty.ok);
        assert_eq!(empty.windows, 0);
    }

    #[test]
    fn oos_start_skips_training_samples() {
        let timestamps = [10, 20, 30, 40, 50];
        assert_eq!(oos_start(&timestamps, 30), 3);
        assert_eq!(oos_start(&timestamps, 0), 0);
        assert_eq!(oos_start(&timestamps, 99), 5);
    }
}
