use log::{debug, error, info, warn};
use quant::diff::{grad, lead};
use quant::{
    Checkpoint, Metrics, Payload, MIN_PREDICTION_STD, MODEL_VERSION, SCALE_FEATURE_INDEX, asset_type,
    build_context, checkpoint_is_valid, fetch, graph, julia_path, position_for, run_julia,
};
use std::{
    env, fs,
    io::{BufWriter, Write},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let default = if env::args().any(|arg| arg == "--debug") {
        "debug"
    } else {
        "info"
    };
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or(default)).init();
    info!("Starting pipeline");
    for token in env::args().skip(1) {
        if token == "--debug" {
            continue;
        }

        info!("Processing token: {}", token);
        let data = fetch(&token).await?;
        if data.x.len() < 50 {
            warn!(
                "{}: insufficient valid completed history ({} samples)",
                token,
                data.x.len()
            );
            continue;
        }
        if data.last_features_ts != Some(data.last_ts) {
            warn!(
                "{}: latest valid candle has no current feature vector; skipping prediction",
                token
            );
            continue;
        }
        fs::create_dir_all("checkpoints")?;
        let path = format!("checkpoints/{token}.json");
        let old: Option<Checkpoint> = fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let cache_valid = old.as_ref().is_some_and(|c| checkpoint_is_valid(c, &data));

        if cache_valid {
            info!("Using cached checkpoint for {}", token);
        } else {
            info!(
                "Cache invalid or missing, running Julia model for {}",
                token
            );
        }

        let mut payload = if cache_valid {
            let c = old.as_ref().unwrap();
            debug!(
                "Loading cached model: status={}, equation={:?}",
                c.status, c.equation
            );
            Payload {
                status: c.status.clone(),
                equation: c.equation.clone(),
                prediction_mean: c.prediction_mean,
                prediction_std: c.prediction_std,
                feature_min: c.feature_min.clone(),
                feature_max: c.feature_max.clone(),
                n: c.sample_count,
                metrics: c.metrics.clone(),
                validation: c.validation.clone(),
                reason: None,
            }
        } else {
            let julia = julia_path();
            debug!("Julia path: {}", julia);
            serde_json::from_str(&run_julia(
                default,
                &data.x,
                &data.target_scaled_return,
                &data.target_scales,
                &data.target_timestamps,
                asset_type(&token),
                None,
                None,
                false,
                &julia,
            )?)?
        };
        if payload.status == "ok" {
            payload.status = "accepted".into();
        }

        info!(
            "Model result: token={} status={} samples={} reason={:?}",
            token, payload.status, payload.n, payload.reason
        );

        let checkpoint = Checkpoint {
            model_version: MODEL_VERSION.into(),
            history: data.target_scaled_return.clone(),
            status: payload.status.clone(),
            equation: payload.equation.clone(),
            prediction_mean: payload.prediction_mean,
            prediction_std: payload.prediction_std,
            feature_min: payload.feature_min.clone(),
            feature_max: payload.feature_max.clone(),
            rejection_reason: payload.reason.clone(),
            first_ts: data.first_ts,
            last_ts: data.last_ts,
            sample_count: data.x.len(),
            metrics: payload.metrics.clone(),
            validation: payload.validation.clone(),
        };
        debug!("Saving checkpoint to {}", path);
        let mut out = BufWriter::new(fs::File::create(&path)?);
        serde_json::to_writer_pretty(&mut out, &checkpoint)?;
        out.flush()?;
        if payload.status != "accepted" {
            warn!("Model rejected, skipping prediction");
            continue;
        }
        let equation = payload
            .equation
            .as_deref()
            .ok_or("accepted model without equation")?;
        let metrics = payload.metrics.unwrap_or_else(|| Metrics::default());
        let prediction_mean = payload
            .prediction_mean
            .filter(|v| v.is_finite())
            .ok_or("accepted model without finite prediction mean")?;
        let prediction_std = payload
            .prediction_std
            .filter(|v| v.is_finite() && *v > MIN_PREDICTION_STD)
            .ok_or("accepted model without positive prediction standard deviation")?;
        debug!("Evaluating equation: {}", equation);
        let minima = payload
            .feature_min
            .as_deref()
            .ok_or("accepted model without feature minima")?;
        let maxima = payload
            .feature_max
            .as_deref()
            .ok_or("accepted model without feature maxima")?;
        let ctx = build_context(&data.last_features, minima, maxima);
        match meval::eval_str_with_context(equation, &ctx) {
            Ok(prediction) if prediction.is_finite() => {
                let scale = data.last_features[SCALE_FEATURE_INDEX];
                let raw_return = prediction * scale;
                let position = position_for(prediction, prediction_mean, prediction_std);
                let annualization = metrics.annualization.unwrap_or_else(|| 0.0);
                let ins_sharpe = metrics.ins_sharpe.unwrap_or_else(|| 0.0);
                let oos_sharpe = metrics.oos_sharpe.unwrap_or_else(|| 0.0);
                let overfitted = if (ins_sharpe / oos_sharpe).abs() > 1.44 {
                    "YES"
                } else {
                    "NO"
                };

                info!("###########################################################################################");
                info!("Equation: {equation}");
                info!(
                    "Prediction for {}: position={}, scaled_return={}, raw_return={}",
                    token,
                    (position * 10000.0).round() / 10000.0,
                    (prediction * 10000.0).round() / 10000.0,
                    (raw_return * 10000.0).round() / 10000.0
                );

                info!("###########################################################################################");
                info!("Overfitted: {}", overfitted);
                info!(
                    "[INS] Sharpe: {:#?}; deannualized: {:#?}",
                    (ins_sharpe * 10000.0).round() / 10000.0,
                    (ins_sharpe * 10000.0 / annualization.sqrt()).round() / 10000.0
                );
                info!(
                    "[OOS] Sharpe: {:#?}; deannualized: {:#?}",
                    (oos_sharpe * 10000.0).round() / 10000.0,
                    (oos_sharpe * 10000.0 / annualization.sqrt()).round() / 10000.0
                );
                info!("###########################################################################################");

                let gradient = match grad(equation, &data.last_features, minima, maxima) {
                    Ok(values) => {
                        let loco = lead(values.clone());
                        let det = match loco.1 {
                            _ if loco.1 < 0.5 => "low",
                            _ if loco.1 > 0.9 => "high",
                            _ => "mid",
                        };
                        info!("Gradient (∂f/∂x_scaled): {:?}", values);
                        info!(
                            "Leading variable: x{} ({}%); determination: {}",
                            loco.0,
                            ((loco.1) * 100.0).round(),
                            det
                        );
                        Some(values)
                    }
                    Err(e) => {
                        warn!("Gradient computation failed: {e}");
                        None
                    }
                };

                info!("###########################################################################################");
                let graph_path = graph::render_passport(
                    &token,
                    &data.bars,
                    &data.last_features,
                    minima,
                    maxima,
                    prediction,
                    raw_return,
                    position,
                    metrics.ins_sharpe.unwrap_or(0.0),
                    metrics.oos_sharpe.unwrap_or(0.0),
                    equation,
                    gradient.as_deref(),
                )?;
                info!("Passport saved to {}", graph_path.display());
            }
            Ok(_) => warn!("Non-finite equation result for {}", token),
            Err(e) => error!("Evaluation error for {}: {}", token, e),
        }
    }
    info!("Pipeline complete");
    Ok(())
}
