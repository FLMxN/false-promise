//! Classic, well-known strategies that trade the finest available candles.
//!
//! The demo agent can run in model mode (symbolic-regression equation) or in
//! strategy mode. Strategy mode needs no checkpoint: it derives a target
//! position straight from the candle series, which is why it is the cheapest
//! way to exercise the execution path.

use crate::Bar;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Strategy {
    /// Long while the fast SMA is above the slow SMA, short otherwise.
    Sma { fast: usize, slow: usize },
    /// Wilder-style mean reversion: buy oversold, sell overbought, hold in between.
    Rsi { period: usize, low: f64, high: f64 },
    /// Donchian breakout on the previous `period` candles.
    Breakout { period: usize },
}

impl Strategy {
    pub const SPECS: &'static str = "sma:<fast>:<slow>, rsi:<period>:<low>:<high>, breakout:<period>";

    pub fn parse(spec: &str) -> Result<Self, String> {
        let parts: Vec<&str> = spec.split(':').collect();
        match parts.as_slice() {
            ["sma", fast, slow] => {
                let fast: usize = fast
                    .parse()
                    .map_err(|e| format!("invalid Sma fast period: {e}"))?;
                let slow: usize = slow
                    .parse()
                    .map_err(|e| format!("invalid Sma slow period: {e}"))?;
                if fast < 2 || fast >= slow {
                    return Err("sma requires 2 <= fast < slow".into());
                }
                Ok(Self::Sma { fast, slow })
            }
            ["rsi", period, low, high] => {
                let period: usize = period
                    .parse()
                    .map_err(|e| format!("invalid Rsi period: {e}"))?;
                let low: f64 = low.parse().map_err(|e| format!("invalid Rsi low: {e}"))?;
                let high: f64 = high
                    .parse()
                    .map_err(|e| format!("invalid Rsi high: {e}"))?;
                if period < 2 {
                    return Err("rsi period must be at least 2".into());
                }
                if !(0.0 < low && low < high && high < 100.0) {
                    return Err("rsi requires 0 < low < high < 100".into());
                }
                Ok(Self::Rsi { period, low, high })
            }
            ["breakout", period] => {
                let period: usize = period
                    .parse()
                    .map_err(|e| format!("invalid Breakout period: {e}"))?;
                if period < 2 {
                    return Err("breakout period must be at least 2".into());
                }
                Ok(Self::Breakout { period })
            }
            _ => Err(format!(
                "expected one of: {}",
                Self::SPECS
            )),
        }
    }

    pub fn label(&self) -> String {
        match *self {
            Self::Sma { fast, slow } => format!("SMA({fast}) vs SMA({slow})"),
            Self::Rsi { period, low, high } => {
                format!("RSI({period}) {low:.0}/{high:.0}")
            }
            Self::Breakout { period } => format!("Donchian({period}) breakout"),
        }
    }

    /// Number of candles required before the first signal can be produced.
    pub fn warmup(&self) -> usize {
        match *self {
            Self::Sma { slow, .. } => slow,
            Self::Rsi { period, .. } => period + 1,
            Self::Breakout { period } => period + 1,
        }
    }

    /// Target position in `[-1, 1]` for the latest completed candle. `None`
    /// means the history is too short to decide; `current` is carried over by
    /// rules that only react on threshold crossings.
    pub fn target(&self, bars: &[Bar], current: f64) -> Option<f64> {
        match *self {
            Self::Sma { fast, slow } => {
                if bars.len() < slow {
                    return None;
                }
                let window = &bars[bars.len() - slow..];
                let slow_mean = window.iter().map(|b| b.close).sum::<f64>() / slow as f64;
                let fast_window = &window[slow - fast..];
                let fast_mean = fast_window.iter().map(|b| b.close).sum::<f64>() / fast as f64;
                Some(if fast_mean >= slow_mean { 1.0 } else { -1.0 })
            }
            Self::Rsi { period, low, high } => {
                if bars.len() < period + 1 {
                    return None;
                }
                let closes: Vec<f64> = bars[bars.len() - period - 1..]
                    .iter()
                    .map(|b| b.close)
                    .collect();
                let mut gains = 0.0;
                let mut losses = 0.0;
                for pair in closes.windows(2) {
                    let change = pair[1] - pair[0];
                    if change > 0.0 {
                        gains += change;
                    } else {
                        losses -= change;
                    }
                }
                let average_gain = gains / period as f64;
                let average_loss = losses / period as f64;
                let rsi = if average_loss == 0.0 {
                    if average_gain == 0.0 {
                        50.0
                    } else {
                        100.0
                    }
                } else {
                    let rs = average_gain / average_loss;
                    100.0 - 100.0 / (1.0 + rs)
                };
                Some(if rsi < low {
                    1.0
                } else if rsi > high {
                    -1.0
                } else {
                    current
                })
            }
            Self::Breakout { period } => {
                if bars.len() < period + 1 {
                    return None;
                }
                let window = &bars[bars.len() - 1 - period..bars.len() - 1];
                let highest = window.iter().map(|b| b.high).fold(f64::MIN, f64::max);
                let lowest = window.iter().map(|b| b.low).fold(f64::MAX, f64::min);
                let close = bars.last()?.close;
                Some(if close > highest {
                    1.0
                } else if close < lowest {
                    -1.0
                } else {
                    current
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar(ts: i64, close: f64, high: f64, low: f64) -> Bar {
        Bar {
            ts,
            open: close,
            high,
            low,
            close,
            volume: 1.0,
        }
    }

    fn series(closes: &[f64]) -> Vec<Bar> {
        closes
            .iter()
            .enumerate()
            .map(|(i, close)| bar(i as i64, *close, close + 0.5, close - 0.5))
            .collect()
    }

    #[test]
    fn sma_goes_long_on_rising_series_and_short_on_falling() {
        let rising = series(&(0..40).map(|i| 100.0 + i as f64).collect::<Vec<_>>());
        let falling = series(&(0..40).map(|i| 200.0 - i as f64).collect::<Vec<_>>());
        let strategy = Strategy::Sma { fast: 5, slow: 20 };
        assert_eq!(strategy.target(&rising, 0.0), Some(1.0));
        assert_eq!(strategy.target(&falling, 0.0), Some(-1.0));
        assert_eq!(strategy.target(&rising[..10], 0.0), None);
    }

    #[test]
    fn rsi_reacts_to_threshold_crossings() {
        let strategy = Strategy::Rsi {
            period: 14,
            low: 30.0,
            high: 70.0,
        };
        let rising = series(&(0..40).map(|i| 100.0 + i as f64).collect::<Vec<_>>());
        let falling = series(&(0..40).map(|i| 200.0 - i as f64).collect::<Vec<_>>());
        assert_eq!(strategy.target(&rising, 0.0), Some(-1.0));
        assert_eq!(strategy.target(&falling, 0.0), Some(1.0));

        let flat = series(&[100.0; 40]);
        assert_eq!(strategy.target(&flat, 0.5), Some(0.5));
    }

    #[test]
    fn breakout_uses_the_previous_window() {
        let strategy = Strategy::Breakout { period: 20 };
        let mut bars = series(&[100.0; 20]);
        bars.push(bar(20, 105.0, 105.5, 104.5));
        assert_eq!(strategy.target(&bars, 0.0), Some(1.0));

        let mut bars = series(&[100.0; 20]);
        bars.push(bar(20, 95.0, 95.5, 94.5));
        assert_eq!(strategy.target(&bars, 0.0), Some(-1.0));

        let mut bars = series(&[100.0; 20]);
        bars.push(bar(20, 100.0, 100.3, 99.7));
        assert_eq!(strategy.target(&bars, -1.0), Some(-1.0));
    }

    #[test]
    fn parses_known_specs_and_rejects_bad_ones() {
        assert_eq!(
            Strategy::parse("sma:20:50").unwrap(),
            Strategy::Sma { fast: 20, slow: 50 }
        );
        assert_eq!(
            Strategy::parse("rsi:14:30:70").unwrap(),
            Strategy::Rsi {
                period: 14,
                low: 30.0,
                high: 70.0
            }
        );
        assert_eq!(
            Strategy::parse("breakout:20").unwrap(),
            Strategy::Breakout { period: 20 }
        );
        assert!(Strategy::parse("sma:50:20").is_err());
        assert!(Strategy::parse("rsi:14:80:20").is_err());
        assert!(Strategy::parse("magic:1").is_err());
        assert!(Strategy::parse("").is_err());
    }

    #[test]
    fn labels_are_stable() {
        assert_eq!(Strategy::parse("sma:9:21").unwrap().label(), "SMA(9) vs SMA(21)");
        assert_eq!(Strategy::parse("rsi:14:30:70").unwrap().label(), "RSI(14) 30/70");
        assert_eq!(
            Strategy::parse("breakout:20").unwrap().label(),
            "Donchian(20) breakout"
        );
    }
}
