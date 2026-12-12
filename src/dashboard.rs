//! Local web dashboard for the demo agent.
//!
//! The agent publishes one [`AccountView`] per ticker into a [`Hub`]; a tiny
//! HTTP server exposes the latest snapshot at `/api/state` and serves a static
//! page at `/`. No external crates: `tokio` handles the sockets.

use serde::Serialize;
use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
};

#[derive(Clone, Debug, Serialize)]
pub struct BarView {
    pub ts: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PointView {
    pub ts: i64,
    pub close: f64,
    pub equity: f64,
    pub drawdown: f64,
    pub position: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct LogView {
    pub ts: String,
    pub text: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct AccountView {
    pub ticker: String,
    pub mode: String,
    pub updated_at: String,
    pub equation: String,
    pub model_version: String,
    pub ins_sharpe: f64,
    pub oos_sharpe: f64,
    pub replay_sharpe: Option<f64>,
    pub guard: Option<String>,
    pub overfitted: bool,
    pub prediction: f64,
    pub raw_forecast: f64,
    pub candidate: f64,
    pub position: f64,
    pub signal: f64,
    pub leverage: f64,
    pub starting_balance: f64,
    pub equity: f64,
    pub mark: f64,
    pub pnl_pct: f64,
    pub drawdown: f64,
    pub peak_equity: f64,
    pub fees: f64,
    pub trades: u64,
    pub bars_seen: u64,
    pub last_close: f64,
    pub bar_close: f64,
    pub live_price: Option<f64>,
    pub stale_after: u64,
    pub last_bar_ts: Option<i64>,
    pub bars: Vec<BarView>,
    pub equity_curve: Vec<PointView>,
    pub log: Vec<LogView>,
}

#[derive(Clone, Default)]
pub struct Hub {
    accounts: Arc<RwLock<BTreeMap<String, AccountView>>>,
    levers: Arc<RwLock<BTreeMap<String, f64>>>,
}

impl Hub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn publish(&self, view: AccountView) {
        if let Ok(mut accounts) = self.accounts.write() {
            accounts.insert(view.ticker.clone(), view);
        }
    }

    /// Sets the leverage requested from the dashboard. The map is keyed by
    /// ticker; the agent polls it once per cycle. The account snapshot is
    /// updated immediately so the selector reflects the choice before the next
    /// candle closes.
    pub fn set_leverage(&self, ticker: &str, value: f64) {
        let value = value.clamp(1.0, 10.0);
        if let Ok(mut levers) = self.levers.write() {
            levers.insert(ticker.to_string(), value);
        }
        if let Ok(mut accounts) = self.accounts.write() {
            if let Some(account) = accounts.get_mut(ticker) {
                account.leverage = value;
            }
        }
    }

    pub fn leverage(&self, ticker: &str) -> f64 {
        self.levers
            .read()
            .ok()
            .and_then(|levers| levers.get(ticker).copied())
            .unwrap_or(1.0)
    }

    fn snapshot(&self) -> String {
        let accounts: Vec<AccountView> = self
            .accounts
            .read()
            .map(|accounts| accounts.values().cloned().collect())
            .unwrap_or_default();
        serde_json::json!({
            "updated": chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            "accounts": accounts,
        })
        .to_string()
    }
}

pub async fn serve(port: u16, hub: Hub) -> std::io::Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    log::info!("Dashboard live at http://127.0.0.1:{port}");
    loop {
        let (stream, _) = listener.accept().await?;
        let hub = hub.clone();
        tokio::spawn(async move {
            if let Err(e) = handle(stream, hub).await {
                log::debug!("dashboard connection failed: {e}");
            }
        });
    }
}

async fn handle(mut stream: TcpStream, hub: Hub) -> std::io::Result<()> {
    let mut buffer = vec![0u8; 4096];
    let read = stream.read(&mut buffer).await?;
    let request = String::from_utf8_lossy(&buffer[..read]);
    let mut request_line = request.lines().next().unwrap_or("").split_whitespace();
    let method = request_line.next().unwrap_or("GET");
    let target = request_line.next().unwrap_or("/");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));

    let (status, content_type, body) = match path {
        "/" | "/index.html" => ("200 OK", "text/html; charset=utf-8", PAGE.to_string()),
        "/api/state" => ("200 OK", "application/json", hub.snapshot()),
        "/api/leverage" if method == "GET" || method == "POST" => {
            let ticker = query_param(query, "ticker");
            let value = query_param(query, "value").and_then(|value| value.parse::<f64>().ok());
            match (ticker, value) {
                (Some(ticker), Some(value))
                    if value.is_finite() && (1.0..=10.0).contains(&value) =>
                {
                    hub.set_leverage(&ticker, value);
                    log::info!("dashboard: leverage {ticker} → x{value:.0}");
                    (
                        "200 OK",
                        "application/json",
                        serde_json::json!({
                            "ok": true,
                            "ticker": ticker,
                            "leverage": value.clamp(1.0, 10.0),
                        })
                        .to_string(),
                    )
                }
                _ => (
                    "400 Bad Request",
                    "application/json",
                    serde_json::json!({
                        "ok": false,
                        "error": "ticker and value (1..=10) are required",
                    })
                    .to_string(),
                ),
            }
        }
        "/api/leverage" => (
            "405 Method Not Allowed",
            "application/json",
            serde_json::json!({"ok": false, "error": "use GET or POST"}).to_string(),
        ),
        _ => (
            "404 Not Found",
            "text/plain; charset=utf-8",
            "not found".into(),
        ),
    };

    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await?;
    Ok(())
}

fn query_param(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|pair| {
        let (name, value) = pair.split_once('=')?;
        (percent_decode(name) == key).then(|| percent_decode(value))
    })
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3])
                    .ok()
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok());
                if let Some(byte) = hex {
                    out.push(byte);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

const PAGE: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>False Promise · demo desk</title>
<style>
  :root {
    --bg: #0d121e; --panel: #171e2e; --panel-2: #1d2639; --line: #263149;
    --text: #e8eef7; --muted: #93a2b8; --up: #38d0a0; --down: #ff7567;
    --accent: #cba6f7; --warn: #f9e2af;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 14px/1.45 system-ui, "Segoe UI", Roboto, sans-serif;
  }
  header {
    display: flex; align-items: center; gap: 18px; padding: 14px 22px;
    border-bottom: 1px solid var(--line); background: rgba(23,30,46,.75);
    position: sticky; top: 0; z-index: 5; backdrop-filter: blur(6px);
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 650; letter-spacing: .12em; font-size: 13px; }
  .brand .sub { color: var(--muted); font-weight: 400; letter-spacing: .04em; text-transform: uppercase; font-size: 11px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--up); box-shadow: 0 0 0 0 rgba(56,208,160,.7); animation: pulse 2.4s infinite; }
  .dot.stale { background: var(--warn); animation: none; }
  @keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(56,208,160,.6); } 70% { box-shadow: 0 0 0 9px rgba(56,208,160,0); } 100% { box-shadow: 0 0 0 0 rgba(56,208,160,0); } }
  nav { display: flex; gap: 8px; flex-wrap: wrap; }
  nav button {
    background: transparent; color: var(--muted); border: 1px solid var(--line);
    padding: 5px 12px; border-radius: 999px; cursor: pointer; font: inherit; font-size: 12px;
  }
  nav button.active { color: var(--bg); background: var(--accent); border-color: var(--accent); font-weight: 600; }
  .clock { margin-left: auto; color: var(--muted); font-variant-numeric: tabular-nums; font-size: 12px; }
  main { padding: 18px 22px 34px; max-width: 1720px; margin: 0 auto; }
  .grid { display: grid; grid-template-columns: minmax(0, 1.65fr) minmax(320px, 1fr); gap: 16px; align-items: start; }
  .left { display: flex; flex-direction: column; gap: 16px; min-width: 0; }
  .panel {
    background: var(--panel); border: 1px solid var(--line); border-radius: 14px;
    padding: 14px 16px; min-width: 0;
  }
  .panel h2 {
    margin: 0 0 12px; font-size: 11px; letter-spacing: .14em; text-transform: uppercase;
    color: var(--muted); font-weight: 600; display: flex; align-items: baseline; gap: 10px;
  }
  .panel h2 .value { color: var(--text); font-size: 13px; letter-spacing: 0; text-transform: none; margin-left: auto; font-variant-numeric: tabular-nums; }
  aside { display: flex; flex-direction: column; gap: 16px; }
  canvas { width: 100%; display: block; }
  #candles { height: 430px; }
  #equity { height: 150px; }
  table.bars { width: 100%; border-collapse: collapse; font-family: ui-monospace, Consolas, monospace; font-size: 12px; font-variant-numeric: tabular-nums; }
  table.bars th { text-align: right; color: var(--muted); font-weight: 500; font-size: 10px; letter-spacing: .1em; text-transform: uppercase; padding: 4px 6px; border-bottom: 1px solid var(--line); }
  table.bars th:first-child, table.bars td:first-child { text-align: left; }
  table.bars td { text-align: right; padding: 5px 6px; border-bottom: 1px dashed rgba(38,49,73,.7); }
  table.bars tr:last-child td { border-bottom: 0; }
  .hero { display: flex; align-items: flex-end; gap: 16px; margin-bottom: 12px; }
  .hero .equity { font-size: 34px; font-weight: 650; font-variant-numeric: tabular-nums; letter-spacing: -.02em; }
  .hero .delta { font-size: 15px; font-variant-numeric: tabular-nums; }
  .hero .meta { margin-left: auto; text-align: right; color: var(--muted); font-size: 12px; }
  .up { color: var(--up); } .down { color: var(--down); } .muted { color: var(--muted); }
  .equation {
    font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; font-size: 13px;
    background: var(--panel-2); border: 1px solid var(--line); border-radius: 10px;
    padding: 10px 12px; overflow-wrap: anywhere; color: var(--text);
  }
  .badges { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
  .badge {
    font-size: 11px; letter-spacing: .04em; padding: 3px 9px; border-radius: 999px;
    border: 1px solid var(--line); color: var(--muted); font-variant-numeric: tabular-nums;
  }
  .badge.good { color: var(--up); border-color: rgba(56,208,160,.4); }
  .badge.bad { color: var(--down); border-color: rgba(255,117,103,.4); }
  .badge.warn { color: var(--warn); border-color: rgba(249,226,175,.4); }
  .gauge { position: relative; height: 74px; margin: 6px 2px 2px; }
  .gauge .track {
    position: absolute; inset: 30px 0 auto; height: 12px; border-radius: 999px;
    background: linear-gradient(90deg, rgba(255,117,103,.55), rgba(147,162,184,.22) 50%, rgba(56,208,160,.55));
  }
  .gauge .center { position: absolute; top: 26px; bottom: 0; left: 50%; width: 1px; background: var(--line); }
  .gauge .needle {
    position: absolute; top: 20px; width: 3px; height: 32px; border-radius: 2px;
    background: var(--text); transform: translateX(-50%); box-shadow: 0 0 10px rgba(232,238,247,.45);
  }
  .gauge .tick { position: absolute; top: 48px; font-size: 11px; color: var(--muted); transform: translateX(-50%); }
  .readout { display: grid; grid-template-columns: repeat(auto-fit, minmax(68px, 1fr)); gap: 10px; margin-top: 6px; }
  .readout div { background: var(--panel-2); border: 1px solid var(--line); border-radius: 10px; padding: 8px 10px; }
  .readout span { display: block; color: var(--muted); font-size: 10px; letter-spacing: .1em; text-transform: uppercase; }
  .readout strong { font-variant-numeric: tabular-nums; font-size: 15px; font-weight: 600; }
  select.lev {
    background: transparent; color: var(--text); border: 0; outline: 0;
    font: inherit; font-size: 15px; font-weight: 600; font-variant-numeric: tabular-nums;
    cursor: pointer; padding: 0;
  }
  select.lev option { background: var(--panel-2); color: var(--text); }
  .tape { max-height: 226px; overflow: auto; margin: 0; padding: 0; list-style: none; }
  .tape li {
    display: flex; gap: 10px; padding: 5px 0; border-bottom: 1px dashed rgba(38,49,73,.7);
    font-family: ui-monospace, Consolas, monospace; font-size: 12px; color: var(--muted);
  }
  .tape li:last-child { border-bottom: 0; }
  .tape time { color: #5c6a82; flex: 0 0 74px; }
  .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(64px, 1fr)); gap: 10px; margin-top: 12px; }
  .stats div span { display: block; color: var(--muted); font-size: 10px; letter-spacing: .1em; text-transform: uppercase; }
  .stats div strong { font-variant-numeric: tabular-nums; }
  .empty { padding: 70px 0; text-align: center; color: var(--muted); }
  @media (max-width: 1080px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot" id="pulse"></span>FALSE PROMISE <span class="sub">demo desk</span></div>
  <nav id="tabs"></nav>
  <div class="clock" id="clock"></div>
</header>
<main id="root"><div class="empty">Connecting to the agent…</div></main>
<script>
const state = { data: null, active: null, lastUpdate: 0, error: null, pause: false };
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : (v >= 0 ? '+' : '') + Number(v).toFixed(d) + '%';
const cls = v => v > 0 ? 'up' : v < 0 ? 'down' : 'muted';
const iso = ts => new Date(ts * 1000).toISOString().replace('T', ' ').replace('Z', 'Z');
const shortTime = ts => iso(ts).slice(5, 16);

function clock() {
  document.getElementById('clock').textContent = new Date().toLocaleTimeString('en-GB');
}
function setPulse(stale) {
  document.getElementById('pulse').className = 'dot' + (stale ? ' stale' : '');
}
setInterval(clock, 1000);

function tabs() {
  const accounts = state.data ? state.data.accounts : [];
  document.getElementById('tabs').innerHTML = accounts.map(a =>
    `<button class="${a.ticker === state.active ? 'active' : ''}" onclick="selectTicker('${a.ticker.replace(/'/g, "\\'")}')">${a.ticker}</button>`
  ).join('');
}
function selectTicker(t) { state.active = t; render(); }

function render() {
  tabs();
  const root = document.getElementById('root');
  const accounts = state.data ? state.data.accounts : [];
  const a = accounts.find(x => x.ticker === state.active) || accounts[0];
  if (!a) {
    setPulse(true);
    root.innerHTML = `<div class="empty">${state.error ? 'Agent unreachable: ' + state.error : 'Waiting for the first completed candle…'}</div>`;
    return;
  }
  state.active = a.ticker;
  const lev = Math.max(1, Math.min(10, Math.round(a.leverage || 1)));
  const base = Math.max(-1, Math.min(1, a.signal ?? (a.position / lev)));
  const ageSec = (Date.now() - Date.parse(a.updated_at)) / 1000;
  setPulse(!(ageSec <= a.stale_after));
  const gateHold = Math.abs(a.candidate - a.position) > 1e-9;
  root.innerHTML = `
  <section class="grid">
    <div class="left">
      <article class="panel">
        <h2>Last candles <span class="value">${a.ticker} · ${shortTime(a.last_bar_ts || 0)}Z</span></h2>
        <canvas id="candles"></canvas>
      </article>
      <article class="panel">
        <h2>Bar tape <span class="value">last completed candles</span></h2>
        <table class="bars">
          <thead><tr><th>time (utc)</th><th>open</th><th>high</th><th>low</th><th>close</th><th>Δ</th></tr></thead>
          <tbody>${barRows(a.bars)}</tbody>
        </table>
      </article>
    </div>
    <aside>
      <article class="panel">
        <h2>Account <span class="value ${cls(a.pnl_pct)}">${pct(a.pnl_pct)}</span></h2>
        <div class="hero">
          <div class="equity">$${fmt(a.equity)}</div>
          <div class="delta ${cls(a.pnl_pct)}">${a.equity >= a.starting_balance ? '▲' : '▼'} $${fmt(Math.abs(a.equity - a.starting_balance))}</div>
          <div class="meta">start $${fmt(a.starting_balance)}<br>peak $${fmt(a.peak_equity)} · dd ${(a.drawdown * 100).toFixed(2)}%</div>
        </div>
        <canvas id="equity"></canvas>
        <div class="stats">
          <div><span>Trades</span><strong>${a.trades}</strong></div>
          <div><span>Fees</span><strong>$${fmt(a.fees, 2)}</strong></div>
          <div><span>Bars</span><strong>${a.bars_seen}</strong></div>
          <div><span>Close</span><strong>${fmt(a.bar_close, 2)}</strong></div>
          <div><span>Live</span><strong class="${cls(a.live_price && a.bar_close ? a.live_price - a.bar_close : 0)}">${a.live_price ? fmt(a.live_price, 2) : '—'}</strong></div>
        </div>
      </article>
      <article class="panel">
        <h2>Position <span class="value">${a.mode === 'replay' ? 'backtest' : a.mode === 'strategy' ? 'target' : gateHold ? 'cost gate · hold' : 'applied'} · x${lev}</span></h2>
        <div class="gauge">
          <div class="track"></div><div class="center"></div>
          <div class="needle" style="left:${50 + base * 50}%"></div>
          <div class="tick" style="left:0%">short −x${lev}</div>
          <div class="tick" style="left:50%">flat</div>
          <div class="tick" style="left:100%">long +x${lev}</div>
        </div>
        <div class="readout">
          <div><span>signal</span><strong class="${cls(base)}">${base >= 0 ? '+' : ''}${base.toFixed(3)}</strong></div>
          <div><span>exposure</span><strong class="${cls(a.position)}">${a.position >= 0 ? '+' : ''}${a.position.toFixed(3)}</strong></div>
          <div><span>leverage</span><strong>${levOptions(lev, a.mode === 'replay')}</strong></div>
          <div><span>target</span><strong>${a.candidate >= 0 ? '+' : ''}${a.candidate.toFixed(3)}</strong></div>
          <div><span>forecast/candle</span><strong class="${cls(a.raw_forecast)}">${(a.raw_forecast * 100).toFixed(4)}%</strong></div>
        </div>
      </article>
      <article class="panel">
        <h2>${a.mode === 'strategy' ? 'Strategy' : 'Model'} <span class="value">${a.model_version}</span></h2>
        <div class="equation">${a.equation.replace(/</g, '&lt;')}</div>
        <div class="badges">
          ${a.mode === 'strategy'
            ? '<span class="badge good">classic rules · 1m candles</span><span class="badge">target ' + (a.candidate >= 0 ? '+' : '') + a.candidate.toFixed(2) + '</span>'
            : `<span class="badge ${a.ins_sharpe >= 0 ? 'good' : 'bad'}">INS Sharpe ${fmt(a.ins_sharpe, 2)}</span>
          <span class="badge ${a.oos_sharpe >= 0 ? 'good' : 'bad'}">OOS Sharpe ${fmt(a.oos_sharpe, 2)}</span>
          ${a.replay_sharpe === null || a.replay_sharpe === undefined ? '' : `<span class="badge ${a.replay_sharpe >= 0 ? 'good' : 'bad'}">replay Sharpe ${fmt(a.replay_sharpe, 2)}</span>`}
          ${a.guard ? `<span class="badge ${a.guard.startsWith('ok') ? 'good' : 'bad'}">${a.guard}</span>` : ''}
          ${a.mode === 'ether' ? '<span class="badge warn">1m candles</span>' : ''}
          <span class="badge ${a.overfitted ? 'warn' : 'good'}">${a.overfitted ? 'overfitted' : 'in line'}</span>
          <span class="badge">pred ${a.prediction.toFixed(4)}</span>`}
        </div>
      </article>
      <article class="panel">
        <h2>Agent tape <span class="value">polled ${a.updated_at.slice(11, 19)}Z</span></h2>
        <ul class="tape">${a.log.slice().reverse().map(l => `<li><time>${a.mode === 'replay' ? l.ts.slice(5, 16) : l.ts.slice(11, 19)}</time><span>${l.text.replace(/</g, '&lt;')}</span></li>`).join('') || '<li><time>—</time><span>waiting for the next completed candle</span></li>'}</ul>
      </article>
    </aside>
  </section>`;
  drawCandles(a.bars);
  drawEquity(a.equity_curve, a.starting_balance);
  const levSelect = document.getElementById('lev');
  if (levSelect) {
    levSelect.addEventListener('focus', () => { state.pause = true; });
    levSelect.addEventListener('blur', () => { state.pause = false; });
    levSelect.addEventListener('change', e => setLeverage(e.target.value));
  }
}

function levOptions(current, disabled) {
  const options = [];
  for (let i = 1; i <= 10; i++) {
    options.push(`<option value="${i}" ${i === current ? 'selected' : ''}>x${i}</option>`);
  }
  return `<select class="lev" id="lev" ${disabled ? 'disabled' : ''}>${options.join('')}</select>`;
}

async function setLeverage(value) {
  const accounts = state.data ? state.data.accounts : [];
  const a = accounts.find(x => x.ticker === state.active) || accounts[0];
  if (!a) return;
  state.pause = false;
  try {
    await fetch('/api/leverage?ticker=' + encodeURIComponent(a.ticker) + '&value=' + encodeURIComponent(value), { method: 'POST', cache: 'no-store' });
  } catch (e) {
    console.error(e);
  }
  poll();
}

function fit(canvas, cssHeight) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = cssHeight || canvas.clientHeight;
  canvas.width = Math.max(1, Math.round(width * dpr));
  canvas.height = Math.max(1, Math.round(height * dpr));
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width, height };
}

function barRows(bars) {
  if (!bars || !bars.length) return '<tr><td colspan="6" class="muted">waiting for completed candles…</td></tr>';
  const rows = [];
  for (let i = bars.length - 1; i >= Math.max(0, bars.length - 10); i--) {
    const b = bars[i];
    const prev = i > 0 ? bars[i - 1].close : null;
    const d = prev ? (b.close - prev) / prev * 100 : null;
    rows.push(`<tr><td>${shortTime(b.ts)}</td><td>${b.open.toFixed(2)}</td><td>${b.high.toFixed(2)}</td><td>${b.low.toFixed(2)}</td><td>${b.close.toFixed(2)}</td><td class="${cls(d)}">${d === null ? '—' : pct(d)}</td></tr>`);
  }
  return rows.join('');
}

function drawCandles(bars) {
  const canvas = document.getElementById('candles');
  if (!canvas) return;
  const { ctx, width, height } = fit(canvas);
  ctx.clearRect(0, 0, width, height);
  if (!bars || bars.length < 2) {
    ctx.fillStyle = '#93a2b8'; ctx.font = '13px system-ui'; ctx.fillText('waiting for candles…', 16, 30);
    return;
  }
  const padL = 8, padR = 58, padT = 10, volH = 44, gap = 10, padB = 18;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB - volH - gap;
  const volTop = padT + plotH + gap;
  let lo = Math.min(...bars.map(b => b.low)), hi = Math.max(...bars.map(b => b.high));
  const volMax = Math.max(...bars.map(b => b.volume || 0), 1);
  const span = (hi - lo) || 1;
  lo -= span * 0.06; hi += span * 0.06;
  const y = p => padT + (hi - p) / (hi - lo) * plotH;
  const x = i => padL + (i + 0.5) * (plotW / bars.length);
  const slot = plotW / bars.length;

  ctx.strokeStyle = 'rgba(38,49,73,.85)'; ctx.fillStyle = '#5c6a82'; ctx.font = '11px ui-monospace, Consolas, monospace';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const price = lo + (hi - lo) * g / 4;
    const yy = Math.round(y(price)) + .5;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + plotW, yy); ctx.stroke();
    ctx.fillText(price.toFixed(2), padL + plotW + 8, yy + 4);
  }

  const body = Math.max(1, slot * 0.6);
  bars.forEach((b, i) => {
    const up = b.close >= b.open;
    ctx.strokeStyle = up ? '#38d0a0' : '#ff7567';
    ctx.fillStyle = up ? 'rgba(56,208,160,.9)' : 'rgba(255,117,103,.9)';
    ctx.beginPath(); ctx.moveTo(x(i), y(b.high)); ctx.lineTo(x(i), y(b.low)); ctx.stroke();
    const top = y(Math.max(b.open, b.close));
    const h = Math.max(1, Math.abs(y(b.open) - y(b.close)));
    ctx.fillRect(x(i) - body / 2, top, body, h);
    const vh = (b.volume || 0) / volMax * volH;
    ctx.fillStyle = up ? 'rgba(56,208,160,.28)' : 'rgba(255,117,103,.28)';
    ctx.fillRect(x(i) - body / 2, volTop + volH - vh, body, vh);
  });

  const last = bars[bars.length - 1];
  ctx.setLineDash([4, 4]); ctx.strokeStyle = 'rgba(232,238,247,.55)';
  const yy = Math.round(y(last.close)) + .5;
  ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(padL + plotW, yy); ctx.stroke();
  ctx.setLineDash([]);
  const label = last.close.toFixed(2);
  ctx.fillStyle = '#e8eef7';
  const tw = ctx.measureText(label).width + 10;
  ctx.fillRect(padL + plotW + 2, yy - 9, tw, 18);
  ctx.fillStyle = '#0d121e'; ctx.fillText(label, padL + plotW + 7, yy + 4);
  ctx.fillStyle = '#5c6a82';
  ctx.fillText(shortTime(bars[0].ts), padL, height - 4);
  const endLabel = shortTime(last.ts);
  ctx.fillText(endLabel, padL + plotW - ctx.measureText(endLabel).width, height - 4);
}

function drawEquity(points, start) {
  const canvas = document.getElementById('equity');
  if (!canvas) return;
  const { ctx, width, height } = fit(canvas);
  ctx.clearRect(0, 0, width, height);
  if (!points || !points.length) {
    ctx.fillStyle = '#93a2b8'; ctx.font = '12px system-ui'; ctx.fillText('equity curve builds as candles close', 6, 22);
    return;
  }
  const pad = 6;
  const values = points.map(p => p.equity).concat([start]);
  let lo = Math.min(...values), hi = Math.max(...values);
  if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
  const x = i => pad + i * (width - pad * 2) / Math.max(1, points.length - 1);
  const y = v => pad + (hi - v) / (hi - lo) * (height - pad * 2);
  if (points.length > 1) {
    ctx.fillStyle = 'rgba(203,166,247,.10)';
    ctx.beginPath(); ctx.moveTo(x(0), height - pad);
    points.forEach((p, i) => ctx.lineTo(x(i), y(p.equity)));
    ctx.lineTo(x(points.length - 1), height - pad); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = '#cba6f7'; ctx.lineWidth = 1.6;
    ctx.beginPath(); points.forEach((p, i) => i ? ctx.lineTo(x(i), y(p.equity)) : ctx.moveTo(x(i), y(p.equity))); ctx.stroke();
  }
  ctx.setLineDash([3, 4]); ctx.strokeStyle = 'rgba(147,162,184,.45)'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, y(start)); ctx.lineTo(width - pad, y(start)); ctx.stroke(); ctx.setLineDash([]);
  const last = points[points.length - 1];
  ctx.fillStyle = last.equity >= start ? '#38d0a0' : '#ff7567';
  ctx.beginPath(); ctx.arc(x(points.length - 1), y(last.equity), 3, 0, Math.PI * 2); ctx.fill();
}

async function poll() {
  try {
    const response = await fetch('/api/state', { cache: 'no-store' });
    state.data = await response.json();
    state.lastUpdate = Date.now();
    state.error = null;
    if (!state.pause) render();
  } catch (e) {
    state.error = String(e && e.message || e);
    if (!state.pause) render();
  }
}
poll();
setInterval(poll, 2000);
window.addEventListener('resize', () => render());
</script>
</body>
</html>
"##;

#[cfg(test)]
mod tests {
    use super::*;

    fn account() -> AccountView {
        AccountView {
            ticker: "TEST".into(),
            mode: "live".into(),
            updated_at: "2026-12-09T00:00:00Z".into(),
            equation: "x1 + x2".into(),
            model_version: "test".into(),
            ins_sharpe: 1.0,
            oos_sharpe: 0.5,
            replay_sharpe: None,
            guard: None,
            overfitted: false,
            prediction: 0.1,
            raw_forecast: 0.001,
            candidate: -0.2,
            position: 0.0,
            signal: 0.0,
            leverage: 1.0,
            starting_balance: 1000.0,
            equity: 1010.0,
            mark: 1010.0,
            pnl_pct: 1.0,
            drawdown: 0.0,
            peak_equity: 1010.0,
            fees: 0.5,
            trades: 2,
            bars_seen: 3,
            last_close: 100.0,
            bar_close: 100.0,
            live_price: Some(100.5),
            stale_after: 60,
            last_bar_ts: Some(1_700_000_000),
            bars: vec![BarView {
                ts: 1_700_000_000,
                open: 99.0,
                high: 101.0,
                low: 98.0,
                close: 100.0,
                volume: 1000.0,
            }],
            equity_curve: vec![PointView {
                ts: 1_700_000_000,
                close: 100.0,
                equity: 1010.0,
                drawdown: 0.0,
                position: 0.0,
            }],
            log: vec![LogView {
                ts: "2026-12-09T00:00:00Z".into(),
                text: "close 100.00".into(),
            }],
        }
    }

    #[test]
    fn snapshot_serializes_accounts() {
        let hub = Hub::new();
        hub.publish(account());
        let value: serde_json::Value = serde_json::from_str(&hub.snapshot()).unwrap();
        assert!(value["updated"].is_string());
        assert_eq!(value["accounts"][0]["ticker"], "TEST");
        assert_eq!(value["accounts"][0]["candidate"], -0.2);
        assert_eq!(value["accounts"][0]["bars"][0]["close"], 100.0);
    }

    #[test]
    fn snapshot_replaces_same_ticker() {
        let hub = Hub::new();
        hub.publish(account());
        let mut updated = account();
        updated.position = 0.5;
        hub.publish(updated);
        let value: serde_json::Value = serde_json::from_str(&hub.snapshot()).unwrap();
        assert_eq!(value["accounts"].as_array().unwrap().len(), 1);
        assert_eq!(value["accounts"][0]["position"], 0.5);
    }

    #[test]
    fn page_contains_dashboard_markup_and_endpoint() {
        assert!(PAGE.contains("id=\"candles\""));
        assert!(PAGE.contains("id=\"equity\""));
        assert!(PAGE.contains("/api/state"));
        assert!(PAGE.contains("/api/leverage"));
        assert!(PAGE.contains("class=\"lev\""));
        assert!(PAGE.contains("Bar tape"));
    }

    #[test]
    fn leverage_round_trips_and_clamps() {
        let hub = Hub::new();
        hub.publish(account());
        assert_eq!(hub.leverage("TEST"), 1.0);
        hub.set_leverage("TEST", 5.0);
        assert_eq!(hub.leverage("TEST"), 5.0);
        let value: serde_json::Value = serde_json::from_str(&hub.snapshot()).unwrap();
        assert_eq!(value["accounts"][0]["leverage"], 5.0);
        hub.set_leverage("TEST", 42.0);
        assert_eq!(hub.leverage("TEST"), 10.0);
    }

    #[test]
    fn query_params_are_decoded() {
        let query = "ticker=NQ%3DF&value=4";
        assert_eq!(query_param(query, "ticker").as_deref(), Some("NQ=F"));
        assert_eq!(query_param(query, "value").as_deref(), Some("4"));
        assert_eq!(percent_decode("BTC%2DUSD"), "BTC-USD");
        assert_eq!(percent_decode("a+b"), "a b");
    }
}
