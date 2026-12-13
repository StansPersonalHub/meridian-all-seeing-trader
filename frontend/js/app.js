/**
 * Meridian Quantitative Trading Desk — Main Terminal Controller
 * Pure ES6 modular frontend communicating via REST + WebSocket (/ws/stream).
 */

import { icon } from './icons.js';
import { CandlestickChart, EquityCurveChart, BacktestChart } from './charts.js';

/* ==========================================================================
   Universe & Domain Metadata (Mirrors backend/config.py)
   ========================================================================== */

const UNIVERSE = [
  { symbol: 'BTC-USD', name: 'Bitcoin', asset_class: 'crypto', price_decimals: 2, qty_decimals: 5 },
  { symbol: 'ETH-USD', name: 'Ethereum', asset_class: 'crypto', price_decimals: 2, qty_decimals: 4 },
  { symbol: 'SOL-USD', name: 'Solana', asset_class: 'crypto', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'XRP-USD', name: 'XRP', asset_class: 'crypto', price_decimals: 4, qty_decimals: 1 },
  { symbol: 'LINK-USD', name: 'Chainlink', asset_class: 'crypto', price_decimals: 3, qty_decimals: 2 },
  { symbol: 'AVAX-USD', name: 'Avalanche', asset_class: 'crypto', price_decimals: 2, qty_decimals: 2 },
  { symbol: 'NVDA', name: 'NVIDIA', asset_class: 'equity', price_decimals: 2, qty_decimals: 2 },
  { symbol: 'AAPL', name: 'Apple', asset_class: 'equity', price_decimals: 2, qty_decimals: 2 },
  { symbol: 'SPY', name: 'S&P 500 ETF', asset_class: 'equity', price_decimals: 2, qty_decimals: 2 },
  { symbol: 'TSLA', name: 'Tesla', asset_class: 'equity', price_decimals: 2, qty_decimals: 2 },
];

const SYMBOL_MAP = Object.fromEntries(UNIVERSE.map((s) => [s.symbol, s]));

const AGENTS_META = [
  { key: 'mtf_macro', name: 'MTF & Macro Oculus', defaultWeight: 0.22 },
  { key: 'trend', name: 'Trend & Momentum', defaultWeight: 0.20 },
  { key: 'mean_reversion', name: 'Statistical Mean-Rev', defaultWeight: 0.14 },
  { key: 'microstructure', name: 'Orderbook Microstructure', defaultWeight: 0.14 },
  { key: 'news_sentiment', name: 'News & Catalyst NLP', defaultWeight: 0.14 },
  { key: 'vol_breakout', name: 'Volatility Breakout', defaultWeight: 0.09 },
  { key: 'cross_asset', name: 'Cross-Asset Lead-Lag', defaultWeight: 0.07 },
];

/* ==========================================================================
   Application State
   ========================================================================== */

const state = {
  activeView: 'desk',
  activeDock: 'positions',
  selectedSymbol: 'BTC-USD',
  timeframe: '5m',
  assetFilter: 'all',
  overlays: { ema: true, vwap: true, bb: false },
  compactFeedTab: 'news',

  // Connection
  ws: null,
  wsConnected: false,
  wsRetryMs: 1000,
  lastLatencyMs: null,

  // Live backend snapshot
  config: null,
  configHydrated: false,
  metrics: null,
  risk: null,
  macro: null,
  aiBrain: null,
  experiment: null,
  auditLog: [],
  auditLoading: false,
  ticks: {},
  signals: {},
  sentiments: {},
  positions: [],
  recentTrades: [],
  allTrades: [],
  equityCurve: [],
  recentNews: [],
  allNews: [],
  decisionLog: [],
  agentStats: {},

  // Symbol-specific market data
  candles: [],
  indicators: {},
  orderbooks: {},
  orderbook: null,

  // Interactive UI controls
  ticketSide: 'BUY',
  killConfirmTimer: null,
  killConfirming: false,
  resetConfirmTimer: null,
  resetConfirming: false,
  newTrialConfirmTimer: null,
  newTrialConfirming: false,

  // Weight draft sliders
  draftWeights: Object.fromEntries(AGENTS_META.map((a) => [a.key, a.defaultWeight])),

  // News filters
  newsSearch: '',
  newsSource: 'all',
  newsFilter: 'all',
  newsSymbol: null,

  // Ledger filters & sort
  ledgerSymbol: 'all',
  ledgerAction: 'all',
  ledgerSearch: '',
  ledgerSortKey: 'timestamp',
  ledgerSortDir: 'desc',

  // Backtest
  backtestResult: null,
  backtestLoading: false,
};

let candleChart = null;
let equityChart = null;
let sidebarSparkline = null;
let backtestChart = null;
let marketPollTimer = null;

/* ==========================================================================
   Formatters & Helpers
   ========================================================================== */

function escapeHtml(str) {
  if (str === null || str === undefined) return '';
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

function getPriceDecimals(symbol) {
  return SYMBOL_MAP[symbol]?.price_decimals ?? 2;
}

function getQtyDecimals(symbol) {
  return SYMBOL_MAP[symbol]?.qty_decimals ?? 4;
}

function fmtNum(v, decimals = 2) {
  if (!Number.isFinite(Number(v))) return '--';
  return Number(v).toLocaleString('en-US', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function ccySymbol() {
  const ccy = state.metrics?.currency ?? state.config?.currency ?? 'EUR';
  return ccy === 'EUR' ? '€' : '$';
}

function ccyCode() {
  return ccySymbol() === '€' ? 'EUR' : 'USD';
}

function fmtCcy(v, signed = false) {
  if (!Number.isFinite(Number(v))) return '--';
  const sym = ccySymbol();
  const num = Number(v);
  const abs = Math.abs(num).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (signed) {
    if (num > 0) return `+${sym}${abs}`;
    if (num < 0) return `-${sym}${abs}`;
    return `${sym}${abs}`;
  }
  return num < 0 ? `-${sym}${abs}` : `${sym}${abs}`;
}

function fmtUsd(v, signed = false) {
  return fmtCcy(v, signed);
}

function fmtPct(v, signed = true, decimals = 2) {
  if (!Number.isFinite(Number(v))) return '--';
  const num = Number(v);
  const prefix = signed && num > 0 ? '+' : '';
  return `${prefix}${num.toFixed(decimals)}%`;
}

function fmtPrice(symbol, v) {
  if (!Number.isFinite(Number(v))) return '--';
  return fmtNum(Number(v), getPriceDecimals(symbol));
}

function fmtQty(symbol, v) {
  if (!Number.isFinite(Number(v))) return '--';
  return fmtNum(Number(v), getQtyDecimals(symbol));
}

function fmtObSize(v) {
  const num = Number(v);
  if (!Number.isFinite(num)) return '--';
  const abs = Math.abs(num);
  if (abs >= 1000) return fmtNum(num, 1);
  if (abs >= 10) return fmtNum(num, 2);
  return fmtNum(num, 4);
}

function fmtDuration(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${s % 60}s`;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return `${h}h ${m}m`;
}

function fmtCompactDuration(seconds) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m`;
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

function fmtRelativeTime(epochSec) {
  if (!Number.isFinite(Number(epochSec)) || Number(epochSec) <= 0) return '--';
  const ms = epochSec > 1e12 ? epochSec : epochSec * 1000;
  const diff = Math.max(0, Math.floor((Date.now() - ms) / 1000));
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

function fmtClock(epochSec, withDate = false) {
  if (!Number.isFinite(Number(epochSec)) || Number(epochSec) <= 0) return '--';
  const ms = epochSec > 1e12 ? epochSec : epochSec * 1000;
  const d = new Date(ms);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  if (!withDate) return `${hh}:${mm}:${ss}`;
  const mon = d.toLocaleString('en-US', { month: 'short' });
  const day = String(d.getDate()).padStart(2, '0');
  return `${mon} ${day}, ${hh}:${mm}`;
}

function fmtRegime(regime) {
  const map = {
    TRENDING_UP: 'Trending up',
    TRENDING_DOWN: 'Trending down',
    MEAN_REVERTING: 'Mean reverting',
    HIGH_VOLATILITY: 'High volatility',
  };
  return map[regime] || 'Evaluating';
}

function regimeBadgeClass(regime) {
  if (regime === 'TRENDING_UP') return 'badge pos';
  if (regime === 'TRENDING_DOWN') return 'badge neg';
  if (regime === 'HIGH_VOLATILITY') return 'badge warn';
  if (regime === 'MEAN_REVERTING') return 'badge gold';
  return 'badge';
}

function fmtSignalAction(action) {
  const map = {
    STRONG_BUY: 'Strong buy',
    BUY: 'Buy',
    HOLD: 'Hold',
    SELL: 'Sell',
    STRONG_SELL: 'Strong sell',
  };
  return map[action] || 'Hold';
}

function signalBadgeClass(action) {
  if (action === 'STRONG_BUY' || action === 'BUY') return 'badge pos';
  if (action === 'STRONG_SELL' || action === 'SELL') return 'badge neg';
  return 'badge';
}

function fmtTradeAction(action) {
  const map = {
    OPEN: 'Open',
    CLOSE: 'Close',
    PARTIAL_TP: 'Partial TP',
    STOP_LOSS: 'Stop loss',
    TAKE_PROFIT: 'Take profit',
    TRAILING_STOP: 'Trailing stop',
    SIGNAL_EXIT: 'Signal exit',
    MANUAL: 'Manual',
    KILL_SWITCH: 'Kill switch',
    END_OF_BACKTEST: 'End of backtest',
  };
  return map[action] || action || '--';
}

function fmtNewsCategory(cat) {
  const map = {
    MACRO: 'Macro',
    REGULATORY: 'Regulatory',
    EARNINGS: 'Earnings',
    ETF_FLOW: 'ETF flow',
    SECURITY: 'Security',
    MARKET: 'Market',
    GENERAL: 'General',
  };
  return map[cat] || 'General';
}

function fmtImpact(impact) {
  if (impact === 'HIGH') return 'High impact';
  if (impact === 'MEDIUM') return 'Medium';
  return 'Low';
}

function signClass(v) {
  const n = Number(v);
  if (!Number.isFinite(n) || n === 0) return 'muted';
  return n > 0 ? 'pos' : 'neg';
}

function fmtAIVerdict(verdict, verbose = false) {
  const compactMap = {
    APPROVE: 'Approved',
    VETO_LOW_EV: 'Low EV',
    VETO_MTF_CONFLICT: 'MTF Veto',
    VETO_LLM: 'LLM Veto',
    VETO_RISK: 'Risk Veto',
    HOLD: 'Hold',
  };
  const verboseMap = {
    APPROVE: 'Approved',
    VETO_LOW_EV: 'Vetoed Low EV',
    VETO_MTF_CONFLICT: 'Vetoed MTF',
    VETO_LLM: 'Vetoed LLM',
    VETO_RISK: 'Vetoed Risk',
    HOLD: 'Hold',
  };
  const key = String(verdict || 'HOLD').toUpperCase();
  return (verbose ? verboseMap[key] : compactMap[key]) || 'Hold';
}

function aiVerdictBadgeClass(verdict) {
  const key = String(verdict || 'HOLD').toUpperCase();
  if (key === 'APPROVE') return 'badge pos';
  if (key === 'VETO_LOW_EV') return 'badge warn';
  if (key === 'VETO_MTF_CONFLICT' || key === 'VETO_LLM' || key === 'VETO_RISK') return 'badge neg';
  return 'badge';
}

function fmtLlmProvider(provider) {
  if (!provider) return 'LLM';
  const map = {
    gemini: 'Gemini',
    openai: 'OpenAI',
    ollama: 'Ollama',
    anthropic: 'Anthropic',
  };
  const k = String(provider).toLowerCase();
  return map[k] || String(provider);
}

function fmtReadinessVerdict(verdict) {
  const key = String(verdict || 'IN_PROGRESS').toUpperCase();
  if (key === 'READY') return { label: 'Ready', cls: 'badge pos' };
  if (key === 'CAUTION') return { label: 'Caution', cls: 'badge warn' };
  if (key === 'HALTED' || key === 'FAILED') return { label: 'Halted', cls: 'badge neg' };
  return { label: 'In progress', cls: 'badge gold' };
}

function fmtAuditEventType(ev) {
  if (!ev) return 'Event';
  return String(ev)
    .toLowerCase()
    .replaceAll('_', ' ')
    .replace(/^./, (ch) => ch.toUpperCase());
}

function fmtAuditSummary(entry) {
  if (entry?.summary) return String(entry.summary);
  if (entry?.message) return String(entry.message);
  const data = entry?.payload ?? entry?.data ?? entry?.details;
  if (!data || typeof data !== 'object') return '--';
  const parts = [];
  if (data.symbol) parts.push(String(data.symbol));
  if (data.side) parts.push(String(data.side));
  if (data.action) parts.push(fmtTradeAction(data.action));
  if (Number.isFinite(Number(data.realized_pnl)) && Number(data.realized_pnl) !== 0) {
    parts.push(`P&L ${fmtCcy(data.realized_pnl, true)}`);
  }
  if (Number.isFinite(Number(data.nav))) {
    parts.push(`NAV ${fmtCcy(data.nav)}`);
  }
  if (data.reason || data.rationale) {
    parts.push(String(data.reason || data.rationale));
  }
  if (parts.length) return parts.join(' · ');
  const keys = Object.keys(data).slice(0, 3);
  return keys.map((k) => `${k}: ${String(data[k])}`).join(' · ') || '--';
}

/* ==========================================================================
   Toast Notifications
   ========================================================================== */

function showToast(message, type = 'info') {
  const stack = document.getElementById('toast-stack');
  if (!stack) return;
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  const iconName = type === 'success' ? 'check' : type === 'error' ? 'alertTriangle' : 'activity';
  const iconColor = type === 'success' ? 'pos' : type === 'error' ? 'neg' : 'gold';
  el.innerHTML = `<span class="${iconColor}">${icon(iconName, 15)}</span><span>${escapeHtml(message)}</span>`;
  stack.appendChild(el);
  requestAnimationFrame(() => el.classList.add('visible'));
  setTimeout(() => {
    el.classList.remove('visible');
    setTimeout(() => el.remove(), 220);
  }, 3400);
}

/* ==========================================================================
   API Client Helpers
   ========================================================================== */

async function apiGet(path) {
  const res = await fetch(path, { headers: { Accept: 'application/json' } });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) detail = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

async function apiPost(path, body) {
  const res = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body ?? {}),
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) detail = typeof err.detail === 'string' ? err.detail : JSON.stringify(err.detail);
      else if (err?.message) detail = err.message;
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return res.json();
}

/* ==========================================================================
   Icon Hydration & Static Selectors
   ========================================================================== */

function hydrateStaticIcons() {
  document.querySelectorAll('[data-icon]').forEach((el) => {
    const name = el.getAttribute('data-icon');
    const size = Number(el.getAttribute('data-icon-size')) || 15;
    el.innerHTML = icon(name, size);
  });
}

function populateSymbolSelects() {
  const ticketSel = document.getElementById('ticket-symbol');
  const btSel = document.getElementById('bt-symbol');
  const ledSel = document.getElementById('ledger-symbol-filter');

  const optionsHtml = UNIVERSE.map(
    (s) => `<option value="${s.symbol}">${s.symbol} · ${escapeHtml(s.name)}</option>`
  ).join('');

  if (ticketSel) {
    ticketSel.innerHTML = optionsHtml;
    ticketSel.value = state.selectedSymbol;
  }
  if (btSel) {
    btSel.innerHTML = optionsHtml;
    btSel.value = state.selectedSymbol;
  }
  if (ledSel) {
    ledSel.innerHTML = `<option value="all">All symbols</option>${UNIVERSE.map(
      (s) => `<option value="${s.symbol}">${s.symbol}</option>`
    ).join('')}`;
  }
}

/* ==========================================================================
   State Hydration & WebSocket Stream
   ========================================================================== */

function applySnapshot(snap) {
  if (!snap || typeof snap !== 'object') return;

  if (Number.isFinite(Number(snap.avg_latency_ms))) {
    state.lastLatencyMs = Number(snap.avg_latency_ms);
  }
  if (snap.config) state.config = snap.config;
  if (snap.metrics) state.metrics = snap.metrics;
  if (snap.risk) state.risk = snap.risk;
  if (snap.macro || snap.macro_context) state.macro = snap.macro || snap.macro_context;
  if (snap.ai_brain || snap.ai_status) state.aiBrain = snap.ai_brain || snap.ai_status;
  if (snap.experiment || snap.experiment_status) state.experiment = snap.experiment || snap.experiment_status;
  if (snap.ticks) state.ticks = snap.ticks;
  if (snap.signals) state.signals = snap.signals;
  if (snap.sentiments) state.sentiments = snap.sentiments;
  if (snap.orderbooks && typeof snap.orderbooks === 'object') {
    state.orderbooks = { ...state.orderbooks, ...snap.orderbooks };
    if (state.orderbooks[state.selectedSymbol]) {
      state.orderbook = state.orderbooks[state.selectedSymbol];
    }
  }
  if (Array.isArray(snap.positions)) state.positions = snap.positions;
  if (Array.isArray(snap.recent_trades)) {
    state.recentTrades = snap.recent_trades;
    if (!state.allTrades.length || snap.recent_trades.length >= state.allTrades.length) {
      state.allTrades = snap.recent_trades;
    } else {
      // Merge newest trades into allTrades by id
      const seen = new Set(state.allTrades.map((t) => t.id));
      const fresh = snap.recent_trades.filter((t) => !seen.has(t.id));
      if (fresh.length) state.allTrades = [...fresh, ...state.allTrades];
    }
  }
  if (Array.isArray(snap.equity_curve)) state.equityCurve = snap.equity_curve;
  if (Array.isArray(snap.recent_news)) {
    state.recentNews = snap.recent_news;
    if (!state.allNews.length) {
      state.allNews = snap.recent_news;
    } else {
      const seen = new Set(state.allNews.map((n) => n.id));
      const fresh = snap.recent_news.filter((n) => !seen.has(n.id));
      if (fresh.length) state.allNews = [...fresh, ...state.allNews];
    }
  }
  if (Array.isArray(snap.decision_log)) state.decisionLog = snap.decision_log;
  if (snap.agent_stats) state.agentStats = snap.agent_stats;

  // Keep currency labels synchronized with active account currency
  const ticketLbl = document.getElementById('ticket-notional-label');
  if (ticketLbl) ticketLbl.textContent = `Notional size (${ccyCode()})`;
  const btCapLbl = document.getElementById('bt-capital-label');
  if (btCapLbl) btCapLbl.textContent = `Initial capital (${ccySymbol()})`;

  // Hydrate Alpha Swarm controls once on first snapshot
  if (state.config && !state.configHydrated) {
    syncConfigFormsFromState(state.config);
    state.configHydrated = true;
  }

  renderAll();
}

function updateConnectionIndicator() {
  const dot = document.getElementById('ws-status-dot');
  const label = document.getElementById('ws-status-label');
  const lat = document.getElementById('rail-latency');

  const isHalted = Boolean(state.risk?.kill_switch_active || state.risk?.status === 'HALTED');
  if (dot) {
    dot.className = 'status-dot ' + (isHalted ? 'halted' : state.wsConnected ? 'connected' : 'connecting');
  }
  if (label) {
    label.textContent = isHalted ? 'Halted' : state.wsConnected ? 'Live' : 'Connecting';
  }
  if (lat) {
    lat.textContent = Number.isFinite(state.lastLatencyMs) ? `${Math.round(state.lastLatencyMs)} ms` : '-- ms';
  }
}

function connectWebSocket() {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${proto}//${window.location.host}/ws/stream`;

  try {
    const ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.addEventListener('open', () => {
      state.wsConnected = true;
      state.wsRetryMs = 1000;
      updateConnectionIndicator();
    });

    ws.addEventListener('message', (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg && (msg.type === 'state_snapshot' || msg.ticks || msg.metrics)) {
          applySnapshot(msg);
        }
      } catch {
        // Ignore malformed frames
      }
    });

    ws.addEventListener('close', () => {
      state.wsConnected = false;
      updateConnectionIndicator();
      const delay = state.wsRetryMs;
      state.wsRetryMs = Math.min(15000, Math.round(state.wsRetryMs * 1.6));
      setTimeout(connectWebSocket, delay);
    });

    ws.addEventListener('error', () => {
      try {
        ws.close();
      } catch {
        // ignore
      }
    });
  } catch {
    setTimeout(connectWebSocket, 3000);
  }
}

async function fetchInitialState() {
  try {
    const snap = await apiGet('/api/state');
    applySnapshot(snap);
  } catch {
    // WebSocket or retry will hydrate once backend finishes booting
  }
}

async function fetchSelectedMarketData() {
  const sym = state.selectedSymbol;
  const tf = state.timeframe;
  const hasStreamBook = Boolean(state.orderbooks?.[sym]);
  try {
    const requests = [
      apiGet(`/api/candles/${encodeURIComponent(sym)}?timeframe=${encodeURIComponent(tf)}&limit=200`),
    ];
    if (!hasStreamBook) {
      requests.push(apiGet(`/api/orderbook/${encodeURIComponent(sym)}`));
    }

    const [candleRes, obRes] = await Promise.allSettled(requests);

    // Guard against stale response if user switched symbol mid-flight
    if (state.selectedSymbol !== sym || state.timeframe !== tf) return;

    if (candleRes.status === 'fulfilled' && candleRes.value) {
      state.candles = candleRes.value.candles || [];
      state.indicators = candleRes.value.indicators || {};
      updateCandlestickChart();
    }
    if (obRes && obRes.status === 'fulfilled' && obRes.value) {
      state.orderbooks[sym] = obRes.value;
      state.orderbook = obRes.value;
      renderOrderbook();
    }
  } catch {
    // Non-fatal polling error
  }
}

async function fetchFullNews() {
  try {
    const res = await apiGet('/api/news?limit=100');
    if (Array.isArray(res.items)) state.allNews = res.items;
    if (res.sentiments) state.sentiments = { ...state.sentiments, ...res.sentiments };
    renderNewsWire();
  } catch {
    // ignore
  }
}

async function fetchFullTrades() {
  try {
    const res = await apiGet('/api/trades?limit=250');
    if (Array.isArray(res.trades)) {
      state.allTrades = res.trades;
      renderLedger();
      updateCandlestickChart();
    }
  } catch {
    // ignore
  }
}

async function fetchAuditLog() {
  state.auditLoading = true;
  try {
    const res = await apiGet('/api/experiment/audit-log?limit=40');
    const records = Array.isArray(res)
      ? res
      : res?.entries || res?.records || res?.audit_log || res?.items || [];
    state.auditLog = records;
    renderExperimentAuditLog();
  } catch {
    // Endpoint may still be warming up
  } finally {
    state.auditLoading = false;
  }
}

async function verifyAuditChain() {
  const btn = document.getElementById('btn-exp-verify-chain');
  if (btn) btn.disabled = true;
  try {
    let res;
    try {
      res = await apiGet('/api/experiment/verify');
    } catch (err) {
      if (String(err?.message || '').includes('405')) {
        res = await apiPost('/api/experiment/verify', {});
      } else {
        throw err;
      }
    }
    const verified = Boolean(res?.verified ?? res?.valid ?? res?.ok ?? true);
    const checked = res?.records_checked ?? res?.chain_length ?? res?.length ?? state.auditLog.length;
    if (state.experiment) {
      state.experiment.audit_chain_verified = verified;
      if (Number.isFinite(Number(checked))) {
        state.experiment.audit_chain_length = Number(checked);
      }
    }
    renderExperiment();
    await fetchAuditLog();
    showToast(
      verified
        ? `SHA-256 audit chain verified across ${checked} records.`
        : `Audit chain verification failed: ${res?.detail || res?.error || 'hash mismatch'}.`,
      verified ? 'success' : 'error'
    );
  } catch (err) {
    showToast(`Chain verification error: ${err.message}`, 'error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function downloadExperimentReport(format) {
  const isMd = format === 'markdown';
  const ext = isMd ? 'md' : 'json';
  const expId = state.experiment?.experiment_id || new Date().toISOString().slice(0, 10);
  try {
    const res = await fetch(`/api/experiment/report?format=${encodeURIComponent(format)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const text = await res.text();
    const mime = isMd ? 'text/markdown;charset=utf-8;' : 'application/json;charset=utf-8;';
    const blob = new Blob([text], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `meridian-${expId}.${ext}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast(`Exported experiment ${isMd ? 'report (.md)' : 'audit bundle (.json)'}.`, 'success');
  } catch (err) {
    showToast(`Failed to export experiment ${ext}: ${err.message}`, 'error');
  }
}

/* ==========================================================================
   Rendering: Top Telemetry Rail
   ========================================================================== */

function renderTopRail() {
  updateConnectionIndicator();

  const m = state.metrics;
  const r = state.risk;
  const c = state.config;

  const navEl = document.getElementById('rail-nav');
  const pnlEl = document.getElementById('rail-total-pnl');
  const unrEl = document.getElementById('rail-unrealized');
  const wrEl = document.getElementById('rail-win-rate');
  const riskBadge = document.getElementById('rail-risk-badge');

  if (m) {
    if (navEl) navEl.textContent = fmtUsd(m.nav);
    if (pnlEl) {
      pnlEl.textContent = `${fmtUsd(m.total_pnl, true)} (${fmtPct(m.total_return_pct)})`;
      pnlEl.className = `rail-metric-value ${signClass(m.total_pnl)}`;
    }
    if (unrEl) {
      unrEl.textContent = fmtUsd(m.unrealized_pnl, true);
      unrEl.className = `rail-metric-value ${signClass(m.unrealized_pnl)}`;
    }
    if (wrEl) {
      wrEl.textContent = `${Number(m.win_rate_pct || 0).toFixed(1)}%`;
    }
  }

  if (riskBadge) {
    const st = r?.status || 'NOMINAL';
    const cls = st === 'HALTED' ? 'halted' : st === 'CAUTION' ? 'caution' : 'nominal';
    const text = st === 'HALTED' ? 'Halted' : st === 'CAUTION' ? 'Caution' : 'Nominal';
    riskBadge.className = `risk-badge ${cls}`;
    riskBadge.textContent = text;
  }

  const autoBtn = document.getElementById('btn-auto-toggle');
  const autoState = document.getElementById('auto-switch-state');
  const enabled = Boolean(c?.autonomous_enabled);
  if (autoBtn && autoState) {
    autoBtn.classList.toggle('active', enabled);
    autoBtn.setAttribute('aria-pressed', String(enabled));
    autoState.textContent = enabled ? 'Active' : 'Paused';
  }

  const killBtn = document.getElementById('btn-kill-switch');
  const killLabel = document.getElementById('kill-btn-label');
  const killed = Boolean(r?.kill_switch_active);
  if (killBtn && killLabel) {
    if (killed) {
      killBtn.className = 'kill-btn halted-state';
      killLabel.textContent = 'Reset kill switch';
    } else if (state.killConfirming) {
      killBtn.className = 'kill-btn confirming';
      killLabel.textContent = 'Confirm flatten';
    } else {
      killBtn.className = 'kill-btn';
      killLabel.textContent = 'Kill switch';
    }
  }
}

/* ==========================================================================
   Rendering: Left Watchlist Sidebar + Mini Sparkline
   ========================================================================== */

function renderMacroStrip() {
  const fxEl = document.getElementById('macro-eur-usd');
  const fngEl = document.getElementById('macro-fng-pill');
  const macro = state.macro;

  if (fxEl) {
    const rate = macro?.eur_usd_rate ?? state.metrics?.eur_usd_rate ?? 1.08;
    fxEl.textContent = `EUR/USD ${Number(rate).toFixed(4)}`;
  }

  if (fngEl) {
    const rawVal = macro?.fear_greed_value;
    if (rawVal !== undefined && rawVal !== null && Number.isFinite(Number(rawVal))) {
      const val = Math.round(Number(rawVal));
      const label =
        macro?.fear_greed_label ||
        (val < 25 ? 'Extreme Fear' : val > 75 ? 'Extreme Greed' : 'Neutral');
      const cls = val < 25 ? 'fear' : val > 75 ? 'greed' : 'neutral';
      fngEl.className = `macro-fng-pill ${cls} mono`;
      fngEl.textContent = `F&G ${val} · ${label}`;
      const delta = Number(macro?.fear_greed_delta_24h || 0);
      const breadth = Number(macro?.crypto_breadth_pct ?? 50);
      fngEl.title = `Fear & Greed ${val} (${delta >= 0 ? '+' : ''}${delta} 24h) · Crypto breadth ${breadth.toFixed(0)}%`;
    } else {
      fngEl.className = 'macro-fng-pill neutral mono';
      fngEl.textContent = 'F&G -- · Neutral';
    }
  }
}

function renderWatchlist() {
  renderMacroStrip();

  const container = document.getElementById('watchlist-items');
  const countEl = document.getElementById('watchlist-count');
  if (!container) return;

  const openSyms = new Set(state.positions.map((p) => p.symbol));
  const filtered = UNIVERSE.filter((item) => {
    if (state.assetFilter === 'all') return true;
    return item.asset_class === state.assetFilter;
  });

  if (countEl) {
    countEl.textContent = `${filtered.length} ${filtered.length === 1 ? 'symbol' : 'symbols'}`;
  }

  container.innerHTML = filtered
    .map((spec) => {
      const tick = state.ticks[spec.symbol];
      const sig = state.signals[spec.symbol];
      const active = spec.symbol === state.selectedSymbol;
      const hasPos = openSyms.has(spec.symbol);

      const priceText = tick ? fmtPrice(spec.symbol, tick.price) : '--';
      const chg = tick ? Number(tick.change_24h_pct) : null;
      const chgText = chg !== null && Number.isFinite(chg) ? fmtPct(chg, true, 2) : '--';
      const chgCls = chg !== null ? signClass(chg) : 'muted';
      const regimeText = sig ? fmtRegime(sig.regime) : 'Waiting';

      const score = sig ? Number(sig.composite_score || 0) : 0;
      const clamped = Math.max(-100, Math.min(100, score));
      const pct = Math.abs(clamped) / 2; // 0..50% from center
      const leftPct = clamped >= 0 ? 50 : 50 - pct;
      const barColor =
        clamped >= 15 ? 'var(--pos)' : clamped <= -15 ? 'var(--neg)' : 'var(--accent-gold)';
      const scoreText = `${score > 0 ? '+' : ''}${Math.round(score)}`;

      return `
        <button class="watch-row${active ? ' active' : ''}" data-symbol="${spec.symbol}" type="button">
          <div class="watch-top">
            <span class="watch-symbol-wrap">
              <span class="watch-symbol">${spec.symbol}</span>
              ${hasPos ? '<span class="watch-pos-dot" title="Open position"></span>' : ''}
            </span>
            <span class="watch-price">${priceText}</span>
          </div>
          <div class="watch-mid">
            <span class="watch-name">${escapeHtml(spec.name)}</span>
            <span class="watch-chg ${chgCls}">${chgText}</span>
          </div>
          <div class="watch-bottom">
            <span class="watch-regime">${escapeHtml(regimeText)}</span>
            <span class="mini-alpha-wrap">
              <span class="mini-alpha-track">
                <span class="mini-alpha-mid"></span>
                <span class="mini-alpha-fill" style="left:${leftPct}%;width:${pct}%;background-color:${barColor};"></span>
              </span>
              <span class="mini-alpha-num ${score > 12 ? 'pos' : score < -12 ? 'neg' : ''}">${scoreText}</span>
            </span>
          </div>
        </button>
      `;
    })
    .join('');

  // Sidebar bottom equity card
  const m = state.metrics;
  const navEl = document.getElementById('sidebar-eq-nav');
  const retEl = document.getElementById('sidebar-eq-ret');
  if (m) {
    if (navEl) navEl.textContent = fmtCcy(m.nav);
    if (retEl) {
      retEl.textContent = fmtPct(m.total_return_pct);
      retEl.className = `sidebar-eq-ret ${signClass(m.total_return_pct)}`;
    }
  }
  if (sidebarSparkline) {
    sidebarSparkline.setData(state.equityCurve, ccySymbol());
  }
}

/* ==========================================================================
   Rendering: View 1 — Live Desk
   ========================================================================== */

function renderLiveDeskHeader() {
  const sym = state.selectedSymbol;
  const spec = SYMBOL_MAP[sym] || { symbol: sym, name: sym, asset_class: 'crypto' };
  const tick = state.ticks[sym];
  const sig = state.signals[sym];

  const elSym = document.getElementById('desk-symbol');
  const elName = document.getElementById('desk-name');
  const elVenue = document.getElementById('desk-venue');
  const elRegime = document.getElementById('desk-regime');
  const elPrice = document.getElementById('desk-price');
  const elChg = document.getElementById('desk-change');
  const elSpread = document.getElementById('desk-spread');
  const elBasis = document.getElementById('desk-basis');
  const elRange = document.getElementById('desk-range');

  if (elSym) elSym.textContent = spec.symbol;
  if (elName) elName.textContent = spec.name;

  if (elVenue) {
    if (tick?.venue) {
      elVenue.textContent = tick.cross_venue_price
        ? `${tick.venue} · Cross-venue`
        : tick.venue;
    } else {
      elVenue.textContent = spec.asset_class === 'crypto' ? 'Coinbase · Kraken' : 'Yahoo';
    }
  }

  if (elRegime) {
    elRegime.className = regimeBadgeClass(sig?.regime);
    elRegime.textContent = fmtRegime(sig?.regime);
  }

  if (tick) {
    if (elPrice) elPrice.textContent = fmtPrice(sym, tick.price);
    if (elChg) {
      elChg.textContent = fmtPct(tick.change_24h_pct);
      elChg.className = `sym-change ${signClass(tick.change_24h_pct)}`;
    }
    if (elSpread) elSpread.textContent = `${Number(tick.spread_bps || 0).toFixed(2)} bps`;
    if (elBasis) {
      if (
        tick.cross_venue_spread_bps !== null &&
        tick.cross_venue_spread_bps !== undefined &&
        Number.isFinite(Number(tick.cross_venue_spread_bps))
      ) {
        const bps = Number(tick.cross_venue_spread_bps);
        elBasis.textContent = `${bps > 0 ? '+' : ''}${bps.toFixed(2)} bps`;
        elBasis.className = `sym-stat-val ${Math.abs(bps) > 5 ? 'gold' : ''}`;
      } else {
        elBasis.textContent = 'Single venue';
        elBasis.className = 'sym-stat-val muted';
      }
    }
    if (elRange) {
      elRange.textContent = `${fmtPrice(sym, tick.low_24h)} – ${fmtPrice(sym, tick.high_24h)}`;
    }
  } else {
    if (elPrice) elPrice.textContent = '--';
    if (elChg) elChg.textContent = '--';
    if (elSpread) elSpread.textContent = '-- bps';
    if (elBasis) elBasis.textContent = '--';
    if (elRange) elRange.textContent = '--';
  }
}

function updateCandlestickChart() {
  if (!candleChart) return;
  const sym = state.selectedSymbol;
  const openPos = state.positions.find((p) => p.symbol === sym) || null;
  const symTrades = (state.allTrades.length ? state.allTrades : state.recentTrades).filter(
    (t) => t.symbol === sym
  );
  candleChart.setData({
    candles: state.candles,
    indicators: state.indicators,
    position: openPos,
    trades: symTrades,
    decimals: getPriceDecimals(sym),
    overlays: state.overlays,
  });
}

function renderChartHud(hoverInfo) {
  const hud = document.getElementById('chart-ohlc-hud');
  if (!hud) return;
  if (!hoverInfo?.candle) return;
  const c = hoverInfo.candle;
  const sym = state.selectedSymbol;
  const up = c.close >= c.open;
  const cls = up ? 'pos' : 'neg';
  const parts = [
    `<span>O<strong class="${cls}">${fmtPrice(sym, c.open)}</strong></span>`,
    `<span>H<strong class="${cls}">${fmtPrice(sym, c.high)}</strong></span>`,
    `<span>L<strong class="${cls}">${fmtPrice(sym, c.low)}</strong></span>`,
    `<span>C<strong class="${cls}">${fmtPrice(sym, c.close)}</strong></span>`,
    `<span>Vol<strong>${fmtNum(c.volume, c.volume > 100 ? 0 : 2)}</strong></span>`,
  ];
  if (Number.isFinite(hoverInfo.ema9)) {
    parts.push(`<span class="gold">EMA9<strong>${fmtPrice(sym, hoverInfo.ema9)}</strong></span>`);
  }
  if (Number.isFinite(hoverInfo.vwap)) {
    parts.push(`<span>VWAP<strong>${fmtPrice(sym, hoverInfo.vwap)}</strong></span>`);
  }
  hud.innerHTML = parts.join('');
}

function renderConsensusCard() {
  const sig = state.signals[state.selectedSymbol];
  const scoreEl = document.getElementById('consensus-score');
  const confEl = document.getElementById('consensus-conf');
  const pillEl = document.getElementById('consensus-action-pill');
  const gaugeBar = document.getElementById('consensus-gauge-bar');
  const rsiEl = document.getElementById('ind-rsi');
  const adxEl = document.getElementById('ind-adx');
  const atrEl = document.getElementById('ind-atr');
  const mtfEl = document.getElementById('ind-mtf-bias');
  const evEl = document.getElementById('ind-net-ev');
  const verdictEl = document.getElementById('ind-ai-verdict');
  const votesEl = document.getElementById('agent-votes-list');

  if (!sig) {
    if (scoreEl) {
      scoreEl.textContent = '0.0';
      scoreEl.className = 'consensus-score muted';
    }
    if (pillEl) {
      pillEl.className = 'badge';
      pillEl.textContent = 'Hold';
    }
    if (mtfEl) {
      mtfEl.textContent = '--';
      mtfEl.className = 'muted';
    }
    if (evEl) {
      evEl.textContent = '-- bps';
      evEl.className = 'mono muted';
    }
    if (verdictEl) {
      verdictEl.className = 'badge ai-verdict-pill';
      verdictEl.textContent = 'Hold';
    }
    if (votesEl) {
      votesEl.innerHTML = '<div class="empty-state" style="padding:12px 0;">Awaiting ensemble evaluation.</div>';
    }
    return;
  }

  const score = Number(sig.composite_score || 0);
  if (scoreEl) {
    scoreEl.textContent = `${score > 0 ? '+' : ''}${score.toFixed(1)}`;
    scoreEl.className = `consensus-score ${score >= 15 ? 'pos' : score <= -15 ? 'neg' : 'gold'}`;
  }
  if (confEl) {
    confEl.textContent = `Conf ${Math.round(Number(sig.confidence || 0) * 100)}%`;
  }
  if (pillEl) {
    pillEl.className = signalBadgeClass(sig.action);
    pillEl.textContent = fmtSignalAction(sig.action);
  }
  if (gaugeBar) {
    const clamped = Math.max(-100, Math.min(100, score));
    const w = Math.abs(clamped) / 2;
    const left = clamped >= 0 ? 50 : 50 - w;
    gaugeBar.style.left = `${left}%`;
    gaugeBar.style.width = `${w}%`;
    gaugeBar.style.backgroundColor =
      clamped >= 15 ? 'var(--pos)' : clamped <= -15 ? 'var(--neg)' : 'var(--accent-gold)';
  }

  if (rsiEl) rsiEl.textContent = Number.isFinite(sig.rsi_14) ? sig.rsi_14.toFixed(1) : '--';
  if (adxEl) adxEl.textContent = Number.isFinite(sig.adx_14) ? sig.adx_14.toFixed(1) : '--';
  if (atrEl) atrEl.textContent = Number.isFinite(sig.atr) ? fmtPrice(state.selectedSymbol, sig.atr) : '--';

  if (mtfEl) {
    const htf = Number(sig.htf_bias ?? 0);
    mtfEl.textContent = `${htf > 0 ? '+' : ''}${htf.toFixed(2)}`;
    mtfEl.className = htf > 0.1 ? 'pos' : htf < -0.1 ? 'neg' : 'secondary';
  }
  if (evEl) {
    const ev = Number(sig.expected_edge_bps ?? 0);
    const minEv = Number(state.config?.min_ev_edge_bps ?? 10);
    evEl.textContent = `${ev > 0 ? '+' : ''}${ev.toFixed(1)} bps`;
    evEl.className = `mono ${ev >= minEv ? 'pos' : ev < 0 ? 'neg' : 'gold'}`;
    if (sig.ai_thesis) evEl.title = sig.ai_thesis;
  }
  if (verdictEl) {
    verdictEl.className = `${aiVerdictBadgeClass(sig.ai_verdict)} ai-verdict-pill`;
    verdictEl.textContent = fmtAIVerdict(sig.ai_verdict, false);
    if (sig.ai_thesis) verdictEl.title = sig.ai_thesis;
  }

  if (votesEl) {
    const votes = Array.isArray(sig.agents) ? sig.agents : [];
    votesEl.innerHTML = votes
      .map((a) => {
        const sc = Math.max(-1, Math.min(1, Number(a.score || 0)));
        const widthPct = Math.abs(sc) * 50;
        const leftPct = sc >= 0 ? 50 : 50 - widthPct;
        const barColor = sc > 0.1 ? 'var(--pos)' : sc < -0.1 ? 'var(--neg)' : 'var(--accent-gold)';
        const scoreDisp = `${sc > 0 ? '+' : ''}${(sc * 100).toFixed(0)}`;
        const wPct = `${Math.round(Number(a.weight || 0) * 100)}%`;
        return `
          <div class="agent-vote-row" title="${escapeHtml(a.rationale || '')}">
            <div class="agent-vote-top">
              <span class="agent-vote-name">${escapeHtml(a.display_name || a.agent_name)}</span>
              <span class="agent-vote-nums">
                <span class="muted">${wPct}</span>
                <span class="${sc > 0.1 ? 'pos' : sc < -0.1 ? 'neg' : 'secondary'}">${scoreDisp}</span>
              </span>
            </div>
            <div class="agent-bar-track">
              <div class="agent-bar-center"></div>
              <div class="agent-bar-fill" style="left:${leftPct}%;width:${widthPct}%;background-color:${barColor};"></div>
            </div>
          </div>
        `;
      })
      .join('');
  }
}

function renderOrderbook() {
  const ob = state.orderbook;
  const sym = state.selectedSymbol;
  const asksEl = document.getElementById('ob-asks');
  const bidsEl = document.getElementById('ob-bids');
  const midEl = document.getElementById('ob-mid-price');
  const spreadLabel = document.getElementById('ob-spread-label');
  const venueSpread = document.getElementById('ob-venue-spread');
  const obiVal = document.getElementById('ob-obi-value');
  const obiBar = document.getElementById('ob-obi-bar');

  if (!ob || (!ob.bids?.length && !ob.asks?.length)) {
    if (asksEl) asksEl.innerHTML = '<div class="empty-state" style="padding:10px;">No L2 ask depth.</div>';
    if (bidsEl) bidsEl.innerHTML = '<div class="empty-state" style="padding:10px;">No L2 bid depth.</div>';
    return;
  }

  const topAsks = ob.asks.slice(0, 8);
  const topBids = ob.bids.slice(0, 8);

  // Cumulative totals from inside out
  let askCum = 0;
  const askRows = topAsks.map((lv) => {
    askCum += Number(lv.size || 0);
    return { price: lv.price, size: lv.size, total: askCum };
  });

  let bidCum = 0;
  const bidRows = topBids.map((lv) => {
    bidCum += Number(lv.size || 0);
    return { price: lv.price, size: lv.size, total: bidCum };
  });

  const maxDepth = Math.max(askCum, bidCum, 1e-9);

  // Display asks highest-to-lowest (best ask right above spread)
  if (asksEl) {
    asksEl.innerHTML = [...askRows]
      .reverse()
      .map((r) => {
        const w = Math.min(100, (r.total / maxDepth) * 100);
        return `
          <div class="ob-level">
            <div class="ob-depth-bar ask" style="width:${w.toFixed(1)}%;"></div>
            <span class="neg">${fmtPrice(sym, r.price)}</span>
            <span>${fmtObSize(r.size)}</span>
            <span>${fmtObSize(r.total)}</span>
          </div>
        `;
      })
      .join('');
  }

  if (bidsEl) {
    bidsEl.innerHTML = bidRows
      .map((r) => {
        const w = Math.min(100, (r.total / maxDepth) * 100);
        return `
          <div class="ob-level">
            <div class="ob-depth-bar bid" style="width:${w.toFixed(1)}%;"></div>
            <span class="pos">${fmtPrice(sym, r.price)}</span>
            <span>${fmtObSize(r.size)}</span>
            <span>${fmtObSize(r.total)}</span>
          </div>
        `;
      })
      .join('');
  }

  if (midEl) midEl.textContent = fmtPrice(sym, ob.mid_price);
  if (spreadLabel) spreadLabel.textContent = `Spread ${Number(ob.spread_bps || 0).toFixed(2)} bps`;
  if (venueSpread) venueSpread.textContent = `${ob.venue || ''} · ${Number(ob.spread_bps || 0).toFixed(2)} bps`;

  const obi = Math.max(-1, Math.min(1, Number(ob.imbalance || 0)));
  if (obiVal) {
    obiVal.textContent = `${obi > 0 ? '+' : ''}${(obi * 100).toFixed(1)}%`;
    obiVal.className = `mono ${obi > 0.05 ? 'pos' : obi < -0.05 ? 'neg' : 'secondary'}`;
  }
  if (obiBar) {
    const w = Math.abs(obi) * 50;
    const left = obi >= 0 ? 50 : 50 - w;
    obiBar.style.left = `${left}%`;
    obiBar.style.width = `${w}%`;
    obiBar.style.backgroundColor = obi >= 0 ? 'var(--pos)' : 'var(--neg)';
  }
}

function renderCompactFeed() {
  const listEl = document.getElementById('compact-feed-list');
  if (!listEl) return;

  if (state.compactFeedTab === 'news') {
    const sym = state.selectedSymbol;
    const pool = state.allNews.length ? state.allNews : state.recentNews;
    const relevant = pool.filter((n) => Array.isArray(n.symbols) && n.symbols.includes(sym));
    const items = (relevant.length ? relevant : pool).slice(0, 6);

    if (!items.length) {
      listEl.innerHTML = '<div class="empty-state" style="padding:14px 8px;">No headlines available yet.</div>';
      return;
    }

    listEl.innerHTML = items
      .map((n) => {
        const sc = Number(n.sentiment_score || 0);
        const cls = sc > 0.1 ? 'pos' : sc < -0.1 ? 'neg' : 'muted';
        const scoreStr = `${sc > 0 ? '+' : ''}${sc.toFixed(2)}`;
        return `
          <a class="compact-item" href="${escapeHtml(n.url || '#')}" target="_blank" rel="noopener noreferrer">
            <div class="compact-item-top">
              <span>${escapeHtml(n.source)} · ${fmtRelativeTime(n.published_at)}</span>
              <span class="mono ${cls}">${scoreStr}</span>
            </div>
            <div class="compact-item-title">${escapeHtml(n.title)}</div>
          </a>
        `;
      })
      .join('');
  } else {
    const fills = state.recentTrades.slice(0, 6);
    if (!fills.length) {
      listEl.innerHTML = '<div class="empty-state" style="padding:14px 8px;">No recent paper fills.</div>';
      return;
    }

    listEl.innerHTML = fills
      .map((t) => {
        const pnlStr = t.action === 'OPEN' ? 'Entry' : fmtUsd(t.realized_pnl, true);
        const pnlCls = t.action === 'OPEN' ? 'muted' : signClass(t.realized_pnl);
        const sideCls = t.side === 'LONG' ? 'pos' : 'neg';
        return `
          <div class="compact-item">
            <div class="compact-item-top">
              <span><strong class="${sideCls}">${t.side === 'LONG' ? 'Long' : 'Short'}</strong> ${t.symbol} · ${fmtTradeAction(t.action)}</span>
              <span class="mono ${pnlCls}">${pnlStr}</span>
            </div>
            <div class="compact-item-top" style="color:var(--text-secondary);">
              <span class="mono">${fmtQty(t.symbol, t.quantity)} @ ${fmtPrice(t.symbol, t.fill_price)}</span>
              <span class="mono muted">${fmtClock(t.timestamp)}</span>
            </div>
          </div>
        `;
      })
      .join('');
  }
}

function renderDockPositions() {
  const tbody = document.getElementById('positions-tbody');
  const countEl = document.getElementById('dock-pos-count');
  const expEl = document.getElementById('dock-exposure-meta');

  if (countEl) countEl.textContent = String(state.positions.length);
  if (expEl && state.risk) {
    expEl.textContent = `Gross exposure: ${fmtUsd(state.risk.gross_exposure_usd)} (${Number(
      state.risk.gross_exposure_pct || 0
    ).toFixed(1)}%)`;
  }

  if (!tbody) return;
  if (!state.positions.length) {
    tbody.innerHTML =
      '<tr><td colspan="9" class="empty-state">No open positions. Autonomous engine monitors all active symbols.</td></tr>';
    return;
  }

  const nowSec = Date.now() / 1000;
  tbody.innerHTML = state.positions
    .map((p) => {
      const isLong = p.side === 'LONG';
      const pnlCls = signClass(p.unrealized_pnl);

      // Compute SL -> TP progress 0..100%
      const sl = Number(p.stop_loss || 0);
      const tp = Number(p.take_profit || 0);
      const mark = Number(p.current_price || p.entry_price);
      let prog = 50;
      if (isLong && tp > sl) {
        prog = ((mark - sl) / (tp - sl)) * 100;
      } else if (!isLong && sl > tp) {
        prog = ((sl - mark) / (sl - tp)) * 100;
      }
      prog = Math.max(0, Math.min(100, prog));
      const barColor = p.unrealized_pnl >= 0 ? 'var(--pos)' : 'var(--neg)';
      const holdSec = Math.max(0, nowSec - Number(p.opened_at || nowSec));

      return `
        <tr>
          <td>
            <button class="ticker-chip" data-jump-symbol="${p.symbol}" type="button">${p.symbol}</button>
          </td>
          <td><span class="badge ${isLong ? 'pos' : 'neg'}">${isLong ? 'Long' : 'Short'}</span></td>
          <td class="right mono">${fmtQty(p.symbol, p.quantity)}</td>
          <td class="right mono">${fmtPrice(p.symbol, p.entry_price)}</td>
          <td class="right mono">${fmtPrice(p.symbol, p.current_price)}</td>
          <td class="sl-tp-cell">
            <div class="sl-tp-track">
              <div class="sl-tp-fill" style="width:${prog.toFixed(1)}%;background-color:${barColor};"></div>
              <div class="sl-tp-marker" style="left:${prog.toFixed(1)}%;"></div>
            </div>
            <div class="sl-tp-labels">
              <span>SL ${fmtPrice(p.symbol, sl)}</span>
              <span>TP ${fmtPrice(p.symbol, tp)}</span>
            </div>
          </td>
          <td class="right mono ${pnlCls}">
            <div class="pnl-stack">
              <span>${fmtUsd(p.unrealized_pnl, true)}</span>
              <span class="pnl-pct-sub">${fmtPct(p.unrealized_pnl_pct)}</span>
            </div>
          </td>
          <td class="right mono muted">${fmtCompactDuration(holdSec)}</td>
          <td class="right">
            <button class="btn btn-sm" data-close-position="${p.symbol}" type="button">Close</button>
          </td>
        </tr>
      `;
    })
    .join('');
}

function renderDockEquity() {
  const m = state.metrics;
  if (m) {
    const set = (id, text, cls = '') => {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = text;
      el.className = `mini-kpi-val ${cls}`.trim();
    };
    set('eq-nav', fmtUsd(m.nav));
    set('eq-cash', fmtUsd(m.cash));
    set('eq-realized', fmtUsd(m.realized_pnl, true), signClass(m.realized_pnl));
    set('eq-unrealized', fmtUsd(m.unrealized_pnl, true), signClass(m.unrealized_pnl));
    set('eq-maxdd', `-${Math.abs(Number(m.max_drawdown_pct || 0)).toFixed(2)}%`, Number(m.max_drawdown_pct) > 0 ? 'neg' : '');
    set('eq-sharpe', Number(m.sharpe_ratio || 0).toFixed(2));
  }
  if (equityChart) {
    equityChart.setData(state.equityCurve, ccySymbol());
  }
}

function updateOrderTicketPreview() {
  const symSel = document.getElementById('ticket-symbol');
  const notionalIn = document.getElementById('ticket-notional');
  const slIn = document.getElementById('ticket-sl-pct');
  const tpIn = document.getElementById('ticket-tp-pct');
  const submitBtn = document.getElementById('ticket-submit-btn');

  if (!symSel || !notionalIn) return;
  const sym = symSel.value || state.selectedSymbol;
  const tick = state.ticks[sym];
  const price = tick?.price || 0;
  const notional = Math.max(0, Number(notionalIn.value) || 0);
  const slPct = Math.max(0, Number(slIn?.value) || 0);
  const tpPct = Math.max(0, Number(tpIn?.value) || 0);
  const isBuy = state.ticketSide === 'BUY';

  const feeBps = Number(state.config?.taker_fee_bps ?? 6.0);
  const fxRate = ccySymbol() === '€' ? Number(state.macro?.eur_usd_rate || state.metrics?.eur_usd_rate || 1.08) : 1;
  const qty = price > 0 ? (notional * fxRate) / price : 0;
  const slPrice = price > 0 ? (isBuy ? price * (1 - slPct / 100) : price * (1 + slPct / 100)) : 0;
  const tpPrice = price > 0 ? (isBuy ? price * (1 + tpPct / 100) : price * (1 - tpPct / 100)) : 0;
  const rr = slPct > 0 ? tpPct / slPct : 0;
  const estFee = (notional * feeBps) / 10000;

  const set = (id, text) => {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  };
  set('prev-price', price > 0 ? fmtPrice(sym, price) : '--');
  set('prev-qty', qty > 0 ? `${fmtQty(sym, qty)} ${sym.split('-')[0]}` : '--');
  set('prev-sl', slPrice > 0 ? fmtPrice(sym, slPrice) : '--');
  set('prev-tp', tpPrice > 0 ? fmtPrice(sym, tpPrice) : '--');
  set('prev-rr', rr > 0 ? `1 : ${rr.toFixed(2)}` : '--');
  set('prev-fee', fmtCcy(estFee));

  if (submitBtn) {
    submitBtn.className = `btn ${isBuy ? 'btn-pos' : 'btn-neg'}`;
    submitBtn.textContent = isBuy ? `Submit buy order (${sym})` : `Submit sell order (${sym})`;
  }
}

/* ==========================================================================
   Rendering: View 2 — Experiment (All-Seeing Eye Command Center)
   ========================================================================== */

function renderExperimentAuditLog() {
  const tbody = document.getElementById('exp-audit-tbody');
  const countEl = document.getElementById('exp-audit-count');
  const records = state.auditLog || [];
  const totalLen = state.experiment?.audit_chain_length ?? records.length;

  if (countEl) {
    countEl.textContent = `${totalLen} immutable ${totalLen === 1 ? 'record' : 'records'}`;
  }
  if (!tbody) return;

  if (!records.length) {
    tbody.innerHTML =
      '<tr><td colspan="5" class="empty-state">No cryptographic audit entries recorded yet.</td></tr>';
    return;
  }

  tbody.innerHTML = records
    .slice(0, 40)
    .map((entry, idx) => {
      const seq = entry.seq ?? entry.sequence ?? entry.id ?? records.length - idx;
      const ts = entry.timestamp ?? entry.ts ?? entry.created_at ?? 0;
      const evType = entry.event_type ?? entry.type ?? entry.event ?? 'EVENT';
      const rawHash = String(entry.hash ?? entry.entry_hash ?? entry.record_hash ?? entry.chain_hash ?? '');
      const shortHash = rawHash ? rawHash.slice(0, 10) : '--------';
      const summary = fmtAuditSummary(entry);
      return `
        <tr>
          <td class="mono muted">#${escapeHtml(seq)}</td>
          <td class="mono muted">${fmtClock(ts, true)}</td>
          <td><span class="badge">${escapeHtml(fmtAuditEventType(evType))}</span></td>
          <td><span class="audit-hash-pill" title="${escapeHtml(rawHash)}">${escapeHtml(shortHash)}</span></td>
          <td class="audit-summary-cell">${escapeHtml(summary)}</td>
        </tr>
      `;
    })
    .join('');
}

function renderExperiment() {
  const exp = state.experiment;
  const ai = state.aiBrain;
  const m = state.metrics;

  // 1. Oculus Editorial Hero Banner
  const idEl = document.getElementById('exp-id');
  const elapsedEl = document.getElementById('exp-elapsed');
  const hashEl = document.getElementById('exp-config-hash');
  const chainPill = document.getElementById('exp-chain-pill');
  const progFill = document.getElementById('exp-progress-fill');
  const progLbl = document.getElementById('exp-progress-label');

  const targetDays = Number(exp?.target_days || 14);
  const elapsedHours = Number(exp?.elapsed_hours || 0);
  const elapsedDays = elapsedHours / 24;
  const remDays = Math.max(0, targetDays - elapsedDays);
  const progPct = Math.max(
    0,
    Math.min(100, Number(exp?.progress_pct ?? (targetDays > 0 ? (elapsedDays / targetDays) * 100 : 0)))
  );

  if (idEl) idEl.textContent = exp?.experiment_id || 'exp-initializing';
  if (elapsedEl) elapsedEl.textContent = `Day ${elapsedDays.toFixed(1)} of ${targetDays}`;
  if (hashEl) {
    const ch = String(exp?.config_hash || '--------');
    hashEl.textContent = `cfg ${ch.slice(0, 10)}`;
    hashEl.title = ch;
  }
  if (chainPill) {
    const verified = exp ? Boolean(exp.audit_chain_verified) : true;
    const recCount = exp?.audit_chain_length ?? state.auditLog.length ?? 0;
    chainPill.className = `badge ${verified ? 'pos' : 'neg'} oculus-chain-pill`;
    chainPill.innerHTML = `${icon(verified ? 'shieldCheck' : 'alertTriangle', 13)}<span>${
      verified ? 'SHA-256 Chain Verified' : 'Chain Mismatch'
    } · ${recCount} ${recCount === 1 ? 'record' : 'records'}</span>`;
  }
  if (progFill) progFill.style.width = `${progPct.toFixed(1)}%`;
  if (progLbl) progLbl.textContent = `${progPct.toFixed(1)}% · ${remDays.toFixed(1)}d remaining`;

  // 2. 5-Card Benchmark KPI Row
  const startCap = Number(exp?.initial_capital ?? m?.initial_capital ?? 5000);
  const liveNav = Number(exp?.current_nav ?? m?.nav ?? startCap);
  const stratRet = Number(exp?.strategy_return_pct ?? m?.total_return_pct ?? 0);
  const basketRet = Number(exp?.basket_benchmark_return_pct ?? 0);
  const btcRet = Number(exp?.btc_benchmark_return_pct ?? 0);
  const alphaBasket = Number(exp?.alpha_vs_basket_pct ?? stratRet - basketRet);
  const alphaBtc = Number(exp?.alpha_vs_btc_pct ?? stratRet - btcRet);
  const feeDrag = Math.abs(Number(exp?.fee_drag_pct ?? 0));
  const feesPaid = Number(m?.total_fees_usd ?? 0);
  const netPnl = liveNav - startCap;

  const setExpKpi = (id, text, cls = '') => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.className = `kpi-val ${cls}`.trim();
  };
  const setSub = (id, text) => {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  };

  setExpKpi('exp-kpi-nav', fmtCcy(liveNav));
  setSub('exp-kpi-nav-sub', `vs ${fmtCcy(startCap)} start`);

  setExpKpi('exp-kpi-return', fmtPct(stratRet), signClass(stratRet));
  setSub('exp-kpi-return-sub', `Net P&L: ${fmtCcy(netPnl, true)}`);

  setExpKpi('exp-kpi-basket', fmtPct(basketRet), signClass(basketRet));
  setSub('exp-kpi-basket-sub', `BTC: ${fmtPct(btcRet)} · Equal-wt B&H`);

  const alphaCls = alphaBasket > 0.05 ? 'pos' : alphaBasket < -0.05 ? 'neg' : 'gold';
  setExpKpi('exp-kpi-alpha', fmtPct(alphaBasket), alphaCls);
  setSub('exp-kpi-alpha-sub', `vs BTC: ${fmtPct(alphaBtc)}`);

  setExpKpi('exp-kpi-fees', `${feeDrag.toFixed(2)}%`, feeDrag > 1.0 ? 'warn' : '');
  setSub('exp-kpi-fees-sub', `${fmtCcy(feesPaid)} fees paid`);

  // 3. Built-In AI Brain & Online Bayesian Learning
  const modeEl = document.getElementById('ai-brain-mode');
  const llmBadge = document.getElementById('ai-llm-badge');
  if (modeEl) modeEl.textContent = ai?.mode || 'Meridian Bayesian Quant AI';
  if (llmBadge) {
    if (ai?.llm_active && ai?.llm_provider) {
      llmBadge.className = 'badge pos';
      llmBadge.textContent = `LLM: ${fmtLlmProvider(ai.llm_provider)}`;
    } else {
      llmBadge.className = 'badge gold';
      llmBadge.textContent = 'Local Bayesian AI';
    }
  }

  const setText = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = String(val);
  };
  setText('ai-stat-evals', ai?.total_evaluations ?? 0);
  setText('ai-stat-approved', ai?.approved_count ?? 0);
  setText('ai-stat-veto-ev', ai?.vetoed_low_ev ?? 0);
  setText('ai-stat-veto-mtf', ai?.vetoed_mtf_conflict ?? 0);

  const updates = Number(ai?.learning_updates ?? 0);
  setText('ai-learning-updates', `${updates} Bayesian ${updates === 1 ? 'update' : 'updates'}`);

  // 7-Agent Online Bayesian Learning Table
  const bayesTbody = document.getElementById('ai-bayesian-tbody');
  if (bayesTbody) {
    const baseWeights = state.config?.strategy_weights || {};
    const mults = ai?.learned_multipliers || {};
    const postWrs = ai?.agent_posterior_win_rate || {};

    bayesTbody.innerHTML = AGENTS_META.map((a) => {
      const baseW = Number(baseWeights[a.key] ?? a.defaultWeight);
      const mult = Number(mults[a.key] ?? 1.0);
      const rawWr = Number(postWrs[a.key] ?? 0.5);
      const wrPct = rawWr <= 1.0 ? rawWr * 100 : rawWr;
      const clampedWr = Math.max(0, Math.min(100, wrPct));
      const multCls = mult > 1.03 ? 'pos' : mult < 0.97 ? 'neg' : 'gold';
      const barColor = clampedWr >= 55 ? 'var(--pos)' : clampedWr <= 45 ? 'var(--neg)' : 'var(--accent-gold)';

      return `
        <tr>
          <td>${escapeHtml(a.name)}</td>
          <td class="right mono muted">${(baseW * 100).toFixed(0)}%</td>
          <td class="right mono ${multCls}">${mult.toFixed(2)}x</td>
          <td class="right">
            <span class="bayes-win-wrap">
              <span class="mono">${clampedWr.toFixed(1)}%</span>
              <span class="bayes-bar-track">
                <span class="bayes-bar-fill" style="width:${clampedWr.toFixed(1)}%;background-color:${barColor};"></span>
              </span>
            </span>
          </td>
        </tr>
      `;
    }).join('');
  }

  // Live AI Decision Theses Feed
  const theses = Array.isArray(ai?.recent_theses) ? ai.recent_theses : [];
  setText('ai-theses-count', `${theses.length} recent`);
  const thesesEl = document.getElementById('ai-theses-list');
  if (thesesEl) {
    if (!theses.length) {
      thesesEl.innerHTML =
        '<div class="empty-state" style="padding:18px 8px;">Awaiting live EV-gated AI evaluations.</div>';
    } else {
      thesesEl.innerHTML = theses
        .slice(0, 20)
        .map((t) => {
          const verdict = t.verdict ?? t.ai_verdict ?? 'HOLD';
          const ev = Number(t.expected_edge_bps ?? t.net_ev_bps ?? t.ev_bps ?? 0);
          const evCls = ev > 0 ? 'pos' : ev < 0 ? 'neg' : 'muted';
          const sym = t.symbol || 'MARKET';
          const thesisText = t.thesis ?? t.ai_thesis ?? t.reason ?? 'Evaluated composite alpha and macro alignment.';
          return `
            <div class="ai-thesis-row">
              <div class="ai-thesis-head">
                <div class="ai-thesis-left">
                  <span class="mono muted" style="font-size:10.5px;">${fmtClock(t.timestamp)}</span>
                  <button class="ticker-chip" data-jump-symbol="${escapeHtml(sym)}" type="button">${escapeHtml(sym)}</button>
                  <span class="${aiVerdictBadgeClass(verdict)}">${fmtAIVerdict(verdict, true)}</span>
                </div>
                <div class="ai-thesis-right">
                  <span class="mono ${evCls}">${ev > 0 ? '+' : ''}${ev.toFixed(1)} bps EV</span>
                </div>
              </div>
              <p class="ai-thesis-body">${escapeHtml(thesisText)}</p>
            </div>
          `;
        })
        .join('');
    }
  }

  // 4. Live Capital Readiness Scorecard
  const verdictBadge = document.getElementById('exp-readiness-verdict');
  if (verdictBadge) {
    const rv = fmtReadinessVerdict(exp?.readiness_verdict);
    verdictBadge.className = rv.cls;
    verdictBadge.textContent = rv.label;
  }

  const gatesEl = document.getElementById('exp-readiness-gates');
  if (gatesEl) {
    const gates = Array.isArray(exp?.readiness_gates) ? exp.readiness_gates : [];
    if (!gates.length) {
      gatesEl.innerHTML =
        '<div class="empty-state" style="padding:18px 8px;">Evaluating 6 institutional readiness gates.</div>';
    } else {
      gatesEl.innerHTML = gates
        .map((g) => {
          const passed = Boolean(g.passed ?? g.ok ?? g.met);
          const name = g.name ?? g.label ?? g.title ?? 'Readiness gate';
          const current = g.current ?? g.value ?? g.actual ?? '--';
          const target = g.target ?? g.threshold ?? g.required ?? '--';
          const detail = g.detail ?? g.description ?? '';
          const iconMarkup = passed
            ? `<span class="readiness-gate-icon pos">${icon('checkCircle', 15)}</span>`
            : `<span class="readiness-gate-icon warn">${icon('clock', 15)}</span>`;
          return `
            <div class="readiness-gate-row${passed ? ' passed' : ''}">
              <div class="readiness-gate-left">
                ${iconMarkup}
                <div class="readiness-gate-text">
                  <span class="readiness-gate-name">${escapeHtml(name)}</span>
                  ${detail ? `<span class="readiness-gate-detail">${escapeHtml(detail)}</span>` : ''}
                </div>
              </div>
              <div class="readiness-gate-right">
                <div class="readiness-gate-vals mono">
                  <span class="${passed ? 'pos' : 'secondary'}">${escapeHtml(current)}</span>
                  <span class="muted">Target ${escapeHtml(target)}</span>
                </div>
                <span class="badge ${passed ? 'pos' : ''}">${passed ? 'Pass' : 'Pending'}</span>
              </div>
            </div>
          `;
        })
        .join('');
    }
  }

  // 5. Audit Chain Table
  renderExperimentAuditLog();
}

/* ==========================================================================
   Rendering: View 2 — News Wire
   ========================================================================== */

function renderNewsWire() {
  const heatEl = document.getElementById('sentiment-heatmap-grid');
  const sourceSel = document.getElementById('news-source-select');
  const feedEl = document.getElementById('news-feed-list');
  const countEl = document.getElementById('news-count-label');
  const chipWrap = document.getElementById('news-symbol-chip-wrap');

  // 1. Sentiment Heatmap
  if (heatEl) {
    heatEl.innerHTML = UNIVERSE.map((spec) => {
      const s = state.sentiments[spec.symbol] || {
        score: 0,
        momentum: 0,
        article_count: 0,
        high_impact_count: 0,
      };
      const sc = Number(s.score || 0);
      const mom = Number(s.momentum || 0);
      const scCls = sc > 0.08 ? 'pos' : sc < -0.08 ? 'neg' : 'secondary';
      const selected = state.newsSymbol === spec.symbol;
      const momIcon = mom >= 0 ? icon('trendingUp', 13, 'pos') : icon('trendingDown', 13, 'neg');

      const artCount = Number(s.article_count || 0);
      const artLabel = `${artCount} ${artCount === 1 ? 'article' : 'articles'}`;

      return `
        <button class="heat-card${selected ? ' selected' : ''}" data-heat-symbol="${spec.symbol}" type="button">
          <div class="heat-top">
            <span class="heat-symbol">${spec.symbol}</span>
            <span>${momIcon}</span>
          </div>
          <div class="heat-score ${scCls}">${sc > 0 ? '+' : ''}${sc.toFixed(2)}</div>
          <div class="heat-meta">
            <span class="mono">${artLabel}</span>
            ${s.high_impact_count > 0 ? `<span class="gold mono">${s.high_impact_count} high</span>` : '<span>Quiet</span>'}
          </div>
        </button>
      `;
    }).join('');
  }

  const newsPool = state.allNews.length ? state.allNews : state.recentNews;

  // Populate dynamic source dropdown while preserving selection
  if (sourceSel) {
    const sources = [...new Set(newsPool.map((n) => n.source).filter(Boolean))].sort();
    const current = state.newsSource;
    const opts = ['<option value="all">All sources</option>']
      .concat(sources.map((src) => `<option value="${escapeHtml(src)}">${escapeHtml(src)}</option>`))
      .join('');
    if (sourceSel.dataset.sig !== sources.join('|')) {
      sourceSel.innerHTML = opts;
      sourceSel.dataset.sig = sources.join('|');
      sourceSel.value = sources.includes(current) ? current : 'all';
    }
  }

  if (chipWrap) {
    chipWrap.innerHTML = state.newsSymbol
      ? `<button id="btn-clear-news-sym" class="badge gold" type="button" style="cursor:pointer;">
           <span>${state.newsSymbol}</span>
           ${icon('x', 12)}
         </button>`
      : '';
  }

  // Apply filters
  const q = state.newsSearch.trim().toLowerCase();
  const filtered = newsPool.filter((item) => {
    if (state.newsSymbol && !(item.symbols || []).includes(state.newsSymbol)) return false;
    if (state.newsSource !== 'all' && item.source !== state.newsSource) return false;
    if (state.newsFilter === 'high' && item.impact !== 'HIGH') return false;
    if (state.newsFilter === 'bullish' && Number(item.sentiment_score || 0) <= 0.1) return false;
    if (state.newsFilter === 'bearish' && Number(item.sentiment_score || 0) >= -0.1) return false;
    if (q) {
      const hay = [
        item.title,
        item.summary,
        item.source,
        ...(item.symbols || []),
        ...(item.matched_terms || []),
      ]
        .join(' ')
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (countEl) {
    countEl.textContent = `${filtered.length} ${filtered.length === 1 ? 'headline' : 'headlines'}`;
  }
  if (!feedEl) return;

  if (!filtered.length) {
    feedEl.innerHTML = '<div class="panel empty-state">No news items match the current filters.</div>';
    return;
  }

  feedEl.innerHTML = filtered
    .slice(0, 80)
    .map((n) => {
      const sc = Number(n.sentiment_score || 0);
      const scCls = sc > 0.08 ? 'pos' : sc < -0.08 ? 'neg' : 'secondary';
      const barColor = sc > 0.08 ? 'var(--pos)' : sc < -0.08 ? 'var(--neg)' : 'var(--accent-gold)';
      const barW = Math.min(100, Math.max(8, Math.abs(sc) * 100));
      const impactCls = n.impact === 'HIGH' ? 'badge gold' : n.impact === 'MEDIUM' ? 'badge' : 'badge';

      const symChips = (n.symbols || [])
        .map(
          (s) =>
            `<button class="ticker-chip" data-jump-symbol="${escapeHtml(s)}" type="button">${escapeHtml(s)}</button>`
        )
        .join('');

      const terms = (n.matched_terms || [])
        .slice(0, 6)
        .map((term) => `<span class="nlp-term">${escapeHtml(term)}</span>`)
        .join('');

      return `
        <article class="news-card">
          <div class="news-score-col">
            <span class="news-score-num ${scCls}">${sc > 0 ? '+' : ''}${sc.toFixed(2)}</span>
            <div class="news-score-bar">
              <div class="news-score-bar-fill" style="width:${barW.toFixed(0)}%;background-color:${barColor};"></div>
            </div>
            <span class="mono muted" style="font-size:10.5px;">Conf ${Math.round(Number(n.confidence || 0.5) * 100)}%</span>
          </div>
          <div class="news-content">
            <div class="news-meta-top">
              <span class="${impactCls}">${fmtImpact(n.impact)}</span>
              <span class="badge">${fmtNewsCategory(n.category)}</span>
              <span>${escapeHtml(n.source)}</span>
              <span>·</span>
              <span class="mono">${fmtRelativeTime(n.published_at)}</span>
            </div>
            <a class="news-headline" href="${escapeHtml(n.url || '#')}" target="_blank" rel="noopener noreferrer">
              <span>${escapeHtml(n.title)}</span>
              <span class="muted">${icon('arrowUpRight', 13)}</span>
            </a>
            ${n.summary ? `<p class="news-summary">${escapeHtml(n.summary)}</p>` : ''}
            <div class="news-tags-row">
              ${symChips}
              ${terms}
            </div>
          </div>
        </article>
      `;
    })
    .join('');
}

/* ==========================================================================
   Rendering: View 3 — Alpha Swarm
   ========================================================================== */

function syncConfigFormsFromState(cfg) {
  if (!cfg) return;
  if (cfg.strategy_weights) {
    for (const a of AGENTS_META) {
      if (Number.isFinite(Number(cfg.strategy_weights[a.key]))) {
        state.draftWeights[a.key] = Number(cfg.strategy_weights[a.key]);
      }
    }
  }
  const setVal = (id, v) => {
    const el = document.getElementById(id);
    if (el && v !== undefined && v !== null) el.value = v;
  };
  const setChk = (id, v) => {
    const el = document.getElementById(id);
    if (el) el.checked = Boolean(v);
  };

  setVal('cfg-entry-threshold', cfg.entry_threshold);
  setVal('cfg-exit-threshold', cfg.exit_threshold);
  setVal('cfg-risk-per-trade', cfg.risk_per_trade_pct);
  setVal('cfg-max-position', cfg.max_position_pct);
  setVal('cfg-max-gross', cfg.max_gross_exposure_pct);
  setVal('cfg-daily-dd', cfg.daily_drawdown_limit_pct);
  setVal('cfg-atr-sl', cfg.atr_stop_multiplier);
  setVal('cfg-atr-tp', cfg.atr_tp_multiplier);
  setVal('cfg-min-ev', cfg.min_ev_edge_bps);
  setChk('cfg-allow-shorting', cfg.allow_shorting);
  setChk('cfg-trade-closed', cfg.trade_equities_when_closed);
  setChk('cfg-mtf-filter', cfg.mtf_filter_enabled);
  setChk('cfg-partial-tp', cfg.partial_tp_enabled);

  renderAgentMatrix(true);
}

function renderAgentMatrix(rebuildSliders = false) {
  const grid = document.getElementById('agent-matrix-grid');
  const totalEl = document.getElementById('weights-total-label');
  if (!grid) return;

  const totalWeight = AGENTS_META.reduce((acc, a) => acc + (state.draftWeights[a.key] || 0), 0);
  if (totalEl) {
    totalEl.textContent = `Total: ${Math.round(totalWeight * 100)}%`;
  }

  // Only rebuild slider DOM on initial hydrate / config reset so dragging never loses focus
  if (rebuildSliders || !grid.children.length) {
    grid.innerHTML = AGENTS_META.map((a) => {
      const st = state.agentStats[a.key] || {};
      const wPct = Math.round((state.draftWeights[a.key] ?? a.defaultWeight) * 100);
      return `
        <div class="agent-card" data-agent-card="${a.key}">
          <div class="agent-card-head">
            <span class="agent-card-title">${escapeHtml(st.display_name || a.name)}</span>
            <span class="agent-weight-badge" id="weight-val-${a.key}">${wPct}%</span>
          </div>
          <div class="agent-stats-3">
            <div class="agent-stat-box">
              <span>Avg conviction</span>
              <span id="stat-conv-${a.key}">${(Number(st.avg_abs_score || 0) * 100).toFixed(1)}</span>
            </div>
            <div class="agent-stat-box">
              <span>Trades led</span>
              <span id="stat-led-${a.key}">${st.trades_led ?? 0}</span>
            </div>
            <div class="agent-stat-box">
              <span>Win rate</span>
              <span id="stat-wr-${a.key}">${Number(st.win_rate_pct || 0).toFixed(1)}%</span>
            </div>
          </div>
          <input
            type="range"
            class="range-slider"
            data-weight-slider="${a.key}"
            min="0"
            max="50"
            step="1"
            value="${wPct}"
            aria-label="${escapeHtml(a.name)} weight percentage"
          />
        </div>
      `;
    }).join('');
  } else {
    // Update live stats in place without disturbing active range slider input
    for (const a of AGENTS_META) {
      const st = state.agentStats[a.key] || {};
      const cEl = document.getElementById(`stat-conv-${a.key}`);
      const lEl = document.getElementById(`stat-led-${a.key}`);
      const wEl = document.getElementById(`stat-wr-${a.key}`);
      if (cEl) cEl.textContent = (Number(st.avg_abs_score || 0) * 100).toFixed(1);
      if (lEl) lEl.textContent = String(st.trades_led ?? 0);
      if (wEl) wEl.textContent = `${Number(st.win_rate_pct || 0).toFixed(1)}%`;
    }
  }
}

function renderAlphaSwarm() {
  const engEl = document.getElementById('swarm-engine-state');
  const regEl = document.getElementById('swarm-regime-summary');
  const posEl = document.getElementById('swarm-open-pos');
  const expEl = document.getElementById('swarm-gross-exp');

  const isHalted = Boolean(state.risk?.kill_switch_active);
  const isAuto = Boolean(state.config?.autonomous_enabled);
  if (engEl) {
    engEl.textContent = isHalted ? 'Kill switch active' : isAuto ? 'Active' : 'Paused';
    engEl.className = isHalted ? 'neg' : isAuto ? 'pos' : 'warn';
  }

  if (regEl) {
    const counts = { TRENDING_UP: 0, TRENDING_DOWN: 0, MEAN_REVERTING: 0, HIGH_VOLATILITY: 0 };
    Object.values(state.signals).forEach((s) => {
      if (s?.regime && counts[s.regime] !== undefined) counts[s.regime]++;
    });
    const trend = counts.TRENDING_UP + counts.TRENDING_DOWN;
    regEl.textContent = `${trend} trend · ${counts.MEAN_REVERTING} mean-rev · ${counts.HIGH_VOLATILITY} vol`;
  }
  if (posEl) posEl.textContent = String(state.positions.length);
  if (expEl) expEl.textContent = `${Number(state.risk?.gross_exposure_pct || 0).toFixed(1)}%`;

  renderAgentMatrix(false);

  // Decision Audit Log
  const tbody = document.getElementById('decision-log-tbody');
  const countEl = document.getElementById('decision-log-count');
  const logs = state.decisionLog || [];
  if (countEl) countEl.textContent = `${logs.length} evaluations`;

  if (tbody) {
    if (!logs.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-state">Awaiting ensemble evaluation stream.</td></tr>';
    } else {
      tbody.innerHTML = logs
        .slice(0, 60)
        .map((d) => {
          const sc = Number(d.composite_score || 0);
          return `
            <tr>
              <td class="mono muted">${fmtClock(d.timestamp)}</td>
              <td class="mono"><strong>${escapeHtml(d.symbol)}</strong></td>
              <td><span class="${regimeBadgeClass(d.regime)}">${fmtRegime(d.regime)}</span></td>
              <td class="right mono ${sc >= 15 ? 'pos' : sc <= -15 ? 'neg' : 'secondary'}">${sc > 0 ? '+' : ''}${sc.toFixed(1)}</td>
              <td><span class="${signalBadgeClass(d.action)}">${fmtSignalAction(d.action)}</span></td>
              <td><span class="badge ${d.executed ? 'gold' : ''}">${d.executed ? 'Executed' : 'Evaluated'}</span></td>
              <td class="rationale-cell">${escapeHtml(d.reason || '--')}</td>
            </tr>
          `;
        })
        .join('');
    }
  }
}

/* ==========================================================================
   Rendering: View 4 — Backtest Lab
   ========================================================================== */

function renderBacktestResult(res) {
  state.backtestResult = res;
  if (!res) return;

  const setKpi = (id, text, cls = '') => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.className = `kpi-val ${cls}`.trim();
  };

  setKpi('bt-kpi-return', fmtPct(res.total_return_pct), signClass(res.total_return_pct));
  setKpi('bt-kpi-bh', fmtPct(res.buy_and_hold_pct), signClass(res.buy_and_hold_pct));
  setKpi('bt-kpi-alpha', fmtPct(res.alpha_pct), signClass(res.alpha_pct));
  setKpi('bt-kpi-sharpe', Number(res.sharpe_ratio || 0).toFixed(2));
  setKpi('bt-kpi-sortino', Number(res.sortino_ratio || 0).toFixed(2));
  setKpi('bt-kpi-maxdd', `-${Math.abs(Number(res.max_drawdown_pct || 0)).toFixed(2)}%`, 'neg');
  setKpi('bt-kpi-winrate', `${Number(res.win_rate_pct || 0).toFixed(1)}%`);
  setKpi('bt-kpi-pf', Number(res.profit_factor || 0).toFixed(2));

  const metaEl = document.getElementById('bt-meta-strip');
  if (metaEl) {
    metaEl.textContent = `${res.symbol} (${res.timeframe}) · ${res.bars_tested} bars · ${res.total_trades} trades · Fees ${fmtUsd(res.total_fees_usd)}`;
  }

  if (backtestChart) {
    backtestChart.setData(res.equity_curve || [], res.initial_capital || 5000, ccySymbol());
  }

  // Regime Breakdown Table
  const regTbody = document.getElementById('bt-regime-tbody');
  if (regTbody) {
    const entries = Object.entries(res.regime_breakdown || {});
    if (!entries.length) {
      regTbody.innerHTML = '<tr><td colspan="4" class="empty-state">No regime trade attribution recorded.</td></tr>';
    } else {
      regTbody.innerHTML = entries
        .map(([regime, stats]) => {
          const trades = stats?.trades ?? stats?.count ?? 0;
          const wr = Number(stats?.win_rate_pct ?? stats?.win_rate ?? 0);
          const pnl = Number(stats?.total_pnl ?? stats?.pnl ?? stats?.net_pnl ?? 0);
          return `
            <tr>
              <td><span class="${regimeBadgeClass(regime)}">${fmtRegime(regime)}</span></td>
              <td class="right mono">${trades}</td>
              <td class="right mono">${wr.toFixed(1)}%</td>
              <td class="right mono ${signClass(pnl)}">${fmtUsd(pnl, true)}</td>
            </tr>
          `;
        })
        .join('');
    }
  }

  // Backtest Trades Table
  const trTbody = document.getElementById('bt-trades-tbody');
  const trCount = document.getElementById('bt-trades-count');
  const trades = Array.isArray(res.trades) ? res.trades : [];
  if (trCount) trCount.textContent = `${trades.length} trades`;

  if (trTbody) {
    if (!trades.length) {
      trTbody.innerHTML = '<tr><td colspan="8" class="empty-state">Zero simulated trades triggered under these thresholds.</td></tr>';
    } else {
      const sym = res.symbol || 'BTC-USD';
      trTbody.innerHTML = trades
        .map((t) => {
          const ts = t.exit_time ?? t.timestamp ?? t.entry_time ?? 0;
          const side = String(t.side || 'LONG').toUpperCase();
          const pnl = Number(t.realized_pnl ?? t.pnl ?? t.net_pnl ?? 0);
          const fee = Number(t.fee_usd ?? t.fee ?? 0);
          const entry = Number(t.entry_price ?? 0);
          const exit = Number(t.exit_price ?? t.fill_price ?? 0);
          return `
            <tr>
              <td class="mono muted">${fmtClock(ts, true)}</td>
              <td><span class="badge ${side === 'LONG' ? 'pos' : 'neg'}">${side === 'LONG' ? 'Long' : 'Short'}</span></td>
              <td>${escapeHtml(fmtTradeAction(t.action || t.exit_reason || 'CLOSE'))}</td>
              <td class="right mono">${entry ? fmtPrice(sym, entry) : '--'}</td>
              <td class="right mono">${exit ? fmtPrice(sym, exit) : '--'}</td>
              <td class="right mono muted">${fmtUsd(fee)}</td>
              <td class="right mono ${signClass(pnl)}">${fmtUsd(pnl, true)}</td>
              <td class="rationale-cell">${escapeHtml(t.rationale || t.reason || t.exit_reason || '--')}</td>
            </tr>
          `;
        })
        .join('');
    }
  }
}

/* ==========================================================================
   Rendering: View 5 — Ledger
   ========================================================================== */

function getFilteredSortedTrades() {
  const pool = state.allTrades.length ? state.allTrades : state.recentTrades;
  const q = state.ledgerSearch.trim().toLowerCase();

  const filtered = pool.filter((t) => {
    if (state.ledgerSymbol !== 'all' && t.symbol !== state.ledgerSymbol) return false;
    if (state.ledgerAction !== 'all' && t.action !== state.ledgerAction) return false;
    if (q) {
      const hay = `${t.symbol} ${t.side} ${t.action} ${t.rationale || ''}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const key = state.ledgerSortKey;
  const dir = state.ledgerSortDir === 'asc' ? 1 : -1;

  return filtered.sort((a, b) => {
    const va = a[key];
    const vb = b[key];
    if (typeof va === 'number' || typeof vb === 'number') {
      return ((Number(va) || 0) - (Number(vb) || 0)) * dir;
    }
    return String(va || '').localeCompare(String(vb || '')) * dir;
  });
}

function renderLedger() {
  const m = state.metrics;
  if (m) {
    const set = (id, text, cls = '') => {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = text;
      el.className = `kpi-val ${cls}`.trim();
    };
    set('led-realized', fmtUsd(m.realized_pnl, true), signClass(m.realized_pnl));
    set('led-fees', fmtUsd(m.total_fees_usd));
    set('led-closed', String(m.closed_trades ?? 0));
    set('led-winrate', `${Number(m.win_rate_pct || 0).toFixed(1)}%`);
    set('led-avgwin', fmtUsd(m.avg_win_usd, true), Number(m.avg_win_usd) > 0 ? 'pos' : '');
    set('led-avgloss', fmtUsd(m.avg_loss_usd, true), Number(m.avg_loss_usd) < 0 ? 'neg' : '');
    set('led-expectancy', fmtUsd(m.expectancy_usd, true), signClass(m.expectancy_usd));
    set('led-pf', Number(m.profit_factor || 0).toFixed(2));
  }

  const rows = getFilteredSortedTrades();
  const countEl = document.getElementById('ledger-row-count');
  const tbody = document.getElementById('ledger-tbody');
  if (countEl) countEl.textContent = `${rows.length} executions`;
  if (!tbody) return;

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="12" class="empty-state">No executions match the active filters.</td></tr>';
    return;
  }

  tbody.innerHTML = rows
    .map((t) => {
      const isOpen = t.action === 'OPEN';
      const pnlText = isOpen ? '--' : `${fmtUsd(t.realized_pnl, true)} (${fmtPct(t.realized_pnl_pct)})`;
      const pnlCls = isOpen ? 'muted' : signClass(t.realized_pnl);
      return `
        <tr>
          <td class="mono muted">${fmtClock(t.timestamp, true)}</td>
          <td class="mono"><strong>${escapeHtml(t.symbol)}</strong></td>
          <td><span class="badge ${t.side === 'LONG' ? 'pos' : 'neg'}">${t.side === 'LONG' ? 'Long' : 'Short'}</span></td>
          <td><span class="badge">${fmtTradeAction(t.action)}</span></td>
          <td class="right mono">${fmtQty(t.symbol, t.quantity)}</td>
          <td class="right mono">${fmtPrice(t.symbol, t.entry_price)}</td>
          <td class="right mono">${fmtPrice(t.symbol, t.fill_price)}</td>
          <td class="right mono muted">${Number(t.slippage_bps || 0).toFixed(2)} bps</td>
          <td class="right mono muted">${fmtUsd(t.fee_usd)}</td>
          <td class="right mono ${pnlCls}">${pnlText}</td>
          <td class="right mono muted">${t.hold_seconds > 0 ? fmtDuration(t.hold_seconds) : '--'}</td>
          <td class="rationale-cell">${escapeHtml(t.rationale || '--')}</td>
        </tr>
      `;
    })
    .join('');
}

function exportLedgerCsv() {
  const rows = getFilteredSortedTrades();
  if (!rows.length) {
    showToast('No trades available to export.', 'info');
    return;
  }
  const headers = [
    'id',
    'timestamp_iso',
    'symbol',
    'side',
    'action',
    'quantity',
    'entry_price',
    'fill_price',
    'slippage_bps',
    'fee_usd',
    'realized_pnl',
    'realized_pnl_pct',
    'hold_seconds',
    'rationale',
  ];
  const esc = (v) => `"${String(v ?? '').replaceAll('"', '""')}"`;
  const lines = [headers.join(',')];
  for (const t of rows) {
    const iso = new Date((t.timestamp > 1e12 ? t.timestamp : t.timestamp * 1000)).toISOString();
    lines.push(
      [
        t.id,
        iso,
        t.symbol,
        t.side,
        t.action,
        t.quantity,
        t.entry_price,
        t.fill_price,
        t.slippage_bps,
        t.fee_usd,
        t.realized_pnl,
        t.realized_pnl_pct,
        t.hold_seconds,
        t.rationale,
      ]
        .map(esc)
        .join(',')
    );
  }
  const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `meridian-ledger-${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
  showToast(`Exported ${rows.length} executions to CSV.`, 'success');
}

/* ==========================================================================
   Master Render Coordinator
   ========================================================================== */

function renderAll() {
  renderTopRail();
  renderWatchlist();

  if (state.activeView === 'desk') {
    renderLiveDeskHeader();
    renderConsensusCard();
    renderOrderbook();
    renderCompactFeed();
    renderDockPositions();
    renderDockEquity();
    updateOrderTicketPreview();
    updateCandlestickChart();
  } else if (state.activeView === 'experiment') {
    renderExperiment();
  } else if (state.activeView === 'news') {
    renderNewsWire();
  } else if (state.activeView === 'swarm') {
    renderAlphaSwarm();
  } else if (state.activeView === 'ledger') {
    renderLedger();
  }
}

/* ==========================================================================
   Navigation & View Switching
   ========================================================================== */

function switchView(viewId) {
  state.activeView = viewId;
  document.querySelectorAll('.nav-tab').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === viewId);
  });
  document.querySelectorAll('.view-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `view-${viewId}`);
  });

  if (viewId === 'experiment') fetchAuditLog();
  if (viewId === 'news') fetchFullNews();
  if (viewId === 'ledger') fetchFullTrades();

  renderAll();

  // Trigger canvas resize on newly visible views
  requestAnimationFrame(() => {
    if (viewId === 'desk') {
      candleChart?.resize();
      if (state.activeDock === 'equity') equityChart?.resize();
    } else if (viewId === 'backtest') {
      backtestChart?.resize();
    }
  });
}

function selectSymbol(symbol, jumpToDesk = false) {
  if (!SYMBOL_MAP[symbol]) return;
  state.selectedSymbol = symbol;
  state.orderbook = state.orderbooks?.[symbol] || null;
  const ticketSel = document.getElementById('ticket-symbol');
  if (ticketSel) ticketSel.value = symbol;

  if (jumpToDesk && state.activeView !== 'desk') {
    switchView('desk');
  } else {
    renderAll();
  }
  fetchSelectedMarketData();
}

/* ==========================================================================
   Event Wiring
   ========================================================================== */

function wireEvents() {
  // Primary navigation tabs
  document.querySelectorAll('.nav-tab').forEach((btn) => {
    btn.addEventListener('click', () => switchView(btn.dataset.view));
  });

  // Watchlist filter pills
  document.querySelectorAll('[data-asset-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.assetFilter = btn.dataset.assetFilter;
      document.querySelectorAll('[data-asset-filter]').forEach((b) =>
        b.classList.toggle('active', b === btn)
      );
      renderWatchlist();
    });
  });

  // Watchlist symbol clicks (event delegation)
  document.getElementById('watchlist-items')?.addEventListener('click', (e) => {
    const row = e.target.closest('[data-symbol]');
    if (!row) return;
    selectSymbol(row.dataset.symbol, false);
  });

  // Timeframe selector
  document.querySelectorAll('.tf-btn[data-tf]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.timeframe = btn.dataset.tf;
      document.querySelectorAll('.tf-btn[data-tf]').forEach((b) =>
        b.classList.toggle('active', b === btn)
      );
      fetchSelectedMarketData();
    });
  });

  // Chart overlay toggles
  document.querySelectorAll('.overlay-btn[data-overlay]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.overlay;
      state.overlays[key] = !state.overlays[key];
      btn.classList.toggle('active', state.overlays[key]);
      candleChart?.setOverlays(state.overlays);
    });
  });

  // Bottom dock tabs
  document.querySelectorAll('.dock-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.activeDock = btn.dataset.dock;
      document.querySelectorAll('.dock-tab').forEach((b) => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.dock-pane').forEach((p) =>
        p.classList.toggle('active', p.id === `dock-pane-${state.activeDock}`)
      );
      if (state.activeDock === 'equity') {
        requestAnimationFrame(() => equityChart?.resize());
      }
      if (state.activeDock === 'ticket') {
        updateOrderTicketPreview();
      }
    });
  });

  // Compact feed toggle (Wire vs Fills)
  document.querySelectorAll('[data-compact-feed]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.compactFeedTab = btn.dataset.compactFeed;
      document.querySelectorAll('[data-compact-feed]').forEach((b) =>
        b.classList.toggle('active', b === btn)
      );
      renderCompactFeed();
    });
  });

  // Autonomous engine toggle
  document.getElementById('btn-auto-toggle')?.addEventListener('click', async () => {
    const next = !Boolean(state.config?.autonomous_enabled);
    try {
      const res = await apiPost('/api/bot/toggle', { autonomous_enabled: next });
      if (res.config) state.config = res.config;
      renderTopRail();
      if (state.activeView === 'swarm') renderAlphaSwarm();
      showToast(next ? 'Autonomous trading engine activated.' : 'Autonomous trading engine paused.', 'info');
    } catch (err) {
      showToast(`Failed to toggle autonomous engine: ${err.message}`, 'error');
    }
  });

  // Kill switch (2-step inline confirmation)
  document.getElementById('btn-kill-switch')?.addEventListener('click', async () => {
    const isHalted = Boolean(state.risk?.kill_switch_active);
    if (isHalted) {
      try {
        const res = await apiPost('/api/bot/kill', { activate: false });
        if (res.risk) state.risk = res.risk;
        renderTopRail();
        showToast('Kill switch cleared. Trading controls unlocked.', 'success');
      } catch (err) {
        showToast(`Failed to reset kill switch: ${err.message}`, 'error');
      }
      return;
    }

    if (!state.killConfirming) {
      state.killConfirming = true;
      renderTopRail();
      clearTimeout(state.killConfirmTimer);
      state.killConfirmTimer = setTimeout(() => {
        state.killConfirming = false;
        renderTopRail();
      }, 5000);
      return;
    }

    clearTimeout(state.killConfirmTimer);
    state.killConfirming = false;
    try {
      const res = await apiPost('/api/bot/kill', { activate: true });
      if (res.risk) state.risk = res.risk;
      const closedCount = res.closed_trades?.length ?? 0;
      renderTopRail();
      showToast(`Kill switch engaged. Flattened ${closedCount} open positions.`, 'error');
    } catch (err) {
      showToast(`Kill switch error: ${err.message}`, 'error');
    }
  });

  // Close position + Jump to symbol (delegated across workspace)
  document.addEventListener('click', async (e) => {
    const closeBtn = e.target.closest('[data-close-position]');
    if (closeBtn) {
      const sym = closeBtn.dataset.closePosition;
      closeBtn.disabled = true;
      try {
        const res = await apiPost(`/api/positions/${encodeURIComponent(sym)}/close`, {});
        if (res.ok) {
          showToast(`Closed ${sym} position.`, 'success');
          fetchInitialState();
        }
      } catch (err) {
        showToast(`Close failed for ${sym}: ${err.message}`, 'error');
      } finally {
        closeBtn.disabled = false;
      }
      return;
    }

    const jumpBtn = e.target.closest('[data-jump-symbol]');
    if (jumpBtn) {
      selectSymbol(jumpBtn.dataset.jumpSymbol, true);
      return;
    }

    const heatBtn = e.target.closest('[data-heat-symbol]');
    if (heatBtn) {
      const sym = heatBtn.dataset.heatSymbol;
      state.newsSymbol = state.newsSymbol === sym ? null : sym;
      renderNewsWire();
      return;
    }

    if (e.target.closest('#btn-clear-news-sym')) {
      state.newsSymbol = null;
      renderNewsWire();
    }
  });

  // Manual Order Ticket
  document.querySelectorAll('.side-btn[data-side]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.ticketSide = btn.dataset.side;
      document.getElementById('ticket-side-buy')?.classList.toggle('active-buy', state.ticketSide === 'BUY');
      document.getElementById('ticket-side-sell')?.classList.toggle('active-sell', state.ticketSide === 'SELL');
      updateOrderTicketPreview();
    });
  });

  document.querySelectorAll('.size-chip[data-size]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const input = document.getElementById('ticket-notional');
      if (input) {
        input.value = btn.dataset.size;
        updateOrderTicketPreview();
      }
    });
  });

  ['ticket-symbol', 'ticket-notional', 'ticket-sl-pct', 'ticket-tp-pct'].forEach((id) => {
    document.getElementById(id)?.addEventListener('input', updateOrderTicketPreview);
    document.getElementById(id)?.addEventListener('change', updateOrderTicketPreview);
  });

  document.getElementById('manual-order-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const sym = document.getElementById('ticket-symbol')?.value || state.selectedSymbol;
    const notional = Number(document.getElementById('ticket-notional')?.value || 0);
    const slPct = Number(document.getElementById('ticket-sl-pct')?.value || 1.8);
    const tpPct = Number(document.getElementById('ticket-tp-pct')?.value || 3.6);
    const btn = document.getElementById('ticket-submit-btn');

    if (notional <= 0) {
      showToast(`Enter a positive notional ${ccyCode()} amount.`, 'error');
      return;
    }

    if (btn) btn.disabled = true;
    try {
      const res = await apiPost('/api/order', {
        symbol: sym,
        side: state.ticketSide,
        notional_usd: notional,
        stop_loss_pct: slPct,
        take_profit_pct: tpPct,
      });
      if (res.ok) {
        showToast(res.message || `Executed ${state.ticketSide} order for ${sym}.`, 'success');
        fetchInitialState();
      } else {
        showToast(res.message || 'Order rejected by risk engine.', 'error');
      }
    } catch (err) {
      showToast(`Order rejected: ${err.message}`, 'error');
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // News Wire Filters
  document.getElementById('news-search-input')?.addEventListener('input', (e) => {
    state.newsSearch = e.target.value;
    renderNewsWire();
  });
  document.getElementById('news-source-select')?.addEventListener('change', (e) => {
    state.newsSource = e.target.value;
    renderNewsWire();
  });
  document.querySelectorAll('[data-news-filter]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.newsFilter = btn.dataset.newsFilter;
      document.querySelectorAll('[data-news-filter]').forEach((b) =>
        b.classList.toggle('active', b === btn)
      );
      renderNewsWire();
    });
  });
  document.getElementById('btn-news-refresh')?.addEventListener('click', async () => {
    await fetchFullNews();
    showToast('News wire refreshed.', 'info');
  });

  // Experiment Command Center Actions
  document.getElementById('btn-exp-report-md')?.addEventListener('click', () => {
    downloadExperimentReport('markdown');
  });
  document.getElementById('btn-exp-report-json')?.addEventListener('click', () => {
    downloadExperimentReport('json');
  });
  document.getElementById('btn-exp-verify-chain')?.addEventListener('click', verifyAuditChain);

  // New €5,000 Trial (2-click inline confirmation)
  document.getElementById('btn-exp-new-trial')?.addEventListener('click', async () => {
    const btn = document.getElementById('btn-exp-new-trial');
    const lbl = document.getElementById('btn-exp-new-trial-label');
    if (!state.newTrialConfirming) {
      state.newTrialConfirming = true;
      btn?.classList.add('confirming');
      if (lbl) lbl.textContent = 'Confirm €5,000 trial';
      clearTimeout(state.newTrialConfirmTimer);
      state.newTrialConfirmTimer = setTimeout(() => {
        state.newTrialConfirming = false;
        btn?.classList.remove('confirming');
        if (lbl) lbl.textContent = 'New €5,000 trial';
      }, 5000);
      return;
    }

    clearTimeout(state.newTrialConfirmTimer);
    state.newTrialConfirming = false;
    btn?.classList.remove('confirming');
    if (lbl) lbl.textContent = 'New €5,000 trial';
    if (btn) btn.disabled = true;

    try {
      await apiPost('/api/experiment/start', { initial_capital: 5000, target_days: 14 });
      state.allTrades = [];
      state.auditLog = [];
      await fetchInitialState();
      await fetchAuditLog();
      showToast('Started new 14-day €5,000.00 scientific trial.', 'success');
    } catch (err) {
      showToast(`Failed to start new trial: ${err.message}`, 'error');
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // Alpha Swarm Weight Sliders (delegated)
  document.getElementById('agent-matrix-grid')?.addEventListener('input', (e) => {
    const slider = e.target.closest('[data-weight-slider]');
    if (!slider) return;
    const key = slider.dataset.weightSlider;
    const valPct = Number(slider.value);
    state.draftWeights[key] = valPct / 100;
    const badge = document.getElementById(`weight-val-${key}`);
    if (badge) badge.textContent = `${valPct}%`;
    const totalWeight = AGENTS_META.reduce((acc, a) => acc + (state.draftWeights[a.key] || 0), 0);
    const totalEl = document.getElementById('weights-total-label');
    if (totalEl) totalEl.textContent = `Total: ${Math.round(totalWeight * 100)}%`;
  });

  document.getElementById('btn-apply-weights')?.addEventListener('click', async () => {
    const sum = AGENTS_META.reduce((acc, a) => acc + (state.draftWeights[a.key] || 0), 0);
    if (sum <= 0) {
      showToast('Total strategy weight must exceed zero.', 'error');
      return;
    }
    const normalized = {};
    for (const a of AGENTS_META) {
      normalized[a.key] = Number(((state.draftWeights[a.key] || 0) / sum).toFixed(4));
    }
    try {
      const res = await apiPost('/api/bot/config', { strategy_weights: normalized });
      if (res.config) {
        state.config = res.config;
        syncConfigFormsFromState(res.config);
      }
      showToast('Strategy weights normalized and applied.', 'success');
    } catch (err) {
      showToast(`Failed to apply weights: ${err.message}`, 'error');
    }
  });

  // Risk & Execution Parameters Form
  document.getElementById('risk-config-form')?.addEventListener('submit', async (e) => {
    e.preventDefault();
    const payload = {
      entry_threshold: Number(document.getElementById('cfg-entry-threshold')?.value),
      exit_threshold: Number(document.getElementById('cfg-exit-threshold')?.value),
      risk_per_trade_pct: Number(document.getElementById('cfg-risk-per-trade')?.value),
      max_position_pct: Number(document.getElementById('cfg-max-position')?.value),
      max_gross_exposure_pct: Number(document.getElementById('cfg-max-gross')?.value),
      daily_drawdown_limit_pct: Number(document.getElementById('cfg-daily-dd')?.value),
      atr_stop_multiplier: Number(document.getElementById('cfg-atr-sl')?.value),
      atr_tp_multiplier: Number(document.getElementById('cfg-atr-tp')?.value),
      min_ev_edge_bps: Number(document.getElementById('cfg-min-ev')?.value),
      allow_shorting: Boolean(document.getElementById('cfg-allow-shorting')?.checked),
      trade_equities_when_closed: Boolean(document.getElementById('cfg-trade-closed')?.checked),
      mtf_filter_enabled: Boolean(document.getElementById('cfg-mtf-filter')?.checked),
      partial_tp_enabled: Boolean(document.getElementById('cfg-partial-tp')?.checked),
    };
    try {
      const res = await apiPost('/api/bot/config', payload);
      if (res.config) {
        state.config = res.config;
        syncConfigFormsFromState(res.config);
      }
      showToast('Risk and execution parameters saved.', 'success');
    } catch (err) {
      showToast(`Failed to save parameters: ${err.message}`, 'error');
    }
  });

  // Paper Account Reset (2-step inline confirm)
  document.getElementById('btn-reset-account')?.addEventListener('click', async () => {
    const btn = document.getElementById('btn-reset-account');
    if (!state.resetConfirming) {
      state.resetConfirming = true;
      if (btn) btn.innerHTML = `${icon('alertTriangle', 15)}<span>Confirm account reset</span>`;
      clearTimeout(state.resetConfirmTimer);
      state.resetConfirmTimer = setTimeout(() => {
        state.resetConfirming = false;
        if (btn) btn.innerHTML = `${icon('refresh', 15)}<span>Reset paper account</span>`;
      }, 5000);
      return;
    }

    clearTimeout(state.resetConfirmTimer);
    state.resetConfirming = false;
    if (btn) btn.innerHTML = `${icon('refresh', 15)}<span>Reset paper account</span>`;

    const capital = Math.max(500, Number(document.getElementById('reset-capital-input')?.value) || 5000);
    try {
      await apiPost('/api/bot/reset', { initial_capital: capital });
      state.allTrades = [];
      await fetchInitialState();
      showToast(`Paper account reset to ${fmtCcy(capital)}.`, 'success');
    } catch (err) {
      showToast(`Account reset failed: ${err.message}`, 'error');
    }
  });

  // Backtest Lab Runner
  async function runBacktest() {
    const btn = document.getElementById('btn-run-backtest');
    if (state.backtestLoading) return;
    state.backtestLoading = true;
    if (btn) {
      btn.disabled = true;
      btn.innerHTML = `${icon('refresh', 15)}<span>Running simulation...</span>`;
    }

    const rawFee = document.getElementById('bt-fee')?.value;
    const parsedFee =
      rawFee !== undefined && rawFee !== '' && Number.isFinite(Number(rawFee))
        ? Number(rawFee)
        : 6.0;
    const req = {
      symbol: document.getElementById('bt-symbol')?.value || 'BTC-USD',
      timeframe: document.getElementById('bt-timeframe')?.value || '15m',
      initial_capital: Number(document.getElementById('bt-capital')?.value) || 5000,
      entry_threshold: Number(document.getElementById('bt-threshold')?.value) || 32,
      risk_per_trade_pct: Number(document.getElementById('bt-risk')?.value) || 1.0,
      fee_bps: parsedFee,
      allow_shorting: Boolean(document.getElementById('bt-shorting')?.checked),
    };

    try {
      const result = await apiPost('/api/backtest', req);
      if (!result || result.ok === false || !Array.isArray(result.equity_curve)) {
        throw new Error(result?.detail || result?.message || 'Invalid backtest response.');
      }
      renderBacktestResult(result);
      showToast(`Backtest complete on ${result.bars_tested} bars for ${result.symbol}.`, 'success');
    } catch (err) {
      showToast(`Backtest failed: ${err?.message || 'Unable to reach backtest engine.'}`, 'error');
    } finally {
      state.backtestLoading = false;
      if (btn) {
        btn.disabled = false;
        btn.innerHTML = `${icon('play', 15)}<span>Run backtest</span>`;
      }
    }
  }

  document.getElementById('backtest-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    runBacktest();
  });

  // Ledger Filters, Sorting, CSV Export
  document.getElementById('ledger-symbol-filter')?.addEventListener('change', (e) => {
    state.ledgerSymbol = e.target.value;
    renderLedger();
  });
  document.getElementById('ledger-action-filter')?.addEventListener('change', (e) => {
    state.ledgerAction = e.target.value;
    renderLedger();
  });
  document.getElementById('ledger-search-input')?.addEventListener('input', (e) => {
    state.ledgerSearch = e.target.value;
    renderLedger();
  });
  document.getElementById('btn-export-csv')?.addEventListener('click', exportLedgerCsv);

  document.querySelectorAll('#view-ledger th.sortable').forEach((th) => {
    th.addEventListener('click', () => {
      const key = th.dataset.sort;
      if (state.ledgerSortKey === key) {
        state.ledgerSortDir = state.ledgerSortDir === 'asc' ? 'desc' : 'asc';
      } else {
        state.ledgerSortKey = key;
        state.ledgerSortDir = 'desc';
      }
      renderLedger();
    });
  });
}

/* ==========================================================================
   Bootstrap
   ========================================================================== */

function init() {
  hydrateStaticIcons();
  populateSymbolSelects();

  // Initialize Retina Canvas charts
  const candleCanvas = document.getElementById('candlestick-canvas');
  if (candleCanvas) {
    candleChart = new CandlestickChart(candleCanvas, {
      onHover: renderChartHud,
    });
  }

  const eqCanvas = document.getElementById('equity-curve-canvas');
  if (eqCanvas) {
    equityChart = new EquityCurveChart(eqCanvas, { compact: false });
  }

  const sparkCanvas = document.getElementById('sidebar-sparkline-canvas');
  if (sparkCanvas) {
    sidebarSparkline = new EquityCurveChart(sparkCanvas, { compact: true });
  }

  const btCanvas = document.getElementById('backtest-canvas');
  if (btCanvas) {
    backtestChart = new BacktestChart(btCanvas);
  }

  wireEvents();
  renderAll();
  renderAgentMatrix(true);

  // Hydrate live state + open WebSocket stream + 8s candle poll
  fetchInitialState();
  fetchSelectedMarketData();
  connectWebSocket();

  marketPollTimer = setInterval(() => {
    if (state.activeView === 'desk') {
      fetchSelectedMarketData();
    } else if (state.activeView === 'experiment' && !state.auditLoading) {
      fetchAuditLog();
    }
  }, 8000);
}

window.addEventListener('DOMContentLoaded', init);
window.addEventListener('beforeunload', () => {
  if (marketPollTimer) clearInterval(marketPollTimer);
  try {
    state.ws?.close();
  } catch {
    // ignore
  }
});
