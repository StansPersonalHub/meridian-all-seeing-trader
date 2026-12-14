/**
 * Meridian Quantitative Trading Desk — Main Terminal Controller
 * Pure ES6 modular frontend communicating via REST + WebSocket (/ws/stream).
 */

import { icon } from './icons.js';
import { CandlestickChart, EquityCurveChart, BacktestChart } from './charts.js';
import { OculusGraphCanvas } from './mind_graph.js';

/* ==========================================================================
   Universe & Domain Metadata (Mirrors backend/config.py)
   ========================================================================== */

const UNIVERSE = [
  // Primary US & European Institutional Equities & ETFs
  { symbol: 'NVDA', name: 'NVIDIA', asset_class: 'equity', sector: 'Semiconductors & AI', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'AAPL', name: 'Apple', asset_class: 'equity', sector: 'Consumer Tech', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'MSFT', name: 'Microsoft', asset_class: 'equity', sector: 'Cloud & Enterprise AI', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'AMZN', name: 'Amazon', asset_class: 'equity', sector: 'Cloud & E-Commerce', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'META', name: 'Meta Platforms', asset_class: 'equity', sector: 'Digital Ads & AI', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'TSLA', name: 'Tesla', asset_class: 'equity', sector: 'EV & Autonomy', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'AMD', name: 'AMD', asset_class: 'equity', sector: 'Semiconductors', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'ASML', name: 'ASML Holding', asset_class: 'equity', sector: 'European Lithography', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'SPY', name: 'S&P 500 ETF', asset_class: 'equity', sector: 'US Broad Market', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'QQQ', name: 'Nasdaq-100 ETF', asset_class: 'equity', sector: 'US Tech Index', price_decimals: 2, qty_decimals: 3 },
  // Secondary 24/7 Crypto Companion Markets
  { symbol: 'BTC-USD', name: 'Bitcoin', asset_class: 'crypto', sector: 'Digital Store of Value', price_decimals: 2, qty_decimals: 5 },
  { symbol: 'ETH-USD', name: 'Ethereum', asset_class: 'crypto', sector: 'Smart Contracts', price_decimals: 2, qty_decimals: 4 },
  { symbol: 'SOL-USD', name: 'Solana', asset_class: 'crypto', sector: 'High-Throughput L1', price_decimals: 2, qty_decimals: 3 },
  { symbol: 'LINK-USD', name: 'Chainlink', asset_class: 'crypto', sector: 'DeFi Infrastructure', price_decimals: 3, qty_decimals: 2 },
];

const EQUITY_UNIVERSE = UNIVERSE.filter((s) => s.asset_class === 'equity');
const SYMBOL_MAP = Object.fromEntries(UNIVERSE.map((s) => [s.symbol, s]));

const AGENTS_META = [
  { key: 'mtf_macro', name: 'MTF & Macro Oculus', defaultWeight: 0.20 },
  { key: 'trend', name: 'Trend & Kalman Velocity', defaultWeight: 0.19 },
  { key: 'mean_reversion', name: 'Statistical Mean-Rev', defaultWeight: 0.13 },
  { key: 'microstructure', name: 'Orderbook Microstructure', defaultWeight: 0.13 },
  { key: 'news_sentiment', name: 'News & Catalyst NLP', defaultWeight: 0.13 },
  { key: 'vol_breakout', name: 'Volatility Breakout', defaultWeight: 0.08 },
  { key: 'cross_asset', name: 'Cross-Asset Lead-Lag', defaultWeight: 0.06 },
  { key: 'options_flow', name: 'Options Flow & IV Skew', defaultWeight: 0.08 },
];

/* ==========================================================================
   Application State
   ========================================================================== */

const state = {
  activeView: 'desk',
  activeDock: 'positions',
  selectedSymbol: 'NVDA',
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
  memoryGraph: null,
  experiment: null,
  diagnostics: null,
  notifications: null,
  optionsFlow: {},
  limitRouter: null,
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

  // Institutional Equity Deep Research & All-Seeing Eye Radar
  researchSymbol: 'NVDA',
  researchDossier: null,
  researchLoading: false,
  researchError: null,
  researchInitialized: false,
  researchRequestSeq: 0,
  researchScreener: [],
  researchScreenerLoading: false,
  dynamicSymbols: [],
  radar: null,
  radarThemeFilter: 'all',
  radarGemsOnly: true,
  radarLoading: false,
  thoughtStream: [],
  totalThoughtsCount: 0,
  thoughtStageFilter: 'all',
  graphTopology: { nodes: [], edges: [], total_nodes: 0, total_edges: 0 },
  wsFeedLive: false,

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
let mindGraph = null;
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

function fmtMarketSession(tick, spec) {
  if (spec?.asset_class === 'crypto') {
    return { label: '24/7', cls: 'badge pos' };
  }
  const raw = String(tick?.market_state || '').toUpperCase();
  if (raw === 'REGULAR') return { label: 'Regular', cls: 'badge pos' };
  if (raw === 'PRE' || raw === 'PREPRE' || raw === 'PREMARKET') {
    return { label: 'Pre-mkt', cls: 'badge gold' };
  }
  if (raw === 'POST' || raw === 'POSTPOST' || raw === 'AFTERHOURS') {
    return { label: 'After-hrs', cls: 'badge gold' };
  }
  if (raw === '24/7') return { label: '24/7', cls: 'badge pos' };
  if (raw === 'CLOSED') return { label: 'Closed', cls: 'badge' };
  if (tick?.market_open) return { label: 'Regular', cls: 'badge pos' };
  return { label: 'Closed', cls: 'badge' };
}

function fmtCompactUsd(v) {
  if (v === null || v === undefined || v === '') return '--';
  const num = Number(v);
  if (!Number.isFinite(num)) return '--';
  const sign = num < 0 ? '-' : '';
  const abs = Math.abs(num);
  if (abs >= 1e12) return `${sign}$${(abs / 1e12).toFixed(2)}T`;
  if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(1)}M`;
  if (abs >= 1e3) return `${sign}$${(abs / 1e3).toFixed(1)}K`;
  return `${sign}$${abs.toFixed(2)}`;
}

function fmtConvictionRating(rating) {
  if (!rating) return 'Neutral';
  const raw = String(rating).trim().toUpperCase().replaceAll(' ', '_');
  const map = {
    STRONG_BUY: 'Strong buy',
    ACCUMULATE: 'Accumulate',
    BUY: 'Accumulate',
    OUTPERFORM: 'Accumulate',
    NEUTRAL: 'Neutral',
    HOLD: 'Neutral',
    REDUCE: 'Reduce',
    UNDERPERFORM: 'Reduce',
    AVOID: 'Avoid',
    SELL: 'Avoid',
    STRONG_SELL: 'Avoid',
  };
  return map[raw] || String(rating);
}

function convictionRatingBadgeClass(rating) {
  const label = fmtConvictionRating(rating).toLowerCase();
  if (label === 'strong buy' || label === 'accumulate') return 'badge pos';
  if (label === 'neutral') return 'badge gold';
  if (label === 'reduce') return 'badge warn';
  if (label === 'avoid') return 'badge neg';
  return 'badge';
}

function pillarBarColor(score) {
  const n = Number(score);
  if (!Number.isFinite(n)) return 'var(--accent-gold)';
  if (n >= 65) return 'var(--pos)';
  if (n <= 38) return 'var(--neg)';
  return 'var(--accent-gold)';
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
  if (snap.memory_graph) state.memoryGraph = snap.memory_graph;
  if (snap.experiment || snap.experiment_status) state.experiment = snap.experiment || snap.experiment_status;
  if (snap.diagnostics && typeof snap.diagnostics === 'object') state.diagnostics = snap.diagnostics;
  if (snap.notifications && typeof snap.notifications === 'object') state.notifications = snap.notifications;
  if (snap.options_flow && typeof snap.options_flow === 'object') state.optionsFlow = snap.options_flow;
  if (snap.limit_router && typeof snap.limit_router === 'object') state.limitRouter = snap.limit_router;
  if (Array.isArray(snap.recent_audit_log) && snap.recent_audit_log.length) {
    state.auditLog = snap.recent_audit_log;
  }
  if (Array.isArray(snap.dynamic_symbols)) {
    state.dynamicSymbols = snap.dynamic_symbols;
    for (const ds of snap.dynamic_symbols) {
      if (ds && ds.symbol && !SYMBOL_MAP[ds.symbol]) {
        SYMBOL_MAP[ds.symbol] = {
          symbol: ds.symbol,
          name: ds.name || ds.symbol,
          asset_class: ds.asset_class || 'equity',
          sector: ds.sector || 'All-Seeing Radar',
          price_decimals: ds.price_decimals ?? 2,
          qty_decimals: ds.qty_decimals ?? 3,
          isDynamic: true,
        };
      }
    }
  }
  if (snap.radar && typeof snap.radar === 'object' && Object.keys(snap.radar).length) {
    state.radar = snap.radar;
  }
  if (Array.isArray(snap.thought_stream)) {
    state.thoughtStream = snap.thought_stream;
  }
  if (Number.isFinite(Number(snap.total_thoughts_count))) {
    state.totalThoughtsCount = Math.max(state.totalThoughtsCount, Number(snap.total_thoughts_count));
  } else if (Array.isArray(snap.thought_stream)) {
    state.totalThoughtsCount = Math.max(state.totalThoughtsCount, snap.thought_stream.length);
  }
  if (snap.graph_topology && Array.isArray(snap.graph_topology.nodes)) {
    state.graphTopology = snap.graph_topology;
  }
  if (typeof snap.ws_feed_live === 'boolean') {
    state.wsFeedLive = snap.ws_feed_live;
  }
  if (snap.ticks) state.ticks = snap.ticks;
  if (snap.signals) state.signals = snap.signals;
  if (snap.sentiments) state.sentiments = snap.sentiments;
  if (mindGraph && (snap.graph_topology || snap.radar || snap.signals)) {
    mindGraph.updateData(state.graphTopology, state.signals, state.dynamicSymbols, state.radar);
  }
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
        if (!msg) return;
        if (msg.type === 'tick_delta' && msg.symbol && msg.tick) {
          const prevPrice = state.ticks[msg.symbol]?.price;
          state.ticks[msg.symbol] = msg.tick;
          state.lastLatencyMs = Number(msg.tick.latency_ms ?? 12);
          updateConnectionIndicator();
          if (state.activeView === 'desk' && msg.symbol === state.selectedSymbol) {
            renderLiveDeskHeader();
          }
          // Fast targeted price update in watchlist row with subtle flash
          const rowBtn = document.querySelector(`.watch-item[data-symbol="${CSS.escape(msg.symbol)}"]`);
          if (rowBtn) {
            const pEl = rowBtn.querySelector('.watch-price');
            if (pEl) pEl.textContent = fmtPrice(msg.symbol, msg.tick.price);
            if (prevPrice && msg.tick.price !== prevPrice) {
              const cls = msg.tick.price > prevPrice ? 'tick-flash-up' : 'tick-flash-down';
              rowBtn.classList.remove('tick-flash-up', 'tick-flash-down');
              rowBtn.classList.add(cls);
              setTimeout(() => rowBtn.classList.remove(cls), 240);
            }
          }
        } else if (msg.type === 'thought_event' && msg.event) {
          const existing = state.thoughtStream || [];
          if (Number.isFinite(Number(msg.total_thoughts_count))) {
            state.totalThoughtsCount = Math.max(state.totalThoughtsCount, Number(msg.total_thoughts_count));
          }
          if (!existing.some((x) => x.id === msg.event.id)) {
            state.thoughtStream = [msg.event, ...existing].slice(0, 80);
            if (!Number.isFinite(Number(msg.total_thoughts_count))) {
              state.totalThoughtsCount = Math.max(state.totalThoughtsCount + 1, state.thoughtStream.length);
            }
            renderDeskThoughtRibbon();
            if (state.activeView === 'mind') renderMindThoughtFeed();
          }
        } else if (msg.type === 'state_snapshot' || msg.ticks || msg.metrics) {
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
   API Actions: Institutional Equity Deep Research
   ========================================================================== */

async function fetchResearchScreener() {
  state.researchScreenerLoading = true;
  try {
    const res = await apiGet('/api/research/screener');
    const items = Array.isArray(res) ? res : res?.items || res?.equities || [];
    if (Array.isArray(items) && items.length) {
      state.researchScreener = items;
    }
  } catch {
    // Graceful fallback: live state.ticks + state.signals hydrate the screener automatically
  } finally {
    state.researchScreenerLoading = false;
    if (state.activeView === 'research') renderResearchScreener();
  }
}

async function fetchResearchDossier(symbol, forceRefresh = false) {
  const sym = String(symbol || state.researchSymbol || 'NVDA').trim().toUpperCase();
  if (!sym) {
    showToast('Enter a valid US equity ticker symbol.', 'error');
    return;
  }

  state.researchSymbol = sym;
  state.researchLoading = true;
  state.researchError = null;
  state.researchInitialized = true;
  const reqId = ++state.researchRequestSeq;

  const inputEl = document.getElementById('research-symbol-input');
  if (inputEl && document.activeElement !== inputEl) {
    inputEl.value = sym;
  }

  const runBtn = document.getElementById('btn-run-research');
  if (runBtn) {
    runBtn.disabled = true;
    runBtn.innerHTML = `${icon('refresh', 14)}<span>Analyzing ${escapeHtml(sym)}...</span>`;
  }

  renderResearchQuickPills();
  renderResearchScreener();
  renderResearchDossier();

  try {
    const qs = forceRefresh ? '?refresh=true' : '';
    const data = await apiGet(`/api/research/${encodeURIComponent(sym)}${qs}`);
    if (reqId !== state.researchRequestSeq) return;
    state.researchDossier = data;
    state.researchError = null;
    if (forceRefresh) {
      showToast(`Refreshed institutional research dossier for ${sym}.`, 'success');
    }
  } catch (err) {
    if (reqId !== state.researchRequestSeq) return;
    state.researchError = err?.message || `Unable to fetch research dossier for ${sym}.`;
    showToast(`Deep research failed for ${sym}: ${state.researchError}`, 'error');
  } finally {
    if (reqId === state.researchRequestSeq) {
      state.researchLoading = false;
      if (runBtn) {
        runBtn.disabled = false;
        runBtn.innerHTML = `${icon('fileSearch', 14)}<span>Run deep research</span>`;
      }
      renderResearchDossier();
    }
  }
}

function buildFallbackMarkdownDossier(raw) {
  const d = normalizeResearchDossier(raw);
  const lines = [
    `# Meridian Institutional Equity Research Dossier — ${d.symbol} (${d.companyName})`,
    '',
    `- **Sector:** ${d.sector}`,
    `- **Live Price:** $${fmtNum(d.price, 2)} (${fmtPct(d.change1dPct)})`,
    `- **Overall Conviction:** ${Math.round(d.convictionScore)}/100 (${d.rating})`,
    '',
    '## Pillar Scores',
    `- Fundamental quality: ${Math.round(d.pillars.fundamental)}/100`,
    `- Momentum vs SPY: ${Math.round(d.pillars.momentum)}/100`,
    `- Catalyst sentiment: ${Math.round(d.pillars.sentiment)}/100`,
    `- Risk discipline: ${Math.round(d.pillars.risk)}/100`,
    '',
    '## Bull Case',
    ...(d.bullCase.length ? d.bullCase.map((b) => `- ${b}`) : ['- N/A']),
    '',
    '## Bear Case',
    ...(d.bearCase.length ? d.bearCase.map((b) => `- ${b}`) : ['- N/A']),
    '',
    '## Actionable €5,000 Trade Plan',
    `- Bias: ${d.plan.bias}`,
    `- Entry Zone: ${d.plan.entryZone}`,
    `- Invalidation SL: ${d.plan.stopLoss}`,
    `- Target 1: ${d.plan.target1}`,
    `- Target 2: ${d.plan.target2}`,
    `- R:R Ratio: ${d.plan.rrRatio}`,
    `- Suggested Allocation: ${d.plan.allocationEur}`,
  ];
  return lines.join('\n');
}

async function exportResearchDossier() {
  const sym = String(state.researchSymbol || 'NVDA').trim().toUpperCase();
  const forceRefresh = Boolean(document.getElementById('research-force-refresh')?.checked);
  const btn = document.getElementById('btn-export-research');
  if (btn) btn.disabled = true;

  try {
    let mdText = null;
    try {
      const qs = forceRefresh ? '?refresh=true' : '';
      const res = await fetch(`/api/research/${encodeURIComponent(sym)}/report${qs}`);
      if (res.ok) {
        mdText = await res.text();
      }
    } catch {
      // Fall through to client-side dossier export if available
    }

    if (!mdText) {
      if (state.researchDossier) {
        mdText = buildFallbackMarkdownDossier(state.researchDossier);
      } else {
        throw new Error('Run deep research first before exporting.');
      }
    }

    const blob = new Blob([mdText], { type: 'text/markdown;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${sym}_deep_research.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast(`Exported ${sym} institutional research dossier (.md).`, 'success');
  } catch (err) {
    showToast(`Export failed: ${err.message}`, 'error');
  } finally {
    if (btn) btn.disabled = false;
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
      pnlEl.className = `subbar-value ${signClass(m.total_pnl)}`;
    }
    if (unrEl) {
      unrEl.textContent = fmtUsd(m.unrealized_pnl, true);
      unrEl.className = `subbar-value ${signClass(m.unrealized_pnl)}`;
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

  const volEl = document.getElementById('rail-vol-posture');
  if (volEl) {
    const mult = Number(r?.vol_target_multiplier ?? 1.0);
    const posture = r?.vol_posture || 'Normal';
    volEl.textContent = `${mult.toFixed(2)}x · ${posture}`;
    volEl.className = `subbar-value ${mult <= 0.55 ? 'neg' : mult < 0.99 ? 'gold' : ''}`.trim();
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
      const rawLabel =
        macro?.fear_greed_label ||
        (val < 25 ? 'Extreme Fear' : val > 75 ? 'Extreme Greed' : 'Neutral');
      const shortLabel = rawLabel
        .replace('Extreme Fear', 'Ext. Fear')
        .replace('Extreme Greed', 'Ext. Greed');
      const cls = val < 25 ? 'fear' : val > 75 ? 'greed' : 'neutral';
      fngEl.className = `macro-fng-pill ${cls} mono`;
      fngEl.textContent = `F&G ${val} · ${shortLabel}`;
      const delta = Number(macro?.fear_greed_delta_24h || 0);
      const breadth = Number(macro?.crypto_breadth_pct ?? 50);
      fngEl.title = `Fear & Greed ${val} (${rawLabel}, ${delta >= 0 ? '+' : ''}${delta} 24h) · Crypto breadth ${breadth.toFixed(0)}%`;
    } else {
      fngEl.className = 'macro-fng-pill neutral mono';
      fngEl.textContent = 'F&G -- · Neutral';
    }
  }

  const vixEl = document.getElementById('macro-vix');
  const y10El = document.getElementById('macro-us10y');
  const oilEl = document.getElementById('macro-oil');
  if (vixEl) vixEl.textContent = macro?.vix != null ? `VIX ${Number(macro.vix).toFixed(1)}` : 'VIX --';
  if (y10El) y10El.textContent = macro?.us10y_yield != null ? `10Y ${Number(macro.us10y_yield).toFixed(2)}%` : '10Y --';
  if (oilEl) oilEl.textContent = macro?.crude_oil != null ? `WTI $${Number(macro.crude_oil).toFixed(1)}` : 'WTI --';
}

function renderWatchlistRow(spec, openSyms) {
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
}

function renderWatchlist() {
  renderMacroStrip();

  const container = document.getElementById('watchlist-items');
  const countEl = document.getElementById('watchlist-count');
  if (!container) return;

  const openSyms = new Set(state.positions.map((p) => p.symbol));
  const coreSyms = new Set(UNIVERSE.map((u) => u.symbol));
  const dynamicList = (state.dynamicSymbols || [])
    .filter((d) => d && d.symbol && !coreSyms.has(d.symbol))
    .map((d) => ({
      symbol: d.symbol,
      name: d.name || d.symbol,
      asset_class: d.asset_class || 'equity',
      sector: d.sector || 'All-Seeing Radar',
      price_decimals: d.price_decimals ?? 2,
      qty_decimals: d.qty_decimals ?? 3,
    }));

  const allItems = [...UNIVERSE, ...dynamicList];
  const filtered = allItems.filter((item) => {
    if (state.assetFilter === 'all') return true;
    return item.asset_class === state.assetFilter;
  });

  if (countEl) {
    countEl.textContent = `${filtered.length} ${filtered.length === 1 ? 'symbol' : 'symbols'}`;
  }

  if (state.assetFilter === 'all') {
    const equities = UNIVERSE.filter((s) => s.asset_class === 'equity');
    const cryptos = UNIVERSE.filter((s) => s.asset_class === 'crypto');
    const sections = [];
    if (equities.length) {
      sections.push(
        `<div class="watch-group-header"><span>Equities &amp; ETFs</span><span class="watch-group-count">${equities.length}</span></div>`
      );
      sections.push(equities.map((spec) => renderWatchlistRow(spec, openSyms)).join(''));
    }
    if (dynamicList.length) {
      sections.push(
        `<div class="watch-group-header"><span class="radar-tag">Radar · Discovered</span><span class="watch-group-count">${dynamicList.length}</span></div>`
      );
      sections.push(dynamicList.map((spec) => renderWatchlistRow(spec, openSyms)).join(''));
    }
    if (cryptos.length) {
      sections.push(
        `<div class="watch-group-header"><span>Crypto · 24/7</span><span class="watch-group-count">${cryptos.length}</span></div>`
      );
      sections.push(cryptos.map((spec) => renderWatchlistRow(spec, openSyms)).join(''));
    }
    container.innerHTML = sections.join('');
  } else {
    container.innerHTML = filtered.map((spec) => renderWatchlistRow(spec, openSyms)).join('');
  }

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
  const spec = SYMBOL_MAP[sym] || { symbol: sym, name: sym, asset_class: 'equity' };
  const tick = state.ticks[sym];
  const sig = state.signals[sym];

  const elSym = document.getElementById('desk-symbol');
  const elSession = document.getElementById('desk-session');
  const elName = document.getElementById('desk-name');
  const elVenue = document.getElementById('desk-venue');
  const elRegime = document.getElementById('desk-regime');
  const elPrice = document.getElementById('desk-price');
  const elChg = document.getElementById('desk-change');
  const elSpread = document.getElementById('desk-spread');
  const elBasis = document.getElementById('desk-basis');
  const elRange = document.getElementById('desk-range');

  if (elSym) elSym.textContent = spec.symbol;
  if (elName) elName.textContent = spec.sector ? `${spec.name} · ${spec.sector}` : spec.name;

  if (elSession) {
    const sess = fmtMarketSession(tick, spec);
    elSession.className = sess.cls;
    elSession.textContent = sess.label;
  }

  if (elVenue) {
    if (tick?.venue) {
      elVenue.textContent = tick.cross_venue_price
        ? `${tick.venue} · Cross-venue`
        : tick.venue;
    } else {
      elVenue.textContent = spec.asset_class === 'crypto' ? 'Coinbase · Kraken' : 'Yahoo Finance';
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
   Rendering: View 2 — Institutional Equity Deep Research
   ========================================================================== */

function renderResearchQuickPills() {
  const activeSym = String(state.researchSymbol || 'NVDA').toUpperCase();
  document.querySelectorAll('#research-quick-pills [data-research-ticker]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.researchTicker === activeSym);
  });
}

function renderResearchScreener() {
  const tbody = document.getElementById('research-screener-tbody');
  const metaEl = document.getElementById('research-screener-meta');
  if (!tbody) return;

  // Merge API screener items with live ticks & signals so screener is always live
  const bySym = new Map();
  for (const spec of EQUITY_UNIVERSE) {
    const tick = state.ticks[spec.symbol];
    const sig = state.signals[spec.symbol];
    bySym.set(spec.symbol, {
      symbol: spec.symbol,
      name: spec.name,
      sector: spec.sector,
      price: tick?.price ?? sig?.target_entry ?? null,
      change_24h_pct: tick?.change_24h_pct ?? null,
      market_state: tick?.market_state || (tick?.market_open ? 'REGULAR' : 'CLOSED'),
      regime: sig?.regime || null,
      composite_score: sig?.composite_score ?? 0,
      htf_bias: sig?.htf_bias ?? 0,
      expected_edge_bps: sig?.expected_edge_bps ?? 0,
      ai_verdict: sig?.ai_verdict || 'HOLD',
      action: sig?.action || 'HOLD',
    });
  }

  for (const item of state.researchScreener || []) {
    if (!item?.symbol) continue;
    const prev = bySym.get(item.symbol) || {};
    const tick = state.ticks[item.symbol];
    const sig = state.signals[item.symbol];
    bySym.set(item.symbol, {
      ...prev,
      ...item,
      price: tick?.price ?? item.price ?? prev.price,
      change_24h_pct: tick?.change_24h_pct ?? item.change_24h_pct ?? prev.change_24h_pct,
      composite_score: sig?.composite_score ?? item.composite_score ?? prev.composite_score ?? 0,
      regime: sig?.regime ?? item.regime ?? prev.regime,
      action: sig?.action ?? item.action ?? prev.action ?? 'HOLD',
    });
  }

  const rows = [...bySym.values()].sort(
    (a, b) => Math.abs(Number(b.composite_score || 0)) - Math.abs(Number(a.composite_score || 0))
  );

  if (metaEl) {
    metaEl.textContent = `${rows.length} institutional equities & ETFs · Click any row to load deep dossier`;
  }

  const activeSym = String(state.researchSymbol || '').toUpperCase();
  tbody.innerHTML = rows
    .map((r) => {
      const score = Number(r.composite_score || 0);
      const convPct = Math.max(
        0,
        Math.min(100, Number(r.conviction_score ?? Math.round(50 + score * 0.5)))
      );
      const ratingText = r.rating
        ? fmtConvictionRating(r.rating)
        : fmtSignalAction(r.action || 'HOLD');
      const ratingCls = r.rating
        ? convictionRatingBadgeClass(r.rating)
        : signalBadgeClass(r.action || 'HOLD');
      const barColor = pillarBarColor(convPct);
      const isSelected = r.symbol === activeSym;
      const chg = r.change_24h_pct;

      return `
        <tr class="${isSelected ? 'active-row' : ''}" data-screener-symbol="${escapeHtml(r.symbol)}">
          <td class="mono"><strong>${escapeHtml(r.symbol)}</strong></td>
          <td>
            <div class="screener-company-cell">
              <span>${escapeHtml(r.name || r.symbol)}</span>
              ${r.sector ? `<span class="screener-sector-sub">${escapeHtml(r.sector)}</span>` : ''}
            </div>
          </td>
          <td class="right mono">${Number.isFinite(Number(r.price)) && Number(r.price) > 0 ? `$${fmtNum(r.price, 2)}` : '--'}</td>
          <td class="right mono ${chg !== null && chg !== undefined ? signClass(chg) : 'muted'}">${chg !== null && chg !== undefined ? fmtPct(chg) : '--'}</td>
          <td class="right mono ${score >= 15 ? 'pos' : score <= -15 ? 'neg' : 'secondary'}">${score > 0 ? '+' : ''}${score.toFixed(1)}</td>
          <td><span class="${regimeBadgeClass(r.regime)}">${fmtRegime(r.regime)}</span></td>
          <td>
            <span class="bayes-win-wrap" style="justify-content:flex-start;">
              <span class="mono" style="min-width:28px;">${Math.round(convPct)}</span>
              <span class="bayes-bar-track">
                <span class="bayes-bar-fill" style="width:${convPct.toFixed(0)}%;background-color:${barColor};"></span>
              </span>
            </span>
          </td>
          <td class="right"><span class="${ratingCls}">${escapeHtml(ratingText)}</span></td>
        </tr>
      `;
    })
    .join('');
}

function normalizeResearchDossier(raw) {
  const r = raw || {};
  const sym = String(r.symbol || r.ticker || state.researchSymbol || 'NVDA').toUpperCase();
  const spec = SYMBOL_MAP[sym];
  const tick = state.ticks[sym];
  const md = r.market_data || r.market || r.quote || {};
  const q = r.quant_metrics || r.quant || r.performance || r.returns || {};
  const tech = r.technicals || r.technical || {};
  const sec = r.sec_fundamentals || r.sec_edgar || r.fundamentals || r.financials || {};
  const secM = sec.metrics || sec;
  const pillarsRaw = r.pillars || r.pillar_scores || r.scores || {};
  const planRaw = r.trade_plan || r.actionable_plan || r.plan || r.position_plan || {};

  const numOrNull = (...vals) => {
    for (const v of vals) {
      if (v !== null && v !== undefined && v !== '' && Number.isFinite(Number(v))) {
        return Number(v);
      }
    }
    return null;
  };

  const price = numOrNull(md.current_price, r.price, r.current_price, tech.price, tick?.price) ?? 0;
  const change1dPct = numOrNull(
    md.change_1d_pct,
    r.change_1d_pct,
    r.change_24h_pct,
    q.ret_1d,
    q['1d'],
    tick?.change_24h_pct
  );

  const low52w = numOrNull(q.low_52w, r.week_52_low, r.low_52w, tech.low_52w, r.range_52w?.low);
  const high52w = numOrNull(q.high_52w, r.week_52_high, r.high_52w, tech.high_52w, r.range_52w?.high);
  let pos52w = numOrNull(
    q.range_52w_pct,
    r.week_52_position_pct,
    r.position_in_52w_pct,
    r.range_52w?.position_pct,
    tech.position_in_52w_pct
  );
  if (pos52w === null && low52w !== null && high52w !== null && high52w > low52w && price > 0) {
    pos52w = ((price - low52w) / (high52w - low52w)) * 100;
  }

  const getPillar = (keys, fallback = 50) => {
    for (const k of keys) {
      const val = pillarsRaw[k];
      if (val !== undefined && val !== null) {
        if (typeof val === 'object' && Number.isFinite(Number(val.score))) return Number(val.score);
        if (Number.isFinite(Number(val))) return Number(val);
      }
    }
    return fallback;
  };

  const pillars = {
    fundamental: getPillar(['fundamental_quality', 'fundamentals', 'fundamental', 'quality'], 50),
    momentum: getPillar(['momentum_rs', 'momentum_vs_spy', 'momentum', 'technical_momentum', 'relative_strength'], 50),
    sentiment: getPillar(['catalyst_sentiment', 'sentiment', 'catalysts', 'news_sentiment'], 50),
    risk: getPillar(['risk_discipline', 'risk', 'risk_profile'], 50),
  };

  const convictionScore =
    numOrNull(r.overall_score, r.conviction_score, r.score, r.conviction?.score) ??
    Math.round((pillars.fundamental + pillars.momentum + pillars.sentiment + pillars.risk) / 4);

  const rating = fmtConvictionRating(
    r.rating || r.conviction_rating || r.recommendation || r.conviction?.rating || 'Neutral'
  );

  const instType = String(md.instrument_type || sec.asset_classification || '').toUpperCase();
  const isEtf = Boolean(
    r.is_etf ??
      sec.is_etf ??
      (instType.includes('ETF') || instType.includes('INDEX') || ['SPY', 'QQQ', 'IWM', 'DIA', 'VTI', 'VOO'].includes(sym))
  );

  // Multi-horizon performance rows
  const horizons = [
    { key: '1D', ret: numOrNull(md.change_1d_pct, q.ret_1d, q['1d'], change1dPct), alpha: numOrNull(q.alpha_vs_spy_1d) },
    { key: '5D', ret: numOrNull(q.ret_5d, q['5d'], q.ret_5d_pct), alpha: numOrNull(q.alpha_vs_spy_5d) },
    { key: '1M', ret: numOrNull(q.ret_1m, q['1m'], q.ret_1m_pct), alpha: numOrNull(q.alpha_vs_spy_1m, r.alpha_1m_pct) },
    { key: '3M', ret: numOrNull(q.ret_3m, q['3m'], q.ret_3m_pct), alpha: numOrNull(q.alpha_vs_spy_3m, r.alpha_3m_pct) },
    { key: '6M', ret: numOrNull(q.ret_6m, q['6m'], q.ret_6m_pct), alpha: numOrNull(q.alpha_vs_spy_6m, r.alpha_6m_pct) },
    { key: '1Y', ret: numOrNull(q.ret_1y, q['1y'], q.ret_1y_pct), alpha: numOrNull(q.alpha_vs_spy_1y, r.alpha_1y_pct) },
  ];

  // MTF alignment (15m, 1h, 1d)
  const rawMtf = r.mtf_matrix || tech.mtf_matrix || r.mtf_alignment || r.mtf || {};
  const mtfList = ['15m', '1h', '1d'].map((tf) => {
    let entry = null;
    if (Array.isArray(rawMtf)) {
      entry = rawMtf.find((x) => String(x?.timeframe || x?.tf || '').toLowerCase() === tf);
    } else if (rawMtf && typeof rawMtf === 'object') {
      entry = rawMtf[tf] || rawMtf[tf.toUpperCase()] || null;
    }
    return {
      tf,
      trend: entry?.trend || entry?.bias || entry?.direction || entry?.regime || 'Neutral',
      rsi: numOrNull(entry?.rsi, entry?.rsi_14),
      ema21Dist: numOrNull(entry?.ema_21_dist_pct, entry?.ema21_dist_pct, entry?.dist_ema21_pct, entry?.vs_ema21_pct),
    };
  });

  // SEC filings list
  const rawFilings = sec.filings || sec.recent_filings || r.filings || r.sec_filings || [];
  const filings = (Array.isArray(rawFilings) ? rawFilings : []).map((f) => ({
    form: f.form || f.form_type || f.type || 'Filing',
    date: f.filing_date || f.date || f.filed_at || '--',
    desc: f.description || f.title || f.primary_doc_description || f.form || 'SEC filing',
    url: f.url || f.sec_url || f.document_url || f.link || 'https://www.sec.gov/edgar/searchedgar/companysearch',
  }));

  // Trade plan formatting
  let entryZoneStr = '--';
  if (typeof planRaw.entry_zone === 'string' && planRaw.entry_zone.trim()) {
    entryZoneStr = planRaw.entry_zone;
  } else if (Array.isArray(planRaw.entry_zone) && planRaw.entry_zone.length >= 2) {
    entryZoneStr = `$${fmtNum(planRaw.entry_zone[0], 2)} – $${fmtNum(planRaw.entry_zone[1], 2)}`;
  } else if (
    numOrNull(planRaw.entry_zone_low, planRaw.entry_low) !== null &&
    numOrNull(planRaw.entry_zone_high, planRaw.entry_high) !== null
  ) {
    entryZoneStr = `$${fmtNum(numOrNull(planRaw.entry_zone_low, planRaw.entry_low), 2)} – $${fmtNum(numOrNull(planRaw.entry_zone_high, planRaw.entry_high), 2)}`;
  } else if (numOrNull(planRaw.entry_price, planRaw.entry) !== null) {
    entryZoneStr = `$${fmtNum(numOrNull(planRaw.entry_price, planRaw.entry), 2)}`;
  }

  const slVal = numOrNull(planRaw.invalidation_stop, planRaw.stop_loss, planRaw.invalidation_sl, planRaw.sl);
  const tp1Val = numOrNull(planRaw.target_1, planRaw.tp1, planRaw.take_profit_1);
  const tp2Val = numOrNull(planRaw.target_2, planRaw.tp2, planRaw.take_profit_2);
  const rrVal = numOrNull(planRaw.risk_reward_ratio, planRaw.rr_ratio, planRaw.risk_reward);
  const allocEur = numOrNull(
    planRaw.suggested_eur_allocation,
    planRaw.suggested_allocation_eur,
    planRaw.allocation_eur,
    planRaw.position_size_eur,
    planRaw.notional_eur
  );
  const navBasis = numOrNull(planRaw.nav_eur_basis, state.metrics?.nav, 5000);
  const allocPct = numOrNull(
    planRaw.allocation_pct,
    planRaw.weight_pct,
    allocEur !== null && navBasis > 0 ? (allocEur / navBasis) * 100 : null
  );

  const bullRaw = r.bull_case || r.bull_points || r.thesis?.bull_case || [];
  const bearRaw = r.bear_case || r.bear_points || r.thesis?.bear_case || [];

  const newsRaw = Array.isArray(r.news)
    ? r.news
    : r.news?.recent_headlines || r.catalysts || r.headlines || r.ticker_news || [];

  return {
    symbol: sym,
    companyName: r.company_name || md.company_name || sec.company_name || sec.entity_name || spec?.name || sym,
    sector: r.sector || md.sector || spec?.sector || (isEtf ? 'Index ETF' : sec.sic_description || 'US Equity'),
    cik: sec.cik || r.cik || null,
    sicDesc: sec.sic_description || r.sic_description || r.industry || null,
    isEtf,
    price,
    change1dPct,
    generatedAt: r.generated_at || r.timestamp || r.analyzed_at || null,
    cached: Boolean(r.cached),
    convictionScore,
    rating,
    low52w,
    high52w,
    pos52w,
    pillars,
    horizons,
    risk: {
      beta: numOrNull(q.beta_vs_spy, q.beta, r.beta_vs_spy),
      sharpe1y: numOrNull(q.sharpe_1y, q.sharpe_ratio_1y, q.sharpe),
      annVol: numOrNull(q.annualized_vol_pct, q.annualized_volatility_pct, q.volatility_1y_pct),
      maxDd1y: numOrNull(q.max_drawdown_1y_pct, q.max_dd_1y_pct, q.max_drawdown_pct),
      volSurge: numOrNull(q.volume_surge_ratio, q.volume_surge, tech.volume_surge_ratio),
      support: numOrNull(tech.support_20d, tech.support_level, tech.support, q.support_20d),
      resistance: numOrNull(tech.resistance_20d, tech.resistance_60d, tech.resistance_level, tech.resistance),
    },
    mtfList,
    fundamentals: {
      marketCap: numOrNull(secM.market_cap_usd, secM.market_cap, r.market_cap),
      trailingPe: numOrNull(secM.trailing_pe, secM.pe_ratio, secM.pe_ttm, r.trailing_pe),
      revenue: numOrNull(secM.revenue, secM.revenue_latest, secM.revenue_ttm),
      revenueYoY: numOrNull(secM.revenue_yoy_growth_pct, secM.revenue_yoy_pct, secM.rev_yoy_pct),
      netIncome: numOrNull(secM.net_income, secM.net_income_latest, secM.net_income_ttm),
      netMargin: numOrNull(secM.net_profit_margin_pct, secM.net_margin_pct, secM.profit_margin_pct),
      opMargin: numOrNull(secM.operating_margin_pct, secM.op_margin_pct),
      dilutedEps: numOrNull(secM.diluted_eps, secM.eps_diluted, secM.eps_ttm, secM.eps),
      cash: numOrNull(secM.cash_and_equivalents, secM.cash, secM.cash_usd),
      debt: numOrNull(secM.total_debt, secM.debt, secM.debt_usd),
    },
    filings,
    bullCase: Array.isArray(bullRaw) ? bullRaw : [],
    bearCase: Array.isArray(bearRaw) ? bearRaw : [],
    plan: {
      bias: String(planRaw.bias || planRaw.direction || planRaw.action || 'Wait'),
      entryZone: entryZoneStr,
      stopLoss: slVal !== null ? `$${fmtNum(slVal, 2)}` : (planRaw.stop_loss_str || '--'),
      target1: tp1Val !== null ? `$${fmtNum(tp1Val, 2)}` : (planRaw.target_1_str || '--'),
      target2: tp2Val !== null ? `$${fmtNum(tp2Val, 2)}` : (planRaw.target_2_str || '--'),
      rrRatio: rrVal !== null ? `1 : ${rrVal.toFixed(2)}` : (typeof planRaw.rr_ratio === 'string' ? planRaw.rr_ratio : '--'),
      allocationEur:
        allocEur !== null
          ? `${fmtCcy(allocEur)}${allocPct !== null ? ` (${allocPct.toFixed(0)}%)` : ''}`
          : '--',
    },
    news: Array.isArray(newsRaw) ? newsRaw : [],
    graphMemory: r.graph_memory || r.memory_graph || r.kg_memory || null,
    executiveSummary: r.executive_summary || null,
    llmMemo: r.llm_memo || r.strategist_memo || r.ai_memo || null,
  };
}

function fmtMtfTrendBadge(trend) {
  const t = String(trend || 'NEUTRAL').toUpperCase();
  if (t.includes('BULL') || t.includes('UP') || t === 'LONG') {
    return { label: 'Bullish', cls: 'badge pos' };
  }
  if (t.includes('BEAR') || t.includes('DOWN') || t === 'SHORT') {
    return { label: 'Bearish', cls: 'badge neg' };
  }
  return { label: 'Neutral', cls: 'badge gold' };
}

function fmtBiasBadge(bias) {
  const b = String(bias || 'Wait').toUpperCase();
  if (b.includes('LONG') || b.includes('BUY') || b.includes('BULL')) {
    return { label: 'Long', cls: 'badge pos' };
  }
  if (b.includes('SHORT') || b.includes('SELL') || b.includes('BEAR')) {
    return { label: 'Short', cls: 'badge neg' };
  }
  return { label: 'Neutral / Wait', cls: 'badge gold' };
}

function renderResearchDossier() {
  const container = document.getElementById('research-dossier-container');
  if (!container) return;

  if (state.researchLoading) {
    const sym = escapeHtml(state.researchSymbol || 'NVDA');
    container.innerHTML = `
      <div class="panel research-skeleton-panel">
        <div class="research-skeleton-status">
          <span class="gold">${icon('fileSearch', 15)}</span>
          <span>Compiling institutional dossier for <strong class="mono">${sym}</strong> — loading SEC EDGAR filings, 1Y Yahoo Finance series, and relative strength vs SPY...</span>
        </div>
        <div class="skeleton-bar" style="width:42%;"></div>
        <div class="research-skeleton-grid">
          <div class="skeleton-card"></div>
          <div class="skeleton-card"></div>
          <div class="skeleton-card"></div>
          <div class="skeleton-card"></div>
        </div>
        <div class="research-analytics-grid">
          <div class="skeleton-card" style="height:220px;"></div>
          <div class="skeleton-card" style="height:220px;"></div>
        </div>
      </div>
    `;
    return;
  }

  if (state.researchError) {
    const sym = escapeHtml(state.researchSymbol || 'NVDA');
    container.innerHTML = `
      <div class="panel research-skeleton-panel">
        <div class="research-skeleton-status">
          <span class="neg">${icon('alertTriangle', 15)}</span>
          <span>Research dossier unavailable for <strong class="mono">${sym}</strong>: ${escapeHtml(state.researchError)}</span>
        </div>
        <div>
          <button id="btn-retry-research" class="btn btn-sm" type="button">
            ${icon('refresh', 13)}
            <span>Retry ${sym}</span>
          </button>
        </div>
      </div>
    `;
    document.getElementById('btn-retry-research')?.addEventListener('click', () => {
      fetchResearchDossier(state.researchSymbol, true);
    });
    return;
  }

  if (!state.researchDossier) {
    container.innerHTML =
      '<div class="panel empty-state">Select an equity or enter any US ticker to generate an institutional research dossier.</div>';
    return;
  }

  const d = normalizeResearchDossier(state.researchDossier);
  const convScore = Math.max(0, Math.min(100, Number(d.convictionScore || 0)));
  const convCls = convScore >= 65 ? 'pos' : convScore <= 38 ? 'neg' : 'gold';
  const pos52wClamped = d.pos52w !== null ? Math.max(0, Math.min(100, d.pos52w)) : null;

  const secMetaParts = [];
  if (d.cik) secMetaParts.push(`CIK ${escapeHtml(String(d.cik).padStart(10, '0'))}`);
  if (d.sicDesc) secMetaParts.push(escapeHtml(d.sicDesc));
  if (d.generatedAt) secMetaParts.push(`Updated ${fmtRelativeTime(d.generatedAt)}`);
  if (d.cached) secMetaParts.push('Cached');

  const pillarRows = [
    { name: 'Fundamental quality', score: d.pillars.fundamental },
    { name: 'Momentum vs SPY', score: d.pillars.momentum },
    { name: 'Catalyst sentiment', score: d.pillars.sentiment },
    { name: 'Risk discipline', score: d.pillars.risk },
  ];

  const horizonRowsHtml = d.horizons
    .map((h) => {
      const retTxt = h.ret !== null ? fmtPct(h.ret) : '--';
      const retCls = h.ret !== null ? signClass(h.ret) : 'muted';
      const alphaTxt = h.alpha !== null ? fmtPct(h.alpha) : '--';
      const alphaCls = h.alpha !== null ? signClass(h.alpha) : 'muted';
      return `
        <tr>
          <td class="mono"><strong>${h.key}</strong></td>
          <td class="right mono ${retCls}">${retTxt}</td>
          <td class="right mono ${alphaCls}">${alphaTxt}</td>
        </tr>
      `;
    })
    .join('');

  const srText =
    d.risk.support !== null && d.risk.resistance !== null
      ? `$${fmtNum(d.risk.support, 2)} / $${fmtNum(d.risk.resistance, 2)}`
      : d.risk.support !== null
        ? `Sup $${fmtNum(d.risk.support, 2)}`
        : '--';

  const mtfCardsHtml = d.mtfList
    .map((m) => {
      const tb = fmtMtfTrendBadge(m.trend);
      const rsiTxt = m.rsi !== null ? m.rsi.toFixed(1) : '--';
      const emaTxt = m.ema21Dist !== null ? fmtPct(m.ema21Dist) : '--';
      const emaCls = m.ema21Dist !== null ? signClass(m.ema21Dist) : 'muted';
      return `
        <div class="mtf-card">
          <div class="mtf-card-head">
            <span class="mtf-tf-label">${m.tf}</span>
            <span class="${tb.cls}">${tb.label}</span>
          </div>
          <div class="mtf-kv-row">
            <span>RSI 14</span>
            <span class="mono">${rsiTxt}</span>
          </div>
          <div class="mtf-kv-row">
            <span>EMA 21 dist</span>
            <span class="mono ${emaCls}">${emaTxt}</span>
          </div>
        </div>
      `;
    })
    .join('');

  const f = d.fundamentals;
  const secMetrics = [
    { label: 'Market cap', val: fmtCompactUsd(f.marketCap) },
    { label: 'Trailing P/E', val: f.trailingPe !== null ? `${f.trailingPe.toFixed(1)}x` : '--' },
    { label: 'Revenue (Latest)', val: fmtCompactUsd(f.revenue) },
    {
      label: 'Revenue YoY',
      val: f.revenueYoY !== null ? fmtPct(f.revenueYoY) : '--',
      cls: f.revenueYoY !== null ? signClass(f.revenueYoY) : '',
    },
    { label: 'Net income', val: fmtCompactUsd(f.netIncome) },
    { label: 'Net margin', val: f.netMargin !== null ? `${f.netMargin.toFixed(1)}%` : '--' },
    { label: 'Operating margin', val: f.opMargin !== null ? `${f.opMargin.toFixed(1)}%` : '--' },
    { label: 'Diluted EPS', val: f.dilutedEps !== null ? `$${f.dilutedEps.toFixed(2)}` : '--' },
    { label: 'Cash & equiv.', val: fmtCompactUsd(f.cash) },
    { label: 'Total debt', val: fmtCompactUsd(f.debt) },
  ];

  const filingsHtml = d.filings.length
    ? d.filings
        .slice(0, 8)
        .map((fil) => {
          const isKeyForm = fil.form === '10-K' || fil.form === '10-Q';
          return `
            <a class="sec-filing-row" href="${escapeHtml(fil.url)}" target="_blank" rel="noopener noreferrer">
              <div class="sec-filing-left">
                <span class="badge ${isKeyForm ? 'gold' : ''} mono">${escapeHtml(fil.form)}</span>
                <span class="sec-filing-desc">${escapeHtml(fil.desc)}</span>
              </div>
              <div class="sec-filing-right">
                <span class="mono">${escapeHtml(fil.date)}</span>
                <span>${icon('externalLink', 12)}</span>
              </div>
            </a>
          `;
        })
        .join('')
    : `<div class="empty-state" style="padding:14px 8px;">${
        d.isEtf
          ? 'ETF / Index Fund — individual corporate 10-K / 10-Q filings are not applicable.'
          : 'No recent SEC EDGAR filings returned for this ticker.'
      }</div>`;

  const bullHtml = d.bullCase.length
    ? d.bullCase
        .map(
          (pt) => `
          <li class="thesis-bullet-item">
            <span class="thesis-dot bull"></span>
            <span>${escapeHtml(pt)}</span>
          </li>`
        )
        .join('')
    : '<li class="thesis-bullet-item"><span class="muted">No bullish thesis factors extracted.</span></li>';

  const bearHtml = d.bearCase.length
    ? d.bearCase
        .map(
          (pt) => `
          <li class="thesis-bullet-item">
            <span class="thesis-dot bear"></span>
            <span>${escapeHtml(pt)}</span>
          </li>`
        )
        .join('')
    : '<li class="thesis-bullet-item"><span class="muted">No bearish risk factors extracted.</span></li>';

  const biasBadge = fmtBiasBadge(d.plan.bias);

  // Ticker Catalysts (prefer dossier news, fall back to live news feed for this symbol)
  const fallbackNews = (state.allNews.length ? state.allNews : state.recentNews).filter((n) =>
    Array.isArray(n.symbols) && n.symbols.includes(d.symbol)
  );
  const catalysts = (d.news.length ? d.news : fallbackNews).slice(0, 6);
  const catalystsHtml = catalysts.length
    ? catalysts
        .map((n) => {
          const sc = Number(n.sentiment_score ?? n.sentiment ?? 0);
          const scCls = sc > 0.08 ? 'pos' : sc < -0.08 ? 'neg' : 'muted';
          return `
            <a class="compact-item" href="${escapeHtml(n.url || '#')}" target="_blank" rel="noopener noreferrer">
              <div class="compact-item-top">
                <span>${escapeHtml(n.source || 'Market wire')} · ${fmtRelativeTime(n.published_at || n.timestamp)}</span>
                <span class="mono ${scCls}">${sc > 0 ? '+' : ''}${sc.toFixed(2)}</span>
              </div>
              <div class="compact-item-title">${escapeHtml(n.title || '')}</div>
            </a>
          `;
        })
        .join('')
    : '<div class="empty-state" style="padding:16px 8px;">No recent scored headlines matched this ticker.</div>';

  // Knowledge Graph Memory section
  const gm = d.graphMemory;
  const gmBlocks = [];
  if (gm && typeof gm === 'object') {
    if (gm.lesson?.summary) {
      gmBlocks.push(
        `<div class="research-memory-note"><strong class="gold">Pattern lesson:</strong> ${escapeHtml(gm.lesson.summary)}</div>`
      );
    }
    if (gm.regime_memory && Number(gm.regime_memory.episodes) > 0) {
      const rm = gm.regime_memory;
      gmBlocks.push(
        `<div class="research-memory-note"><strong>Regime track record (${escapeHtml(fmtRegime(rm.regime))}):</strong> <span class="mono">${rm.episodes}</span> episodes · <span class="mono">${Number(rm.win_rate_pct || 0).toFixed(1)}%</span> win rate · avg <span class="mono ${signClass(rm.avg_pnl_pct)}">${fmtPct(rm.avg_pnl_pct)}</span></div>`
      );
    }
    if (Array.isArray(gm.similar_episodes) && gm.similar_episodes.length) {
      const eps = gm.similar_episodes
        .slice(0, 3)
        .map((ep) => `<div class="mono" style="font-size:11px;color:var(--text-secondary);">· ${escapeHtml(ep.label || JSON.stringify(ep))}</div>`)
        .join('');
      gmBlocks.push(
        `<div class="research-memory-note"><strong>Recent symbol episodes:</strong><div style="margin-top:4px;display:flex;flex-direction:column;gap:3px;">${eps}</div></div>`
      );
    }
  }
  if (!gmBlocks.length) {
    gmBlocks.push(
      '<div class="research-memory-note">No prior closed-trade episodes recorded in the Temporal Knowledge Graph for this symbol yet. Lessons distill automatically as trades complete.</div>'
    );
  }

  // Optional LLM Strategist Memo (plus Executive Summary note)
  let llmMemoHtml = '';
  const llmObj = d.llmMemo && typeof d.llmMemo === 'object' ? d.llmMemo : null;
  const memoText =
    typeof d.llmMemo === 'string'
      ? d.llmMemo
      : llmObj?.synthesis || llmObj?.memo || llmObj?.content || llmObj?.text || d.executiveSummary || '';
  const memoProvider =
    llmObj?.active && llmObj?.provider
      ? `LLM strategist overlay · ${fmtLlmProvider(llmObj.provider)}`
      : 'Executive research summary';
  if (memoText && memoText.trim()) {
    const extras = [];
    if (llmObj?.key_catalyst) {
      extras.push(`<div style="font-size:11.5px;color:var(--pos);margin-top:4px;"><strong>Key catalyst:</strong> ${escapeHtml(llmObj.key_catalyst)}</div>`);
    }
    if (llmObj?.key_risk) {
      extras.push(`<div style="font-size:11.5px;color:var(--neg);margin-top:2px;"><strong>Key risk:</strong> ${escapeHtml(llmObj.key_risk)}</div>`);
    }
    llmMemoHtml = `
      <div class="research-llm-memo">
        <div class="research-llm-memo-head">
          <span>${escapeHtml(memoProvider)}</span>
          <span class="badge gold">${llmObj?.active ? 'LLM active' : 'Quant synthesis'}</span>
        </div>
        <p class="research-llm-memo-body">${escapeHtml(memoText.trim())}</p>
        ${extras.join('')}
      </div>
    `;
  }

  container.innerHTML = `
    <!-- 1. Header Summary Card -->
    <div class="panel research-hero-card">
      <div class="research-hero-top">
        <div class="research-identity">
          <div class="research-title-row">
            <span class="research-ticker-title">${escapeHtml(d.symbol)}</span>
            <span class="research-company-name">${escapeHtml(d.companyName)}</span>
            <span class="badge">${escapeHtml(d.sector)}</span>
            ${d.isEtf ? '<span class="badge gold">ETF / Index Fund</span>' : ''}
          </div>
          ${secMetaParts.length ? `<div class="research-meta-row mono">${secMetaParts.join(' · ')}</div>` : ''}
          <div class="research-price-row">
            <span class="research-live-price">${d.price > 0 ? `$${fmtNum(d.price, 2)}` : '--'}</span>
            <span class="sym-change ${d.change1dPct !== null ? signClass(d.change1dPct) : 'muted'}">
              ${d.change1dPct !== null ? `${fmtPct(d.change1dPct)} (1D)` : '--'}
            </span>
            ${SYMBOL_MAP[d.symbol] ? `<button class="btn btn-sm" data-jump-symbol="${escapeHtml(d.symbol)}" type="button">${icon('activity', 13)}<span>Open in Desk</span></button>` : ''}
          </div>
        </div>

        <div class="research-conviction-box">
          <div class="research-score-stack">
            <span class="research-score-label">Overall conviction</span>
            <span class="research-score-num ${convCls}">${Math.round(convScore)}<span class="muted" style="font-size:12px;font-weight:400;"> / 100</span></span>
          </div>
          <span class="${convictionRatingBadgeClass(d.rating)} research-rating-badge">${escapeHtml(d.rating)}</span>
        </div>
      </div>

      <!-- 52-Week Price Range Bar -->
      <div class="range-52w-block">
        <div class="range-52w-head">
          <span class="mono">52W Low ${d.low52w !== null ? `$${fmtNum(d.low52w, 2)}` : '--'}</span>
          <span class="mono secondary">${pos52wClamped !== null ? `${pos52wClamped.toFixed(0)}% of 52-week range` : '52-week price range'}</span>
          <span class="mono">52W High ${d.high52w !== null ? `$${fmtNum(d.high52w, 2)}` : '--'}</span>
        </div>
        <div class="range-52w-track">
          ${pos52wClamped !== null ? `<div class="range-52w-fill" style="width:${pos52wClamped.toFixed(1)}%;"></div><div class="range-52w-marker" style="left:${pos52wClamped.toFixed(1)}%;"></div>` : ''}
        </div>
      </div>

      <!-- 4 Pillar Progress Bars -->
      <div class="research-pillars-grid">
        ${pillarRows
          .map((p) => {
            const sc = Math.max(0, Math.min(100, Number(p.score || 0)));
            const color = pillarBarColor(sc);
            const cls = sc >= 65 ? 'pos' : sc <= 38 ? 'neg' : 'gold';
            return `
              <div class="pillar-card">
                <div class="pillar-head">
                  <span class="pillar-name">${escapeHtml(p.name)}</span>
                  <span class="pillar-score ${cls}">${Math.round(sc)}</span>
                </div>
                <div class="pillar-track">
                  <div class="pillar-fill" style="width:${sc.toFixed(0)}%;background-color:${color};"></div>
                </div>
              </div>
            `;
          })
          .join('')}
      </div>
    </div>

    <!-- 2. 2-Column Deep Analytics Grid -->
    <div class="research-analytics-grid">
      <!-- Left Card: Multi-Horizon Performance & Relative Strength vs SPY -->
      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">
            ${icon('trendingUp', 14)}
            <span>Multi-horizon performance &amp; relative strength vs SPY</span>
          </span>
          <span class="panel-subtitle mono">1Y Yahoo Finance series</span>
        </div>
        <div class="panel-body research-section-body">
          <div class="table-scroll">
            <table class="data-table compact-table">
              <thead>
                <tr>
                  <th>Horizon</th>
                  <th class="right">Return</th>
                  <th class="right">Alpha vs SPY</th>
                </tr>
              </thead>
              <tbody>
                ${horizonRowsHtml}
              </tbody>
            </table>
          </div>

          <!-- Risk & Technical Strip -->
          <div class="research-risk-grid">
            <div class="mini-kpi">
              <span class="mini-kpi-label">Beta vs SPY</span>
              <span class="mini-kpi-val">${d.risk.beta !== null ? d.risk.beta.toFixed(2) : '--'}</span>
            </div>
            <div class="mini-kpi">
              <span class="mini-kpi-label">1Y Sharpe</span>
              <span class="mini-kpi-val ${d.risk.sharpe1y !== null ? signClass(d.risk.sharpe1y) : ''}">${d.risk.sharpe1y !== null ? d.risk.sharpe1y.toFixed(2) : '--'}</span>
            </div>
            <div class="mini-kpi">
              <span class="mini-kpi-label">Annualized vol</span>
              <span class="mini-kpi-val">${d.risk.annVol !== null ? `${d.risk.annVol.toFixed(1)}%` : '--'}</span>
            </div>
            <div class="mini-kpi">
              <span class="mini-kpi-label">1Y max DD</span>
              <span class="mini-kpi-val ${d.risk.maxDd1y !== null ? 'neg' : ''}">${d.risk.maxDd1y !== null ? `-${Math.abs(d.risk.maxDd1y).toFixed(1)}%` : '--'}</span>
            </div>
            <div class="mini-kpi">
              <span class="mini-kpi-label">Volume surge</span>
              <span class="mini-kpi-val ${d.risk.volSurge !== null && d.risk.volSurge >= 1.3 ? 'gold' : ''}">${d.risk.volSurge !== null ? `${d.risk.volSurge.toFixed(2)}x` : '--'}</span>
            </div>
            <div class="mini-kpi">
              <span class="mini-kpi-label">Support / Resistance</span>
              <span class="mini-kpi-val" style="font-size:11.5px;">${srText}</span>
            </div>
          </div>

          <!-- Multi-Timeframe Alignment Matrix -->
          <div>
            <div class="exp-subhead" style="margin-bottom:8px;">
              <span class="exp-subhead-title">Multi-timeframe alignment matrix</span>
              <span class="mono muted" style="font-size:11px;">15m · 1h · 1d</span>
            </div>
            <div class="mtf-matrix-grid">
              ${mtfCardsHtml}
            </div>
          </div>
        </div>
      </div>

      <!-- Right Card: Official SEC EDGAR Audited Fundamentals & Filings -->
      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">
            ${icon('building', 14)}
            <span>Official SEC EDGAR audited fundamentals &amp; filings</span>
          </span>
          <span class="panel-subtitle mono">sec.gov</span>
        </div>
        <div class="panel-body research-section-body">
          ${
            d.isEtf
              ? '<div class="sec-etf-notice"><strong>ETF / Index Fund</strong> — Exchange-traded index funds do not file corporate income statements or balance sheets with SEC EDGAR. Evaluation emphasizes relative strength, volatility, and macro catalysts.</div>'
              : ''
          }

          <div class="sec-metrics-grid">
            ${secMetrics
              .map(
                (m) => `
                <div class="sec-metric-cell">
                  <span class="sec-metric-label">${escapeHtml(m.label)}</span>
                  <span class="sec-metric-val ${m.cls || ''}">${escapeHtml(m.val)}</span>
                </div>`
              )
              .join('')}
          </div>

          <div>
            <div class="exp-subhead" style="margin-bottom:8px;">
              <span class="exp-subhead-title">Recent official SEC filings</span>
              <span class="mono muted" style="font-size:11px;">10-K · 10-Q · 8-K · Form 4</span>
            </div>
            <div class="sec-filings-list">
              ${filingsHtml}
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- 3. AI Investment Memo & Actionable €5,000 Plan -->
    <div class="panel">
      <div class="panel-header">
        <span class="panel-title">
          ${icon('target', 14)}
          <span>AI investment memo &amp; actionable €5,000 trade plan</span>
        </span>
        <span class="panel-subtitle">Risk-sized against live €5,000 paper portfolio parameters</span>
      </div>
      <div class="panel-body research-section-body">
        <div class="research-thesis-grid">
          <div class="thesis-col-card bull">
            <div class="thesis-col-head">
              <span class="pos">Bull case</span>
              <span class="badge pos">${d.bullCase.length} factors</span>
            </div>
            <ul class="thesis-bullet-list">${bullHtml}</ul>
          </div>
          <div class="thesis-col-card bear">
            <div class="thesis-col-head">
              <span class="neg">Bear case</span>
              <span class="badge neg">${d.bearCase.length} risks</span>
            </div>
            <ul class="thesis-bullet-list">${bearHtml}</ul>
          </div>
        </div>

        <!-- Actionable €5,000 Trade Plan Bar -->
        <div class="trade-plan-bar">
          <div class="trade-plan-cell">
            <span class="trade-plan-label">Bias</span>
            <div><span class="${biasBadge.cls}">${biasBadge.label}</span></div>
          </div>
          <div class="trade-plan-cell">
            <span class="trade-plan-label">Entry zone</span>
            <span class="trade-plan-val">${escapeHtml(d.plan.entryZone)}</span>
          </div>
          <div class="trade-plan-cell">
            <span class="trade-plan-label">Invalidation SL</span>
            <span class="trade-plan-val neg">${escapeHtml(d.plan.stopLoss)}</span>
          </div>
          <div class="trade-plan-cell">
            <span class="trade-plan-label">Target 1</span>
            <span class="trade-plan-val pos">${escapeHtml(d.plan.target1)}</span>
          </div>
          <div class="trade-plan-cell">
            <span class="trade-plan-label">Target 2</span>
            <span class="trade-plan-val pos">${escapeHtml(d.plan.target2)}</span>
          </div>
          <div class="trade-plan-cell">
            <span class="trade-plan-label">R:R ratio</span>
            <span class="trade-plan-val gold">${escapeHtml(d.plan.rrRatio)}</span>
          </div>
          <div class="trade-plan-cell">
            <span class="trade-plan-label">Suggested allocation (€)</span>
            <span class="trade-plan-val gold">${escapeHtml(d.plan.allocationEur)}</span>
          </div>
        </div>
      </div>
    </div>

    <!-- 4. Ticker Catalysts & Knowledge Graph Memory -->
    <div class="research-bottom-grid">
      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">
            ${icon('newspaper', 14)}
            <span>Live ticker catalysts</span>
          </span>
          <span class="mono muted" style="font-size:11px;">${catalysts.length} scored headlines</span>
        </div>
        <div class="panel-body">
          <div class="research-news-list">${catalystsHtml}</div>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header">
          <span class="panel-title">
            ${icon('network', 14)}
            <span>Knowledge graph memory &amp; strategist note</span>
          </span>
          <span class="panel-subtitle">Temporal Graph-RAG</span>
        </div>
        <div class="panel-body research-memory-block">
          ${gmBlocks.join('')}
          ${llmMemoHtml}
        </div>
      </div>
    </div>
  `;
}

function renderRadarPanel() {
  const metaEl = document.getElementById('radar-meta-line');
  const themesEl = document.getElementById('radar-themes-bar');
  const gridEl = document.getElementById('radar-cards-grid');
  if (!gridEl) return;

  const radar = state.radar;
  if (!radar || !Array.isArray(radar.discoveries)) {
    gridEl.innerHTML = `<div class="empty-state">${
      state.radarLoading
        ? 'Scanning 10,338 SEC public companies and 12 causal supply-chain themes...'
        : 'Click "Scan global news" to discover hidden-gem stocks across 10,338 SEC issuers.'
    }</div>`;
    return;
  }

  const secTotal = Number(radar.sec_universe_size || 10338).toLocaleString('en-US');
  const scanned = Number(radar.scanned_headlines || 0);
  const llmTag = radar.llm_powered
    ? `LLM active (${radar.llm_provider})`
    : 'Causal Graph + SEC 10K';
  if (metaEl) {
    metaEl.textContent = `${secTotal} SEC stocks indexed · ${scanned} live headlines scanned · ${llmTag}`;
  }

  const themes = radar.active_themes || [];
  if (themesEl) {
    const allActive = state.radarThemeFilter === 'all' ? 'active' : '';
    const chips = [
      `<button class="radar-theme-chip ${allActive}" data-radar-theme="all" type="button">All themes (${radar.discoveries.length})</button>`,
      ...themes.map((t) => {
        const active = state.radarThemeFilter === t.name ? 'active' : '';
        const dotColor =
          t.sentiment > 0.08 ? 'var(--pos)' : t.sentiment < -0.08 ? 'var(--neg)' : 'var(--accent-gold)';
        return `<button class="radar-theme-chip ${active}" data-radar-theme="${escapeHtml(t.name)}" type="button">
          <span class="radar-theme-dot" style="background:${dotColor}"></span>
          <span>${escapeHtml(t.name)}</span>
          <span class="mono">${t.headline_count}</span>
        </button>`;
      }),
    ];
    themesEl.innerHTML = chips.join('');
  }

  let items = radar.discoveries || [];
  if (state.radarGemsOnly) {
    const gems = items.filter((d) => d.is_hidden_gem);
    if (gems.length) items = gems;
  }
  if (state.radarThemeFilter !== 'all') {
    items = items.filter((d) => d.theme === state.radarThemeFilter);
  }

  if (!items.length) {
    gridEl.innerHTML =
      '<div class="empty-state">No discoveries match the current filter. Toggle "Hidden gems only" or click "Scan global news".</div>';
    return;
  }

  const coreSet = new Set(UNIVERSE.map((u) => u.symbol));
  const liveDynamicSet = new Set((state.dynamicSymbols || []).map((d) => d.symbol));

  gridEl.innerHTML = items
    .slice(0, 10)
    .map((d) => {
      const sym = d.symbol;
      const isCore = coreSet.has(sym);
      const isPromoted = isCore || liveDynamicSet.has(sym) || Boolean(d.promoted_to_live);
      const dirCls = d.direction === 'SHORT' ? 'short' : 'long';
      const dirLbl = d.direction === 'SHORT' ? 'Short' : 'Long';
      const typeLbl =
        d.discovery_type === 'LLM_CONNECTION'
          ? 'LLM reasoning'
          : d.discovery_type === 'DIRECT_NEWS'
            ? 'Direct news'
            : `${d.order === 2 ? '2nd-order' : '1st-order'} ripple`;
      const gemBadge = d.is_hidden_gem ? '<span class="radar-badge gem">Hidden gem</span>' : '';
      const hlHtml = (d.trigger_headlines || [])
        .slice(0, 2)
        .map((h) => `<span>· ${escapeHtml(h)}</span>`)
        .join('');

      const promoteBtn = isCore
        ? `<button class="btn btn-sm" data-radar-open-desk="${escapeHtml(sym)}" type="button">${icon('activity', 12)} <span>Open in Desk</span></button>`
        : isPromoted
          ? `<button class="btn btn-sm" data-radar-open-desk="${escapeHtml(sym)}" type="button">${icon('check', 12)} <span>Live on Desk</span></button>
             <button class="btn btn-sm btn-ghost" data-radar-unpromote="${escapeHtml(sym)}" type="button" title="Remove from live pool">${icon('x', 12)}</button>`
          : `<button class="btn btn-sm" data-radar-promote="${escapeHtml(sym)}" type="button">${icon('plus', 12)} <span>Promote to Desk</span></button>`;

      return `
        <article class="radar-card">
          <div class="radar-card-top">
            <div class="radar-card-identity">
              <div class="radar-card-title-row">
                <span class="radar-card-ticker">${escapeHtml(sym)}</span>
                <span class="radar-badge ${dirCls}">${dirLbl}</span>
                <span class="radar-badge">${escapeHtml(typeLbl)}</span>
                ${gemBadge}
              </div>
              <span class="radar-card-company" title="${escapeHtml(d.company_name || sym)}">${escapeHtml(d.company_name || sym)} · CIK ${escapeHtml(d.cik || '--')}</span>
            </div>
            <div class="radar-conv-box">
              <div class="radar-conv-val">${Number(d.conviction_score || 0).toFixed(0)} / 100</div>
              <div class="radar-conv-lbl">Conviction</div>
            </div>
          </div>

          <div class="radar-quant-strip">
            <span>$${Number(d.price || 0).toFixed(2)}</span>
            <span class="${signClass(d.change_1d_pct)}">1D ${fmtPct(d.change_1d_pct)}</span>
            <span class="${signClass(d.change_5d_pct)}">5D ${fmtPct(d.change_5d_pct)}</span>
            <span class="${signClass(d.change_1m_pct)}">1M ${fmtPct(d.change_1m_pct)}</span>
            <span>Vol ${Number(d.volume_surge || 1).toFixed(2)}x</span>
          </div>

          <div class="radar-chain-box">
            <strong>${escapeHtml(d.theme || 'Causal theme')}:</strong> ${escapeHtml(d.causal_chain || '')}
          </div>

          ${hlHtml ? `<div class="radar-headlines">${hlHtml}</div>` : ''}

          <div class="radar-card-actions">
            <button class="btn btn-sm btn-primary" data-radar-research="${escapeHtml(sym)}" type="button">
              ${icon('fileSearch', 12)}
              <span>Deep research</span>
            </button>
            <div style="display:flex;gap:6px;align-items:center;">${promoteBtn}</div>
          </div>
        </article>
      `;
    })
    .join('');
}

async function triggerRadarScan() {
  state.radarLoading = true;
  const btn = document.getElementById('btn-radar-scan');
  if (btn) btn.disabled = true;
  renderRadarPanel();
  try {
    const res = await fetch('/api/radar/scan', { method: 'POST' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.radar = await res.json();
    showToast(`All-Seeing Radar scanned ${state.radar.sec_universe_size?.toLocaleString('en-US') || '10,338'} SEC stocks.`, 'success');
  } catch (err) {
    showToast(`Radar scan failed: ${err.message}`, 'error');
  } finally {
    state.radarLoading = false;
    if (btn) btn.disabled = false;
    renderRadarPanel();
  }
}

async function promoteRadarSymbol(symbol) {
  try {
    const res = await fetch(`/api/radar/promote/${encodeURIComponent(symbol)}`, { method: 'POST' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    showToast(`${symbol} promoted to live trading desk & autonomous pool.`, 'success');
    await fetchInitialState();
    populateSymbolSelects();
  } catch (err) {
    showToast(`Promote failed: ${err.message}`, 'error');
  }
}

async function unpromoteRadarSymbol(symbol) {
  try {
    const res = await fetch(`/api/radar/promote/${encodeURIComponent(symbol)}`, { method: 'DELETE' });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    showToast(`${symbol} removed from dynamic radar pool.`, 'info');
    await fetchInitialState();
    populateSymbolSelects();
  } catch (err) {
    showToast(`Remove failed: ${err.message}`, 'error');
  }
}

/* ==========================================================================
   Rendering: Live AI Mind, Thought Ribbon & Knowledge Graph Inspector
   ========================================================================== */

function fmtThoughtStage(stage) {
  const map = {
    CAUSAL_LINK: 'Causal link',
    RADAR_PROMOTE: 'Radar promote',
    SIGNAL_EVAL: 'Signal eval',
    EV_GATE: 'EV gate',
    LLM_REVIEW: 'LLM review',
    PAPER_EXEC: 'Paper exec',
    BAYESIAN_LEARN: 'Bayesian learn',
    NEWS_SCAN: 'News scan',
  };
  return map[stage] || stage || 'Oculus';
}

function fmtTimeMs(ts) {
  if (!ts) return '--:--:--';
  const d = new Date(Number(ts) * 1000);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  const ss = String(d.getSeconds()).padStart(2, '0');
  return `${hh}:${mm}:${ss}`;
}

function renderDeskThoughtRibbon() {
  const stageEl = document.getElementById('desk-thought-stage');
  const textEl = document.getElementById('desk-thought-text');
  const timeEl = document.getElementById('desk-thought-time');
  const latest = (state.thoughtStream || [])[0];
  if (!latest) return;
  if (stageEl) {
    stageEl.textContent = fmtThoughtStage(latest.stage);
    stageEl.className = `thought-stage-pill ${latest.sentiment || 'gold'}`;
  }
  if (textEl) {
    textEl.textContent = latest.headline + (latest.detail ? ` — ${latest.detail}` : '');
    textEl.title = textEl.textContent;
  }
  if (timeEl) {
    timeEl.textContent = fmtTimeMs(latest.timestamp);
  }
}

function formatThoughtDetailHtml(detail) {
  if (!detail) return '';
  const text = String(detail).trim();
  const match = text.match(/^(Why [^:]+:)\s*(.*)$/i);
  if (match) {
    return `<div class="thought-card-detail"><span class="thought-why-label">${escapeHtml(match[1])}</span> ${escapeHtml(match[2])}</div>`;
  }
  return `<div class="thought-card-detail">${escapeHtml(text)}</div>`;
}

function renderMindThoughtFeed() {
  const feedEl = document.getElementById('mind-thought-feed');
  const countEl = document.getElementById('mind-stream-count');
  if (!feedEl) return;

  const all = state.thoughtStream || [];
  const filtered =
    state.thoughtStageFilter === 'all'
      ? all
      : all.filter((ev) => ev.stage === state.thoughtStageFilter);

  const totalSession = Math.max(Number(state.totalThoughtsCount || 0), all.length);
  if (countEl) {
    if (state.thoughtStageFilter === 'all') {
      countEl.textContent =
        totalSession > filtered.length
          ? `${filtered.length} shown · ${totalSession} total`
          : `${totalSession} ${totalSession === 1 ? 'thought' : 'thoughts'}`;
    } else {
      countEl.textContent = `${filtered.length} matching · ${totalSession} total`;
    }
  }
  if (!filtered.length) {
    feedEl.innerHTML =
      '<div class="empty-state">Monitoring live global news wires, 10,338 SEC issuers, and market regimes...</div>';
    return;
  }

  feedEl.innerHTML = filtered
    .slice(0, 80)
    .map((ev) => {
      const sentCls = ev.sentiment || 'neutral';
      const symChip = ev.symbol
        ? `<button class="thought-sym-btn" data-thought-sym="${escapeHtml(ev.symbol)}" type="button">${escapeHtml(ev.symbol)}</button>`
        : '';
      return `
        <article class="thought-card ${sentCls}">
          <div class="thought-card-top">
            <div class="thought-card-meta">
              <span class="thought-stage-pill ${sentCls}">${escapeHtml(fmtThoughtStage(ev.stage))}</span>
              ${symChip}
            </div>
            <span class="mono muted" style="font-size:10.5px;">${fmtTimeMs(ev.timestamp)}</span>
          </div>
          <div class="thought-card-headline">${escapeHtml(ev.headline || '')}</div>
          ${formatThoughtDetailHtml(ev.detail)}
        </article>
      `;
    })
    .join('');
}

function renderMindNodeInspector(node, neighbors = [], edges = []) {
  const box = document.getElementById('mind-node-inspector');
  if (!box) return;
  if (!node) {
    box.innerHTML =
      '<span class="muted">Hover any News, Theme, or Stock card to spotlight the full chain and see why the AI connected them. Click any stock to open Deep Research or trade on Desk.</span>';
    return;
  }

  const typeLabelMap = {
    NewsEvent: 'Live news',
    Theme: 'AI connection',
    Symbol: 'Impacted stock',
    TradeDecision: 'Paper trade',
  };
  const typeLabel = typeLabelMap[node.type] || node.type || 'Entity';
  const dirPill =
    node.direction === 'LONG'
      ? '<span class="thought-stage-pill pos">LONG bias</span>'
      : node.direction === 'SHORT'
        ? '<span class="thought-stage-pill neg">SHORT bias</span>'
        : '';
  const convPill =
    Number.isFinite(Number(node.conviction)) && Number(node.conviction) > 0
      ? `<span class="mono muted" style="font-size:11px;">Conviction ${Math.round(Number(node.conviction))}/100</span>`
      : '';

  const whyText = node.why || '';
  const connText = neighbors
    .slice(0, 5)
    .map((n) => n.shortLabel || n.label)
    .filter(Boolean)
    .join(' → ');

  let actionsHtml = '';
  if (node.type === 'Symbol') {
    const sym = node.label;
    const isLive = Boolean(SYMBOL_MAP[sym]);
    actionsHtml = `
      <div style="display:flex;gap:8px;align-items:center;flex-shrink:0;">
        <button class="btn btn-sm btn-primary" data-mind-research="${escapeHtml(sym)}" type="button">${icon('fileSearch', 12)} <span>Deep research</span></button>
        ${
          isLive
            ? `<button class="btn btn-sm" data-mind-desk="${escapeHtml(sym)}" type="button">${icon('activity', 12)} <span>Open in Desk</span></button>`
            : `<button class="btn btn-sm" data-mind-promote="${escapeHtml(sym)}" type="button">${icon('plus', 12)} <span>Promote to Desk</span></button>`
        }
      </div>
    `;
  }

  box.innerHTML = `
    <div style="display:flex;flex-direction:column;gap:4px;min-width:0;flex:1;">
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
        <span class="thought-stage-pill gold">${escapeHtml(typeLabel)}</span>
        <strong style="color:var(--text-primary);">${escapeHtml(node.label)}${node.companyName ? ` · ${escapeHtml(node.companyName)}` : ''}</strong>
        ${dirPill}
        ${convPill}
        <span class="mono muted" style="font-size:11px;">${edges.length} ${edges.length === 1 ? 'link' : 'links'}</span>
      </div>
      ${
        whyText
          ? `<div class="mind-why-callout"><span class="thought-why-label">Why the AI connected this:</span> ${escapeHtml(whyText)}</div>`
          : connText
            ? `<span class="muted" style="font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">Connected chain: ${escapeHtml(connText)}</span>`
            : ''
      }
    </div>
    ${actionsHtml}
  `;
}

function renderMindView() {
  const statsEl = document.getElementById('mind-graph-stats');
  const topo = state.graphTopology || { nodes: [], edges: [], total_nodes: 0, total_edges: 0 };
  if (statsEl) {
    const nTot = topo.total_nodes || topo.nodes.length || 0;
    const eTot = topo.total_edges || topo.edges.length || 0;
    const isConstellation = mindGraph?.mode === 'constellation';
    statsEl.textContent = isConstellation
      ? `Constellation overview · ${nTot} nodes · ${eTot} edges in SQLite Graph-RAG`
      : `Read left → right: News → AI link → Stocks · ${nTot} nodes · ${eTot} links`;
  }
  if (mindGraph) {
    mindGraph.updateData(topo, state.signals, state.dynamicSymbols, state.radar);
  }
  renderMindThoughtFeed();
}

function renderResearchView() {
  renderResearchQuickPills();
  renderRadarPanel();
  renderResearchScreener();
  renderResearchDossier();
}

/* ==========================================================================
   Rendering: View 3 — Experiment (All-Seeing Eye Command Center)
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

  // Temporal Knowledge Graph Memory Footer
  const kg = state.memoryGraph;
  setText('kg-nodes', kg?.total_nodes ?? 0);
  setText('kg-edges', kg?.total_edges ?? 0);
  const lessonsCount =
    kg?.nodes_by_type?.Lesson ??
    (Array.isArray(kg?.recent_lessons) ? kg.recent_lessons.length : 0);
  setText('kg-lessons', lessonsCount);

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

  // 6. v4.0 Institutional TCA, Self-Diagnostics & Live Alerts
  const diag = state.diagnostics;
  const tca = diag?.tca;
  const notif = state.notifications;

  const alertsBadge = document.getElementById('exp-alerts-status');
  if (alertsBadge) {
    const ch = [];
    if (notif?.discord_configured) ch.push('Discord');
    if (notif?.telegram_configured) ch.push('Telegram');
    if (ch.length) {
      alertsBadge.className = 'badge pos';
      alertsBadge.textContent = `Alerts: ${ch.join(' + ')} (${notif?.sent_count || 0} sent)`;
    } else {
      alertsBadge.className = 'badge';
      alertsBadge.textContent = 'Alerts: Local UI only';
    }
  }

  if (tca) {
    setText('tca-volume', fmtCcy(Number(tca.total_volume_traded || 0)));
    setText('tca-slip-bps', `${Number(tca.avg_slippage_bps || 0).toFixed(2)} bps`);
    setText('tca-fee-bps', `${Number(tca.avg_fee_bps || 0).toFixed(2)} bps`);
    setText(
      'tca-drag',
      `${fmtCcy(Number(tca.total_execution_drag || 0))} (${Number(tca.drag_pct_of_capital || 0).toFixed(2)}%)`
    );
  }

  const closedCnt = Number(diag?.closed_trades || 0);
  setText('tca-closed-count', `${closedCnt} closed ${closedCnt === 1 ? 'trade' : 'trades'}`);

  const optCount = Object.keys(state.optionsFlow || {}).length;
  setText('tca-options-count', `Options flow: ${optCount} ${optCount === 1 ? 'equity' : 'equities'} cached`);

  const agTbody = document.getElementById('tca-agent-tbody');
  if (agTbody) {
    const rows = Array.isArray(diag?.agent_attribution) ? diag.agent_attribution : [];
    if (!rows.length) {
      agTbody.innerHTML =
        '<tr><td colspan="4" class="empty-state">Closed paper trades will populate per-agent attribution automatically.</td></tr>';
    } else {
      agTbody.innerHTML = rows
        .map((r) => {
          const pnl = Number(r.attributed_pnl || 0);
          const cls = pnl > 0 ? 'pos' : pnl < 0 ? 'neg' : 'secondary';
          const meta = AGENTS_META.find((a) => a.key === r.agent);
          return `
            <tr>
              <td>${escapeHtml(meta ? meta.name : r.agent)}</td>
              <td class="right mono muted">${r.trades}</td>
              <td class="right mono">${Number(r.win_rate_pct || 0).toFixed(1)}%</td>
              <td class="right mono ${cls}">${fmtCcy(pnl, true)}</td>
            </tr>
          `;
        })
        .join('');
    }
  }

  const recsEl = document.getElementById('tca-recs-list');
  if (recsEl) {
    const recs = Array.isArray(diag?.recommendations) ? diag.recommendations : [];
    if (recs.length) {
      recsEl.innerHTML = recs
        .map((r) => `<div class="tca-rec-item">${escapeHtml(r)}</div>`)
        .join('');
    }
  }

  const sessEl = document.getElementById('tca-session-chips');
  if (sessEl) {
    const sessions = Array.isArray(diag?.session_breakdown) ? diag.session_breakdown : [];
    const sectors = Array.isArray(diag?.sector_breakdown) ? diag.sector_breakdown.slice(0, 4) : [];
    const chips = [
      ...sessions.map((s) => {
        const pnl = Number(s.net_pnl || 0);
        const cls = pnl > 0 ? 'pos' : pnl < 0 ? 'neg' : 'secondary';
        return `<span class="tca-session-chip"><span>${escapeHtml(s.session)}</span><strong class="mono ${cls}">${fmtCcy(pnl, true)}</strong></span>`;
      }),
      ...sectors.map((s) => {
        const pnl = Number(s.net_pnl || 0);
        const cls = pnl > 0 ? 'pos' : pnl < 0 ? 'neg' : 'secondary';
        return `<span class="tca-session-chip"><span>${escapeHtml(s.sector)}</span><strong class="mono ${cls}">${fmtCcy(pnl, true)}</strong></span>`;
      }),
    ];
    sessEl.innerHTML = chips.join('');
  }

  const makerBadge = document.getElementById('tca-maker-badge');
  if (makerBadge && state.limitRouter) {
    const lr = state.limitRouter;
    const fills = Number(lr.maker_fills || 0);
    const pend = Number(lr.pending_count || 0);
    const saved = Number(lr.total_bps_saved || 0);
    makerBadge.textContent = fills > 0
      ? `Quarter-Kelly & Maker Router · ${fills} maker fills (${saved.toFixed(1)} bps saved)`
      : pend > 0
        ? `Quarter-Kelly & Maker Router · ${pend} resting limit`
        : 'Quarter-Kelly & Passive Maker Router · Active';
  }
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
  setChk('cfg-extended-hours', cfg.trade_extended_hours ?? true);
  setChk('cfg-auto-promote', cfg.auto_promote_discoveries ?? true);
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

function renderWalkForwardResult(wf) {
  if (!wf || typeof wf !== 'object') return;
  if (wf.full_backtest) {
    renderBacktestResult(wf.full_backtest);
  }
  const badge = document.getElementById('wf-verdict-badge');
  if (badge) {
    const v = String(wf.verdict || 'NEEDS_MORE_DATA');
    const cls = v === 'ROBUST' ? 'pos' : v === 'PROMISING' ? 'gold' : v === 'FRAGILE' ? 'neg' : '';
    badge.className = `badge ${cls}`.trim();
    badge.textContent = v.replaceAll('_', ' ');
  }
  const setVal = (id, text, cls = '') => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.className = `mini-kpi-val mono ${cls}`.trim();
  };
  const dsrPct = Number(wf.deflated_sharpe_prob ?? 0.5) * 100;
  const eff = Number(wf.walk_forward?.walk_forward_efficiency ?? 0);
  const mc = wf.monte_carlo || {};
  const probProf = Number(mc.prob_profit_pct ?? 50);
  const dd95 = Math.abs(Number(mc.p95_tail_max_dd_pct ?? 0));

  setVal('wf-dsr', `${dsrPct.toFixed(1)}%`, dsrPct >= 70 ? 'pos' : dsrPct < 45 ? 'neg' : 'gold');
  setVal('wf-eff', `${eff.toFixed(2)}x`, eff >= 0.5 ? 'pos' : eff < 0 ? 'neg' : 'gold');
  setVal('wf-mc-prob', `${probProf.toFixed(1)}%`, probProf >= 60 ? 'pos' : probProf < 45 ? 'neg' : 'gold');
  setVal('wf-mc-dd95', `-${dd95.toFixed(2)}%`, dd95 <= 8 ? 'gold' : 'neg');

  const tbody = document.getElementById('wf-folds-tbody');
  if (tbody) {
    const folds = Array.isArray(wf.walk_forward?.folds) ? wf.walk_forward.folds : [];
    if (!folds.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-state">Insufficient bars for multi-fold walk-forward split.</td></tr>';
    } else {
      tbody.innerHTML = folds
        .map(
          (f) => `
          <tr>
            <td class="mono">Fold #${f.fold}</td>
            <td class="right mono muted">${f.bars}</td>
            <td class="right mono ${signClass(f.return_pct)}">${fmtPct(f.return_pct)}</td>
            <td class="right mono ${signClass(f.buy_and_hold_pct)}">${fmtPct(f.buy_and_hold_pct)}</td>
            <td class="right mono ${signClass(f.alpha_pct)}">${fmtPct(f.alpha_pct)}</td>
            <td class="right mono">${Number(f.sharpe || 0).toFixed(2)}</td>
            <td class="right mono muted">${f.trades}</td>
          </tr>
        `
        )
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
    renderDeskThoughtRibbon();
    renderConsensusCard();
    renderOrderbook();
    renderCompactFeed();
    renderDockPositions();
    renderDockEquity();
    updateOrderTicketPreview();
    updateCandlestickChart();
  } else if (state.activeView === 'mind') {
    renderMindView();
  } else if (state.activeView === 'research') {
    renderResearchQuickPills();
    renderRadarPanel();
    renderResearchScreener();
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

  if (mindGraph) {
    mindGraph.setVisible(viewId === 'mind');
  }

  if (viewId === 'research') {
    fetchResearchScreener();
    if (!state.radar) {
      fetch('/api/radar/discoveries')
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          if (d) {
            state.radar = d;
            renderRadarPanel();
          }
        })
        .catch(() => {});
    }
    if (!state.researchInitialized) {
      fetchResearchDossier('NVDA', false);
    } else {
      renderResearchView();
    }
  }
  if (viewId === 'experiment') fetchAuditLog();
  if (viewId === 'news') fetchFullNews();
  if (viewId === 'ledger') fetchFullTrades();

  renderAll();

  // Trigger canvas resize on newly visible views
  requestAnimationFrame(() => {
    if (viewId === 'desk') {
      candleChart?.resize();
      if (state.activeDock === 'equity') equityChart?.resize();
    } else if (viewId === 'mind') {
      mindGraph?.setVisible(true);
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

  // Institutional Equity Deep Research Controls
  document.getElementById('research-quick-pills')?.addEventListener('click', (e) => {
    const pill = e.target.closest('[data-research-ticker]');
    if (!pill) return;
    const sym = pill.dataset.researchTicker;
    const force = Boolean(document.getElementById('research-force-refresh')?.checked);
    fetchResearchDossier(sym, force);
  });

  document.getElementById('research-search-form')?.addEventListener('submit', (e) => {
    e.preventDefault();
    const input = document.getElementById('research-symbol-input');
    const raw = (input?.value || state.researchSymbol || 'NVDA').trim().toUpperCase();
    const force = Boolean(document.getElementById('research-force-refresh')?.checked);
    fetchResearchDossier(raw, force);
  });

  document.getElementById('btn-export-research')?.addEventListener('click', exportResearchDossier);

  document.getElementById('btn-refresh-screener')?.addEventListener('click', async () => {
    await fetchResearchScreener();
    showToast('Equity conviction screener refreshed.', 'info');
  });

  document.getElementById('research-screener-tbody')?.addEventListener('click', (e) => {
    const row = e.target.closest('[data-screener-symbol]');
    if (!row) return;
    const sym = row.dataset.screenerSymbol;
    const force = Boolean(document.getElementById('research-force-refresh')?.checked);
    fetchResearchDossier(sym, force);
  });

  // All-Seeing Eye 10,338-Stock Radar controls
  document.getElementById('btn-radar-scan')?.addEventListener('click', triggerRadarScan);
  document.getElementById('radar-gems-only')?.addEventListener('change', (e) => {
    state.radarGemsOnly = Boolean(e.target.checked);
    renderRadarPanel();
  });
  document.getElementById('radar-themes-bar')?.addEventListener('click', (e) => {
    const chip = e.target.closest('[data-radar-theme]');
    if (!chip) return;
    state.radarThemeFilter = chip.dataset.radarTheme || 'all';
    renderRadarPanel();
  });
  document.getElementById('radar-cards-grid')?.addEventListener('click', (e) => {
    const resBtn = e.target.closest('[data-radar-research]');
    if (resBtn) {
      const sym = resBtn.dataset.radarResearch;
      fetchResearchDossier(sym, false);
      document.getElementById('research-dossier-container')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      return;
    }
    const promBtn = e.target.closest('[data-radar-promote]');
    if (promBtn) {
      promoteRadarSymbol(promBtn.dataset.radarPromote);
      return;
    }
    const unpromBtn = e.target.closest('[data-radar-unpromote]');
    if (unpromBtn) {
      unpromoteRadarSymbol(unpromBtn.dataset.radarUnpromote);
      return;
    }
    const deskBtn = e.target.closest('[data-radar-open-desk]');
    if (deskBtn) {
      selectSymbol(deskBtn.dataset.radarOpenDesk);
      switchView('desk');
    }
  });

  // Live Mind & Knowledge Graph Controls + Desk Thought Ribbon
  document.getElementById('btn-open-mind-from-desk')?.addEventListener('click', () => {
    switchView('mind');
  });
  document.getElementById('mind-graph-filters')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-graph-mode]');
    if (!btn) return;
    document.querySelectorAll('#mind-graph-filters .seg-pill').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    mindGraph?.setMode(btn.dataset.graphMode || 'flow');
    renderMindView();
  });
  document.getElementById('mind-stage-filters')?.addEventListener('click', (e) => {
    const chip = e.target.closest('[data-thought-stage]');
    if (!chip) return;
    document.querySelectorAll('#mind-stage-filters .radar-theme-chip').forEach((c) => c.classList.remove('active'));
    chip.classList.add('active');
    state.thoughtStageFilter = chip.dataset.thoughtStage || 'all';
    renderMindThoughtFeed();
  });
  document.getElementById('mind-thought-feed')?.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-thought-sym]');
    if (!btn) return;
    const sym = btn.dataset.thoughtSym;
    if (SYMBOL_MAP[sym]) {
      selectSymbol(sym, true);
    } else {
      switchView('research');
      fetchResearchDossier(sym, false);
    }
  });
  document.getElementById('mind-node-inspector')?.addEventListener('click', (e) => {
    const resBtn = e.target.closest('[data-mind-research]');
    if (resBtn) {
      switchView('research');
      fetchResearchDossier(resBtn.dataset.mindResearch, false);
      return;
    }
    const deskBtn = e.target.closest('[data-mind-desk]');
    if (deskBtn) {
      selectSymbol(deskBtn.dataset.mindDesk, true);
      return;
    }
    const promBtn = e.target.closest('[data-mind-promote]');
    if (promBtn) {
      promoteRadarSymbol(promBtn.dataset.mindPromote);
    }
  });

  // Global 10,338 SEC Stock Instant Search inside Watchlist Sidebar
  let secSearchTimer = null;
  const secInput = document.getElementById('global-sec-search');
  const secDrop = document.getElementById('global-sec-dropdown');
  if (secInput && secDrop) {
    secInput.addEventListener('input', () => {
      const q = secInput.value.trim();
      clearTimeout(secSearchTimer);
      if (!q) {
        secDrop.hidden = true;
        secDrop.innerHTML = '';
        return;
      }
      secSearchTimer = setTimeout(async () => {
        try {
          const res = await fetch(`/api/radar/search?q=${encodeURIComponent(q)}&limit=10`);
          if (!res.ok) return;
          const data = await res.json();
          const hits = data.matches || [];
          if (!hits.length) {
            secDrop.innerHTML = '<div class="empty-state" style="padding:10px;font-size:11px;">No SEC stock match</div>';
            secDrop.hidden = false;
            return;
          }
          secDrop.innerHTML = hits
            .map(
              (h) => `
              <button class="global-sec-item" data-sec-add="${escapeHtml(h.symbol)}" type="button">
                <span class="global-sec-item-main">
                  <span class="global-sec-item-tk">${escapeHtml(h.symbol)}</span>
                  <span class="global-sec-item-name">${escapeHtml(h.company_name)}</span>
                </span>
                <span class="global-sec-item-act">${SYMBOL_MAP[h.symbol] ? 'Open' : '+ Trade'}</span>
              </button>`
            )
            .join('');
          secDrop.hidden = false;
        } catch {
          // ignore transient search errors
        }
      }, 180);
    });

    secDrop.addEventListener('click', async (e) => {
      const item = e.target.closest('[data-sec-add]');
      if (!item) return;
      const sym = item.dataset.secAdd;
      secDrop.hidden = true;
      secInput.value = '';
      if (!SYMBOL_MAP[sym]) {
        await promoteRadarSymbol(sym);
      }
      selectSymbol(sym, true);
    });

    document.addEventListener('click', (e) => {
      if (!e.target.closest('.global-sec-search-wrap')) {
        secDrop.hidden = true;
      }
    });
  }

  // Experiment Command Center Actions
  document.getElementById('btn-exp-report-md')?.addEventListener('click', () => {
    downloadExperimentReport('markdown');
  });
  document.getElementById('btn-exp-report-json')?.addEventListener('click', () => {
    downloadExperimentReport('json');
  });
  document.getElementById('btn-exp-audit-jsonl')?.addEventListener('click', () => {
    window.location.href = '/api/experiment/audit-jsonl';
  });
  document.getElementById('btn-exp-verify-script')?.addEventListener('click', () => {
    window.location.href = '/api/experiment/verify-script';
  });
  document.getElementById('btn-exp-verify-chain')?.addEventListener('click', verifyAuditChain);
  document.getElementById('btn-exp-test-alert')?.addEventListener('click', async () => {
    const btn = document.getElementById('btn-exp-test-alert');
    if (btn) btn.disabled = true;
    try {
      const res = await apiPost('/api/notifications/test', {});
      if (res?.status) state.notifications = res.status;
      renderExperiment();
      showToast(res?.message || (res?.ok ? 'Test alert sent.' : 'Alerts not configured.'), res?.ok ? 'success' : 'info');
    } catch (err) {
      showToast(`Alert test failed: ${err.message}`, 'error');
    } finally {
      if (btn) btn.disabled = false;
    }
  });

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
      trade_extended_hours: Boolean(document.getElementById('cfg-extended-hours')?.checked),
      auto_promote_discoveries: Boolean(document.getElementById('cfg-auto-promote')?.checked),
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
      symbol: document.getElementById('bt-symbol')?.value || 'NVDA',
      timeframe: document.getElementById('bt-timeframe')?.value || '1h',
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

  document.getElementById('btn-run-walkforward')?.addEventListener('click', async () => {
    const btn = document.getElementById('btn-run-walkforward');
    if (state.backtestLoading) return;
    state.backtestLoading = true;
    if (btn) {
      btn.disabled = true;
      btn.innerHTML = `${icon('refresh', 15)}<span>Validating OOS + 500x MC...</span>`;
    }
    const rawFee = document.getElementById('bt-fee')?.value;
    const parsedFee =
      rawFee !== undefined && rawFee !== '' && Number.isFinite(Number(rawFee)) ? Number(rawFee) : 6.0;
    const req = {
      symbol: document.getElementById('bt-symbol')?.value || 'NVDA',
      timeframe: document.getElementById('bt-timeframe')?.value || '1h',
      initial_capital: Number(document.getElementById('bt-capital')?.value) || 5000,
      entry_threshold: Number(document.getElementById('bt-threshold')?.value) || 32,
      risk_per_trade_pct: Number(document.getElementById('bt-risk')?.value) || 1.0,
      fee_bps: parsedFee,
      allow_shorting: Boolean(document.getElementById('bt-shorting')?.checked),
    };
    try {
      const wf = await apiPost('/api/backtest/walk-forward', req);
      if (!wf || !wf.monte_carlo) {
        throw new Error(wf?.detail || 'Invalid walk-forward response.');
      }
      renderWalkForwardResult(wf);
      showToast(`Walk-Forward & 500-path Monte-Carlo complete (${wf.verdict}) for ${wf.symbol}.`, 'success');
    } catch (err) {
      showToast(`Walk-Forward failed: ${err?.message || 'Unable to run validation.'}`, 'error');
    } finally {
      state.backtestLoading = false;
      if (btn) {
        btn.disabled = false;
        btn.innerHTML = `${icon('shieldCheck', 15)}<span>Walk-Forward + Monte-Carlo</span>`;
      }
    }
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

  const mindCanvas = document.getElementById('mind-graph-canvas');
  if (mindCanvas) {
    mindGraph = new OculusGraphCanvas(
      mindCanvas,
      (node, neighbors, edges) => {
        renderMindNodeInspector(node, neighbors, edges);
      },
      (node, neighbors, edges) => {
        renderMindNodeInspector(node, neighbors, edges);
      }
    );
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
