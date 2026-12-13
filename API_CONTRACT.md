# Meridian Quantitative Trading Desk — Internal Module & API Contract

All modules share Pydantic models from `backend/models.py` and universe specs from `backend/config.py`.

## 1. Python Module Interfaces

### `backend/data/market_feed.py` — `class MarketFeed`
- `async def initialize(self) -> None`: Preload initial candles (`5m` default + `1m`), ticks, and orderbooks for all universe symbols.
- `async def close(self) -> None`: Close async `httpx.AsyncClient`.
- `async def refresh_ticks_and_books(self) -> dict[str, MarketTick]`: Fetch live ticks and L2 orderbooks for crypto (Coinbase Exchange primary + Kraken cross-venue) and quotes for equities (Yahoo Finance). Updates internal caches `self.ticks`, `self.orderbooks`.
- `async def refresh_candles(self, timeframe: Timeframe = "5m") -> None`: Refresh OHLCV candle caches for active symbols.
- `async def fetch_candles(self, symbol: str, timeframe: Timeframe = "5m", limit: int = 240) -> list[Candle]`: Fetch real OHLCV candles from Coinbase Exchange (for crypto) or Yahoo Finance (for equities or fallback), sorted oldest->newest.
- `def get_tick(self, symbol: str) -> MarketTick | None`
- `def get_orderbook(self, symbol: str) -> OrderBook | None`
- `def get_cached_candles(self, symbol: str, timeframe: Timeframe = "5m") -> list[Candle]`
- `def get_all_ticks(self) -> dict[str, MarketTick]`
- `def get_avg_latency_ms(self) -> float`

### `backend/news/sentiment_engine.py` — `class NewsSentimentEngine`
- `async def refresh_news(self) -> list[NewsItem]`: Poll all RSS feeds from `NEWS_RSS_FEEDS`, deduplicate, score financial NLP sentiment, tag symbols, classify impact/category, update rolling time-decayed `SymbolSentiment` per symbol.
- `async def close(self) -> None`
- `def get_news(self, symbol: str | None = None, limit: int = 80) -> list[NewsItem]` (newest first)
- `def get_symbol_sentiment(self, symbol: str) -> SymbolSentiment`
- `def get_all_sentiments(self) -> dict[str, SymbolSentiment]`

### `backend/data/storage.py` — `class MeridianStorage`
- `__init__(self, db_path: Path = DB_PATH)` — initializes SQLite tables (`trades`, `equity_curve`, `positions`, `news`, `kv_state`).
- `save_trade(self, trade: TradeRecord) -> None`
- `load_trades(self, limit: int = 250) -> list[TradeRecord]`
- `save_equity_point(self, point: EquityPoint) -> None`
- `load_equity_curve(self, limit: int = 500) -> list[EquityPoint]`
- `save_positions(self, positions: dict[str, Position]) -> None`
- `load_positions(self) -> dict[str, Position]`
- `save_kv(self, key: str, value: Any) -> None`
- `load_kv(self, key: str, default: Any = None) -> Any`
- `clear_paper_account(self) -> None` (resets trades, equity_curve, positions, account cash state)

### `backend/strategies/ensemble.py` — `class AlphaEnsemble`
- `def evaluate(self, symbol: str, candles: list[Candle], tick: MarketTick | None, orderbook: OrderBook | None, sentiment: SymbolSentiment | None, btc_candles: list[Candle] | None, config: BotConfig) -> CompositeSignal`
- Evaluates all 6 agents (`trend`, `mean_reversion`, `microstructure`, `news_sentiment`, `vol_breakout`, `cross_asset`), detects `MarketRegime`, applies regime-adaptive weight multipliers to `config.strategy_weights`, computes `composite_score` in `[-100, +100]`, action (`STRONG_BUY`, `BUY`, `HOLD`, `SELL`, `STRONG_SELL`), ATR-based `stop_loss` & `take_profit`, and full `AgentVote` list.

### `backend/backtest/engine.py` — `class BacktestEngine`
- `def run(self, req: BacktestRequest, candles: list[Candle], btc_candles: list[Candle] | None = None) -> BacktestResult`
- Strictly zero-lookahead: at bar `i`, only slices `candles[:i+1]` are seen; entry executes at bar `i` close (or next bar open with simulated spread/slippage + fee).

### `backend/execution/risk.py` — `class RiskManager`
- `def compute_position_size(self, nav: float, cash: float, entry_price: float, stop_loss: float, signal_confidence: float, current_gross_exposure: float, config: BotConfig) -> float`
- `def evaluate_risk_state(self, nav: float, day_start_nav: float, peak_nav: float, positions: dict[str, Position], kill_switch_active: bool, config: BotConfig) -> RiskState`
- `def can_open_position(self, symbol: str, notional: float, risk_state: RiskState, positions: dict[str, Position], config: BotConfig) -> tuple[bool, str]`

### `backend/execution/broker.py` — `class PaperBroker`
- Holds cash, initial_capital, peak_nav, day_start_nav, positions, trades, equity_curve, cooldowns.
- `open_position(...) -> TradeRecord | None` (walks live L2 orderbook if available for realistic slippage, applies fees)
- `close_position(...) -> TradeRecord | None`
- `update_marks_and_check_exits(ticks, orderbooks, signals, config) -> list[TradeRecord]` (updates unrealized PnL, updates trailing stops, executes SL/TP/trailing-stop exits)
- `flatten_all(ticks, orderbooks, action="KILL_SWITCH") -> list[TradeRecord]`
- `get_metrics() -> PerformanceMetrics`

---

## 2. REST & WebSocket API Contract (`http://localhost:8000`)

### WebSocket: `ws://<host>/ws/stream`
Sends JSON frames every ~1.5s (and immediately upon trade execution or control toggle):
```json
{
  "type": "state_snapshot",
  "timestamp": 1765634000.0,
  "server_uptime_s": 120.5,
  "avg_latency_ms": 84.2,
  "config": { ...BotConfig },
  "metrics": { ...PerformanceMetrics },
  "risk": { ...RiskState },
  "ticks": { "BTC-USD": { ...MarketTick }, ... },
  "signals": { "BTC-USD": { ...CompositeSignal }, ... },
  "sentiments": { "BTC-USD": { ...SymbolSentiment }, ... },
  "positions": [ { ...Position } ],
  "recent_trades": [ { ...TradeRecord } ],
  "equity_curve": [ { ...EquityPoint } ],
  "recent_news": [ { ...NewsItem } ],
  "decision_log": [ { ...DecisionLogEntry } ],
  "agent_stats": {
    "trend": { "display_name": "Trend & Momentum", "avg_abs_score": 0.42, "trades_led": 3, "win_rate_pct": 66.7 },
    ...
  }
}
```

### REST Endpoints
- `GET /` -> serves `frontend/index.html`
- `GET /static/*` -> serves `frontend/*` (css, js, assets)
- `GET /api/health` -> `{"status": "ok", "uptime_s": ..., "symbols": 10}`
- `GET /api/state` -> same full JSON snapshot as WebSocket `state_snapshot`
- `GET /api/candles/{symbol}?timeframe=5m&limit=200` -> `{"symbol": ..., "timeframe": ..., "candles": [...], "indicators": {"ema_9": [...], "ema_21": [...], "ema_55": [...], "vwap": [...], "bb_upper": [...], "bb_lower": [...]}}`
- `GET /api/orderbook/{symbol}` -> `OrderBook` JSON
- `GET /api/news?symbol=BTC-USD&limit=80` -> `{"items": [...NewsItem], "sentiments": {...}}`
- `GET /api/trades?limit=250` -> `{"trades": [...TradeRecord]}`
- `POST /api/order` (body: `ManualOrderRequest`) -> `{"ok": true, "trade": {...}, "message": "..."}`
- `POST /api/positions/{symbol}/close` -> `{"ok": true, "trade": {...}}`
- `POST /api/bot/toggle` (body: `{"autonomous_enabled": true|false}`) -> `{"ok": true, "config": {...}}`
- `POST /api/bot/kill` (body: `{"activate": true|false}`) -> `{"ok": true, "closed_trades": [...], "risk": {...}}`
- `POST /api/bot/config` (body: partial or full `BotConfig` dict) -> `{"ok": true, "config": {...}}`
- `POST /api/bot/reset` (body: `{"initial_capital": 100000.0}`) -> `{"ok": true, "metrics": {...}}`
- `POST /api/backtest` (body: `BacktestRequest`) -> `BacktestResult` JSON
