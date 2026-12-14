"""Autonomous trading coordinator orchestrating market data, news NLP sentiment,
multi-agent alpha ensemble, risk management, paper execution, persistence,
backtesting, and real-time WebSocket state streaming.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections import deque
from typing import Any

from fastapi import WebSocket

from backend.ai.adaptive_brain import MeridianAIBrain
from backend.ai.llm_strategist import LLMStrategist
from backend.ai.memory_graph import TemporalMemoryGraph
from backend.ai.omniscience_radar import OmniscienceRadar
from backend.backtest.engine import BacktestEngine
from backend.config import (
    CRYPTO_SYMBOLS,
    DB_PATH,
    DEFAULT_STRATEGY_WEIGHTS,
    EQUITY_SYMBOLS,
    MAX_DYNAMIC_POOL,
    PAPER_TRADING_ONLY,
    SYMBOL_MAP,
    UNIVERSE,
)
from backend.data.market_feed import MarketFeed
from backend.data.storage import MeridianStorage
from backend.execution.broker import PaperBroker
from backend.execution.risk import RiskManager
from backend.experiment.tracker import ExperimentTracker
from backend.models import (
    AIBrainStatus,
    BacktestRequest,
    BacktestResult,
    BotConfig,
    Candle,
    CompositeSignal,
    DecisionLogEntry,
    ExperimentStatus,
    MacroContext,
    ManualOrderRequest,
    MarketRegime,
    OrderBook,
    PositionSide,
    RiskState,
    Timeframe,
    TradeRecord,
)
from backend.news.sentiment_engine import NewsSentimentEngine
from backend.strategies.ensemble import AlphaEnsemble
from backend.strategies.indicators import compute_chart_overlays

logger = logging.getLogger("meridian.engine")


class TradingEngine:
    """Central autonomous coordinator for Meridian Quantitative Trading Desk v2.0."""

    TICK_INTERVAL_S = 1.2
    CANDLE_INTERVAL_S = 20.0
    NEWS_INTERVAL_S = 45.0
    MACRO_HTF_INTERVAL_S = 60.0
    EQUITY_RECORD_INTERVAL_S = 15.0
    EXPERIMENT_EQUITY_INTERVAL_S = 300.0

    def __init__(
        self,
        market_feed: MarketFeed | None = None,
        news_engine: NewsSentimentEngine | None = None,
        ensemble: AlphaEnsemble | None = None,
        risk_manager: RiskManager | None = None,
        broker: PaperBroker | None = None,
        storage: MeridianStorage | None = None,
        backtest_engine: BacktestEngine | None = None,
        ai_brain: MeridianAIBrain | None = None,
        llm_strategist: LLMStrategist | None = None,
        experiment: ExperimentTracker | None = None,
        research_engine: Any | None = None,
    ) -> None:
        self.storage = storage or MeridianStorage(DB_PATH)
        self.market_feed = market_feed or MarketFeed()
        self.news_engine = news_engine or NewsSentimentEngine()
        self.ensemble = ensemble or AlphaEnsemble()
        self.risk_manager = risk_manager or RiskManager()
        self.broker = broker or PaperBroker(initial_capital=5000.0, currency="EUR")
        self.backtest_engine = backtest_engine or BacktestEngine()
        self.ai_brain = ai_brain or MeridianAIBrain()
        self.llm_strategist = llm_strategist or LLMStrategist()
        self.experiment = experiment or ExperimentTracker(self.storage)
        self.memory_graph = TemporalMemoryGraph(self.storage.db_path)
        if research_engine is not None:
            self.research_engine: Any = research_engine
        else:
            try:
                from backend.research.deep_research import EquityDeepResearchEngine

                self.research_engine = EquityDeepResearchEngine()
            except ImportError:
                self.research_engine = None

        self.radar = OmniscienceRadar()
        self.latest_radar: dict[str, Any] = {}
        self.RADAR_INTERVAL_S = 180.0

        from backend.data.event_calendar import EventCalendarGuard
        from backend.data.options_flow import OptionsFlowAnalyzer
        from backend.data.sec_filings import SECFilingsScanner
        from backend.execution.alpaca_paper import AlpacaPaperClient
        from backend.execution.limit_router import PassiveLimitRouter
        from backend.notifications.alerts import NotificationManager

        self.alpaca_paper = AlpacaPaperClient()
        self.market_feed.alpaca_client = self.alpaca_paper
        self.sec_filings = SECFilingsScanner()
        self.event_calendar = EventCalendarGuard()
        self.options_flow = OptionsFlowAnalyzer()
        self.notifier = NotificationManager()
        self.limit_router = PassiveLimitRouter()
        self.relative_strength: dict[str, dict[str, Any]] = {}
        self._last_daily_summary_date: str = ""

        self.config: BotConfig = BotConfig()
        self.signals: dict[str, CompositeSignal] = {}
        self.decision_log: deque[DecisionLogEntry] = deque(maxlen=120)
        self.thought_stream: deque[dict[str, Any]] = deque(maxlen=80)
        self.total_thoughts_count: int = 0
        self._last_thought_dedupe: dict[str, float] = {}
        self._last_thought_score: dict[str, float] = {}
        self._last_skip_log: dict[tuple[str, str], float] = {}
        self.ws_feed_live: bool = False
        self._last_ws_tick_push: dict[str, float] = {}

        self.start_time: float = time.time()
        self._last_equity_record_ts: float = 0.0
        self._last_experiment_equity_ts: float = 0.0
        self._running: bool = False
        self._tasks: list[asyncio.Task[Any]] = []
        self._state_lock = asyncio.Lock()
        self._ws_clients: set[WebSocket] = set()
        self._ws_lock = asyncio.Lock()

        self._load_persisted_state()
        self.broker.active_experiment_id = self.experiment.experiment_id

    # ------------------------------------------------------------------
    # Persistence & Lifecycle
    # ------------------------------------------------------------------

    def _load_persisted_state(self) -> None:
        """Hydrate full config, cash, positions, dynamic stocks, cooldowns, trades, equity, AI brain, and thoughts from SQLite."""
        try:
            saved_cfg = self.storage.load_kv("bot_config")
            if isinstance(saved_cfg, dict):
                merged_weights = dict(DEFAULT_STRATEGY_WEIGHTS)
                if isinstance(saved_cfg.get("strategy_weights"), dict):
                    merged_weights.update(saved_cfg["strategy_weights"])
                saved_cfg = dict(saved_cfg)
                saved_cfg["strategy_weights"] = merged_weights
                self.config = BotConfig.model_validate(saved_cfg)
        except Exception as exc:
            logger.warning("Failed to load persisted bot_config; using defaults: %s", exc)
            self.config = BotConfig()

        try:
            acct = self.storage.load_kv("account_state")
            if isinstance(acct, dict):
                self.broker.currency = str(acct.get("currency", self.config.currency)).upper()
                self.broker.set_fx_rate(float(acct.get("eur_usd_rate", self.broker.eur_usd_rate)))
                self.broker.initial_capital = float(acct.get("initial_capital", self.config.initial_capital))
                self.broker.cash = float(acct.get("cash", self.broker.initial_capital))
                self.broker.peak_nav = float(acct.get("peak_nav", self.broker.initial_capital))
                self.broker.day_start_nav = float(acct.get("day_start_nav", self.broker.initial_capital))
                self.broker.day_start_date = str(acct.get("day_start_date", self.broker.day_start_date))
                self.broker.kill_switch_active = bool(acct.get("kill_switch_active", False))
                raw_pos_fx = acct.get("position_fx")
                if isinstance(raw_pos_fx, dict):
                    self.broker._position_fx = {
                        str(k): float(v) for k, v in raw_pos_fx.items() if v is not None and float(v) > 0.0
                    }
                raw_pos_atr = acct.get("position_atr")
                if isinstance(raw_pos_atr, dict):
                    self.broker._position_atr = {
                        str(k): float(v) for k, v in raw_pos_atr.items() if v is not None and float(v) > 0.0
                    }
                raw_cooldowns = acct.get("cooldowns")
                if isinstance(raw_cooldowns, dict):
                    now_ts = time.time()
                    self.broker.cooldowns = {
                        str(k): float(v) for k, v in raw_cooldowns.items() if v is not None and float(v) > now_ts
                    }
            else:
                self.broker.currency = self.config.currency.upper()
                self.broker.initial_capital = self.config.initial_capital
                self.broker.cash = self.config.initial_capital
                self.broker.peak_nav = self.config.initial_capital
                self.broker.day_start_nav = self.config.initial_capital

            trades = self.storage.load_trades(limit=10000)
            self.broker.trades = sorted(trades, key=lambda t: t.timestamp)

            positions = self.storage.load_positions()
            self.broker.positions = dict(positions)

            # Rebuild entry agent attributions for any open positions from their OPEN trade records
            for trade in reversed(self.broker.trades):
                if (
                    trade.action == "OPEN"
                    and trade.symbol in self.broker.positions
                    and trade.symbol not in self.broker._entry_agent_contributions
                ):
                    self.broker._entry_agent_contributions[trade.symbol] = dict(trade.agent_contributions)

            eq = self.storage.load_equity_curve(limit=10000)
            self.broker.equity_curve = sorted(eq, key=lambda p: p.timestamp)

            if not self.broker.equity_curve:
                pt = self.broker.record_equity_point()
                self.storage.save_equity_point(pt)
            self._last_equity_record_ts = self.broker.equity_curve[-1].timestamp
        except Exception as exc:
            logger.exception("Error loading persisted paper account state: %s", exc)

        # Restore dynamically promoted radar stocks AND any open non-core positions so stops/quotes resume instantly!
        try:
            from backend.config import SymbolSpec

            saved_dyn = self.storage.load_kv("dynamic_symbols")
            if isinstance(saved_dyn, list):
                for item in saved_dyn[:MAX_DYNAMIC_POOL]:
                    if not isinstance(item, dict):
                        continue
                    sym = str(item.get("symbol", "")).strip().upper()
                    if not sym or sym in SYMBOL_MAP or sym in self.market_feed.dynamic_specs:
                        continue
                    self.market_feed.dynamic_specs[sym] = SymbolSpec(
                        symbol=sym,
                        name=str(item.get("name") or sym)[:48],
                        asset_class="equity",
                        sector=str(item.get("sector") or "All-Seeing Radar")[:40],
                        yahoo_symbol=sym,
                        keywords=(sym.lower(),),
                        price_decimals=int(item.get("price_decimals", 2)),
                        qty_decimals=int(item.get("qty_decimals", 3)),
                    )
            # Guarantee every open non-core position is ALWAYS tracked in dynamic_specs even if kv missed it
            for sym in self.broker.positions:
                if sym not in SYMBOL_MAP and sym not in self.market_feed.dynamic_specs:
                    self.market_feed.dynamic_specs[sym] = SymbolSpec(
                        symbol=sym,
                        name=sym,
                        asset_class="equity",
                        sector="Recovered Position",
                        yahoo_symbol=sym,
                        keywords=(sym.lower(),),
                        price_decimals=2,
                        qty_decimals=3,
                    )
        except Exception as exc:
            logger.warning("Failed to hydrate dynamic_symbols: %s", exc)

        # Restore AI cognition stream & monotonic thought counter seamlessly across restarts
        try:
            saved_thoughts = self.storage.load_kv("thought_state")
            if isinstance(saved_thoughts, dict):
                self.total_thoughts_count = max(0, int(saved_thoughts.get("total_thoughts_count", 0)))
                events = saved_thoughts.get("events")
                if isinstance(events, list):
                    self.thought_stream.clear()
                    for ev in events[:80]:
                        if isinstance(ev, dict):
                            self.thought_stream.append(ev)
                    self.total_thoughts_count = max(self.total_thoughts_count, len(self.thought_stream))
        except Exception as exc:
            logger.warning("Failed to hydrate thought_state: %s", exc)

        try:
            saved_ai = self.storage.load_kv("ai_brain_state")
            if isinstance(saved_ai, dict):
                self.ai_brain.load_state(saved_ai)
        except Exception as exc:
            logger.warning("Failed to hydrate ai_brain_state; starting fresh: %s", exc)

    def _persist_dynamic_symbols(self) -> None:
        """Persist dynamically promoted SEC stocks so open positions & radar watchlist survive crashes."""
        try:
            payload = [
                {
                    "symbol": s.symbol,
                    "name": s.name,
                    "sector": s.sector,
                    "price_decimals": s.price_decimals,
                    "qty_decimals": s.qty_decimals,
                }
                for s in self.market_feed.dynamic_specs.values()
            ]
            self.storage.save_kv("dynamic_symbols", payload)
        except Exception as exc:
            logger.warning("Failed to persist dynamic_symbols: %s", exc)

    def _persist_account_state(self) -> None:
        """Persist cash, currency, FX, ATR, cooldowns, peak/day NAV, open positions, dynamic stocks, and thoughts to SQLite."""
        try:
            self.storage.save_positions(self.broker.positions)
            now_ts = time.time()
            active_cooldowns = {k: v for k, v in self.broker.cooldowns.items() if v > now_ts}
            self.storage.save_kv(
                "account_state",
                {
                    "currency": self.broker.currency,
                    "eur_usd_rate": self.broker.eur_usd_rate,
                    "position_fx": dict(self.broker._position_fx),
                    "position_atr": dict(self.broker._position_atr),
                    "cooldowns": active_cooldowns,
                    "initial_capital": self.broker.initial_capital,
                    "cash": self.broker.cash,
                    "peak_nav": self.broker.peak_nav,
                    "day_start_nav": self.broker.day_start_nav,
                    "day_start_date": self.broker.day_start_date,
                    "kill_switch_active": self.broker.kill_switch_active,
                },
            )
            self._persist_dynamic_symbols()
            self.storage.save_kv(
                "thought_state",
                {
                    "total_thoughts_count": self.total_thoughts_count,
                    "events": list(self.thought_stream)[:60],
                },
            )
        except Exception as exc:
            logger.warning("Failed to persist account state: %s", exc)

    def _persist_ai_brain(self) -> None:
        """Persist Bayesian AI Brain posteriors, counters, and theses to SQLite."""
        try:
            self.storage.save_kv("ai_brain_state", self.ai_brain.export_state())
        except Exception as exc:
            logger.warning("Failed to persist ai_brain_state: %s", exc)

    def _persist_config(self) -> None:
        try:
            self.storage.save_kv("bot_config", self.config.model_dump())
        except Exception as exc:
            logger.warning("Failed to persist bot_config: %s", exc)

    def _compute_avg_news_sentiment(self) -> float:
        sentiments = self.news_engine.get_all_sentiments()
        scores = [s.score for s in sentiments.values() if s.article_count > 0]
        return (sum(scores) / len(scores)) if scores else 0.0

    def _currency_label(self) -> str:
        return self.broker.currency or "EUR"

    def _build_trade_open_payload(
        self,
        trade: TradeRecord,
        sig: CompositeSignal | None,
        macro: MacroContext,
        source: str,
    ) -> dict[str, Any]:
        tick = self.market_feed.get_tick(trade.symbol)
        headlines = self.news_engine.get_news(symbol=trade.symbol, limit=3)
        sentiment = self.news_engine.get_symbol_sentiment(trade.symbol)
        return {
            "source": source,
            "trade": trade.model_dump(),
            "currency": self.broker.currency,
            "eur_usd_rate": self.broker.eur_usd_rate,
            "market_tick": tick.model_dump() if tick is not None else None,
            "signal": {
                "regime": sig.regime,
                "composite_score": sig.composite_score,
                "confidence": sig.confidence,
                "action": sig.action,
                "htf_bias": sig.htf_bias,
                "expected_edge_bps": sig.expected_edge_bps,
                "ai_verdict": sig.ai_verdict,
                "ai_thesis": sig.ai_thesis,
                "atr": sig.atr,
                "rsi_14": sig.rsi_14,
                "adx_14": sig.adx_14,
                "agents": [a.model_dump() for a in sig.agents],
            }
            if sig is not None
            else None,
            "sentiment": sentiment.model_dump() if sentiment is not None else None,
            "headlines": [
                {
                    "title": h.title,
                    "source": h.source,
                    "sentiment_score": h.sentiment_score,
                    "impact": h.impact,
                }
                for h in headlines
            ],
            "macro": macro.model_dump(),
            "nav_after": round(self.broker.get_nav(), 4),
            "cash_after": round(self.broker.cash, 4),
        }

    def _build_trade_close_payload(
        self,
        trade: TradeRecord,
        entry_regime: MarketRegime,
        entry_agent_votes: dict[str, float],
        macro: MacroContext,
    ) -> dict[str, Any]:
        tick = self.market_feed.get_tick(trade.symbol)
        return {
            "trade": trade.model_dump(),
            "currency": self.broker.currency,
            "eur_usd_rate": self.broker.eur_usd_rate,
            "entry_regime": entry_regime,
            "entry_agent_votes": entry_agent_votes,
            "market_tick": tick.model_dump() if tick is not None else None,
            "macro": macro.model_dump(),
            "nav_after": round(self.broker.get_nav(), 4),
            "cash_after": round(self.broker.cash, 4),
            "total_realized_pnl": round(self.broker.get_realized_pnl(), 4),
        }

    async def start(self) -> None:
        """Initialize live feeds, experiment audit chain, and start 4 autonomous background loops."""
        if self._running:
            return
        self._running = True
        self.start_time = time.time()
        logger.info("Starting Meridian TradingEngine v2.0 (All-Seeing Eye)...")

        try:
            await asyncio.wait_for(self.market_feed.initialize(), timeout=30.0)
        except Exception as exc:
            logger.warning("MarketFeed initial preload encountered an issue: %s", exc)

        # Ensure scientific experiment chain & benchmarks are initialized right after market preload
        try:
            macro = self.market_feed.get_macro_context()
            self.broker.set_fx_rate(macro.eur_usd_rate)
            self.experiment.ensure_initialized(self.config, self.market_feed.get_all_ticks())
            self.broker.active_experiment_id = self.experiment.experiment_id
        except Exception as exc:
            logger.warning("ExperimentTracker initialization encountered an issue: %s", exc)

        try:
            await asyncio.wait_for(self.news_engine.refresh_news(), timeout=12.0)
            await asyncio.wait_for(
                self.market_feed.refresh_macro(self._compute_avg_news_sentiment()),
                timeout=8.0,
            )
        except Exception as exc:
            logger.warning("NewsSentimentEngine/Macro initial refresh encountered an issue: %s", exc)

        if self.alpaca_paper.is_configured:
            try:
                acct_info = await asyncio.wait_for(self.alpaca_paper.verify_paper_account(), timeout=6.0)
                if acct_info:
                    logger.info(
                        "Alpaca Paper API connected (PAPER ONLY · status=%s · equity=$%.2f)",
                        acct_info.get("status"),
                        acct_info.get("equity_usd", 0.0),
                    )
            except Exception as exc:
                logger.warning("Alpaca Paper startup verification skipped: %s", exc)

        # Perform one immediate evaluation pass so state is populated right at boot
        try:
            await self._evaluate_cycle(refresh_remote=False)
        except Exception as exc:
            logger.warning("Initial evaluation pass failed: %s", exc)

        self._tasks = [
            asyncio.create_task(self._coinbase_ws_loop(), name="meridian_coinbase_ws"),
            asyncio.create_task(self._tick_loop(), name="meridian_tick_loop"),
            asyncio.create_task(self._candle_loop(), name="meridian_candle_loop"),
            asyncio.create_task(self._news_loop(), name="meridian_news_loop"),
            asyncio.create_task(self._macro_and_htf_loop(), name="meridian_macro_htf_loop"),
            asyncio.create_task(self._omniscience_loop(), name="meridian_omniscience_loop"),
        ]
        alpaca_note = " + Alpaca Paper NBBO mirror" if self.alpaca_paper.is_configured else ""
        self._emit_thought(
            stage="SIGNAL_EVAL",
            headline="Meridian All-Seeing Eye online (PAPER TRADING ONLY · €5,000 trial)",
            detail=f"Why I am ready: Live Coinbase WebSocket, Yahoo Finance equities{alpaca_note}, 14 news wires, 10,338 SEC issuers, and Temporal Knowledge Graph are active.",
            sentiment="gold",
            dedupe_s=0.0,
        )
        logger.info("Meridian TradingEngine online with %d background loops", len(self._tasks))

    async def stop(self) -> None:
        """Gracefully cancel background loops, persist state, and close network clients."""
        self._running = False
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        async with self._state_lock:
            self._persist_account_state()
            self._persist_ai_brain()
            self._persist_config()

        for closer in (
            self.market_feed.close,
            self.news_engine.close,
            self.radar.close,
            self.alpaca_paper.close,
            self.sec_filings.close,
            self.event_calendar.close,
            self.options_flow.close,
            self.notifier.close,
        ):
            try:
                await closer()
            except Exception as exc:
                logger.warning("Error closing client: %s", exc)
        if self.research_engine is not None and hasattr(self.research_engine, "close"):
            try:
                res = self.research_engine.close()
                if asyncio.iscoroutine(res):
                    await res
            except Exception as exc:
                logger.warning("Error closing research_engine: %s", exc)
        try:
            self.memory_graph.close()
        except Exception as exc:
            logger.warning("Error closing memory_graph: %s", exc)

        logger.info("Meridian TradingEngine stopped cleanly.")

    # ------------------------------------------------------------------
    # Background Loops
    # ------------------------------------------------------------------

    async def _tick_loop(self) -> None:
        while self._running:
            cycle_start = time.monotonic()
            try:
                await self._evaluate_cycle(refresh_remote=True)
                await self.broadcast_snapshot()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Error in _tick_loop: %s", exc)

            elapsed = time.monotonic() - cycle_start
            sleep_for = max(0.25, self.TICK_INTERVAL_S - elapsed)
            await asyncio.sleep(sleep_for)

    async def _candle_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self.CANDLE_INTERVAL_S)
            try:
                await self.market_feed.refresh_candles("5m")
                await self.market_feed.refresh_candles("1m")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Error in _candle_loop: %s", exc)

    async def _news_loop(self) -> None:
        while self._running:
            await asyncio.sleep(self.NEWS_INTERVAL_S)
            try:
                items = await self.news_engine.refresh_news()
                for item in (items or [])[:60]:
                    self.memory_graph.record_news_event(
                        news_id=item.id,
                        title=item.title,
                        source=item.source,
                        category=item.category,
                        impact=item.impact,
                        sentiment_score=item.sentiment_score,
                        symbols=item.symbols,
                        published_at=item.published_at,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Error in _news_loop: %s", exc)

    async def _macro_and_htf_loop(self) -> None:
        """Refresh 15m/1h higher-timeframe candles, live macro context, cached equity earnings, options flow, and daily close brief."""
        from datetime import datetime
        from zoneinfo import ZoneInfo

        ny_tz = ZoneInfo("America/New_York")
        while self._running:
            await asyncio.sleep(self.MACRO_HTF_INTERVAL_S)
            try:
                await self.market_feed.refresh_higher_timeframes()
                avg_sent = self._compute_avg_news_sentiment()
                macro = await self.market_feed.refresh_macro(avg_sent)
                async with self._state_lock:
                    self.broker.set_fx_rate(macro.eur_usd_rate)
                # Refresh scheduled corporate earnings dates (12h cache per symbol, ultra-light)
                eq_syms = [s.symbol for s in self.market_feed.all_specs() if s.asset_class == "equity"]
                if eq_syms:
                    await asyncio.gather(
                        *(self.event_calendar.refresh_earnings_for_symbol(sym) for sym in eq_syms[:18]),
                        return_exceptions=True,
                    )
                # Refresh cached US-equity options flow & IV skew (15m cache per symbol, ultra-light)
                if eq_syms and getattr(self.config, "options_flow_enabled", True):
                    await asyncio.gather(
                        *(self.options_flow.refresh_symbol(sym) for sym in eq_syms[:12]),
                        return_exceptions=True,
                    )
                # Automated Daily Close Brief once per US trading day after 16:05 America/New_York
                if getattr(self.config, "notifications_enabled", True) and self.notifier.is_configured:
                    dt_ny = datetime.now(tz=ny_tz)
                    today_ny = dt_ny.strftime("%Y-%m-%d")
                    mins_ny = dt_ny.hour * 60 + dt_ny.minute
                    if dt_ny.weekday() < 5 and mins_ny >= (16 * 60 + 5) and self._last_daily_summary_date != today_ny:
                        self._last_daily_summary_date = today_ny
                        async with self._state_lock:
                            m = self.broker.get_metrics()
                            open_cnt = len(self.broker.positions)
                        _, _, latest_hash = self.experiment.verify_chain()
                        await self.notifier.notify_daily_summary(
                            experiment_id=self.experiment.experiment_id,
                            nav=m.nav,
                            total_pnl=m.total_pnl,
                            total_return_pct=m.total_return_pct,
                            win_rate_pct=m.win_rate_pct,
                            closed_trades=m.closed_trades,
                            open_positions=open_cnt,
                            latest_hash=latest_hash,
                            currency=self.broker.currency,
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Error in _macro_and_htf_loop: %s", exc)

    def _append_decision(self, entry: DecisionLogEntry, dedupe_seconds: float = 0.0) -> None:
        if dedupe_seconds > 0.0 and not entry.executed:
            key = (entry.symbol, entry.reason)
            last_ts = self._last_skip_log.get(key, 0.0)
            if entry.timestamp - last_ts < dedupe_seconds:
                return
            self._last_skip_log[key] = entry.timestamp
        self.decision_log.appendleft(entry)

    async def _evaluate_cycle(self, refresh_remote: bool = True) -> None:
        """Fetch ticks/books, evaluate all 7 AI-gated alpha agents, manage exits, learn online, and run autonomous entries."""
        if refresh_remote:
            ticks = await self.market_feed.refresh_ticks_and_books()
        else:
            ticks = self.market_feed.get_all_ticks()

        orderbooks: dict[str, OrderBook] = {}
        candles_1h_map: dict[str, list[Candle]] = {}
        active_specs = self.market_feed.all_specs()
        for spec in active_specs:
            ob = self.market_feed.get_orderbook(spec.symbol)
            if ob is not None:
                orderbooks[spec.symbol] = ob
            c1h = self.market_feed.get_cached_candles(spec.symbol, "1h")
            if c1h:
                candles_1h_map[spec.symbol] = c1h

        # Compute live Cross-Sectional Relative Strength rankings (Equities vs SPY, Crypto vs BTC)
        from backend.strategies.cross_sectional import compute_cross_sectional_ranks

        self.relative_strength = compute_cross_sectional_ranks(ticks, candles_1h_map)

        btc_candles = self.market_feed.get_cached_candles("BTC-USD", "5m")
        spy_candles = self.market_feed.get_cached_candles("SPY", "5m")
        macro = self.market_feed.get_macro_context()
        now = time.time()
        llm_pending: list[tuple[str, PositionSide, CompositeSignal, float]] = []
        trades_this_cycle: list[TradeRecord] = []

        async with self._state_lock:
            self.broker.set_fx_rate(macro.eur_usd_rate)
            self.broker.maybe_roll_day(now)

            # Snapshot open position attribution metadata BEFORE exits mutate/delete positions
            open_pos_meta: dict[str, tuple[MarketRegime, dict[str, float]]] = {
                sym: (pos.entry_regime, dict(pos.entry_agent_votes))
                for sym, pos in self.broker.positions.items()
            }

            # 1. Evaluate 7-agent AI-gated alpha ensemble across core + promoted radar symbols
            for spec in active_specs:
                sym = spec.symbol
                tick = ticks.get(sym) or self.market_feed.get_tick(sym)
                candles = self.market_feed.get_cached_candles(sym, "5m")
                if not candles or tick is None or tick.price <= 0.0:
                    continue
                ob = orderbooks.get(sym)
                sentiment = self.news_engine.get_symbol_sentiment(sym)
                candles_15m = self.market_feed.get_cached_candles(sym, "15m")
                candles_1h = candles_1h_map.get(sym) or []
                if spec.asset_class == "equity":
                    benchmark_candles = spy_candles if sym != "SPY" else None
                else:
                    benchmark_candles = btc_candles if sym != "BTC-USD" else None
                try:
                    sig = self.ensemble.evaluate(
                        symbol=sym,
                        candles=candles,
                        tick=tick,
                        orderbook=ob,
                        sentiment=sentiment,
                        btc_candles=benchmark_candles,
                        config=self.config,
                        candles_15m=candles_15m or None,
                        candles_1h=candles_1h or None,
                        macro_context=macro,
                        ai_brain=self.ai_brain,
                        record_ai_stats=True,
                        relative_strength=self.relative_strength.get(sym),
                        options_flow=self.options_flow.get_cached(sym),
                    )
                    self.signals[sym] = sig
                    # Emit concise plain-language AI reasoning ('Why I acted / Why I waited')
                    if sig.ai_verdict in ("APPROVE", "VETO_LOW_EV", "VETO_MTF_CONFLICT"):
                        dir_word = "buying" if sig.composite_score >= 0 else "shorting"
                        if sig.ai_verdict == "APPROVE":
                            why_head = f"Approved {dir_word} {sym} (score {sig.composite_score:+.1f}, net EV {sig.expected_edge_bps:+.1f} bps)"
                            why_det = f"Why: 7 agents aligned with 1h/15m trend ({sig.htf_bias:+.2f}) and expected profit clears exchange fees & slippage. {sig.ai_thesis}"
                        elif sig.ai_verdict == "VETO_MTF_CONFLICT":
                            why_head = f"Skipped {dir_word} {sym} — fighting the higher-timeframe trend"
                            why_det = f"Why I waited: Short-term score hit {sig.composite_score:+.1f}, but the 1h/15m trend ({sig.htf_bias:+.2f}) points the opposite way. Protecting €5,000 capital from whipsaw."
                        else:
                            why_head = f"Skipped {dir_word} {sym} — edge too small after fees ({sig.expected_edge_bps:+.1f} bps)"
                            why_det = f"Why I waited: Signal reached {sig.composite_score:+.1f}, but estimated net edge after spread/slippage/fees is below my +{self.config.min_ev_edge_bps:.0f} bps hurdle."
                        self._emit_thought(
                            stage="EV_GATE",
                            symbol=sym,
                            headline=why_head,
                            detail=why_det,
                            sentiment="pos" if sig.ai_verdict == "APPROVE" else "gold",
                            metrics={"score": round(sig.composite_score, 1), "ev_bps": round(sig.expected_edge_bps, 1), "htf": round(sig.htf_bias, 2)},
                            dedupe_s=120.0,
                        )
                    elif abs(sig.composite_score) >= 15.0:
                        prev_sc = self._last_thought_score.get(sym)
                        if prev_sc is None or abs(sig.composite_score - prev_sc) >= 4.0:
                            self._last_thought_score[sym] = sig.composite_score
                            top_ag = sorted(sig.agents, key=lambda a: abs(a.weighted_contribution), reverse=True)[:2]
                            drivers = " and ".join(f"{a.display_name} ({a.weighted_contribution:+.1f})" for a in top_ag)
                            stance = "bullish" if sig.composite_score > 0 else "bearish"
                            regime_clean = sig.regime.replace("_", " ").lower()
                            why_wait = (
                                f"Not trading yet because score {abs(sig.composite_score):.1f} is still below my {self.config.entry_threshold:.0f}-point conviction threshold."
                                if abs(sig.composite_score) < self.config.entry_threshold
                                else "Evaluating risk limits and market session before execution."
                            )
                            self._emit_thought(
                                stage="SIGNAL_EVAL",
                                symbol=sym,
                                headline=f"Watching {sym} ({stance}, {sig.composite_score:+.1f}/100) in {regime_clean} regime",
                                detail=f"Why: Driven by {drivers} (1h/15m bias {sig.htf_bias:+.2f}). {why_wait}",
                                sentiment="pos" if sig.composite_score > 0 else "neg",
                                metrics={"score": round(sig.composite_score, 1), "rsi": round(sig.rsi_14, 1), "adx": round(sig.adx_14, 1)},
                                dedupe_s=90.0,
                            )
                except Exception as exc:
                    logger.warning("Ensemble evaluation failed for %s: %s", sym, exc)

            # 2. Update marks, execute asymmetric PARTIAL_TP, ratchet trailing stops, and check exits
            exit_trades = self.broker.update_marks_and_check_exits(
                ticks=ticks,
                orderbooks=orderbooks,
                signals=self.signals,
                config=self.config,
                now=now,
            )
            ai_learned = False
            ccy = self._currency_label()
            for tr in exit_trades:
                self.storage.save_trade(tr)
                trades_this_cycle.append(tr)
                sig = self.signals.get(tr.symbol)
                entry_regime, entry_votes = open_pos_meta.get(
                    tr.symbol,
                    (sig.regime if sig else "MEAN_REVERTING", {}),
                )
                if tr.action == "PARTIAL_TP":
                    ex_head = f"Banked 45% paper profit on {tr.symbol} ({tr.realized_pnl:+.2f} {ccy}) & locked breakeven stop"
                    ex_det = f"Why I acted: Price hit +1.6 ATR target @ {tr.fill_price:.2f}. Secured gains and moved stop-loss to breakeven + fees so the remaining 55% runs risk-free."
                else:
                    ex_head = f"Closed paper {tr.side} on {tr.symbol} via {tr.action.replace('_', ' ').lower()} ({tr.realized_pnl:+.2f} {ccy})"
                    ex_det = f"Why I exited: Filled @ {tr.fill_price:.2f} ({tr.slippage_bps:.2f} bps slip, {tr.fee_usd:.2f} {ccy} fee). {tr.rationale}"
                self._emit_thought(
                    stage="PAPER_EXEC",
                    symbol=tr.symbol,
                    headline=ex_head,
                    detail=ex_det,
                    sentiment="pos" if tr.realized_pnl >= 0 else "neg",
                    metrics={"pnl": round(tr.realized_pnl, 2), "slip_bps": round(tr.slippage_bps, 2)},
                    dedupe_s=0.0,
                )
                if entry_votes:
                    self.ai_brain.record_trade_outcome(
                        regime=entry_regime,
                        agent_votes=entry_votes,
                        side=tr.side,
                        realized_pnl_pct=tr.realized_pnl_pct,
                    )
                    ai_learned = True
                    outcome_word = "rewarded" if tr.realized_pnl >= 0 else "penalized"
                    self._emit_thought(
                        stage="BAYESIAN_LEARN",
                        symbol=tr.symbol,
                        headline=f"Learned from {tr.symbol} {tr.side} ({tr.realized_pnl_pct:+.2f}%) — {outcome_word} aligned agents",
                        detail=f"Why: Updated my Bayesian skill weights for {entry_regime.replace('_', ' ').lower()} markets and saved a permanent Lesson node in my Knowledge Graph.",
                        sentiment="gold",
                        dedupe_s=0.0,
                    )
                try:
                    self.experiment.append_event(
                        "TRADE_CLOSED",
                        self._build_trade_close_payload(tr, entry_regime, entry_votes, macro),
                    )
                except Exception as exc:
                    logger.warning("Failed appending TRADE_CLOSED audit event: %s", exc)
                try:
                    sym_news = self.news_engine.get_news(symbol=tr.symbol, limit=4)
                    cats = sorted({n.category for n in sym_news if n.impact != "LOW"})
                    self.memory_graph.record_trade_episode(
                        trade_id=tr.id,
                        symbol=tr.symbol,
                        side=tr.side,
                        regime=entry_regime,
                        realized_pnl=tr.realized_pnl,
                        realized_pnl_pct=tr.realized_pnl_pct,
                        hold_seconds=tr.hold_seconds,
                        action=tr.action,
                        fear_greed_value=macro.fear_greed_value,
                        agent_votes=entry_votes or tr.agent_contributions,
                        catalysts=cats,
                        rationale=tr.rationale,
                        timestamp=tr.timestamp,
                    )
                except Exception as exc:
                    logger.warning("Failed recording trade episode in memory_graph: %s", exc)

                self._append_decision(
                    DecisionLogEntry(
                        timestamp=now,
                        symbol=tr.symbol,
                        regime=sig.regime if sig else entry_regime,
                        composite_score=sig.composite_score if sig else 0.0,
                        action=sig.action if sig else "HOLD",
                        executed=True,
                        reason=f"{tr.action}: closed {tr.side} ({tr.realized_pnl:+.2f} {ccy})",
                        ai_verdict=sig.ai_verdict if sig else "HOLD",
                        expected_edge_bps=sig.expected_edge_bps if sig else 0.0,
                    )
                )
                self._schedule_alert(
                    self.notifier.notify_trade_closed(
                        symbol=tr.symbol,
                        side=tr.side,
                        action=tr.action,
                        fill_price=tr.fill_price,
                        realized_pnl=tr.realized_pnl,
                        realized_pnl_pct=tr.realized_pnl_pct,
                        hold_seconds=tr.hold_seconds,
                        nav=self.broker.get_nav(),
                        currency=self.broker.currency,
                    )
                )

            if ai_learned:
                self._persist_ai_brain()

            # 3. Evaluate portfolio risk state & settle any touched passive Maker limit orders
            risk_state = self._current_risk_state_unlocked()
            maker_trades = self._poll_passive_limits_unlocked(
                ticks=ticks,
                orderbooks=orderbooks,
                macro=macro,
                now=now,
            )
            if maker_trades:
                trades_this_cycle.extend(maker_trades)
                risk_state = self._current_risk_state_unlocked()

            # 4. Autonomous entry evaluation (sorted by highest conviction score first)
            if self.config.autonomous_enabled and not risk_state.kill_switch_active:
                candidates = sorted(
                    self.signals.items(),
                    key=lambda kv: abs(kv[1].composite_score),
                    reverse=True,
                )
                for sym, sig in candidates:
                    spec = self.market_feed.get_spec(sym)
                    if spec is None:
                        continue
                    tick = ticks.get(sym) or self.market_feed.get_tick(sym)
                    if tick is None or tick.price <= 0.0:
                        continue

                    # Respect equity market hours (regular NYSE/Nasdaq by default; PRE/POST only if explicitly enabled)
                    if not tick.market_open:
                        if spec.asset_class == "equity":
                            extended_ok = (
                                self.config.trade_extended_hours
                                and tick.market_state in ("PRE", "POST")
                            )
                            if not (extended_ok or self.config.trade_equities_when_closed):
                                continue
                        else:
                            continue

                    # Publication-grade equity liquidity & penny-stock quality filters
                    if spec.asset_class == "equity":
                        min_px = max(0.0, float(self.config.min_equity_price_usd))
                        if tick.price < min_px:
                            self._append_decision(
                                DecisionLogEntry(
                                    timestamp=now,
                                    symbol=sym,
                                    regime=sig.regime,
                                    composite_score=sig.composite_score,
                                    action=sig.action,
                                    executed=False,
                                    reason=f"Blocked penny stock (${tick.price:.2f} < ${min_px:.2f} minimum)",
                                    ai_verdict="VETO_RISK",
                                    expected_edge_bps=sig.expected_edge_bps,
                                ),
                                dedupe_seconds=60.0,
                            )
                            continue
                        dollar_vol = (
                            tick.dollar_volume_24h
                            if tick.dollar_volume_24h > 0.0
                            else (tick.price * tick.volume_24h)
                        )
                        min_dvol = max(0.0, float(self.config.min_equity_dollar_volume_usd))
                        if tick.volume_24h > 0.0 and dollar_vol < min_dvol:
                            self._append_decision(
                                DecisionLogEntry(
                                    timestamp=now,
                                    symbol=sym,
                                    regime=sig.regime,
                                    composite_score=sig.composite_score,
                                    action=sig.action,
                                    executed=False,
                                    reason=f"Blocked illiquid equity (${dollar_vol / 1e6:.2f}M/day < ${min_dvol / 1e6:.1f}M/day min)",
                                    ai_verdict="VETO_RISK",
                                    expected_edge_bps=sig.expected_edge_bps,
                                ),
                                dedupe_seconds=60.0,
                            )
                            continue

                    # Institutional Earnings, FOMC & US Opening/Closing Bell Blackout Guard
                    is_blackout, blackout_reason = self.event_calendar.check_entry_blackout(
                        symbol=sym,
                        asset_class=spec.asset_class,
                        now=now,
                        earnings_blackout_hours=float(self.config.earnings_blackout_hours),
                        fomc_blackout_enabled=bool(self.config.fomc_blackout_enabled),
                        opening_bell_guard_minutes=int(getattr(self.config, "opening_bell_guard_minutes", 15)),
                        closing_bell_guard_minutes=int(getattr(self.config, "closing_bell_guard_minutes", 10)),
                    )
                    if is_blackout:
                        self._append_decision(
                            DecisionLogEntry(
                                timestamp=now,
                                symbol=sym,
                                regime=sig.regime,
                                composite_score=sig.composite_score,
                                action=sig.action,
                                executed=False,
                                reason=blackout_reason,
                                ai_verdict="VETO_RISK",
                                expected_edge_bps=sig.expected_edge_bps,
                            ),
                            dedupe_seconds=120.0,
                        )
                        if abs(sig.composite_score) >= self.config.entry_threshold:
                            self._emit_thought(
                                stage="EV_GATE",
                                symbol=sym,
                                headline=f"Blackout guard blocked {sym} — avoiding binary gap risk",
                                detail=f"Why I waited: {blackout_reason}.",
                                sentiment="gold",
                                dedupe_s=600.0,
                            )
                        continue

                    # VIX Crisis Cash-First discipline: demand stronger conviction (+6 pts) in extreme volatility
                    effective_entry_th = float(self.config.entry_threshold) + (
                        6.0 if risk_state.vol_target_multiplier <= 0.45 else 0.0
                    )

                    side: PositionSide | None = None
                    if (
                        sig.composite_score >= effective_entry_th
                        and sig.action in ("BUY", "STRONG_BUY")
                    ):
                        side = "LONG"
                    elif (
                        sig.composite_score <= -effective_entry_th
                        and sig.action in ("SELL", "STRONG_SELL")
                    ):
                        if not self.config.allow_shorting:
                            self._append_decision(
                                DecisionLogEntry(
                                    timestamp=now,
                                    symbol=sym,
                                    regime=sig.regime,
                                    composite_score=sig.composite_score,
                                    action=sig.action,
                                    executed=False,
                                    reason="Shorting disabled in config",
                                    ai_verdict=sig.ai_verdict,
                                    expected_edge_bps=sig.expected_edge_bps,
                                ),
                                dedupe_seconds=30.0,
                            )
                            continue
                        if spec.asset_class == "equity" and not self.config.allow_short_small_caps:
                            dollar_vol = (
                                tick.dollar_volume_24h
                                if tick.dollar_volume_24h > 0.0
                                else (tick.price * tick.volume_24h)
                            )
                            is_liquid_large_cap = (sym in SYMBOL_MAP) or (dollar_vol >= 50_000_000.0)
                            if not is_liquid_large_cap:
                                self._append_decision(
                                    DecisionLogEntry(
                                        timestamp=now,
                                        symbol=sym,
                                        regime=sig.regime,
                                        composite_score=sig.composite_score,
                                        action=sig.action,
                                        executed=False,
                                        reason=f"Small-cap short blocked for realism ({sym} <$50M/day liquidity)",
                                        ai_verdict="VETO_RISK",
                                        expected_edge_bps=sig.expected_edge_bps,
                                    ),
                                    dedupe_seconds=60.0,
                                )
                                continue
                        side = "SHORT"

                    if side is None:
                        continue

                    # Strict Meridian AI Brain gate: ONLY allow entry when ai_verdict == "APPROVE"
                    if sig.ai_verdict != "APPROVE":
                        self._append_decision(
                            DecisionLogEntry(
                                timestamp=now,
                                symbol=sym,
                                regime=sig.regime,
                                composite_score=sig.composite_score,
                                action=sig.action,
                                executed=False,
                                reason=sig.ai_thesis or f"AI Brain vetoed ({sig.ai_verdict})",
                                ai_verdict=sig.ai_verdict,
                                expected_edge_bps=sig.expected_edge_bps,
                            ),
                            dedupe_seconds=20.0,
                        )
                        continue

                    if sym in self.broker.positions:
                        continue

                    if self.broker.is_in_cooldown(sym, now):
                        self._append_decision(
                            DecisionLogEntry(
                                timestamp=now,
                                symbol=sym,
                                regime=sig.regime,
                                composite_score=sig.composite_score,
                                action=sig.action,
                                executed=False,
                                reason="Post-trade cooldown active",
                                ai_verdict=sig.ai_verdict,
                                expected_edge_bps=sig.expected_edge_bps,
                            ),
                            dedupe_seconds=15.0,
                        )
                        continue

                    entry_ref = (
                        tick.ask
                        if (side == "LONG" and tick.ask > 0.0)
                        else (tick.bid if (side == "SHORT" and tick.bid > 0.0) else tick.price)
                    )

                    # Defer to optional LLM Strategist overlay outside the state lock
                    if self.llm_strategist.is_active:
                        llm_pending.append((sym, side, sig, entry_ref))
                        continue

                    trade = self._execute_autonomous_entry_unlocked(
                        sym=sym,
                        side=side,
                        sig=sig,
                        entry_ref=entry_ref,
                        orderbook=orderbooks.get(sym),
                        macro=macro,
                        now=now,
                    )
                    if trade is not None:
                        trades_this_cycle.append(trade)

        # 4b. Optional LLM Strategist qualitative review (executed outside _state_lock)
        if llm_pending:
            for sym, side, sig, entry_ref in llm_pending:
                headlines = self.news_engine.get_news(symbol=sym, limit=6)
                graph_mem = self.memory_graph.retrieve_context(
                    symbol=sym,
                    regime=sig.regime,
                    side=side,
                    fear_greed_value=macro.fear_greed_value,
                )
                approved, thesis = await self.llm_strategist.review_candidate(
                    sig,
                    headlines,
                    macro,
                    graph_context=graph_mem["prompt_context"],
                )
                async with self._state_lock:
                    if not approved:
                        sig.ai_verdict = "VETO_LLM"
                        sig.ai_thesis = thesis
                        self.ai_brain.record_llm_veto(
                            symbol=sym,
                            thesis=thesis,
                            expected_edge_bps=sig.expected_edge_bps,
                            action=sig.action,
                            regime=sig.regime,
                            composite_score=sig.composite_score,
                            htf_bias=sig.htf_bias,
                            timestamp=now,
                        )
                        self._persist_ai_brain()
                        self._append_decision(
                            DecisionLogEntry(
                                timestamp=now,
                                symbol=sym,
                                regime=sig.regime,
                                composite_score=sig.composite_score,
                                action=sig.action,
                                executed=False,
                                reason=thesis,
                                ai_verdict="VETO_LLM",
                                expected_edge_bps=sig.expected_edge_bps,
                            ),
                            dedupe_seconds=20.0,
                        )
                        logger.info("LLM Strategist vetoed %s %s: %s", sym, side, thesis)
                        continue

                    if thesis:
                        sig.ai_thesis = thesis

                    if self.broker.kill_switch_active or not self.config.autonomous_enabled:
                        continue
                    if sym in self.broker.positions:
                        continue

                    trade = self._execute_autonomous_entry_unlocked(
                        sym=sym,
                        side=side,
                        sig=sig,
                        entry_ref=entry_ref,
                        orderbook=orderbooks.get(sym),
                        macro=macro,
                        now=now,
                    )
                    if trade is not None:
                        trades_this_cycle.append(trade)

        # 5. Record equity curve point every ~15s (or on any trade), persist state, and log ~5m experiment snapshot
        async with self._state_lock:
            should_record_equity = bool(trades_this_cycle) or (
                now - self._last_equity_record_ts >= self.EQUITY_RECORD_INTERVAL_S
            )
            if should_record_equity:
                pt = self.broker.record_equity_point(now)
                self.storage.save_equity_point(pt)
                self._last_equity_record_ts = now
                self._persist_account_state()
            elif self.broker.positions:
                self._persist_account_state()

            if now - self._last_experiment_equity_ts >= self.EXPERIMENT_EQUITY_INTERVAL_S:
                try:
                    metrics = self.broker.get_metrics()
                    risk_snap = self._current_risk_state_unlocked()
                    self.experiment.append_event(
                        "EQUITY_SNAPSHOT",
                        {
                            "currency": self.broker.currency,
                            "eur_usd_rate": self.broker.eur_usd_rate,
                            "nav": metrics.nav,
                            "cash": metrics.cash,
                            "unrealized_pnl": metrics.unrealized_pnl,
                            "realized_pnl": metrics.realized_pnl,
                            "total_return_pct": metrics.total_return_pct,
                            "drawdown_pct": risk_snap.current_drawdown_pct,
                            "open_positions_count": risk_snap.open_positions_count,
                            "macro": macro.model_dump(),
                        },
                    )
                    self._last_experiment_equity_ts = now
                except Exception as exc:
                    logger.warning("Failed appending EQUITY_SNAPSHOT audit event: %s", exc)

    def _poll_passive_limits_unlocked(
        self,
        ticks: dict[str, Any],
        orderbooks: dict[str, OrderBook],
        macro: MacroContext,
        now: float,
    ) -> list[TradeRecord]:
        """Settle any resting passive Maker limit orders whose live price touched limit_price (caller holds _state_lock)."""
        if not self.limit_router.pending:
            return []
        filled_orders, expired_orders = self.limit_router.poll_fills(
            ticks=ticks,
            now=now,
            taker_fee_bps=float(self.config.taker_fee_bps),
            maker_fee_bps=float(self.config.maker_fee_bps),
        )
        for exp_ord in expired_orders:
            self._emit_thought(
                stage="PAPER_EXEC",
                symbol=exp_ord.symbol,
                headline=f"Passive limit expired unfilled: {exp_ord.side} {exp_ord.symbol} @ {exp_ord.limit_price:.2f}",
                detail="Why: Live market moved away before touching our passive bid/ask. Cancelled cleanly to avoid chasing spread.",
                sentiment="neutral",
                dedupe_s=30.0,
            )

        executed_trades: list[TradeRecord] = []
        for order in filled_orders:
            spec = self.market_feed.get_spec(order.symbol)
            if spec is None or order.symbol in self.broker.positions:
                continue
            trade = self.broker.open_position(
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                ref_price=order.ref_mid_price,
                stop_loss=order.stop_loss,
                take_profit=order.take_profit,
                config=self.config,
                orderbook=orderbooks.get(order.symbol),
                strategy_source="meridian_ai_maker",
                entry_score=order.entry_score,
                rationale=f"[MAKER LIMIT] {order.rationale}",
                agent_contributions=order.agent_contributions,
                atr=order.atr,
                now=now,
                entry_regime=order.entry_regime,
                entry_agent_votes=order.entry_agent_votes,
                experiment_id=self.experiment.experiment_id,
                is_maker_fill=True,
                maker_limit_price=order.limit_price,
            )
            if trade is None:
                continue
            executed_trades.append(trade)
            self.storage.save_trade(trade)
            self._persist_account_state()
            sig = self.signals.get(order.symbol)
            try:
                self.experiment.append_event(
                    "TRADE_OPENED",
                    self._build_trade_open_payload(trade, sig, macro, source="autonomous_maker_limit"),
                )
            except Exception as exc:
                logger.warning("Failed appending maker TRADE_OPENED audit event: %s", exc)
            self._append_decision(
                DecisionLogEntry(
                    timestamp=now,
                    symbol=order.symbol,
                    regime=order.entry_regime,
                    composite_score=order.entry_score,
                    action=sig.action if sig else ("BUY" if order.side == "LONG" else "SELL"),
                    executed=True,
                    reason=f"MAKER LIMIT fill {order.side} {order.quantity} @ {trade.fill_price:.{spec.price_decimals}f} (0.0 bps slip)",
                    ai_verdict="APPROVE",
                    expected_edge_bps=order.expected_edge_bps,
                )
            )
            self._emit_thought(
                stage="PAPER_EXEC",
                symbol=order.symbol,
                headline=f"PAPER MAKER FILL · {order.side} {order.symbol} {order.quantity} @ {trade.fill_price:.{spec.price_decimals}f}",
                detail=f"Why I acted: Passive inside-spread limit filled at {trade.fill_price:.{spec.price_decimals}f} (0.00 bps adverse slip, {self.config.maker_fee_bps:.1f} bps maker fee). {order.rationale}",
                sentiment="pos" if order.side == "LONG" else "neg",
                metrics={"score": round(order.entry_score, 1), "ev_bps": round(order.expected_edge_bps, 1)},
                dedupe_s=0.0,
            )
            if spec.asset_class == "equity" and self.alpaca_paper.is_configured:
                self._schedule_alpaca_paper_mirror(order.symbol, order.side, order.quantity, trade.id)
            self._schedule_alert(
                self.notifier.notify_trade_opened(
                    symbol=order.symbol,
                    side=order.side,
                    qty=order.quantity,
                    fill_price=trade.fill_price,
                    stop_loss=order.stop_loss,
                    take_profit=order.take_profit,
                    slippage_bps=0.0,
                    why=f"[MAKER LIMIT] {order.rationale}",
                    vol_mult=order.vol_mult,
                )
            )
        return executed_trades

    def _execute_autonomous_entry_unlocked(
        self,
        sym: str,
        side: PositionSide,
        sig: CompositeSignal,
        entry_ref: float,
        orderbook: OrderBook | None,
        macro: MacroContext,
        now: float,
    ) -> TradeRecord | None:
        """Size (Quarter-Kelly + correlation-adjusted), risk-check, route (Passive Maker or Market Taker), persist, and audit-log."""
        spec = self.market_feed.get_spec(sym)
        if spec is None:
            return None
        if sym in self.limit_router.pending:
            return None
        nav = self.broker.get_nav()
        gross_exp = self.broker.get_gross_exposure()
        fx_rate = self.broker._effective_fx()

        from backend.strategies.cross_sectional import compute_return_correlation, get_sector_cluster

        # Compute live sector cluster exposure and empirical pairwise return correlations against open same-side positions
        sector_cluster = get_sector_cluster(sym, spec)
        current_sector_exp = 0.0
        max_same_side_corr = 0.0
        corr_with_sym: str | None = None
        same_side_corrs: list[float] = []
        cand_bars = (
            self.market_feed.get_cached_candles(sym, "1h")
            or self.market_feed.get_cached_candles(sym, "5m")
            or []
        )
        for open_sym, open_pos in self.broker.positions.items():
            open_spec = self.market_feed.get_spec(open_sym)
            if get_sector_cluster(open_sym, open_spec) == sector_cluster:
                current_sector_exp += abs(float(open_pos.notional_value))
            if open_pos.side == side and cand_bars:
                open_bars = (
                    self.market_feed.get_cached_candles(open_sym, "1h")
                    or self.market_feed.get_cached_candles(open_sym, "5m")
                    or []
                )
                if open_bars:
                    corr = compute_return_correlation(cand_bars, open_bars)
                    if corr > 0.0:
                        same_side_corrs.append(corr)
                    if corr > max_same_side_corr:
                        max_same_side_corr = corr
                        corr_with_sym = open_sym

        raw_qty = self.risk_manager.compute_position_size(
            nav=nav,
            cash=self.broker.cash,
            entry_price=entry_ref,
            stop_loss=sig.stop_loss,
            signal_confidence=sig.confidence,
            current_gross_exposure=gross_exp,
            config=self.config,
            fx_rate=fx_rate,
            vix=macro.vix,
            take_profit=sig.take_profit,
            expected_edge_bps=sig.expected_edge_bps,
            same_side_correlations=same_side_corrs,
        )
        qty = round(raw_qty, spec.qty_decimals)
        notional_acct = (qty * entry_ref) / fx_rate if fx_rate > 0.0 else qty * entry_ref

        risk_state = self._current_risk_state_unlocked()
        allowed, reason = self.risk_manager.can_open_position(
            symbol=sym,
            notional=notional_acct,
            risk_state=risk_state,
            positions=self.broker.positions,
            config=self.config,
            nav=nav,
            sector_cluster=sector_cluster,
            current_sector_exposure=current_sector_exp,
            max_same_side_correlation=max_same_side_corr,
            correlated_with_symbol=corr_with_sym,
        )
        if not allowed:
            self._append_decision(
                DecisionLogEntry(
                    timestamp=now,
                    symbol=sym,
                    regime=sig.regime,
                    composite_score=sig.composite_score,
                    action=sig.action,
                    executed=False,
                    reason=reason,
                    ai_verdict="VETO_RISK",
                    expected_edge_bps=sig.expected_edge_bps,
                ),
                dedupe_seconds=15.0,
            )
            if "Sector cap" in reason or "Correlation cap" in reason:
                self._emit_thought(
                    stage="EV_GATE",
                    symbol=sym,
                    headline=f"Portfolio guard blocked {side} {sym} — avoiding concentrated bet",
                    detail=f"Why I waited: {reason}. Keeping portfolio diversified across uncorrelated themes.",
                    sentiment="gold",
                    dedupe_s=300.0,
                )
            return None

        agent_contribs = {v.agent_name: v.weighted_contribution for v in sig.agents}
        agent_votes = {v.agent_name: v.score for v in sig.agents}
        rationale_txt = sig.ai_thesis or sig.rationale or f"Autonomous {side} entry ({sig.composite_score:+.1f})"

        # Smart Order Router: rest a passive MAKER limit when spread is meaningful (> 3.5 bps)
        # and urgency is non-extreme (|score| < 62); cross immediately on ultra-tight <= 3.5 bps markets.
        tick_for_sor = self.market_feed.get_tick(sym)
        live_spread_bps = (
            float(orderbook.spread_bps)
            if (orderbook is not None and orderbook.spread_bps > 0.0)
            else (float(tick_for_sor.spread_bps) if tick_for_sor is not None else 0.0)
        )
        if (
            bool(getattr(self.config, "passive_limit_execution", True))
            and abs(sig.composite_score) < 62.0
            and live_spread_bps > 3.5
        ):
            lim_px, ref_mid = self.limit_router.compute_passive_limit_price(
                side=side,
                tick=tick_for_sor,
                orderbook=orderbook,
                price_decimals=spec.price_decimals,
            )
            if lim_px > 0.0:
                pending_ord = self.limit_router.submit_limit(
                    symbol=sym,
                    side=side,
                    quantity=qty,
                    limit_price=lim_px,
                    ref_mid_price=ref_mid,
                    stop_loss=sig.stop_loss,
                    take_profit=sig.take_profit,
                    atr=sig.atr,
                    entry_score=sig.composite_score,
                    entry_regime=sig.regime,
                    rationale=rationale_txt,
                    agent_contributions=agent_contribs,
                    entry_agent_votes=agent_votes,
                    expected_edge_bps=sig.expected_edge_bps,
                    vol_mult=risk_state.vol_target_multiplier,
                    now=now,
                    ttl_seconds=float(getattr(self.config, "limit_order_ttl_seconds", 45)),
                )
                if pending_ord is not None:
                    self._emit_thought(
                        stage="PAPER_EXEC",
                        symbol=sym,
                        headline=f"Resting passive MAKER limit · {side} {sym} {qty} @ {lim_px:.{spec.price_decimals}f}",
                        detail=f"Why: Placing post-only inside-spread limit (TTL {int(self.config.limit_order_ttl_seconds)}s) instead of crossing spread to save fees & slippage.",
                        sentiment="gold",
                        metrics={"score": round(sig.composite_score, 1), "ev_bps": round(sig.expected_edge_bps, 1)},
                        dedupe_s=30.0,
                    )
                    return None

        trade = self.broker.open_position(
            symbol=sym,
            side=side,
            quantity=qty,
            ref_price=entry_ref,
            stop_loss=sig.stop_loss,
            take_profit=sig.take_profit,
            config=self.config,
            orderbook=orderbook,
            strategy_source="meridian_ai_ensemble",
            entry_score=sig.composite_score,
            rationale=rationale_txt,
            agent_contributions=agent_contribs,
            atr=sig.atr,
            now=now,
            entry_regime=sig.regime,
            entry_agent_votes=agent_votes,
            experiment_id=self.experiment.experiment_id,
        )
        if trade is None:
            return None

        self.storage.save_trade(trade)
        self._persist_account_state()
        try:
            self.experiment.append_event(
                "TRADE_OPENED",
                self._build_trade_open_payload(trade, sig, macro, source="autonomous"),
            )
        except Exception as exc:
            logger.warning("Failed appending TRADE_OPENED audit event: %s", exc)

        self._append_decision(
            DecisionLogEntry(
                timestamp=now,
                symbol=sym,
                regime=sig.regime,
                composite_score=sig.composite_score,
                action=sig.action,
                executed=True,
                reason=f"Opened {side} {qty} @ {trade.fill_price:.{spec.price_decimals}f}",
                ai_verdict=sig.ai_verdict,
                expected_edge_bps=sig.expected_edge_bps,
            )
        )
        self._emit_thought(
            stage="PAPER_EXEC",
            symbol=sym,
            headline=f"PAPER ONLY · OPEN {side} {sym} {qty} @ {trade.fill_price:.{spec.price_decimals}f}",
            detail=f"Why I acted: {sig.ai_thesis or sig.rationale} (SL {sig.stop_loss:.{spec.price_decimals}f} / TP {sig.take_profit:.{spec.price_decimals}f} · {trade.slippage_bps:.2f} bps slip · VIX {risk_state.vol_target_multiplier:.2f}x)",
            sentiment="pos" if side == "LONG" else "neg",
            metrics={"score": round(sig.composite_score, 1), "ev_bps": round(sig.expected_edge_bps, 1)},
            dedupe_s=0.0,
        )
        if spec.asset_class == "equity" and self.alpaca_paper.is_configured:
            self._schedule_alpaca_paper_mirror(sym, side, qty, trade.id)
        self._schedule_alert(
            self.notifier.notify_trade_opened(
                symbol=sym,
                side=side,
                qty=qty,
                fill_price=trade.fill_price,
                stop_loss=sig.stop_loss,
                take_profit=sig.take_profit,
                slippage_bps=trade.slippage_bps,
                why=rationale_txt,
                vol_mult=risk_state.vol_target_multiplier,
            )
        )
        return trade

    def _schedule_alert(self, coro: Any) -> None:
        """Fire-and-forget async notification dispatch that never blocks trading and never leaks unawaited coroutines."""
        if not (getattr(self.config, "notifications_enabled", True) and self.notifier.is_configured):
            try:
                coro.close()
            except Exception:
                pass
            return
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(coro)
        except RuntimeError:
            try:
                coro.close()
            except Exception:
                pass

    def _schedule_alpaca_paper_mirror(self, symbol: str, side: str, qty: float, trade_id: str) -> None:
        """Fire-and-forget paper order mirror to Alpaca Paper API + SHA-256 audit chain."""
        async def _mirror() -> None:
            res = await self.alpaca_paper.submit_paper_order(symbol=symbol, side=side, qty=qty)
            if res:
                try:
                    self.experiment.append_event(
                        "ALPACA_PAPER_MIRROR",
                        {"trade_id": trade_id, **res},
                    )
                except Exception as exc:
                    logger.warning("Failed logging ALPACA_PAPER_MIRROR audit event: %s", exc)

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_mirror())
        except RuntimeError:
            pass

    def _current_risk_state_unlocked(self) -> RiskState:
        from backend.strategies.cross_sectional import get_sector_cluster

        nav = self.broker.get_nav()
        sector_totals: dict[str, float] = {}
        for open_sym, open_pos in self.broker.positions.items():
            cluster = get_sector_cluster(open_sym, self.market_feed.get_spec(open_sym))
            sector_totals[cluster] = sector_totals.get(cluster, 0.0) + abs(float(open_pos.notional_value))
        sector_pcts = (
            {k: round((v / nav) * 100.0, 2) for k, v in sector_totals.items() if v > 0.0}
            if nav > 0.0
            else {}
        )
        macro = self.market_feed.get_macro_context()
        return self.risk_manager.evaluate_risk_state(
            nav=nav,
            day_start_nav=self.broker.day_start_nav,
            peak_nav=self.broker.peak_nav,
            positions=self.broker.positions,
            kill_switch_active=self.broker.kill_switch_active,
            config=self.config,
            historical_max_drawdown_pct=self.broker.get_max_drawdown_pct(),
            vix=macro.vix,
            sector_exposures_pct=sector_pcts,
        )

    # ------------------------------------------------------------------
    # WebSocket Streaming
    # ------------------------------------------------------------------

    async def register_ws(self, ws: WebSocket) -> None:
        async with self._ws_lock:
            self._ws_clients.add(ws)

    async def unregister_ws(self, ws: WebSocket) -> None:
        async with self._ws_lock:
            self._ws_clients.discard(ws)

    def _emit_thought(
        self,
        stage: str,
        headline: str,
        detail: str = "",
        symbol: str | None = None,
        sentiment: str = "neutral",
        metrics: dict[str, Any] | None = None,
        dedupe_s: float = 12.0,
    ) -> dict[str, Any] | None:
        now = time.time()
        dedupe_key = f"{stage}:{symbol or headline[:48]}"
        if dedupe_s > 0.0:
            prev = self._last_thought_dedupe.get(dedupe_key, 0.0)
            if (now - prev) < dedupe_s:
                return None
        self._last_thought_dedupe[dedupe_key] = now
        self.total_thoughts_count += 1
        ev = {
            "id": uuid.uuid4().hex[:10],
            "seq": self.total_thoughts_count,
            "timestamp": now,
            "stage": stage,
            "symbol": symbol,
            "headline": headline[:180],
            "detail": detail[:320],
            "sentiment": sentiment,
            "metrics": metrics or {},
        }
        self.thought_stream.appendleft(ev)
        # Fire-and-forget live push to connected browser WebSockets
        if self._ws_clients:
            try:
                asyncio.get_running_loop().create_task(
                    self.broadcast_event(
                        {
                            "type": "thought_event",
                            "event": ev,
                            "total_thoughts_count": self.total_thoughts_count,
                        }
                    )
                )
            except RuntimeError:
                pass
        return ev

    async def broadcast_event(self, payload: dict[str, Any]) -> None:
        """Push an ultra-low-latency incremental WebSocket frame (tick_delta or thought_event)."""
        async with self._ws_lock:
            clients = list(self._ws_clients)
        if not clients:
            return
        dead: list[WebSocket] = []

        async def _send_one(ws: WebSocket) -> None:
            try:
                await asyncio.wait_for(ws.send_json(payload), timeout=1.5)
            except Exception:
                dead.append(ws)

        await asyncio.gather(*(_send_one(ws) for ws in clients), return_exceptions=True)
        if dead:
            async with self._ws_lock:
                for ws in dead:
                    self._ws_clients.discard(ws)

    async def broadcast_snapshot(self) -> None:
        async with self._ws_lock:
            clients = list(self._ws_clients)
        if not clients:
            return

        payload = await self.get_snapshot()
        dead: list[WebSocket] = []

        async def _send_one(ws: WebSocket) -> None:
            try:
                await asyncio.wait_for(ws.send_json(payload), timeout=3.0)
            except Exception:
                dead.append(ws)

        await asyncio.gather(*(_send_one(ws) for ws in clients), return_exceptions=True)

        if dead:
            async with self._ws_lock:
                for ws in dead:
                    self._ws_clients.discard(ws)

    # ------------------------------------------------------------------
    # Public Query & Control APIs (used by FastAPI endpoints)
    # ------------------------------------------------------------------

    async def get_snapshot(self) -> dict[str, Any]:
        """Build the full real-time state snapshot including v2.0 macro, AI brain, thought stream, and graph."""
        now = time.time()
        ticks = self.market_feed.get_all_ticks()
        sentiments = self.news_engine.get_all_sentiments()
        recent_news = self.news_engine.get_news(symbol=None, limit=40)
        macro = self.market_feed.get_macro_context()

        async with self._state_lock:
            metrics = self.broker.get_metrics()
            risk = self._current_risk_state_unlocked()
            positions = [p.model_dump() for p in self.broker.positions.values()]
            recent_trades = [
                t.model_dump()
                for t in sorted(self.broker.trades, key=lambda x: x.timestamp, reverse=True)[:100]
            ]
            equity_curve = [pt.model_dump() for pt in self.broker.equity_curve[-300:]]
            decision_log = [d.model_dump() for d in list(self.decision_log)[:80]]
            signals_dump = {sym: sig.model_dump() for sym, sig in self.signals.items()}
            agent_stats = self.broker.get_agent_stats(self.signals)
            config_dump = self.config.model_dump()
            ai_status = self.ai_brain.get_status(
                llm_provider=self.llm_strategist.provider_name,
                llm_active=self.llm_strategist.is_active,
            )
            exp_status = self.experiment.get_status(metrics=metrics, ticks=ticks, risk=risk)
            from backend.experiment.diagnostics import compute_tca_and_diagnostics

            diagnostics = compute_tca_and_diagnostics(
                trades=self.broker.trades,
                initial_capital=self.broker.initial_capital,
                currency=self.broker.currency,
            )

        return {
            "type": "state_snapshot",
            "paper_only": PAPER_TRADING_ONLY,
            "execution_mode": "PAPER_ONLY_LIVE_DATA",
            "ws_feed_live": self.ws_feed_live,
            "timestamp": now,
            "server_uptime_s": round(max(0.0, now - self.start_time), 2),
            "avg_latency_ms": round(self.market_feed.get_avg_latency_ms(), 2),
            "config": config_dump,
            "metrics": metrics.model_dump(),
            "risk": risk.model_dump(),
            "macro": macro.model_dump(),
            "ai_brain": ai_status.model_dump(),
            "experiment": exp_status.model_dump(),
            "diagnostics": diagnostics,
            "notifications": self.notifier.get_status(),
            "options_flow": self.options_flow.get_all_cached(),
            "limit_router": self.limit_router.get_status(),
            "alpaca_paper": self.alpaca_paper.get_status(),
            "sec_filings_stats": dict(self.sec_filings.last_scan_stats),
            "upcoming_blackouts": self.event_calendar.get_upcoming_blackouts(now=now),
            "relative_strength": dict(self.relative_strength),
            "recent_audit_log": self.experiment.get_audit_log(limit=30),
            "memory_graph": self.memory_graph.get_stats(),
            "graph_topology": self.memory_graph.get_graph_topology(limit_nodes=72),
            "thought_stream": list(self.thought_stream),
            "total_thoughts_count": self.total_thoughts_count,
            "dynamic_symbols": [
                {
                    "symbol": s.symbol,
                    "name": s.name,
                    "asset_class": s.asset_class,
                    "sector": s.sector,
                    "price_decimals": s.price_decimals,
                    "qty_decimals": s.qty_decimals,
                }
                for s in self.market_feed.dynamic_specs.values()
            ],
            "radar": self.latest_radar,
            "ticks": {sym: t.model_dump() for sym, t in ticks.items()},
            "orderbooks": {
                sym: ob.model_dump()
                for sym, ob in list(self.market_feed.orderbooks.items())
            },
            "signals": signals_dump,
            "sentiments": {sym: s.model_dump() for sym, s in sentiments.items()},
            "positions": positions,
            "recent_trades": recent_trades,
            "equity_curve": equity_curve,
            "recent_news": [n.model_dump() for n in recent_news],
            "decision_log": decision_log,
            "agent_stats": agent_stats,
        }

    async def get_candles_with_indicators(
        self,
        symbol: str,
        timeframe: Timeframe = "5m",
        limit: int = 200,
    ) -> dict[str, Any]:
        """Return OHLCV candles along with aligned EMA(9/21/55), VWAP, and Bollinger Bands."""
        if self.market_feed.get_spec(symbol) is None:
            raise ValueError(f"Unknown symbol: {symbol}")

        limit = max(10, min(500, int(limit)))
        fetch_limit = max(limit + 60, 240)

        candles: list[Candle] = []
        if timeframe in ("1m", "5m"):
            cached = self.market_feed.get_cached_candles(symbol, timeframe)
            if len(cached) >= min(limit, 60):
                candles = cached
        if not candles:
            candles = await self.market_feed.fetch_candles(symbol, timeframe=timeframe, limit=fetch_limit)

        if not candles:
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "candles": [],
                "indicators": {
                    "ema_9": [],
                    "ema_21": [],
                    "ema_55": [],
                    "vwap": [],
                    "bb_upper": [],
                    "bb_lower": [],
                },
            }

        overlays = compute_chart_overlays(candles)
        sliced_candles = candles[-limit:]

        return {
            "symbol": symbol,
            "timeframe": timeframe,
            "candles": [c.model_dump() for c in sliced_candles],
            "indicators": {
                key: values[-limit:] for key, values in overlays.items()
            },
        }

    def get_orderbook(self, symbol: str) -> OrderBook | None:
        if self.market_feed.get_spec(symbol) is None:
            raise ValueError(f"Unknown symbol: {symbol}")
        return self.market_feed.get_orderbook(symbol)

    def get_news(self, symbol: str | None = None, limit: int = 80) -> dict[str, Any]:
        items = self.news_engine.get_news(symbol=symbol, limit=limit)
        sentiments = self.news_engine.get_all_sentiments()
        return {
            "items": [n.model_dump() for n in items],
            "sentiments": {sym: s.model_dump() for sym, s in sentiments.items()},
        }

    async def get_trades(self, limit: int = 250) -> list[TradeRecord]:
        async with self._state_lock:
            return sorted(self.broker.trades, key=lambda t: t.timestamp, reverse=True)[:limit]

    async def place_manual_order(self, req: ManualOrderRequest) -> dict[str, Any]:
        """Execute a discretionary manual market order (or close an opposite open position)."""
        spec = self.market_feed.get_spec(req.symbol)
        if spec is None:
            raise ValueError(f"Unknown symbol: {req.symbol}")
        tick = self.market_feed.get_tick(req.symbol)
        ob = self.market_feed.get_orderbook(req.symbol)

        if tick is None or tick.price <= 0.0:
            await self.market_feed.refresh_ticks_and_books()
            tick = self.market_feed.get_tick(req.symbol)
            ob = self.market_feed.get_orderbook(req.symbol)

        if tick is None or tick.price <= 0.0:
            raise ValueError(f"No live market price available for {req.symbol}")

        now = time.time()
        macro = self.market_feed.get_macro_context()
        async with self._state_lock:
            self.broker.set_fx_rate(macro.eur_usd_rate)
            if self.broker.kill_switch_active:
                raise ValueError("Kill switch is active — deactivate kill switch before placing orders")

            existing = self.broker.positions.get(req.symbol)
            target_side: PositionSide = "LONG" if req.side == "BUY" else "SHORT"
            ccy = self._currency_label()

            # If opposite position exists, manual order closes it cleanly
            if existing is not None:
                if existing.side != target_side:
                    entry_regime = existing.entry_regime
                    entry_votes = dict(existing.entry_agent_votes)
                    trade = self.broker.close_position(
                        symbol=req.symbol,
                        ref_price=tick.price,
                        action="MANUAL",
                        config=self.config,
                        orderbook=ob,
                        rationale=f"Manual {req.side} order closed {existing.side} {req.symbol}",
                        now=now,
                        experiment_id=self.experiment.experiment_id,
                    )
                    if trade is None:
                        raise ValueError(f"Failed to close existing position for {req.symbol}")
                    self.storage.save_trade(trade)
                    if entry_votes:
                        self.ai_brain.record_trade_outcome(
                            regime=entry_regime,
                            agent_votes=entry_votes,
                            side=trade.side,
                            realized_pnl_pct=trade.realized_pnl_pct,
                        )
                        self._persist_ai_brain()
                    try:
                        self.experiment.append_event(
                            "TRADE_CLOSED",
                            self._build_trade_close_payload(trade, entry_regime, entry_votes, macro),
                        )
                    except Exception as exc:
                        logger.warning("Failed appending manual TRADE_CLOSED audit event: %s", exc)

                    pt = self.broker.record_equity_point(now)
                    self.storage.save_equity_point(pt)
                    self._last_equity_record_ts = now
                    self._persist_account_state()
                    sig = self.signals.get(req.symbol)
                    self._append_decision(
                        DecisionLogEntry(
                            timestamp=now,
                            symbol=req.symbol,
                            regime=sig.regime if sig else entry_regime,
                            composite_score=sig.composite_score if sig else 0.0,
                            action=sig.action if sig else "HOLD",
                            executed=True,
                            reason=f"Manual close {existing.side} ({trade.realized_pnl:+.2f} {ccy})",
                        )
                    )
                    result = {
                        "ok": True,
                        "trade": trade.model_dump(),
                        "message": f"Closed existing {existing.side} {req.symbol} @ {trade.fill_price:.{spec.price_decimals}f}",
                    }
                else:
                    raise ValueError(f"Already holding {existing.side} position in {req.symbol}; close it first")
            else:
                ref_price = (
                    tick.ask
                    if (req.side == "BUY" and tick.ask > 0.0)
                    else (tick.bid if (req.side == "SELL" and tick.bid > 0.0) else tick.price)
                )
                fx_rate = self.broker._effective_fx()
                if req.quantity is not None and req.quantity > 0.0:
                    qty = float(req.quantity)
                elif req.notional_usd is not None and req.notional_usd > 0.0:
                    # notional_usd represents account currency notional (EUR when currency=EUR)
                    qty = (float(req.notional_usd) * fx_rate) / ref_price
                else:
                    default_notional_acct = min(self.broker.get_nav() * 0.10, self.broker.cash * 0.5)
                    qty = (default_notional_acct * fx_rate) / ref_price

                qty = round(qty, max(spec.qty_decimals, 4))
                notional_acct = (qty * ref_price) / fx_rate if fx_rate > 0.0 else qty * ref_price
                risk_state = self._current_risk_state_unlocked()
                allowed, reason = self.risk_manager.can_open_position(
                    symbol=req.symbol,
                    notional=notional_acct,
                    risk_state=risk_state,
                    positions=self.broker.positions,
                    config=self.config,
                    nav=self.broker.get_nav(),
                )
                if not allowed:
                    raise ValueError(reason)

                sl_pct = (req.stop_loss_pct if req.stop_loss_pct is not None else 1.8) / 100.0
                tp_pct = (req.take_profit_pct if req.take_profit_pct is not None else 3.6) / 100.0
                if target_side == "LONG":
                    stop_loss = ref_price * (1.0 - sl_pct)
                    take_profit = ref_price * (1.0 + tp_pct)
                else:
                    stop_loss = ref_price * (1.0 + sl_pct)
                    take_profit = ref_price * (1.0 - tp_pct)

                sig = self.signals.get(req.symbol)
                trade = self.broker.open_position(
                    symbol=req.symbol,
                    side=target_side,
                    quantity=qty,
                    ref_price=ref_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    config=self.config,
                    orderbook=ob,
                    strategy_source="manual",
                    entry_score=sig.composite_score if sig else 0.0,
                    rationale=f"Manual {req.side} {qty} {req.symbol}",
                    atr=sig.atr if sig else 0.0,
                    now=now,
                    entry_regime=sig.regime if sig else "MEAN_REVERTING",
                    entry_agent_votes={v.agent_name: v.score for v in sig.agents} if sig else {},
                    experiment_id=self.experiment.experiment_id,
                )
                if trade is None:
                    raise ValueError("Insufficient cash collateral to execute manual order")

                self.storage.save_trade(trade)
                try:
                    self.experiment.append_event(
                        "TRADE_OPENED",
                        self._build_trade_open_payload(trade, sig, macro, source="manual"),
                    )
                except Exception as exc:
                    logger.warning("Failed appending manual TRADE_OPENED audit event: %s", exc)

                pt = self.broker.record_equity_point(now)
                self.storage.save_equity_point(pt)
                self._last_equity_record_ts = now
                self._persist_account_state()
                self._append_decision(
                    DecisionLogEntry(
                        timestamp=now,
                        symbol=req.symbol,
                        regime=sig.regime if sig else "MEAN_REVERTING",
                        composite_score=sig.composite_score if sig else 0.0,
                        action=sig.action if sig else "HOLD",
                        executed=True,
                        reason=f"Manual {target_side} {qty} @ {trade.fill_price:.{spec.price_decimals}f}",
                    )
                )
                result = {
                    "ok": True,
                    "trade": trade.model_dump(),
                    "message": f"Opened manual {target_side} {qty} {req.symbol} @ {trade.fill_price:.{spec.price_decimals}f}",
                }

        await self.broadcast_snapshot()
        return result

    async def close_position_manual(self, symbol: str) -> dict[str, Any]:
        """Manually liquidate a single open position."""
        now = time.time()
        tick = self.market_feed.get_tick(symbol)
        ob = self.market_feed.get_orderbook(symbol)
        macro = self.market_feed.get_macro_context()

        async with self._state_lock:
            pos = self.broker.positions.get(symbol)
            if pos is None:
                raise ValueError(f"No open position for {symbol}")

            entry_regime = pos.entry_regime
            entry_votes = dict(pos.entry_agent_votes)
            ref_price = (
                tick.price
                if (tick is not None and tick.price > 0.0)
                else (ob.mid_price if (ob is not None and ob.mid_price > 0.0) else pos.current_price)
            )
            trade = self.broker.close_position(
                symbol=symbol,
                ref_price=ref_price,
                action="MANUAL",
                config=self.config,
                orderbook=ob,
                rationale=f"Manual close of {pos.side} {symbol}",
                now=now,
                experiment_id=self.experiment.experiment_id,
            )
            if trade is None:
                raise ValueError(f"Unable to close position for {symbol}")

            self.storage.save_trade(trade)
            if entry_votes:
                self.ai_brain.record_trade_outcome(
                    regime=entry_regime,
                    agent_votes=entry_votes,
                    side=trade.side,
                    realized_pnl_pct=trade.realized_pnl_pct,
                )
                self._persist_ai_brain()
            try:
                self.experiment.append_event(
                    "TRADE_CLOSED",
                    self._build_trade_close_payload(trade, entry_regime, entry_votes, macro),
                )
            except Exception as exc:
                logger.warning("Failed appending manual TRADE_CLOSED audit event: %s", exc)

            pt = self.broker.record_equity_point(now)
            self.storage.save_equity_point(pt)
            self._last_equity_record_ts = now
            self._persist_account_state()

            sig = self.signals.get(symbol)
            ccy = self._currency_label()
            self._append_decision(
                DecisionLogEntry(
                    timestamp=now,
                    symbol=symbol,
                    regime=sig.regime if sig else entry_regime,
                    composite_score=sig.composite_score if sig else 0.0,
                    action=sig.action if sig else "HOLD",
                    executed=True,
                    reason=f"Manual close {pos.side} ({trade.realized_pnl:+.2f} {ccy})",
                )
            )
            result = {"ok": True, "trade": trade.model_dump()}

        await self.broadcast_snapshot()
        return result

    async def toggle_autonomous(self, enabled: bool) -> dict[str, Any]:
        """Enable or pause autonomous execution loop."""
        async with self._state_lock:
            self.config.autonomous_enabled = bool(enabled)
            self._persist_config()
            cfg_dump = self.config.model_dump()

        await self.broadcast_snapshot()
        return {"ok": True, "config": cfg_dump}

    async def set_kill_switch(self, activate: bool) -> dict[str, Any]:
        """Activate emergency kill switch (halts bot & flattens all positions) or release it."""
        now = time.time()
        ticks = self.market_feed.get_all_ticks()
        macro = self.market_feed.get_macro_context()
        orderbooks = {
            sym: ob
            for sym in SYMBOL_MAP
            if (ob := self.market_feed.get_orderbook(sym)) is not None
        }

        async with self._state_lock:
            self.broker.kill_switch_active = bool(activate)
            closed_trades: list[TradeRecord] = []

            if activate:
                self.limit_router.cancel_all()
                open_meta = {
                    sym: (pos.entry_regime, dict(pos.entry_agent_votes))
                    for sym, pos in self.broker.positions.items()
                }
                self.config.autonomous_enabled = False
                self._persist_config()
                closed_trades = self.broker.flatten_all(
                    ticks=ticks,
                    orderbooks=orderbooks,
                    action="KILL_SWITCH",
                    config=self.config,
                    now=now,
                )
                ccy = self._currency_label()
                ai_learned = False
                for tr in closed_trades:
                    self.storage.save_trade(tr)
                    sig = self.signals.get(tr.symbol)
                    entry_regime, entry_votes = open_meta.get(
                        tr.symbol,
                        (sig.regime if sig else "HIGH_VOLATILITY", {}),
                    )
                    if entry_votes:
                        self.ai_brain.record_trade_outcome(
                            regime=entry_regime,
                            agent_votes=entry_votes,
                            side=tr.side,
                            realized_pnl_pct=tr.realized_pnl_pct,
                        )
                        ai_learned = True
                    try:
                        self.experiment.append_event(
                            "TRADE_CLOSED",
                            self._build_trade_close_payload(tr, entry_regime, entry_votes, macro),
                        )
                    except Exception as exc:
                        logger.warning("Failed appending KILL_SWITCH TRADE_CLOSED event: %s", exc)
                    self._append_decision(
                        DecisionLogEntry(
                            timestamp=now,
                            symbol=tr.symbol,
                            regime=sig.regime if sig else "HIGH_VOLATILITY",
                            composite_score=sig.composite_score if sig else 0.0,
                            action=sig.action if sig else "HOLD",
                            executed=True,
                            reason=f"KILL SWITCH liquidated {tr.side} ({tr.realized_pnl:+.2f} {ccy})",
                        )
                    )
                if ai_learned:
                    self._persist_ai_brain()
                pt = self.broker.record_equity_point(now)
                self.storage.save_equity_point(pt)
                self._last_equity_record_ts = now

            self._persist_account_state()
            risk_dump = self._current_risk_state_unlocked().model_dump()
            closed_dump = [t.model_dump() for t in closed_trades]

        if activate:
            self._schedule_alert(
                self.notifier.send_alert(
                    title="KILL SWITCH ACTIVATED · All Paper Positions Flattened",
                    body=f"Emergency kill switch halted autonomous execution and liquidated `{len(closed_dump)}` open paper position(s).",
                    level="neg",
                )
            )

        await self.broadcast_snapshot()
        return {"ok": True, "closed_trades": closed_dump, "risk": risk_dump}

    async def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Apply partial or full BotConfig updates with Pydantic validation."""
        async with self._state_lock:
            current = self.config.model_dump()
            for key, val in patch.items():
                if key == "strategy_weights" and isinstance(val, dict):
                    merged = dict(current.get("strategy_weights", DEFAULT_STRATEGY_WEIGHTS))
                    merged.update({k: float(v) for k, v in val.items()})
                    current["strategy_weights"] = merged
                elif key in current:
                    current[key] = val
            self.config = BotConfig.model_validate(current)
            self._persist_config()
            cfg_dump = self.config.model_dump()

        await self.broadcast_snapshot()
        return {"ok": True, "config": cfg_dump}

    async def reset_account(self, initial_capital: float = 5000.0) -> dict[str, Any]:
        """Clear persisted paper trading history and reinitialize capital in account currency."""
        cap = float(initial_capital)
        if cap < 100.0:
            raise ValueError("Initial capital must be at least 100")

        async with self._state_lock:
            self.limit_router.cancel_all()
            self.storage.clear_paper_account()
            self.risk_manager.reset()
            self.broker.reset(initial_capital=cap, currency=self.config.currency)
            self.config.initial_capital = cap
            self.decision_log.clear()
            self._last_skip_log.clear()
            if self.broker.equity_curve:
                self.storage.save_equity_point(self.broker.equity_curve[-1])
                self._last_equity_record_ts = self.broker.equity_curve[-1].timestamp
            self._persist_config()
            self._persist_account_state()
            metrics_dump = self.broker.get_metrics().model_dump()

        await self.broadcast_snapshot()
        return {"ok": True, "metrics": metrics_dump}

    async def start_new_experiment(
        self,
        name: str | None = None,
        initial_capital: float = 5000.0,
        target_days: int = 14,
    ) -> dict[str, Any]:
        """Reset paper account to EUR capital, clear old positions/trades, start fresh SHA-256 audit chain, and broadcast."""
        cap = float(initial_capital)
        if cap < 100.0:
            raise ValueError("Initial capital must be at least €100")
        days = max(1, int(target_days))
        ticks = self.market_feed.get_all_ticks()
        macro = self.market_feed.get_macro_context()

        async with self._state_lock:
            self.limit_router.cancel_all()
            self.storage.clear_paper_account()
            self.risk_manager.reset()
            self.config.currency = "EUR"
            self.config.initial_capital = cap
            self.broker.set_fx_rate(macro.eur_usd_rate)
            self.broker.reset(initial_capital=cap, currency="EUR")
            self.decision_log.clear()
            self._last_skip_log.clear()

            exp_status = self.experiment.start_new_experiment(
                config=self.config,
                ticks=ticks,
                name=name,
                initial_capital=cap,
                target_days=days,
            )
            self.broker.active_experiment_id = self.experiment.experiment_id

            if self.broker.equity_curve:
                self.storage.save_equity_point(self.broker.equity_curve[-1])
                self._last_equity_record_ts = self.broker.equity_curve[-1].timestamp
            self._last_experiment_equity_ts = time.time()
            self._persist_config()
            self._persist_account_state()
            exp_dump = exp_status.model_dump()

        await self.broadcast_snapshot()
        return {"ok": True, "experiment": exp_dump}

    async def get_experiment_status(self) -> ExperimentStatus:
        """Return live ExperimentStatus with benchmark alpha and readiness gates."""
        ticks = self.market_feed.get_all_ticks()
        async with self._state_lock:
            metrics = self.broker.get_metrics()
            risk = self._current_risk_state_unlocked()
            return self.experiment.get_status(metrics=metrics, ticks=ticks, risk=risk)

    async def verify_experiment_chain(self) -> dict[str, Any]:
        """Cryptographically verify the SHA-256 audit chain for the active experiment."""
        verified, records, latest_hash = self.experiment.verify_chain()
        return {
            "verified": verified,
            "records": records,
            "latest_hash": latest_hash,
        }

    async def get_experiment_audit_log(self, limit: int = 200) -> dict[str, Any]:
        """Return newest-first SHA-256 chained audit records for the active experiment."""
        return {
            "experiment_id": self.experiment.experiment_id,
            "records": self.experiment.get_audit_log(limit=limit),
        }

    async def get_experiment_report(self, fmt: str = "markdown") -> tuple[str, Any]:
        """Generate a scientific experiment audit report in Markdown or JSON format."""
        ticks = self.market_feed.get_all_ticks()
        async with self._state_lock:
            metrics = self.broker.get_metrics()
            risk = self._current_risk_state_unlocked()
            ai_status = self.ai_brain.get_status(
                llm_provider=self.llm_strategist.provider_name,
                llm_active=self.llm_strategist.is_active,
            )
            trades = sorted(self.broker.trades, key=lambda t: t.timestamp, reverse=True)
            exp_id = self.experiment.experiment_id
            if fmt.lower() == "json":
                return exp_id, self.experiment.generate_report_json(
                    metrics=metrics,
                    ticks=ticks,
                    risk=risk,
                    ai_status=ai_status,
                    trades=trades,
                )
            return exp_id, self.experiment.generate_report_markdown(
                metrics=metrics,
                ticks=ticks,
                risk=risk,
                ai_status=ai_status,
                trades=trades,
            )

    async def get_experiment_diagnostics(self) -> dict[str, Any]:
        """Return institutional Transaction-Cost Analysis (TCA) & self-diagnostic attribution."""
        from backend.experiment.diagnostics import compute_tca_and_diagnostics

        async with self._state_lock:
            return compute_tca_and_diagnostics(
                trades=self.broker.trades,
                initial_capital=self.broker.initial_capital,
                currency=self.broker.currency,
            )

    async def send_test_notification(self) -> dict[str, Any]:
        """Send a safe PAPER-ONLY verification alert to configured Discord/Telegram channels."""
        if not self.notifier.is_configured:
            return {
                "ok": False,
                "status": self.notifier.get_status(),
                "message": "Set DISCORD_WEBHOOK_URL or TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID before starting Meridian to enable live phone alerts.",
            }
        async with self._state_lock:
            m = self.broker.get_metrics()
        ok = await self.notifier.send_alert(
            title=f"Meridian Test Alert · {self.experiment.experiment_id}",
            body=f"Live alert channel verified. Current Paper NAV: `{m.currency} {m.nav:,.2f}` ({m.total_return_pct:+.2f}%).",
            level="gold",
        )
        return {
            "ok": ok,
            "status": self.notifier.get_status(),
            "message": "Test alert delivered." if ok else f"Delivery failed: {self.notifier.last_error or 'network error'}",
        }

    async def get_ai_status(self) -> AIBrainStatus:
        """Return live Meridian AI Brain Bayesian telemetry and LLM overlay status."""
        async with self._state_lock:
            return self.ai_brain.get_status(
                llm_provider=self.llm_strategist.provider_name,
                llm_active=self.llm_strategist.is_active,
            )

    async def run_backtest(self, req: BacktestRequest) -> BacktestResult:
        """Run zero-lookahead historical backtest on real exchange candles."""
        spec = self.market_feed.get_spec(req.symbol)
        if spec is None:
            raise ValueError(f"Unknown symbol: {req.symbol}")

        candles = await self.market_feed.fetch_candles(
            req.symbol, timeframe=req.timeframe, limit=300
        )
        if not candles:
            candles = self.market_feed.get_cached_candles(req.symbol, req.timeframe)
        if len(candles) < 30:
            raise ValueError(
                f"Insufficient historical candles for {req.symbol} ({req.timeframe}): got {len(candles)}"
            )

        benchmark_candles: list[Candle] | None = None
        bench_sym = "SPY" if spec.asset_class == "equity" else "BTC-USD"
        if req.symbol != bench_sym and bench_sym in SYMBOL_MAP:
            benchmark_candles = await self.market_feed.fetch_candles(
                bench_sym, timeframe=req.timeframe, limit=300
            )
            if not benchmark_candles:
                benchmark_candles = (
                    self.market_feed.get_cached_candles(bench_sym, req.timeframe) or None
                )

        return await asyncio.to_thread(
            self.backtest_engine.run, req, candles, benchmark_candles
        )

    async def run_walk_forward(self, req: BacktestRequest) -> dict[str, Any]:
        """Run institutional 3-fold Walk-Forward OOS validation, Deflated Sharpe Ratio & 500-path Monte-Carlo stress test."""
        from backend.backtest.walk_forward import run_walk_forward_validation

        spec = self.market_feed.get_spec(req.symbol)
        if spec is None:
            raise ValueError(f"Unknown symbol: {req.symbol}")

        candles = await self.market_feed.fetch_candles(
            req.symbol, timeframe=req.timeframe, limit=300
        )
        if not candles:
            candles = self.market_feed.get_cached_candles(req.symbol, req.timeframe)
        if len(candles) < 30:
            raise ValueError(
                f"Insufficient historical candles for {req.symbol} ({req.timeframe}): got {len(candles)}"
            )

        benchmark_candles: list[Candle] | None = None
        bench_sym = "SPY" if spec.asset_class == "equity" else "BTC-USD"
        if req.symbol != bench_sym and bench_sym in SYMBOL_MAP:
            benchmark_candles = await self.market_feed.fetch_candles(
                bench_sym, timeframe=req.timeframe, limit=300
            )
            if not benchmark_candles:
                benchmark_candles = (
                    self.market_feed.get_cached_candles(bench_sym, req.timeframe) or None
                )

        return await asyncio.to_thread(
            run_walk_forward_validation, req, candles, benchmark_candles, 3, 500
        )

    # ------------------------------------------------------------------
    # Institutional Equity Deep Research & Screener
    # ------------------------------------------------------------------

    def _ensure_research_engine(self) -> Any:
        if self.research_engine is None:
            from backend.research.deep_research import EquityDeepResearchEngine

            self.research_engine = EquityDeepResearchEngine()
        return self.research_engine

    async def run_deep_research(
        self,
        symbol: str,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Run institutional multi-pillar Equity Deep Research dossier for any valid ticker."""
        sym = symbol.strip().upper()
        if not re.fullmatch(r"[A-Za-z0-9.\-]{1,12}", sym):
            raise ValueError(f"Invalid ticker symbol: {symbol}")

        research_engine = self._ensure_research_engine()
        sig = self.signals.get(sym)
        macro = self.market_feed.get_macro_context()
        async with self._state_lock:
            nav_eur = self.broker.get_nav()
            broker_fx = self.broker.eur_usd_rate
        eur_usd_rate = macro.eur_usd_rate if macro.eur_usd_rate > 0.0 else broker_fx

        dossier = await research_engine.analyze(
            sym,
            signal=sig,
            news_engine=self.news_engine,
            memory_graph=self.memory_graph,
            llm_strategist=self.llm_strategist,
            eur_usd_rate=eur_usd_rate,
            nav_eur=nav_eur,
            force_refresh=force_refresh,
        )
        if "-" not in sym and getattr(self.config, "options_flow_enabled", True):
            try:
                opt = await self.options_flow.refresh_symbol(sym)
                if opt is not None:
                    dossier["options_flow"] = opt
            except Exception:
                pass
        return dossier

    async def get_deep_research_report(
        self,
        symbol: str,
        force_refresh: bool = False,
    ) -> tuple[str, str]:
        """Run or load an equity deep-research dossier and render it as Markdown."""
        sym = symbol.strip().upper()
        dossier = await self.run_deep_research(sym, force_refresh=force_refresh)
        research_engine = self._ensure_research_engine()
        markdown = research_engine.to_markdown_dossier(dossier)
        return sym, markdown

    def get_equity_screener(self) -> list[dict[str, Any]]:
        """Return all universe equities ranked by conviction / |composite_score|."""
        items: list[dict[str, Any]] = []
        for sym in EQUITY_SYMBOLS:
            spec = SYMBOL_MAP[sym]
            tick = self.market_feed.get_tick(sym)
            sig = self.signals.get(sym)
            sentiment = self.news_engine.get_symbol_sentiment(sym)

            price = (
                tick.price
                if (tick is not None and tick.price > 0.0)
                else (sig.target_entry if sig is not None else 0.0)
            )
            items.append(
                {
                    "symbol": spec.symbol,
                    "name": spec.name,
                    "sector": spec.sector,
                    "price": round(float(price), spec.price_decimals),
                    "change_24h_pct": round(float(tick.change_24h_pct), 4) if tick is not None else 0.0,
                    "market_state": tick.market_state if tick is not None else "CLOSED",
                    "regime": sig.regime if sig is not None else "MEAN_REVERTING",
                    "composite_score": round(float(sig.composite_score), 3) if sig is not None else 0.0,
                    "htf_bias": round(float(sig.htf_bias), 4) if sig is not None else 0.0,
                    "expected_edge_bps": round(float(sig.expected_edge_bps), 2) if sig is not None else 0.0,
                    "ai_verdict": sig.ai_verdict if sig is not None else "HOLD",
                    "news_sentiment": round(float(sentiment.score), 4) if sentiment is not None else 0.0,
                    "action": sig.action if sig is not None else "HOLD",
                }
            )

        items.sort(
            key=lambda item: (
                abs(item["composite_score"]),
                abs(item["expected_edge_bps"]),
                abs(item["htf_bias"]),
            ),
            reverse=True,
        )
        return items

    # ------------------------------------------------------------------
    # All-Seeing Eye — 10,338-Stock Omniscience Radar & Dynamic Promotion
    # ------------------------------------------------------------------

    async def _coinbase_ws_loop(self) -> None:
        """Native sub-second Coinbase Exchange WebSocket ticker feed for near-zero-latency crypto updates."""
        try:
            import websockets
        except ImportError:
            logger.info("websockets package not installed; using fast REST polling.")
            return

        ws_url = "wss://ws-feed.exchange.coinbase.com"
        product_ids = [SYMBOL_MAP[s].coinbase_id for s in CRYPTO_SYMBOLS if SYMBOL_MAP[s].coinbase_id]
        backoff = 1.0

        while self._running:
            try:
                async with websockets.connect(
                    ws_url, open_timeout=6.0, ping_interval=20.0, ping_timeout=10.0
                ) as ws:
                    await ws.send(
                        json.dumps(
                            {
                                "type": "subscribe",
                                "product_ids": product_ids,
                                "channels": ["ticker"],
                            }
                        )
                    )
                    self.ws_feed_live = True
                    backoff = 1.0
                    logger.info("Native Coinbase Exchange WebSocket live for %s", ", ".join(product_ids))

                    async for raw in ws:
                        if not self._running:
                            break
                        try:
                            msg = json.loads(raw)
                        except Exception:
                            continue
                        if msg.get("type") != "ticker":
                            continue
                        sym = str(msg.get("product_id", ""))
                        if sym not in SYMBOL_MAP:
                            continue
                        try:
                            price = float(msg["price"])
                            bid = float(msg.get("best_bid") or price)
                            ask = float(msg.get("best_ask") or price)
                            open_24h = float(msg.get("open_24h") or price)
                            high_24h = float(msg.get("high_24h") or price)
                            low_24h = float(msg.get("low_24h") or price)
                            vol_24h = float(msg.get("volume_24h") or 0.0)
                        except (KeyError, ValueError, TypeError):
                            continue
                        if price <= 0.0:
                            continue
                        now = time.time()
                        chg_24h = ((price - open_24h) / open_24h) * 100.0 if open_24h > 0 else 0.0
                        mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else price
                        spread_bps = ((ask - bid) / mid) * 10000.0 if (mid > 0 and ask >= bid) else 0.0
                        prev = self.market_feed.ticks.get(sym)
                        spec = SYMBOL_MAP[sym]
                        updated = prev.model_copy(
                            update={
                                "price": price,
                                "bid": bid,
                                "ask": ask,
                                "spread_bps": round(spread_bps, 4),
                                "change_24h_pct": round(chg_24h, 4),
                                "volume_24h": vol_24h,
                                "high_24h": high_24h,
                                "low_24h": low_24h,
                                "timestamp": now,
                                "latency_ms": 12.0,
                                "market_state": "24/7",
                                "market_open": True,
                            }
                        ) if prev is not None else None
                        if updated is not None:
                            self.market_feed.ticks[sym] = updated
                            # Push sub-second tick delta (throttled cleanly to 180ms/symbol)
                            last_push = self._last_ws_tick_push.get(sym, 0.0)
                            if self._ws_clients and (now - last_push) >= 0.18:
                                self._last_ws_tick_push[sym] = now
                                asyncio.create_task(
                                    self.broadcast_event(
                                        {
                                            "type": "tick_delta",
                                            "symbol": sym,
                                            "tick": updated.model_dump(),
                                            "timestamp": now,
                                        }
                                    )
                                )
            except asyncio.CancelledError:
                self.ws_feed_live = False
                raise
            except Exception as exc:
                self.ws_feed_live = False
                logger.warning("Coinbase WS disconnected (%s); reconnecting in %.1fs", exc, backoff)
                await asyncio.sleep(backoff)
                backoff = min(15.0, backoff * 1.8)

    async def _omniscience_loop(self) -> None:
        """Periodically scan all 10,338 SEC stocks + 12 causal supply-chain themes from live news."""
        await asyncio.sleep(2.0)
        while self._running:
            try:
                await self.run_radar_scan()
                await self.broadcast_snapshot()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Error in _omniscience_loop: %s", exc)
            await asyncio.sleep(self.RADAR_INTERVAL_S)

    async def run_radar_scan(self) -> dict[str, Any]:
        """Run immediate 10,338-stock SEC news & causal ripple scan and optional auto-promotion."""
        news_items = self.news_engine.get_news(symbol=None, limit=140)
        if not news_items:
            try:
                news_items = await self.news_engine.refresh_news()
            except Exception:
                news_items = []

        # Ensure 10,338 SEC issuer directory is indexed before scanning live Form 4 & Form 8-K Atom feeds
        await self.radar.ensure_sec_directory()
        live_sec_filings: list[dict[str, Any]] = []
        if getattr(self.config, "sec_filings_enabled", True) and self.radar.cik_to_company:
            try:
                live_sec_filings = await self.sec_filings.scan_filings(self.radar.cik_to_company)
            except Exception as exc:
                logger.debug("SEC Form 4/8-K scan skipped: %s", exc)

        promoted_now = set(self.market_feed.dynamic_specs.keys())
        snapshot = await self.radar.scan(
            news_items=news_items,
            memory_graph=self.memory_graph,
            llm_strategist=self.llm_strategist,
            promoted_symbols=promoted_now,
            max_discoveries=14,
            sec_filings=live_sec_filings,
        )

        # Emit live cognition thoughts & optional Telegram/Discord alert for top discoveries
        for disc in snapshot.get("discoveries", [])[:5]:
            dir_phrase = "bullish Long" if disc["direction"] == "LONG" else "bearish Short"
            self._emit_thought(
                stage="CAUSAL_LINK",
                symbol=disc["symbol"],
                headline=f"Connected {disc['symbol']} ({dir_phrase}, conv {disc['conviction_score']:.0f}/100) via {disc['theme']}",
                detail=f"Why I linked this: {disc.get('causal_chain', '')}",
                sentiment="pos" if disc["direction"] == "LONG" else "neg",
                metrics={"price": disc.get("price"), "chg_1d": disc.get("change_1d_pct")},
                dedupe_s=1800.0,
            )
            if (
                disc.get("is_liquid", True)
                and "Form 4" in str(disc.get("theme", ""))
                and float(disc.get("conviction_score", 0.0)) >= 68.0
            ):
                self._schedule_alert(
                    self.notifier.notify_sec_insider_cluster(
                        symbol=disc["symbol"],
                        company_name=disc.get("company_name") or disc["symbol"],
                        cluster_count=max(2, int(disc.get("mention_count", 2))),
                        price=float(disc.get("price") or 0.0),
                    )
                )

        # Auto-promote high-conviction hidden gems into the live autonomous trading pool
        if self.config.auto_promote_discoveries:
            max_slots = max(0, min(MAX_DYNAMIC_POOL, int(self.config.max_dynamic_symbols)))
            for disc in snapshot.get("discoveries", []):
                if len(self.market_feed.dynamic_specs) >= max_slots:
                    break
                sym = disc["symbol"]
                if (
                    disc.get("is_hidden_gem")
                    and disc.get("is_liquid", True)
                    and float(disc.get("price", 0.0)) >= float(self.config.min_equity_price_usd)
                    and float(disc.get("conviction_score", 0.0)) >= 66.0
                    and sym not in SYMBOL_MAP
                    and sym not in self.market_feed.dynamic_specs
                ):
                    try:
                        await self.promote_symbol(
                            symbol=sym,
                            name=disc.get("company_name"),
                            sector=disc.get("theme", "All-Seeing Radar"),
                            reason=disc.get("causal_chain", "Auto-promoted by All-Seeing Eye"),
                            broadcast=False,
                        )
                        disc["promoted_to_live"] = True
                    except Exception as exc:
                        logger.debug("Auto-promotion skipped for %s: %s", sym, exc)

        # Sync promoted flags
        live_set = set(self.market_feed.dynamic_specs.keys()) | set(SYMBOL_MAP.keys())
        for disc in snapshot.get("discoveries", []):
            disc["promoted_to_live"] = disc["symbol"] in live_set

        self.latest_radar = snapshot
        return snapshot

    async def promote_symbol(
        self,
        symbol: str,
        name: str | None = None,
        sector: str = "All-Seeing Radar",
        reason: str = "Manual promotion from All-Seeing Radar",
        broadcast: bool = True,
    ) -> dict[str, Any]:
        """Promote ANY of the 10,338 US SEC equities into the live streaming & trading pool."""
        sym = symbol.strip().upper()
        if not re.fullmatch(r"[A-Za-z0-9.\-]{1,12}", sym):
            raise ValueError(f"Invalid ticker symbol: {symbol}")

        if sym in SYMBOL_MAP:
            return {"ok": True, "symbol": sym, "already_core": True}

        if len(self.market_feed.dynamic_specs) >= MAX_DYNAMIC_POOL and sym not in self.market_feed.dynamic_specs:
            raise ValueError(f"Maximum of {MAX_DYNAMIC_POOL} dynamic radar stocks reached; remove one first.")

        if not name:
            resolved = await self.radar.resolve_ticker(sym)
            if resolved:
                name = resolved["company_name"]

        spec = await self.market_feed.register_dynamic_symbol(sym, name=name, sector=sector)
        self._persist_dynamic_symbols()
        why_promo = reason.strip()
        if why_promo and not why_promo.lower().startswith("why "):
            why_promo = f"Why I added {sym}: {why_promo}"
        if len(why_promo) > 250:
            why_promo = why_promo[:247].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
        self._emit_thought(
            stage="RADAR_PROMOTE",
            symbol=sym,
            headline=f"Added {sym} ({spec.name}) into live paper-trading pool",
            detail=why_promo,
            sentiment="gold",
            dedupe_s=1800.0,
        )
        try:
            self.experiment.append_event(
                "RADAR_DISCOVERY_PROMOTED",
                {"symbol": sym, "company_name": spec.name, "sector": spec.sector, "reason": reason[:240]},
            )
        except Exception:
            pass

        # Update latest_radar flag if present
        for disc in self.latest_radar.get("discoveries", []):
            if disc.get("symbol") == sym:
                disc["promoted_to_live"] = True

        # Trigger quick evaluation so signal & consensus appear immediately
        try:
            await self._evaluate_cycle(refresh_remote=False)
        except Exception:
            pass

        if broadcast:
            await self.broadcast_snapshot()

        return {
            "ok": True,
            "symbol": spec.symbol,
            "name": spec.name,
            "sector": spec.sector,
        }

    async def unpromote_symbol(self, symbol: str) -> dict[str, Any]:
        """Remove a dynamically promoted equity from the live watchlist if no open position exists."""
        sym = symbol.strip().upper()
        if sym in SYMBOL_MAP:
            raise ValueError(f"{sym} is a core universe symbol and cannot be removed.")
        async with self._state_lock:
            if sym in self.broker.positions:
                raise ValueError(f"Cannot remove {sym} while an open paper position exists.")
            removed = self.market_feed.unregister_dynamic_symbol(sym)
            self.signals.pop(sym, None)
            self._persist_dynamic_symbols()
        for disc in self.latest_radar.get("discoveries", []):
            if disc.get("symbol") == sym:
                disc["promoted_to_live"] = False
        await self.broadcast_snapshot()
        return {"ok": removed, "symbol": sym}

