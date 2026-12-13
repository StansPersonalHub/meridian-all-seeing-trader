"""Comprehensive live & unit test suite for MarketFeed, NewsSentimentEngine, and MeridianStorage."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import time
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import CRYPTO_SYMBOLS, EQUITY_SYMBOLS, UNIVERSE
from backend.data.market_feed import MarketFeed
from backend.data.storage import MeridianStorage
from backend.experiment.tracker import ExperimentTracker
from backend.models import (
    AIBrainStatus,
    BotConfig,
    EquityPoint,
    MarketTick,
    NewsItem,
    PerformanceMetrics,
    Position,
    RiskState,
    TradeRecord,
)
from backend.news.sentiment_engine import NewsSentimentEngine


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# 1. Live MarketFeed Tests (Coinbase Exchange + Kraken + Yahoo Finance)
# ---------------------------------------------------------------------------


def test_market_feed_live_ticks_books_and_cross_venue():
    async def scenario():
        feed = MarketFeed()
        try:
            ticks = await feed.refresh_ticks_and_books()
            assert len(ticks) >= 8, f"Expected live ticks for most universe symbols, got {list(ticks.keys())}"
            assert feed.get_avg_latency_ms() > 0.0

            # Verify live crypto ticks (Coinbase primary + Kraken cross-venue)
            btc = feed.get_tick("BTC-USD")
            assert btc is not None
            assert btc.asset_class == "crypto"
            assert btc.price > 1000.0
            assert btc.bid > 0 and btc.ask >= btc.bid
            assert btc.spread_bps >= 0.0
            assert btc.high_24h >= btc.low_24h > 0
            assert btc.volume_24h > 0
            assert btc.market_open is True
            assert btc.cross_venue_price is not None and btc.cross_venue_price > 1000.0
            assert btc.cross_venue_spread_bps is not None
            assert abs(btc.cross_venue_spread_bps) < 500.0  # Within 5% across Coinbase vs Kraken

            # Verify all crypto symbols have valid L2 orderbooks
            for sym in CRYPTO_SYMBOLS:
                tick = feed.get_tick(sym)
                assert tick is not None, f"Missing live tick for {sym}"
                assert tick.price > 0
                book = feed.get_orderbook(sym)
                assert book is not None, f"Missing live L2 orderbook for {sym}"
                assert 1 <= len(book.bids) <= 15
                assert 1 <= len(book.asks) <= 15
                assert book.best_bid > 0 and book.best_ask >= book.best_bid
                assert book.mid_price > 0
                assert book.spread_bps >= 0.0
                assert -1.0 <= book.imbalance <= 1.0
                # Bids descending, asks ascending
                for i in range(len(book.bids) - 1):
                    assert book.bids[i].price >= book.bids[i + 1].price
                for i in range(len(book.asks) - 1):
                    assert book.asks[i].price <= book.asks[i + 1].price

            # Verify live US equity ticks (Yahoo Finance + tight synthetic L2 orderbook)
            for sym in EQUITY_SYMBOLS:
                tick = feed.get_tick(sym)
                assert tick is not None, f"Missing live equity tick for {sym}"
                assert tick.asset_class == "equity"
                assert tick.price > 0
                assert tick.venue == "Yahoo Finance"
                book = feed.get_orderbook(sym)
                assert book is not None, f"Missing synthetic L2 orderbook for {sym}"
                assert len(book.bids) == 15 and len(book.asks) == 15
                assert book.best_bid < book.best_ask
                assert 0.0 < book.spread_bps < 25.0  # Tight ~2 bps synthetic spread
                assert -1.0 <= book.imbalance <= 1.0
        finally:
            await feed.close()

    _run(scenario())


def test_market_feed_live_candles_sorted_and_valid():
    async def scenario():
        feed = MarketFeed()
        try:
            btc_5m = await feed.fetch_candles("BTC-USD", timeframe="5m", limit=120)
            assert len(btc_5m) >= 50
            assert len(btc_5m) <= 120
            for i in range(len(btc_5m) - 1):
                assert btc_5m[i].timestamp < btc_5m[i + 1].timestamp
            for c in btc_5m:
                assert c.low <= c.open <= c.high
                assert c.low <= c.close <= c.high
                assert c.low > 0 and c.volume >= 0

            # Cached accessor returns identical data
            assert len(feed.get_cached_candles("BTC-USD", "5m")) == len(btc_5m)

            # Equity candles from Yahoo Finance
            nvda_5m = await feed.fetch_candles("NVDA", timeframe="5m", limit=120)
            assert len(nvda_5m) >= 30
            for i in range(len(nvda_5m) - 1):
                assert nvda_5m[i].timestamp < nvda_5m[i + 1].timestamp
            for c in nvda_5m:
                assert c.low <= c.open <= c.high
                assert c.low <= c.close <= c.high
                assert c.close > 0

            spy_1h = await feed.fetch_candles("SPY", timeframe="1h", limit=100)
            assert len(spy_1h) >= 20
            assert spy_1h[0].timestamp < spy_1h[-1].timestamp
        finally:
            await feed.close()

    _run(scenario())


def test_market_feed_kraken_ohlc_fallback_resilience():
    async def scenario():
        feed = MarketFeed()
        try:
            # Simulate Coinbase candles failing -> should cleanly fallback to live Kraken OHLC
            async def _broken_coinbase(*args, **kwargs):
                return []

            feed._fetch_coinbase_candles = _broken_coinbase  # type: ignore[method-assign]
            eth_candles = await feed.fetch_candles("ETH-USD", timeframe="5m", limit=80)
            assert len(eth_candles) >= 30
            assert eth_candles[0].timestamp < eth_candles[-1].timestamp
            assert all(c.close > 0 for c in eth_candles)
        finally:
            await feed.close()

    _run(scenario())


# ---------------------------------------------------------------------------
# 2. Live NewsSentimentEngine & Financial NLP Tests
# ---------------------------------------------------------------------------


def test_news_engine_live_rss_ingestion():
    async def scenario():
        engine = NewsSentimentEngine()
        try:
            items = await engine.refresh_news()
            assert len(items) >= 15, f"Expected live RSS headlines, got {len(items)}"
            assert len(items) <= engine.MAX_ARTICLES

            # Sorted newest-first and unique IDs
            ids = [item.id for item in items]
            assert len(ids) == len(set(ids))
            for i in range(len(items) - 1):
                assert items[i].published_at >= items[i + 1].published_at

            # Every article respects schema bounds and has clean HTML-stripped titles
            for item in items:
                assert item.title and "<" not in item.title
                assert -1.0 <= item.sentiment_score <= 1.0
                assert 0.0 <= item.confidence <= 1.0
                assert item.impact in ("HIGH", "MEDIUM", "LOW")
                assert item.category in ("MACRO", "REGULATORY", "EARNINGS", "ETF_FLOW", "SECURITY", "MARKET", "GENERAL")

            # Sentiments exist for every symbol in UNIVERSE
            sentiments = engine.get_all_sentiments()
            assert len(sentiments) == len(UNIVERSE)
            for spec in UNIVERSE:
                s = engine.get_symbol_sentiment(spec.symbol)
                assert -1.0 <= s.score <= 1.0
                assert -1.0 <= s.momentum <= 1.0
                assert s.article_count >= 0
                assert s.high_impact_count <= s.article_count

            # At least some symbols matched real live headlines
            total_tagged = sum(s.article_count for s in sentiments.values())
            assert total_tagged > 0
        finally:
            await engine.close()

    _run(scenario())


def test_news_nlp_scoring_negation_intensifiers_and_tagging():
    engine = NewsSentimentEngine()

    # Bullish crypto ETF catalyst
    bull = engine.analyze_article(
        title="Bitcoin surges to record all-time high on massive spot ETF inflows",
        summary="Institutional adoption accelerates as BlackRock IBIT sees net inflows.",
        source="CNBC Markets",
    )
    assert bull.sentiment_score >= 0.55
    assert bull.impact == "HIGH"
    assert bull.category == "ETF_FLOW"
    assert "BTC-USD" in bull.symbols

    # Bearish security / regulatory catalyst
    bear = engine.analyze_article(
        title="Major Ethereum DeFi protocol suffers smart contract exploit and SEC lawsuit",
        summary="Hackers drained funds causing mass liquidations across crypto markets.",
        source="Yahoo Finance",
    )
    assert bear.sentiment_score <= -0.55
    assert bear.impact == "HIGH"
    assert bear.category == "SECURITY"
    assert "ETH-USD" in bear.symbols

    # Negation flips bullish phrase -> negative
    plain_cut = engine.analyze_article(
        title="Federal Reserve delivers rate cut as cooling inflation boosts markets",
        source="CNBC Markets",
    )
    negated_cut = engine.analyze_article(
        title="Federal Reserve unlikely to deliver rate cut as inflation persists",
        source="CNBC Markets",
    )
    assert plain_cut.sentiment_score > 0.35
    assert negated_cut.sentiment_score < -0.25
    # Broad macro news maps to both SPY and BTC-USD
    assert "SPY" in plain_cut.symbols and "BTC-USD" in plain_cut.symbols
    assert "SPY" in negated_cut.symbols and "BTC-USD" in negated_cut.symbols

    # Negation of bearish phrase ("fears ease") flips positive
    easing = engine.analyze_article(
        title="Recession fears ease as payroll data shows soft landing",
        source="CNBC Markets",
    )
    assert easing.sentiment_score > 0.25

    # Negation following bullish noun ("rally fails to hold")
    failed_rally = engine.analyze_article(
        title="Solana rally fails to hold gains amid heavy selling",
        source="Cointelegraph",
    )
    assert failed_rally.sentiment_score < -0.25
    assert "SOL-USD" in failed_rally.symbols

    # Intensifier amplifies magnitude
    mild = engine.analyze_article(title="NVIDIA drops slightly on cautious outlook", source="Yahoo Finance")
    severe = engine.analyze_article(title="NVIDIA plunges sharply on massive earnings miss", source="Yahoo Finance")
    assert severe.sentiment_score < mild.sentiment_score < 0.0
    assert "NVDA" in severe.symbols
    assert severe.category == "EARNINGS"


def test_news_time_decayed_sentiment_and_momentum():
    engine = NewsSentimentEngine()
    now = time.time()

    # Older bearish article (8 hours ago -> decayed to 25% weight at 4h half-life)
    old_bear = engine.analyze_article(
        title="Bitcoin plunges sharply on mass liquidations",
        source="Yahoo Finance",
        published_at=now - 8 * 3600,
    )
    # Recent bullish article (0.5 hours ago -> ~92% weight)
    fresh_bull = engine.analyze_article(
        title="Bitcoin surges to record high on spot ETF approval",
        source="CNBC Markets",
        published_at=now - 0.5 * 3600,
    )

    engine._ordered_articles = [fresh_bull, old_bear]
    engine._recompute_sentiments(now)

    btc_sent = engine.get_symbol_sentiment("BTC-USD")
    assert btc_sent.article_count == 2
    assert btc_sent.high_impact_count == 2
    assert btc_sent.latest_headline == fresh_bull.title
    # Recent strong bullish dominates decayed old bearish -> net positive score & positive momentum
    assert btc_sent.score > 0.25
    assert btc_sent.momentum > 0.5


# ---------------------------------------------------------------------------
# 3. MeridianStorage SQLite Persistence Tests
# ---------------------------------------------------------------------------


def test_storage_crud_roundtrip_and_clear(tmp_path: Path):
    db_file = tmp_path / "meridian_test.db"
    storage = MeridianStorage(db_path=db_file)
    try:
        # Verify WAL mode is active
        conn = sqlite3.connect(str(db_file))
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        conn.close()
        assert str(mode).lower() == "wal"

        # 1. Trades roundtrip
        t1 = TradeRecord(
            id="trd_001",
            symbol="BTC-USD",
            side="LONG",
            action="OPEN",
            quantity=0.15,
            entry_price=48000.0,
            exit_price=None,
            fill_price=48005.0,
            slippage_bps=1.04,
            fee_usd=4.32,
            realized_pnl=0.0,
            realized_pnl_pct=0.0,
            hold_seconds=0.0,
            timestamp=1700000100.0,
            rationale="Strong trend + positive ETF news",
            agent_contributions={"trend": 24.5, "news_sentiment": 18.2},
        )
        t2 = TradeRecord(
            id="trd_002",
            symbol="BTC-USD",
            side="LONG",
            action="TAKE_PROFIT",
            quantity=0.15,
            entry_price=48005.0,
            exit_price=49200.0,
            fill_price=49195.0,
            slippage_bps=1.02,
            fee_usd=4.43,
            realized_pnl=169.75,
            realized_pnl_pct=2.36,
            hold_seconds=1840.0,
            timestamp=1700001940.0,
            rationale="ATR take profit hit",
            agent_contributions={"trend": 15.0},
        )
        storage.save_trade(t1)
        storage.save_trade(t2)

        loaded_trades = storage.load_trades(limit=10)
        assert len(loaded_trades) == 2
        assert loaded_trades[0].id == "trd_002"  # Newest first
        assert loaded_trades[0].realized_pnl == pytest.approx(169.75)
        assert loaded_trades[1].id == "trd_001"
        assert loaded_trades[1].exit_price is None
        assert loaded_trades[1].agent_contributions["news_sentiment"] == pytest.approx(18.2)

        # 2. Equity curve roundtrip (chronological ordering + limit)
        for i in range(5):
            storage.save_equity_point(
                EquityPoint(
                    timestamp=1700000000.0 + i * 60.0,
                    nav=100000.0 + i * 125.0,
                    cash=90000.0 + i * 100.0,
                    unrealized_pnl=i * 25.0,
                    realized_pnl=i * 100.0,
                    drawdown_pct=0.0,
                )
            )
        curve = storage.load_equity_curve(limit=3)
        assert len(curve) == 3
        assert curve[0].timestamp < curve[1].timestamp < curve[2].timestamp
        assert curve[-1].nav == pytest.approx(100500.0)

        # 3. Positions roundtrip
        pos = Position(
            symbol="ETH-USD",
            side="LONG",
            quantity=2.5,
            entry_price=2400.0,
            current_price=2450.0,
            stop_loss=2320.0,
            take_profit=2600.0,
            trailing_stop=2380.0,
            unrealized_pnl=125.0,
            unrealized_pnl_pct=2.08,
            notional_value=6125.0,
            opened_at=1700002000.0,
            highest_price=2460.0,
            lowest_price=2395.0,
        )
        storage.save_positions({"ETH-USD": pos})
        loaded_pos = storage.load_positions()
        assert "ETH-USD" in loaded_pos
        assert loaded_pos["ETH-USD"].quantity == pytest.approx(2.5)
        assert loaded_pos["ETH-USD"].unrealized_pnl == pytest.approx(125.0)

        # 4. News roundtrip
        news_item = NewsItem(
            id="abc123",
            title="Test headline",
            source="CNBC Markets",
            url="https://example.com",
            published_at=1700002100.0,
            symbols=["BTC-USD"],
            sentiment_score=0.65,
            confidence=0.82,
            impact="HIGH",
            category="MARKET",
            matched_terms=["surges"],
        )
        storage.save_news([news_item])
        loaded_news = storage.load_news(limit=10)
        assert len(loaded_news) == 1
        assert loaded_news[0].id == "abc123"

        # 5. KV state roundtrip
        storage.save_kv("cash", 93875.50)
        storage.save_kv("bot_config", {"autonomous_enabled": True, "entry_threshold": 24.0})
        assert storage.load_kv("cash") == pytest.approx(93875.50)
        assert storage.load_kv("bot_config")["entry_threshold"] == 24.0
        assert storage.load_kv("nonexistent_key", default=42) == 42

        # 6. Clear paper account resets trades, equity_curve, positions, and cash state
        storage.clear_paper_account()
        assert storage.load_trades() == []
        assert storage.load_equity_curve() == []
        assert storage.load_positions() == {}
        assert storage.load_kv("cash") is None
        # Bot config preserved
        assert storage.load_kv("bot_config")["autonomous_enabled"] is True
    finally:
        storage.close()


# ---------------------------------------------------------------------------
# 4. Live v2.0 Higher-Timeframe (15m / 1h) Candles & MacroContext Tests
# ---------------------------------------------------------------------------


def test_market_feed_higher_timeframes_and_live_macro_context():
    async def scenario():
        feed = MarketFeed()
        try:
            await feed.refresh_higher_timeframes()

            # Verify 15m and 1h candles loaded & sorted for all crypto symbols
            for sym in CRYPTO_SYMBOLS:
                c15 = feed.get_cached_candles(sym, "15m")
                c1h = feed.get_cached_candles(sym, "1h")
                assert len(c15) >= 30, f"Expected 15m candles for {sym}, got {len(c15)}"
                assert len(c1h) >= 30, f"Expected 1h candles for {sym}, got {len(c1h)}"
                assert c15[0].timestamp < c15[-1].timestamp
                assert c1h[0].timestamp < c1h[-1].timestamp

            # Verify live MacroContext (EUR/USD FX + Fear & Greed + crypto breadth/returns)
            macro = await feed.refresh_macro(avg_news_sentiment=0.22)
            assert 0.80 < macro.eur_usd_rate < 1.60, f"Unexpected EUR/USD rate: {macro.eur_usd_rate}"
            assert 0 <= macro.fear_greed_value <= 100
            assert isinstance(macro.fear_greed_label, str) and len(macro.fear_greed_label) > 0
            assert -100 <= macro.fear_greed_delta_24h <= 100
            assert 0.0 <= macro.crypto_breadth_pct <= 100.0
            assert -50.0 <= macro.median_1h_return_pct <= 50.0
            assert macro.avg_news_sentiment == pytest.approx(0.22)
            assert macro.updated_at > 0.0

            # Accessor returns consistent copy
            cached_macro = feed.get_macro_context()
            assert cached_macro.eur_usd_rate == macro.eur_usd_rate
            assert cached_macro.fear_greed_value == macro.fear_greed_value
        finally:
            await feed.close()

    _run(scenario())


# ---------------------------------------------------------------------------
# 5. ExperimentTracker (SHA-256 Audit Chain, Alpha, Gates & Reports) Tests
# ---------------------------------------------------------------------------


def _make_crypto_ticks(prices: dict[str, float]) -> dict[str, MarketTick]:
    now = time.time()
    ticks: dict[str, MarketTick] = {}
    for sym, px in prices.items():
        ticks[sym] = MarketTick(
            symbol=sym,
            name=sym,
            asset_class="crypto",
            venue="Coinbase",
            price=px,
            bid=px * 0.9999,
            ask=px * 1.0001,
            spread_bps=2.0,
            change_24h_pct=0.0,
            volume_24h=10000.0,
            high_24h=px * 1.02,
            low_24h=px * 0.98,
            timestamp=now,
        )
    return ticks


def test_experiment_tracker_sha256_chain_tamper_detection_and_reports(tmp_path: Path):
    db_file = tmp_path / "exp_test.db"
    exp_dir = tmp_path / "experiments"
    storage = MeridianStorage(db_path=db_file)
    try:
        config = BotConfig(currency="EUR", initial_capital=5000.0)
        start_prices = {
            "BTC-USD": 100000.0,
            "ETH-USD": 3000.0,
            "SOL-USD": 200.0,
            "XRP-USD": 2.0,
            "LINK-USD": 20.0,
            "AVAX-USD": 40.0,
        }
        start_ticks = _make_crypto_ticks(start_prices)

        tracker = ExperimentTracker(storage=storage, experiments_dir=exp_dir)
        tracker.ensure_initialized(config, start_ticks)
        assert tracker.experiment_id.startswith("EXP-")
        assert len(tracker.config_hash) == 64
        assert tracker.audit_chain_path.exists()

        # Append multiple events and verify intact SHA-256 chain
        rec1 = tracker.append_event("SIGNAL_APPROVED", {"symbol": "BTC-USD", "score": 48.5})
        rec2 = tracker.append_event("TRADE_CLOSED", {"symbol": "BTC-USD", "realized_pnl": 145.25})
        assert rec1["seq"] == 2
        assert rec2["seq"] == 3
        assert rec2["prev_hash"] == rec1["hash"]

        verified, count, latest_hash = tracker.verify_chain()
        assert verified is True
        assert count == 3
        assert latest_hash == rec2["hash"]

        # Newest-first audit log
        log = tracker.get_audit_log(limit=10)
        assert len(log) == 3
        assert log[0]["seq"] == 3
        assert log[-1]["event_type"] == "EXPERIMENT_STARTED"

        # Reload tracker from storage and confirm state persists seamlessly
        reloaded = ExperimentTracker(storage=storage, experiments_dir=exp_dir)
        assert reloaded.experiment_id == tracker.experiment_id
        assert reloaded.config_hash == tracker.config_hash
        assert reloaded.verify_chain() == (True, 3, latest_hash)

        # Benchmark alpha calculation:
        # BTC +10%, ETH +0%, SOL -10%, XRP +20%, LINK +0%, AVAX +10% => basket mean = +5.0%
        end_prices = {
            "BTC-USD": 110000.0,  # +10%
            "ETH-USD": 3000.0,    #  0%
            "SOL-USD": 180.0,     # -10%
            "XRP-USD": 2.4,       # +20%
            "LINK-USD": 20.0,     #  0%
            "AVAX-USD": 44.0,     # +10%
        }
        end_ticks = _make_crypto_ticks(end_prices)

        # Strategy return +12.0% -> alpha vs BTC = +2.0%, alpha vs basket = +7.0%
        ready_metrics = PerformanceMetrics(
            currency="EUR",
            eur_usd_rate=1.08,
            nav=5600.0,
            cash=5600.0,
            initial_capital=5000.0,
            total_pnl=600.0,
            total_return_pct=12.0,
            realized_pnl=600.0,
            unrealized_pnl=0.0,
            total_fees_usd=25.0,
            total_trades=64,
            closed_trades=32,
            winning_trades=21,
            losing_trades=11,
            win_rate_pct=65.62,
            profit_factor=1.85,
            sharpe_ratio=1.72,
            max_drawdown_pct=2.8,
            avg_win_usd=42.0,
            avg_loss_usd=-24.0,
            expectancy_usd=18.75,
        )
        risk = RiskState(max_drawdown_pct=2.8, current_drawdown_pct=0.5, status="NOMINAL")

        status = reloaded.get_status(ready_metrics, end_ticks, risk)
        assert status.btc_benchmark_return_pct == pytest.approx(10.0, abs=1e-3)
        assert status.basket_benchmark_return_pct == pytest.approx(5.0, abs=1e-3)
        assert status.alpha_vs_btc_pct == pytest.approx(2.0, abs=1e-3)
        assert status.alpha_vs_basket_pct == pytest.approx(7.0, abs=1e-3)
        assert status.fee_drag_pct == pytest.approx(0.5, abs=1e-3)
        assert len(status.readiness_gates) == 6
        assert all(g["passed"] for g in status.readiness_gates)
        assert status.readiness_verdict == "READY"

        # CAUTION verdict when drawdown exceeds 6%
        caution_metrics = ready_metrics.model_copy(update={"max_drawdown_pct": 7.5})
        caution_status = reloaded.get_status(
            caution_metrics, end_ticks, RiskState(max_drawdown_pct=7.5, status="CAUTION")
        )
        assert caution_status.readiness_verdict == "CAUTION"

        # JSON & Markdown report generation
        ai_status = AIBrainStatus(
            total_evaluations=120,
            approved_count=32,
            vetoed_low_ev=55,
            vetoed_mtf_conflict=33,
            learning_updates=32,
            learned_multipliers={"trend": 1.15, "mtf_macro": 1.22},
            agent_posterior_win_rate={"trend": 0.62, "mtf_macro": 0.68},
        )
        sample_trade = TradeRecord(
            id="trd_exp_01",
            symbol="BTC-USD",
            side="LONG",
            action="TAKE_PROFIT",
            quantity=0.02,
            entry_price=100000.0,
            exit_price=105000.0,
            fill_price=104990.0,
            slippage_bps=1.0,
            fee_usd=2.10,
            realized_pnl=90.5,
            realized_pnl_pct=4.8,
            hold_seconds=3600.0,
            timestamp=time.time(),
            rationale="MTF aligned breakout",
            experiment_id=reloaded.experiment_id,
        )
        report_json = reloaded.generate_report_json(
            ready_metrics, end_ticks, risk, ai_status, [sample_trade]
        )
        assert report_json["experiment"]["experiment_id"] == reloaded.experiment_id
        assert report_json["audit_integrity"]["verified"] is True
        assert "BTC-USD" in report_json["symbol_attribution"]

        report_md = reloaded.generate_report_markdown(
            ready_metrics, end_ticks, risk, ai_status, [sample_trade]
        )
        assert reloaded.experiment_id in report_md
        assert "Institutional Live-Capital Readiness Gates" in report_md
        assert "Benchmark Comparison & Alpha Attribution" in report_md
        assert "VERIFIED (100% SHA-256 Intact)" in report_md
        assert "BTC-USD" in report_md

        # Single-byte tampering detection in audit_chain.jsonl
        raw_bytes = bytearray(reloaded.audit_chain_path.read_bytes())
        target = b"145.25"
        pos = raw_bytes.index(target)
        raw_bytes[pos + len(target) - 1] = ord("6")  # Single-byte flip: 145.25 -> 145.26
        reloaded.audit_chain_path.write_bytes(bytes(raw_bytes))

        tampered_ok, valid_before_tamper, _ = reloaded.verify_chain()
        assert tampered_ok is False
        assert valid_before_tamper == 2  # Records 1 & 2 valid, record 3 detected as tampered

        tampered_status = reloaded.get_status(ready_metrics, end_ticks, risk)
        assert tampered_status.audit_chain_verified is False
        assert tampered_status.readiness_verdict != "READY"

        # Start brand new experiment -> fresh ID, fresh chain, clean verification
        old_id = reloaded.experiment_id
        new_status = reloaded.start_new_experiment(
            config, end_ticks, name="Trial #2", initial_capital=5000.0, target_days=14
        )
        assert new_status.experiment_id != old_id
        assert new_status.experiment_id.startswith("EXP-")
        assert new_status.name == "Trial #2"
        assert new_status.audit_chain_verified is True
        assert new_status.audit_chain_length == 1
        assert new_status.readiness_verdict == "IN_PROGRESS"
    finally:
        storage.close()

