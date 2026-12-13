"""Tests for Equities-first market state, SPY lead-lag, extended hours, screener, and Deep Research API."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.api import server as api_server
from backend.config import EQUITY_SYMBOLS, SYMBOL_MAP
from backend.data.market_feed import MarketFeed
from backend.data.storage import MeridianStorage
from backend.execution.broker import PaperBroker
from backend.execution.engine import TradingEngine
from backend.experiment.tracker import ExperimentTracker
from backend.models import BacktestRequest, BotConfig, Candle, MarketTick, SymbolSentiment
from backend.strategies.ensemble import AlphaEnsemble


def _make_candles(prices: list[float], start_ts: int = 1_700_000_000, step: int = 300) -> list[Candle]:
    out: list[Candle] = []
    for i, px in enumerate(prices):
        prev = prices[i - 1] if i > 0 else px
        o = prev
        c = px
        h = max(o, c) * 1.003
        l = min(o, c) * 0.997
        out.append(
            Candle(
                timestamp=start_ts + i * step,
                open=round(o, 4),
                high=round(h, 4),
                low=round(l, 4),
                close=round(c, 4),
                volume=100_000.0 + i * 500.0,
            )
        )
    return out


class _StubResearchEngine:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    async def analyze(
        self,
        symbol: str,
        *,
        signal=None,
        news_engine=None,
        memory_graph=None,
        llm_strategist=None,
        eur_usd_rate: float = 1.08,
        nav_eur: float = 5000.0,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "symbol": symbol,
                "signal": signal,
                "news_engine": news_engine,
                "memory_graph": memory_graph,
                "llm_strategist": llm_strategist,
                "eur_usd_rate": eur_usd_rate,
                "nav_eur": nav_eur,
                "force_refresh": force_refresh,
            }
        )
        return {
            "symbol": symbol,
            "rating": "BUY",
            "conviction_score": 78.5,
            "eur_usd_rate": eur_usd_rate,
            "nav_eur": nav_eur,
            "force_refresh": force_refresh,
        }

    def to_markdown_dossier(self, dossier: dict[str, Any]) -> str:
        return f"# Institutional Deep Research: {dossier['symbol']}\n\nRating: {dossier['rating']}\n"

    async def close(self) -> None:
        self.closed = True


def test_models_equities_first_defaults() -> None:
    tick = MarketTick(
        symbol="NVDA",
        name="NVIDIA",
        asset_class="equity",
        venue="Yahoo Finance",
        price=140.0,
        bid=139.98,
        ask=140.02,
        spread_bps=2.85,
        change_24h_pct=1.5,
        volume_24h=50_000_000.0,
        high_24h=142.0,
        low_24h=137.0,
        timestamp=time.time(),
    )
    assert tick.market_state == "REGULAR"

    cfg = BotConfig()
    assert cfg.trade_extended_hours is False
    assert cfg.trade_equities_when_closed is False

    bt = BacktestRequest()
    assert bt.symbol == "NVDA"
    assert bt.timeframe == "1h"


def test_market_feed_equity_market_states_and_crypto_24_7() -> None:
    async def _run() -> None:
        feed = MarketFeed()
        assert feed._semaphore._value == 6  # Concurrency semaphore of 6

        for raw_state, expected_state, expected_open in [
            ("REGULAR", "REGULAR", True),
            ("PRE", "PRE", False),
            ("PREPRE", "PRE", False),
            ("POST", "POST", False),
            ("POSTPOST", "POST", False),
            ("CLOSED", "CLOSED", False),
        ]:
            payload = {
                "chart": {
                    "result": [
                        {
                            "meta": {
                                "regularMarketPrice": 145.5,
                                "previousClose": 142.0,
                                "regularMarketVolume": 42_000_000,
                                "regularMarketDayHigh": 147.0,
                                "regularMarketDayLow": 141.5,
                                "marketState": raw_state,
                            }
                        }
                    ]
                }
            }
            feed._request_json = AsyncMock(return_value=(payload, 24.5))  # type: ignore[method-assign]
            await feed._refresh_equity_symbol(SYMBOL_MAP["NVDA"])
            tick = feed.get_tick("NVDA")
            assert tick is not None
            assert tick.market_state == expected_state
            assert tick.market_open is expected_open

        # Crypto sets market_state="24/7"
        book_payload = {"bids": [["95000.0", "1.5"]], "asks": [["95010.0", "1.2"]]}
        stats_payload = {
            "open": "94000.0",
            "high": "96000.0",
            "low": "93500.0",
            "last": "95005.0",
            "volume": "12345.0",
        }
        feed._request_json = AsyncMock(side_effect=[(book_payload, 15.0), (stats_payload, 18.0)])  # type: ignore[method-assign]
        await feed._refresh_crypto_symbol(SYMBOL_MAP["BTC-USD"], None)
        btc = feed.get_tick("BTC-USD")
        assert btc is not None
        assert btc.market_state == "24/7"
        assert btc.market_open is True

        await feed.close()

    asyncio.run(_run())


def test_alpha_ensemble_spy_lead_lag_for_equities() -> None:
    ensemble = AlphaEnsemble()

    # SPY rallies strongly in the last 15 bars; NVDA lags slightly -> bullish catch-up impulse
    spy_prices = [500.0 + i * 0.1 for i in range(45)] + [504.5 + i * 1.4 for i in range(15)]
    nvda_prices = [130.0 + i * 0.05 for i in range(55)] + [132.8, 132.9, 133.0, 133.1, 133.2]

    spy_candles = _make_candles(spy_prices)
    nvda_candles = _make_candles(nvda_prices)

    sig_nvda = ensemble.evaluate(symbol="NVDA", candles=nvda_candles, btc_candles=spy_candles)
    amap = {a.agent_name: a for a in sig_nvda.agents}
    ca = amap["cross_asset"]
    assert ca.key_metrics["mode"] == "spy_lead_lag"
    assert ca.key_metrics["benchmark"] == "SPY"
    assert "SPY" in ca.rationale
    assert "BTC" not in ca.rationale
    assert ca.score > 0.3

    # SPY itself falls back to multi-horizon autocorrelation
    sig_spy = ensemble.evaluate(symbol="SPY", candles=spy_candles, btc_candles=spy_candles)
    spy_ca = {a.agent_name: a for a in sig_spy.agents}["cross_asset"]
    assert spy_ca.key_metrics["mode"] == "multi_horizon_autocorr"


def test_engine_extended_hours_screener_and_research_endpoints(tmp_path: Path) -> None:
    storage = MeridianStorage(db_path=tmp_path / "meridian_eq.db")
    exp_tracker = ExperimentTracker(storage=storage, experiments_dir=tmp_path / "experiments")
    broker = PaperBroker(initial_capital=5000.0, currency="EUR")
    feed = MarketFeed()
    stub_research = _StubResearchEngine()

    engine = TradingEngine(
        market_feed=feed,
        broker=broker,
        storage=storage,
        experiment=exp_tracker,
        research_engine=stub_research,
    )

    now = time.time()
    # Populate strong uptrending candles for SPY and NVDA
    spy_prices = [500.0 * (1.0018 ** i) for i in range(70)]
    nvda_prices = [120.0 * (1.0025 ** i) for i in range(70)]
    spy_candles = _make_candles(spy_prices)
    nvda_candles = _make_candles(nvda_prices)

    feed.candles[("SPY", "5m")] = spy_candles
    feed.candles[("SPY", "15m")] = spy_candles
    feed.candles[("SPY", "1h")] = spy_candles
    feed.candles[("NVDA", "5m")] = nvda_candles
    feed.candles[("NVDA", "15m")] = nvda_candles
    feed.candles[("NVDA", "1h")] = nvda_candles

    # NVDA is in PRE-market (market_open=False, market_state="PRE")
    nvda_px = nvda_candles[-1].close
    feed.ticks["NVDA"] = MarketTick(
        symbol="NVDA",
        name="NVIDIA",
        asset_class="equity",
        venue="Yahoo Finance",
        price=nvda_px,
        bid=round(nvda_px * 0.9999, 2),
        ask=round(nvda_px * 1.0001, 2),
        spread_bps=2.0,
        change_24h_pct=3.2,
        volume_24h=60_000_000.0,
        high_24h=nvda_px * 1.01,
        low_24h=nvda_px * 0.98,
        timestamp=now,
        market_open=False,
        market_state="PRE",
    )
    spy_px = spy_candles[-1].close
    feed.ticks["SPY"] = MarketTick(
        symbol="SPY",
        name="S&P 500 ETF",
        asset_class="equity",
        venue="Yahoo Finance",
        price=spy_px,
        bid=round(spy_px * 0.9999, 2),
        ask=round(spy_px * 1.0001, 2),
        spread_bps=2.0,
        change_24h_pct=1.1,
        volume_24h=75_000_000.0,
        high_24h=spy_px * 1.01,
        low_24h=spy_px * 0.99,
        timestamp=now,
        market_open=False,
        market_state="CLOSED",
    )
    engine.news_engine._sentiments["NVDA"] = SymbolSentiment(
        symbol="NVDA",
        score=0.65,
        momentum=0.25,
        article_count=4,
        high_impact_count=2,
        latest_headline="NVIDIA announces record Blackwell AI demand",
        updated_at=now,
    )

    # First check: CLOSED blocks entry, PRE allows entry when trade_extended_hours=True
    engine.config.entry_threshold = 20.0
    engine.config.min_ev_edge_bps = 1.0
    engine.config.trade_extended_hours = True
    engine.config.trade_equities_when_closed = False

    asyncio.run(engine._evaluate_cycle(refresh_remote=False))

    # NVDA signal evaluated with SPY lead-lag
    nvda_sig = engine.signals["NVDA"]
    nvda_ca = {a.agent_name: a for a in nvda_sig.agents}["cross_asset"]
    assert nvda_ca.key_metrics["mode"] == "spy_lead_lag"
    assert "SPY" in nvda_ca.rationale

    # NVDA opened in PRE-market, SPY stayed closed
    assert "NVDA" in engine.broker.positions
    assert "SPY" not in engine.broker.positions

    # Screener returns all 10 equities sorted by |composite_score|
    screener = engine.get_equity_screener()
    assert len(screener) == len(EQUITY_SYMBOLS) == 10
    assert {item["symbol"] for item in screener} == set(EQUITY_SYMBOLS)
    required_keys = {
        "symbol",
        "name",
        "sector",
        "price",
        "change_24h_pct",
        "market_state",
        "regime",
        "composite_score",
        "htf_bias",
        "expected_edge_bps",
        "ai_verdict",
        "news_sentiment",
        "action",
    }
    assert required_keys.issubset(screener[0].keys())
    scores_abs = [abs(item["composite_score"]) for item in screener]
    assert scores_abs == sorted(scores_abs, reverse=True)

    # Test FastAPI endpoints (including out-of-universe tickers like GOOGL and BRK.B)
    prev_engine = api_server._engine
    api_server._engine = engine
    try:
        client = TestClient(api_server.app)

        r_scr = client.get("/api/research/screener")
        assert r_scr.status_code == 200
        assert len(r_scr.json()["items"]) == 10

        r_googl = client.get("/api/research/googl?refresh=true")
        assert r_googl.status_code == 200
        body = r_googl.json()
        assert body["symbol"] == "GOOGL"
        assert body["force_refresh"] is True
        assert stub_research.calls[-1]["news_engine"] is engine.news_engine
        assert stub_research.calls[-1]["memory_graph"] is engine.memory_graph

        r_brkb = client.get("/api/research/BRK.B")
        assert r_brkb.status_code == 200
        assert r_brkb.json()["symbol"] == "BRK.B"

        r_rep = client.get("/api/research/GOOGL/report")
        assert r_rep.status_code == 200
        assert "text/markdown" in r_rep.headers["content-type"]
        assert 'filename="GOOGL_deep_research.md"' in r_rep.headers["content-disposition"]
        assert "# Institutional Deep Research: GOOGL" in r_rep.text

        # Invalid ticker rejected cleanly
        r_bad = client.get("/api/research/INVALID$TICKER!!")
        assert r_bad.status_code == 400
    finally:
        api_server._engine = prev_engine
        asyncio.run(engine.stop())
        assert stub_research.closed is True
        storage.close()
