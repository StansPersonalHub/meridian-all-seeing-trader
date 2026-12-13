"""Publication-grade realism, provenance, and safety tests for Meridian All-Seeing Eye."""

from __future__ import annotations

import asyncio
import time

import pytest

from backend.ai.memory_graph import TemporalMemoryGraph
from backend.ai.omniscience_radar import OmniscienceRadar
from backend.config import SymbolSpec
from backend.data.market_feed import MarketFeed, _synthesize_equity_book
from backend.execution.alpaca_paper import AlpacaPaperClient
from backend.execution.broker import PaperBroker
from backend.models import BotConfig, NewsItem


def test_bot_config_defaults_regular_hours_and_liquidity_filters() -> None:
    cfg = BotConfig()
    assert cfg.trade_extended_hours is False
    assert cfg.trade_equities_when_closed is False
    assert cfg.min_equity_dollar_volume_usd >= 5_000_000.0
    assert cfg.min_equity_price_usd >= 5.0
    assert cfg.equity_short_borrow_apr_pct > 0.0
    assert cfg.allow_short_small_caps is False


def test_equity_book_tiers_spread_by_liquidity_and_extended_hours() -> None:
    spec = SymbolSpec(symbol="TEST", name="Test Corp", asset_class="equity", yahoo_symbol="TEST", price_decimals=2, qty_decimals=3)
    now = time.time()

    mega_book = _synthesize_equity_book(spec, price=100.0, volume_24h=10_000_000.0, change_24h_pct=1.0, timestamp=now, market_state="REGULAR")
    small_book = _synthesize_equity_book(spec, price=100.0, volume_24h=100_000.0, change_24h_pct=1.0, timestamp=now, market_state="REGULAR")
    ext_book = _synthesize_equity_book(spec, price=100.0, volume_24h=100_000.0, change_24h_pct=1.0, timestamp=now, market_state="PRE")
    nbbo_book = _synthesize_equity_book(spec, price=100.0, volume_24h=100_000.0, change_24h_pct=1.0, timestamp=now, nbbo_bid=99.98, nbbo_ask=100.02, venue="Alpaca/NBBO")

    assert small_book.spread_bps > mega_book.spread_bps * 3.0
    assert ext_book.spread_bps > small_book.spread_bps * 1.8
    assert nbbo_book.venue == "Alpaca/NBBO"
    assert nbbo_book.best_bid == 99.98
    assert nbbo_book.best_ask == 100.02


def test_refresh_equity_uses_true_premarket_price_not_stale_regular_close() -> None:
    feed = MarketFeed()
    spec = SymbolSpec(symbol="NVDA", name="NVIDIA", asset_class="equity", yahoo_symbol="NVDA", price_decimals=2, qty_decimals=3)

    async def fake_request_json(url: str, params: dict | None = None):
        assert params is not None and params.get("includePrePost") == "true"
        return (
            {
                "chart": {
                    "result": [
                        {
                            "meta": {
                                "regularMarketPrice": 125.00,
                                "previousClose": 125.00,
                                "preMarketPrice": 131.50,
                                "preMarketTime": 1797240000,
                                "regularMarketVolume": 42_000_000,
                                "marketState": "PRE",
                            },
                            "timestamp": [1797239940, 1797240000],
                            "indicators": {"quote": [{"close": [131.10, 131.50]}]},
                        }
                    ]
                }
            },
            14.2,
        )

    feed._request_json = fake_request_json  # type: ignore[method-assign]
    asyncio.run(feed._refresh_equity_symbol(spec))

    tick = feed.get_tick("NVDA")
    assert tick is not None
    assert tick.market_state == "PRE"
    assert tick.market_open is False
    assert tick.price == 131.50
    assert tick.quote_timestamp == 1797240000.0
    assert tick.dollar_volume_24h > 5_000_000_000.0


def test_equity_short_borrow_fee_accrues_and_preserves_exact_nav_identity() -> None:
    cfg = BotConfig(initial_capital=5000.0, currency="EUR", taker_fee_bps=6.0, equity_short_borrow_apr_pct=3.65)
    broker = PaperBroker(initial_capital=5000.0, currency="EUR", eur_usd_rate=1.0)
    t0 = 1_700_000_000.0

    tr_open = broker.open_position(
        symbol="NVDA",
        side="SHORT",
        quantity=10.0,
        ref_price=100.0,
        stop_loss=105.0,
        take_profit=90.0,
        config=cfg,
        now=t0,
    )
    assert tr_open is not None

    # Hold for 10 days -> borrow fee should be ~1000 * 3.65% * (10 / 365) = 1.00 EUR
    tr_close = broker.close_position(
        symbol="NVDA",
        ref_price=100.0,
        action="CLOSE",
        config=cfg,
        now=t0 + 10 * 86400.0,
    )
    assert tr_close is not None
    assert tr_close.fee_usd > 1.5  # closing taker fee (~0.60) + borrow fee (~1.00)
    assert broker.get_nav() == pytest.approx(5000.0 + broker.get_realized_pnl(), abs=1e-4)


def test_alpaca_paper_client_unconditionally_blocks_live_endpoint() -> None:
    with pytest.raises(ValueError, match="SAFETY BLOCK"):
        AlpacaPaperClient(api_key="k", secret_key="s", base_url="https://api.alpaca.markets")

    client = AlpacaPaperClient(api_key="", secret_key="", base_url="https://paper-api.alpaca.markets")
    assert client.is_configured is False
    assert client.get_status()["mode"] == "PAPER_ONLY"


def test_radar_causal_polarity_and_zero_cross_company_theme_merging(tmp_path) -> None:
    radar = OmniscienceRadar()
    radar.ticker_to_company = {
        "CRWD": {"symbol": "CRWD", "company_name": "CrowdStrike Holdings, Inc.", "cik": "0001535527"},
        "NET": {"symbol": "NET", "company_name": "Cloudflare, Inc.", "cik": "0001477333"},
        "S": {"symbol": "S", "company_name": "SentinelOne, Inc.", "cik": "0001583708"},
        "AAL": {"symbol": "AAL", "company_name": "American Airlines Group Inc.", "cik": "0000006201"},
        "AXP": {"symbol": "AXP", "company_name": "American Express Company", "cik": "0000004962"},
    }
    radar.name_to_ticker = {
        "american airlines": "AAL",
        "american express": "AXP",
    }
    radar._sec_loaded_at = time.time()

    async def fake_quant(symbol: str):
        return {
            "price": 80.0,
            "change_1d_pct": 1.2,
            "change_5d_pct": 3.5,
            "change_1m_pct": 5.0,
            "volume_surge": 1.5,
            "dollar_volume_usd": 120_000_000.0,
            "is_liquid": True,
            "market_state": "REGULAR",
        }

    radar._fetch_yahoo_quick_quant = fake_quant  # type: ignore[method-assign]

    now = time.time()
    news = [
        NewsItem(
            id="n1",
            title="Wave of severe ransomware cyberattacks hits global enterprises",
            summary="Major breach forces emergency cybersecurity spending.",
            source="CNBC Markets",
            url="https://example.com/1",
            published_at=now,
            sentiment_score=-0.78,
            impact="HIGH",
            category="GENERAL",
        ),
        NewsItem(
            id="n2",
            title="American Airlines reports surge in holiday booking demand",
            summary="Passenger yields rise strongly.",
            source="MarketWatch",
            url="https://example.com/2",
            published_at=now,
            sentiment_score=0.65,
            impact="MEDIUM",
            category="GENERAL",
        ),
        NewsItem(
            id="n3",
            title="American Express warns of temporary payment processing outage",
            summary="Service disruption impacts merchant checkout.",
            source="CNBC Tech",
            url="https://example.com/3",
            published_at=now,
            sentiment_score=-0.62,
            impact="MEDIUM",
            category="GENERAL",
        ),
    ]

    graph = TemporalMemoryGraph(tmp_path / "graph.db")
    try:
        snap = asyncio.run(radar.scan(news_items=news, memory_graph=graph, max_discoveries=10))
        by_sym = {d["symbol"]: d for d in snap["discoveries"]}

        # 1. Negative cyberattack news MUST be LONG (not inverted SHORT) for cybersecurity beneficiaries!
        assert by_sym["NET"]["direction"] == "LONG"
        assert by_sym["S"]["direction"] == "LONG"
        assert by_sym["CRWD"]["direction"] == "LONG"

        # 2. Unrelated GENERAL news companies MUST NOT share a generic "Breaking News (GENERAL)" theme!
        assert by_sym["AAL"]["theme"] != by_sym["AXP"]["theme"]
        assert "AAL" in by_sym["AAL"]["theme"]
        assert "AXP" in by_sym["AXP"]["theme"]
        assert by_sym["AAL"]["direction"] == "LONG"
        assert by_sym["AXP"]["direction"] == "SHORT"
        assert by_sym["AAL"]["trigger_articles"][0]["source"] == "MarketWatch"
        assert by_sym["AXP"]["trigger_articles"][0]["source"] == "CNBC Tech"
    finally:
        graph.close()
