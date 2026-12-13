"""Comprehensive live test suite for EquityDeepResearchEngine & multi-asset ExperimentTracker."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.ai.llm_strategist import LLMStrategist
from backend.ai.memory_graph import TemporalMemoryGraph
from backend.data.storage import MeridianStorage
from backend.experiment.tracker import ExperimentTracker
from backend.models import (
    AgentVote,
    BotConfig,
    CompositeSignal,
    MarketTick,
    PerformanceMetrics,
    RiskState,
)
from backend.news.sentiment_engine import NewsSentimentEngine
from backend.research.deep_research import EquityDeepResearchEngine

VALID_RATINGS = {"STRONG_BUY", "ACCUMULATE", "NEUTRAL", "REDUCE", "AVOID"}


def _run(coro):
    return asyncio.run(coro)


def _sample_nvda_signal(price: float = 130.0) -> CompositeSignal:
    return CompositeSignal(
        symbol="NVDA",
        timestamp=time.time(),
        regime="TRENDING_UP",
        composite_score=44.5,
        confidence=0.82,
        action="BUY",
        target_entry=price,
        stop_loss=round(price * 0.96, 2),
        take_profit=round(price * 1.09, 2),
        atr=round(price * 0.025, 2),
        rsi_14=56.2,
        ema_9=price * 0.995,
        ema_21=price * 0.985,
        ema_55=price * 0.96,
        vwap=price * 0.998,
        adx_14=29.4,
        bb_upper=price * 1.05,
        bb_lower=price * 0.95,
        htf_bias=0.65,
        expected_edge_bps=38.5,
        ai_verdict="APPROVE",
        ai_thesis="Multi-timeframe trend and positive earnings sentiment aligned.",
        agents=[
            AgentVote(
                agent_name="mtf_macro",
                display_name="MTF Macro",
                score=0.72,
                confidence=0.85,
                weight=0.22,
                weighted_contribution=15.84,
                rationale="1h/15m bullish alignment",
            ),
            AgentVote(
                agent_name="trend",
                display_name="Trend",
                score=0.68,
                confidence=0.80,
                weight=0.20,
                weighted_contribution=13.6,
                rationale="Price above EMA21 and EMA55",
            ),
        ],
        rationale="Bullish semiconductor leadership",
    )


def test_deep_research_nvda_live_sec_quant_memory_and_markdown(tmp_path: Path):
    """Live integration test on NVDA: SEC EDGAR CIK 0001045810, XBRL, filings, 1Y quant, KG, memo, MD."""

    async def scenario():
        engine = EquityDeepResearchEngine()
        news_engine = NewsSentimentEngine()
        kg = TemporalMemoryGraph(db_path=tmp_path / "kg_nvda.db")
        kg.record_trade_episode(
            trade_id="trd_nvda_01",
            symbol="NVDA",
            side="LONG",
            regime="TRENDING_UP",
            realized_pnl=112.50,
            realized_pnl_pct=3.15,
            hold_seconds=7200.0,
            action="TAKE_PROFIT",
            fear_greed_value=58,
            agent_votes={"trend": 0.75, "mtf_macro": 0.65},
            catalysts=["EARNINGS"],
            rationale="Post-earnings breakout",
        )
        llm = LLMStrategist()
        try:
            sig = _sample_nvda_signal()
            dossier = await engine.analyze(
                "nvda",
                signal=sig,
                news_engine=news_engine,
                memory_graph=kg,
                llm_strategist=llm,
                eur_usd_rate=1.08,
                nav_eur=5000.0,
                force_refresh=True,
            )

            assert dossier["symbol"] == "NVDA"
            assert dossier["in_universe"] is True
            assert dossier["rating"] in VALID_RATINGS
            assert 0.0 <= dossier["overall_score"] <= 100.0

            # 1. Market Data & 1Y Quant Analytics
            md = dossier["market_data"]
            assert md["current_price"] > 10.0
            assert md["prev_close"] > 10.0
            assert md["market_state"] in {"REGULAR", "PRE", "POST", "CLOSED"}
            assert md["currency"] == "USD"

            q = dossier["quant_metrics"]
            assert q["ret_1y"] is not None
            assert q["ret_3m"] is not None
            assert q["alpha_vs_spy_1y"] is not None
            assert q["beta_vs_spy"] is not None and 0.2 < q["beta_vs_spy"] < 4.5
            assert q["annualized_vol_pct"] > 5.0
            assert q["max_drawdown_1y_pct"] >= 0.0
            assert q["high_52w"] >= q["low_52w"] > 0.0
            assert 0.0 <= q["range_52w_pct"] <= 100.0
            assert q["avg_dollar_vol_20d"] > 1e8

            # Multi-timeframe matrix (15m, 1h, 1d)
            mtf = dossier["mtf_matrix"]
            for tf in ("15m", "1h", "1d"):
                assert tf in mtf
                assert mtf[tf]["trend"] in {"BULLISH", "BEARISH", "NEUTRAL"}
                assert mtf[tf]["rsi"] is not None and 0.0 <= mtf[tf]["rsi"] <= 100.0

            # 2. Official U.S. SEC EDGAR Audited Fundamentals & Filings
            sec = dossier["sec_fundamentals"]
            assert sec["available"] is True
            assert sec["cik"] == "0001045810"
            assert "NVIDIA" in sec["company_name"].upper()
            assert sec["sic"] == "3674"
            assert sec["reporting_currency"] == "USD"

            m = sec["metrics"]
            assert m["revenue"] is not None and m["revenue"] > 50e9
            assert m["net_income"] is not None and m["net_income"] > 20e9
            assert m["operating_income"] is not None and m["operating_income"] > 20e9
            assert m["net_profit_margin_pct"] is not None and m["net_profit_margin_pct"] > 20.0
            assert m["operating_margin_pct"] is not None and m["operating_margin_pct"] > 25.0
            assert m["cash_and_equivalents"] is not None and m["cash_and_equivalents"] > 1e9
            assert m["shares_outstanding"] is not None and m["shares_outstanding"] > 1e9
            assert m["market_cap_usd"] is not None and m["market_cap_usd"] > 500e9
            assert m["trailing_pe"] is not None and 2.0 < m["trailing_pe"] < 200.0

            # Clickable official SEC filings including 10-K / 10-Q / 8-K
            filings = sec["filings"]
            assert 1 <= len(filings) <= 8
            forms_present = {f["form"] for f in filings}
            assert forms_present & {"10-K", "10-Q", "8-K"}, f"Expected periodic/current filings, got {forms_present}"
            for f in filings:
                assert f["url"].startswith("https://www.sec.gov/Archives/edgar/data/1045810/")
                assert f["filing_date"]

            # 3. Ticker News NLP
            news = dossier["news"]
            assert -1.0 <= news["news_sentiment_score"] <= 1.0
            assert isinstance(news["recent_headlines"], list)
            assert isinstance(news["bullish_catalysts"], list)
            assert isinstance(news["bearish_risks"], list)

            # 4. Knowledge Graph Memory & Live 7-Agent Consensus
            assert dossier["graph_memory"]["available"] is True
            assert dossier["graph_memory"]["lesson"] is not None
            assert dossier["live_signal"] is not None
            assert dossier["live_signal"]["action"] == "BUY"

            # 5. 4-Pillar Scores, Theses, €5,000 ATR-Risk Trade Plan, Markdown Dossier
            pillars = dossier["pillars"]
            for k in ("fundamental_quality", "momentum_rs", "catalyst_sentiment", "risk_discipline"):
                assert 0.0 <= pillars[k] <= 100.0
            assert pillars["fundamental_quality"] >= 70.0  # NVDA is an audited elite compounder

            assert 3 <= len(dossier["bull_case"]) <= 4
            assert 3 <= len(dossier["bear_case"]) <= 4
            assert len(dossier["executive_summary"]) > 40

            plan = dossier["trade_plan"]
            assert plan["bias"] in {"LONG", "NEUTRAL_WAIT", "SHORT_OR_AVOID"}
            assert plan["entry_zone_low"] < plan["entry_zone_high"]
            assert plan["risk_reward_ratio"] >= 1.5
            assert plan["risk_budget_eur"] == pytest.approx(50.0)
            assert plan["implied_risk_eur"] <= 50.5  # Respects 1% ATR risk budget on €5,000
            assert 0.0 <= plan["suggested_eur_allocation"] <= 1200.0  # <= 24% cap

            md_report = engine.to_markdown_dossier(dossier)
            assert "INSTITUTIONAL EQUITY RESEARCH DOSSIER" in md_report
            assert "0001045810" in md_report
            assert "https://www.sec.gov/Archives/edgar/data/1045810/" in md_report
            assert "4-Pillar Institutional Research Scorecard" in md_report
            assert "€5,000" in md_report

            # Cache hit verification (should return quickly with identical generated_at)
            cached = await engine.analyze("NVDA", force_refresh=False)
            assert cached["generated_at"] == dossier["generated_at"]
        finally:
            kg.close()
            await news_engine.close()
            await engine.close()

    _run(scenario())


def test_deep_research_asml_foreign_adr_and_spy_etf_and_custom_googl():
    """Verify ASML (Foreign 20-F EUR filer), SPY (ETF graceful handling), and custom non-universe GOOGL."""

    async def scenario():
        engine = EquityDeepResearchEngine()
        try:
            asml, spy, googl = await asyncio.gather(
                engine.analyze("ASML", eur_usd_rate=1.08, nav_eur=5000.0, force_refresh=True),
                engine.analyze("SPY", eur_usd_rate=1.08, nav_eur=5000.0, force_refresh=True),
                engine.analyze("GOOGL", eur_usd_rate=1.08, nav_eur=5000.0, force_refresh=True),
            )

            # --- ASML (European Foreign Private Issuer ADR, 20-F, EUR XBRL) ---
            assert asml["symbol"] == "ASML"
            assert asml["in_universe"] is True
            asml_sec = asml["sec_fundamentals"]
            assert asml_sec["available"] is True
            assert asml_sec["cik"] == "0000937966"
            assert asml_sec["reporting_currency"] == "EUR"
            asml_m = asml_sec["metrics"]
            assert asml_m["revenue"] is not None and asml_m["revenue"] > 15e9
            assert asml_m["net_income"] is not None and asml_m["net_income"] > 3e9
            assert asml_m["operating_income"] is not None and asml_m["operating_income"] > 4e9
            assert asml_m["cash_and_equivalents"] is not None and asml_m["cash_and_equivalents"] > 1e9
            assert asml_m["trailing_pe"] is not None and 5.0 < asml_m["trailing_pe"] < 150.0
            assert any(f["form"] in ("20-F", "6-K") for f in asml_sec["filings"])

            # --- SPY (ETF graceful handling, default fundamental_quality=55) ---
            assert spy["symbol"] == "SPY"
            assert spy["sec_fundamentals"]["available"] is False
            assert spy["sec_fundamentals"]["asset_classification"] == "ETF"
            assert spy["pillars"]["fundamental_quality"] == pytest.approx(55.0)
            assert spy["quant_metrics"]["beta_vs_spy"] == pytest.approx(1.0)
            assert spy["quant_metrics"]["alpha_vs_spy_1y"] == pytest.approx(0.0)
            assert spy["rating"] in VALID_RATINGS
            spy_md = engine.to_markdown_dossier(spy)
            assert "Exchange-Traded Fund" in spy_md

            # --- GOOGL (Custom non-universe US ticker) ---
            assert googl["symbol"] == "GOOGL"
            assert googl["in_universe"] is False
            g_sec = googl["sec_fundamentals"]
            assert g_sec["available"] is True
            assert g_sec["cik"] == "0001652044"
            assert g_sec["metrics"]["revenue"] is not None and g_sec["metrics"]["revenue"] > 200e9
            assert g_sec["metrics"]["net_income"] is not None and g_sec["metrics"]["net_income"] > 50e9
            assert g_sec["metrics"]["trailing_pe"] is not None and 5.0 < g_sec["metrics"]["trailing_pe"] < 100.0
            assert len(g_sec["filings"]) >= 1
            assert googl["rating"] in VALID_RATINGS
            googl_md = engine.to_markdown_dossier(googl)
            assert "0001652044" in googl_md
        finally:
            await engine.close()

    _run(scenario())


def test_experiment_tracker_tracks_spy_equities_and_crypto_benchmarks(tmp_path: Path):
    """Verify ExperimentTracker tracks SPY + Equities Basket alongside BTC-USD + Crypto Basket."""
    storage = MeridianStorage(db_path=tmp_path / "multi_bench.db")
    exp_dir = tmp_path / "experiments"
    try:
        now = time.time()

        def _mk(sym: str, px: float, cls: str) -> MarketTick:
            return MarketTick(
                symbol=sym,
                name=sym,
                asset_class=cls,  # type: ignore[arg-type]
                venue="Yahoo Finance" if cls == "equity" else "Coinbase",
                price=px,
                bid=px * 0.9999,
                ask=px * 1.0001,
                spread_bps=2.0,
                change_24h_pct=0.0,
                volume_24h=100000.0,
                high_24h=px * 1.01,
                low_24h=px * 0.99,
                timestamp=now,
            )

        start_ticks = {
            "SPY": _mk("SPY", 500.0, "equity"),
            "NVDA": _mk("NVDA", 100.0, "equity"),
            "BTC-USD": _mk("BTC-USD", 100000.0, "crypto"),
            "ETH-USD": _mk("ETH-USD", 2000.0, "crypto"),
        }
        # SPY +4%, NVDA +16% -> equities basket = +10%; BTC +10%, ETH -2% -> crypto basket = +4%; full universe = +7%
        end_ticks = {
            "SPY": _mk("SPY", 520.0, "equity"),
            "NVDA": _mk("NVDA", 116.0, "equity"),
            "BTC-USD": _mk("BTC-USD", 110000.0, "crypto"),
            "ETH-USD": _mk("ETH-USD", 1960.0, "crypto"),
        }

        cfg = BotConfig(currency="EUR", initial_capital=5000.0)
        tracker = ExperimentTracker(storage=storage, experiments_dir=exp_dir)
        tracker.ensure_initialized(cfg, start_ticks)

        metrics = PerformanceMetrics(
            currency="EUR",
            eur_usd_rate=1.08,
            nav=5500.0,
            cash=5500.0,
            initial_capital=5000.0,
            total_pnl=500.0,
            total_return_pct=10.0,
            realized_pnl=500.0,
            unrealized_pnl=0.0,
            total_fees_usd=10.0,
            total_trades=10,
            closed_trades=5,
            winning_trades=4,
            losing_trades=1,
            win_rate_pct=80.0,
            profit_factor=2.5,
            sharpe_ratio=1.8,
            max_drawdown_pct=1.2,
            avg_win_usd=150.0,
            avg_loss_usd=-100.0,
            expectancy_usd=100.0,
        )
        risk = RiskState(status="NOMINAL")

        report_json = tracker.generate_report_json(metrics, end_ticks, risk, None, [])
        bench = report_json["benchmarks"]
        assert bench["spy_benchmark_return_pct"] == pytest.approx(4.0, abs=1e-3)
        assert bench["alpha_vs_spy_pct"] == pytest.approx(6.0, abs=1e-3)
        assert bench["equities_basket_return_pct"] == pytest.approx(10.0, abs=1e-3)
        assert bench["btc_return_pct"] == pytest.approx(10.0, abs=1e-3)
        assert bench["crypto_basket_return_pct"] == pytest.approx(4.0, abs=1e-3)
        assert bench["basket_return_pct"] == pytest.approx(7.0, abs=1e-3)

        report_md = tracker.generate_report_markdown(metrics, end_ticks, risk, None, [])
        assert "S&P 500 ETF (`SPY`) Buy & Hold" in report_md
        assert "Equal-Weight Equities Basket" in report_md
        assert "Equal-Weight Crypto Basket" in report_md
    finally:
        storage.close()
