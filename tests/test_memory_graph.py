"""Unit tests for SQLite Temporal Knowledge Graph (Graph-RAG unlimited memory)."""

from __future__ import annotations

import time
from pathlib import Path

from backend.ai.memory_graph import TemporalMemoryGraph


def test_memory_graph_episodes_lessons_and_graph_rag_retrieval(tmp_path: Path) -> None:
    db_file = tmp_path / "kg_test.db"
    kg = TemporalMemoryGraph(db_file)
    try:
        now = time.time()
        kg.record_news_event(
            news_id="n1",
            title="Spot Bitcoin ETF records massive institutional inflow",
            source="CNBC Markets",
            category="ETF_FLOW",
            impact="HIGH",
            sentiment_score=0.72,
            symbols=["BTC-USD"],
            published_at=now - 600,
        )
        kg.record_trade_episode(
            trade_id="t1",
            symbol="BTC-USD",
            side="LONG",
            regime="TRENDING_UP",
            realized_pnl=42.50,
            realized_pnl_pct=2.15,
            hold_seconds=1800,
            action="TAKE_PROFIT",
            fear_greed_value=18,
            agent_votes={"mtf_macro": 0.65, "trend": 0.55, "news_sentiment": 0.72},
            catalysts=["ETF_FLOW"],
            rationale="Strong MTF + ETF flow breakout",
            timestamp=now - 300,
        )
        kg.record_trade_episode(
            trade_id="t2",
            symbol="BTC-USD",
            side="LONG",
            regime="TRENDING_UP",
            realized_pnl=-12.00,
            realized_pnl_pct=-0.60,
            hold_seconds=900,
            action="STOP_LOSS",
            fear_greed_value=19,
            agent_votes={"mtf_macro": 0.40, "trend": 0.30},
            catalysts=["MACRO"],
            rationale="Stopped out on pullback",
            timestamp=now - 60,
        )

        ctx = kg.retrieve_context(
            symbol="BTC-USD",
            regime="TRENDING_UP",
            side="LONG",
            fear_greed_value=17,
        )
        assert ctx["lesson"] is not None
        assert ctx["lesson"]["count"] == 2
        assert ctx["lesson"]["wins"] == 1
        assert ctx["lesson"]["win_rate_pct"] == 50.0
        assert len(ctx["similar_episodes"]) == 2
        assert len(ctx["linked_news"]) == 1
        assert "BTC-USD LONG" in ctx["prompt_context"]
        assert "Spot Bitcoin ETF" in ctx["prompt_context"]

        stats = kg.get_stats()
        assert stats["total_nodes"] >= 8
        assert stats["total_edges"] >= 10
        assert stats["nodes_by_type"].get("Lesson") == 1
    finally:
        kg.close()
