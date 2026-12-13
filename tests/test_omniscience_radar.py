"""Tests for the 10,338-stock All-Seeing Eye OmniscienceRadar & Dynamic Promotion."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from backend.ai.memory_graph import TemporalMemoryGraph
from backend.ai.omniscience_radar import OmniscienceRadar
from backend.models import NewsItem


def test_sec_10k_entity_extraction_and_causal_supply_chain_reasoning(tmp_path: Path) -> None:
    async def _run() -> None:
        radar = OmniscienceRadar()
        kg = TemporalMemoryGraph(tmp_path / "radar_kg.db")
        try:
            count = await radar.ensure_sec_directory()
            assert count >= 9000, f"Expected ~10,338 SEC companies, got {count}"

            # 1. Obscure & mid-cap entity resolution with zero English stopword false positives
            ents = radar.extract_sec_entities(
                "AI infrastructure boom lifts Celestica (CLS), Broadcom, and Vertiv as Rocket Lab wins new contract"
            )
            syms = {e["symbol"] for e in ents}
            assert "CLS" in syms
            assert "AVGO" in syms
            assert "VRT" in syms
            assert "RKLB" in syms
            assert "AI" not in syms

            # 2. Causal 2nd-order theme ripple + live Yahoo quant verification + KG edges
            now = time.time()
            sample_news = [
                NewsItem(
                    id="r1",
                    title="Hyperscalers raise AI data center capex as liquid cooling and power grid bottleneck intensifies",
                    summary="Neocloud buildouts surge demand for nuclear power purchase agreements and optical 800G interconnects.",
                    source="CNBC Tech",
                    url="https://example.com/1",
                    published_at=now - 120,
                    symbols=["NVDA"],
                    sentiment_score=0.68,
                    confidence=0.85,
                    impact="HIGH",
                    category="MARKET",
                ),
                NewsItem(
                    id="r2",
                    title="A surprising boost: How receivables factoring helped turn Celestica (CLS) cash flow positive",
                    summary="Celestica custom AI switch demand accelerates.",
                    source="CNBC Markets",
                    url="https://example.com/2",
                    published_at=now - 60,
                    symbols=[],
                    sentiment_score=0.70,
                    confidence=0.82,
                    impact="HIGH",
                    category="EARNINGS",
                ),
            ]
            snap = await radar.scan(news_items=sample_news, memory_graph=kg, max_discoveries=10)
            assert snap["sec_universe_size"] >= 9000
            assert len(snap["active_themes"]) >= 2
            assert len(snap["discoveries"]) >= 3

            disc_syms = {d["symbol"] for d in snap["discoveries"]}
            # Hidden gems like CLS, VRT, CEG, MOD, ANET, COHR should surface!
            assert disc_syms & {"CLS", "VRT", "CEG", "MOD", "ANET", "COHR", "VST", "GEV"}
            for d in snap["discoveries"]:
                assert d["price"] > 0
                assert d["causal_chain"]
                assert 0 <= d["conviction_score"] <= 100

            # Knowledge graph must record Theme -> CAUSAL_RIPPLE -> Symbol edges
            stats = kg.get_stats()
            assert stats["nodes_by_type"].get("Theme", 0) >= 1
            assert stats["total_edges"] >= 3
        finally:
            await radar.close()
            kg.close()

    asyncio.run(_run())
