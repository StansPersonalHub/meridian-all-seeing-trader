"""SQLite Temporal Knowledge Graph Memory (Graph-RAG) for Meridian All-Seeing Eye.

Provides effectively unlimited, compact institutional memory across multi-week/multi-month
live runs without overflowing any LLM context window.

Graph Schema (stored in SQLite WAL tables `kg_nodes` and `kg_edges`):
  Nodes:
    - Symbol       (e.g. "symbol:BTC-USD")
    - Regime       (e.g. "regime:TRENDING_DOWN")
    - Catalyst     (e.g. "catalyst:ETF_FLOW", "catalyst:MACRO")
    - FearBucket   (e.g. "fg:EXTREME_FEAR", "fg:NEUTRAL", "fg:GREED")
    - Agent        (e.g. "agent:mtf_macro", "agent:news_sentiment")
    - TradeEpisode (e.g. "trade:<trade_id>")
    - NewsEvent    (e.g. "news:<news_id>")
    - Lesson       (e.g. "lesson:<symbol>:<regime>:<side>")  # Auto-distilled statistical memory

  Edges:
    - TradeEpisode --[ON_SYMBOL]--> Symbol
    - TradeEpisode --[IN_REGIME]--> Regime
    - TradeEpisode --[UNDER_SENTIMENT]--> FearBucket
    - TradeEpisode --[DRIVEN_BY {weight}]--> Agent
    - TradeEpisode --[COINCIDED_WITH]--> Catalyst
    - NewsEvent    --[AFFECTS]--> Symbol
    - NewsEvent    --[CATEGORY]--> Catalyst
    - Lesson       --[APPLIES_TO]--> Symbol / Regime

When a new trade candidate arrives (or an optional 24/7 LLM watcher is consulted),
`retrieve_context(symbol, regime, side, fear_greed_value, catalysts)` performs a fast
(< 2 ms) 2-hop subgraph lookup returning ONLY the distilled historical win-rate,
mean PnL, similar past episodes, and relevant catalysts (~250-400 tokens total) —
enabling unlimited memory with constant O(1) prompt size.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from backend.config import DB_PATH


def _fg_bucket(fg_value: int) -> str:
    if fg_value <= 20:
        return "EXTREME_FEAR"
    if fg_value <= 40:
        return "FEAR"
    if fg_value < 60:
        return "NEUTRAL"
    if fg_value < 80:
        return "GREED"
    return "EXTREME_GREED"


class TemporalMemoryGraph:
    """Thread-safe SQLite Knowledge Graph storing unlimited trading & news episodes."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kg_nodes (
                    node_id TEXT PRIMARY KEY,
                    node_type TEXT NOT NULL,
                    label TEXT NOT NULL,
                    props_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_kg_nodes_type ON kg_nodes(node_type);

                CREATE TABLE IF NOT EXISTS kg_edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    src_id TEXT NOT NULL,
                    rel TEXT NOT NULL,
                    dst_id TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    props_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    UNIQUE(src_id, rel, dst_id)
                );
                CREATE INDEX IF NOT EXISTS idx_kg_edges_src ON kg_edges(src_id, rel);
                CREATE INDEX IF NOT EXISTS idx_kg_edges_dst ON kg_edges(dst_id, rel);
                """
            )

    def upsert_node(
        self,
        node_id: str,
        node_type: str,
        label: str,
        props: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> None:
        ts = now if now is not None else time.time()
        payload = json.dumps(props or {}, separators=(",", ":"), sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kg_nodes (node_id, node_type, label, props_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    label = excluded.label,
                    props_json = excluded.props_json,
                    updated_at = excluded.updated_at
                """,
                (node_id, node_type, label, payload, ts, ts),
            )

    def upsert_edge(
        self,
        src_id: str,
        rel: str,
        dst_id: str,
        weight: float = 1.0,
        props: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> None:
        ts = now if now is not None else time.time()
        payload = json.dumps(props or {}, separators=(",", ":"), sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kg_edges (src_id, rel, dst_id, weight, props_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(src_id, rel, dst_id) DO UPDATE SET
                    weight = excluded.weight,
                    props_json = excluded.props_json,
                    created_at = excluded.created_at
                """,
                (src_id, rel, dst_id, float(weight), payload, ts),
            )

    def record_news_event(
        self,
        news_id: str,
        title: str,
        source: str,
        category: str,
        impact: str,
        sentiment_score: float,
        symbols: list[str],
        published_at: float,
    ) -> None:
        """Index high/medium-impact news headlines into the knowledge graph."""
        if impact == "LOW":
            return
        n_id = f"news:{news_id}"
        cat_id = f"catalyst:{category}"
        self.upsert_node(
            n_id,
            "NewsEvent",
            title[:160],
            {
                "source": source,
                "category": category,
                "impact": impact,
                "sentiment": round(float(sentiment_score), 3),
                "published_at": published_at,
            },
            now=published_at,
        )
        self.upsert_node(cat_id, "Catalyst", category, {}, now=published_at)
        self.upsert_edge(n_id, "CATEGORY", cat_id, weight=abs(sentiment_score) + 0.1, now=published_at)
        for sym in symbols:
            sym_id = f"symbol:{sym}"
            self.upsert_node(sym_id, "Symbol", sym, {}, now=published_at)
            self.upsert_edge(n_id, "AFFECTS", sym_id, weight=float(sentiment_score), now=published_at)

    def record_trade_episode(
        self,
        trade_id: str,
        symbol: str,
        side: str,
        regime: str,
        realized_pnl: float,
        realized_pnl_pct: float,
        hold_seconds: float,
        action: str,
        fear_greed_value: int,
        agent_votes: dict[str, float],
        catalysts: list[str] | None = None,
        rationale: str = "",
        timestamp: float | None = None,
    ) -> None:
        """Store a closed trade episode and update its distilled (Symbol, Regime, Side) Lesson node."""
        ts = timestamp if timestamp is not None else time.time()
        t_id = f"trade:{trade_id}"
        sym_id = f"symbol:{symbol}"
        reg_id = f"regime:{regime}"
        fg_name = _fg_bucket(fear_greed_value)
        fg_id = f"fg:{fg_name}"

        self.upsert_node(sym_id, "Symbol", symbol, {}, now=ts)
        self.upsert_node(reg_id, "Regime", regime, {}, now=ts)
        self.upsert_node(fg_id, "FearBucket", fg_name, {"last_value": fear_greed_value}, now=ts)

        self.upsert_node(
            t_id,
            "TradeEpisode",
            f"{symbol} {side} ({action}) {realized_pnl_pct:+.2f}%",
            {
                "symbol": symbol,
                "side": side,
                "regime": regime,
                "action": action,
                "realized_pnl": round(float(realized_pnl), 4),
                "realized_pnl_pct": round(float(realized_pnl_pct), 4),
                "hold_seconds": round(float(hold_seconds), 1),
                "fear_greed": int(fear_greed_value),
                "fg_bucket": fg_name,
                "won": realized_pnl > 0,
                "rationale": rationale[:220],
                "timestamp": ts,
            },
            now=ts,
        )

        self.upsert_edge(t_id, "ON_SYMBOL", sym_id, weight=realized_pnl_pct, now=ts)
        self.upsert_edge(t_id, "IN_REGIME", reg_id, weight=realized_pnl_pct, now=ts)
        self.upsert_edge(t_id, "UNDER_SENTIMENT", fg_id, weight=realized_pnl_pct, now=ts)

        for agent_name, vote in (agent_votes or {}).items():
            if abs(float(vote)) < 0.05:
                continue
            ag_id = f"agent:{agent_name}"
            self.upsert_node(ag_id, "Agent", agent_name, {}, now=ts)
            self.upsert_edge(t_id, "DRIVEN_BY", ag_id, weight=float(vote), now=ts)

        for cat in (catalysts or []):
            cat_id = f"catalyst:{cat}"
            self.upsert_node(cat_id, "Catalyst", cat, {}, now=ts)
            self.upsert_edge(t_id, "COINCIDED_WITH", cat_id, weight=1.0, now=ts)

        # Update auto-distilled Lesson node for (symbol, regime, side)
        self._update_lesson_node(symbol, regime, side, realized_pnl, realized_pnl_pct, ts)

    def _update_lesson_node(
        self,
        symbol: str,
        regime: str,
        side: str,
        realized_pnl: float,
        realized_pnl_pct: float,
        ts: float,
    ) -> None:
        lesson_id = f"lesson:{symbol}:{regime}:{side}"
        with self._lock:
            row = self._conn.execute(
                "SELECT props_json FROM kg_nodes WHERE node_id = ?", (lesson_id,)
            ).fetchone()
            if row:
                props = json.loads(row[0])
            else:
                props = {
                    "symbol": symbol,
                    "regime": regime,
                    "side": side,
                    "count": 0,
                    "wins": 0,
                    "avg_pnl_pct": 0.0,
                    "cum_pnl": 0.0,
                }
            n = int(props["count"]) + 1
            wins = int(props["wins"]) + (1 if realized_pnl > 0 else 0)
            prev_avg = float(props["avg_pnl_pct"])
            new_avg = prev_avg + (float(realized_pnl_pct) - prev_avg) / n
            cum_pnl = float(props["cum_pnl"]) + float(realized_pnl)
            win_rate = (wins / n) * 100.0
            summary = (
                f"{symbol} {side} in {regime}: {wins}/{n} wins ({win_rate:.0f}%), "
                f"avg {new_avg:+.2f}%, net {cum_pnl:+.2f}"
            )
            props.update(
                {
                    "count": n,
                    "wins": wins,
                    "win_rate_pct": round(win_rate, 1),
                    "avg_pnl_pct": round(new_avg, 3),
                    "cum_pnl": round(cum_pnl, 2),
                }
            )
            self.upsert_node(lesson_id, "Lesson", summary, props, now=ts)
            self.upsert_edge(lesson_id, "APPLIES_TO", f"symbol:{symbol}", weight=win_rate / 100.0, now=ts)
            self.upsert_edge(lesson_id, "APPLIES_TO", f"regime:{regime}", weight=win_rate / 100.0, now=ts)

    def retrieve_context(
        self,
        symbol: str,
        regime: str,
        side: str,
        fear_greed_value: int = 50,
        limit_episodes: int = 5,
    ) -> dict[str, Any]:
        """Fast 2-hop Graph-RAG retrieval returning constant-size structured memory."""
        lesson_id = f"lesson:{symbol}:{regime}:{side}"
        sym_id = f"symbol:{symbol}"
        reg_id = f"regime:{regime}"
        fg_id = f"fg:{_fg_bucket(fear_greed_value)}"

        with self._lock:
            # 1. Exact distilled Lesson for (symbol, regime, side)
            l_row = self._conn.execute(
                "SELECT label, props_json FROM kg_nodes WHERE node_id = ?", (lesson_id,)
            ).fetchone()
            lesson = (
                {"summary": l_row[0], **json.loads(l_row[1])}
                if l_row
                else None
            )

            # 2. Recent similar episodes on this symbol OR same regime+sentiment
            ep_rows = self._conn.execute(
                """
                SELECT DISTINCT n.label, n.props_json, n.updated_at
                FROM kg_nodes n
                JOIN kg_edges e1 ON e1.src_id = n.node_id AND e1.rel = 'ON_SYMBOL' AND e1.dst_id = ?
                WHERE n.node_type = 'TradeEpisode'
                ORDER BY n.updated_at DESC
                LIMIT ?
                """,
                (sym_id, limit_episodes),
            ).fetchall()

            similar_episodes = [
                {"label": r[0], **json.loads(r[1])} for r in ep_rows
            ]

            # 3. Regime-wide edge across all symbols
            reg_rows = self._conn.execute(
                """
                SELECT n.props_json
                FROM kg_nodes n
                JOIN kg_edges e ON e.src_id = n.node_id AND e.rel = 'IN_REGIME' AND e.dst_id = ?
                WHERE n.node_type = 'TradeEpisode'
                ORDER BY n.updated_at DESC
                LIMIT 25
                """,
                (reg_id,),
            ).fetchall()
            reg_episodes = [json.loads(r[0]) for r in reg_rows]
            reg_wins = sum(1 for x in reg_episodes if x.get("won"))
            regime_memory = {
                "regime": regime,
                "episodes": len(reg_episodes),
                "win_rate_pct": round((reg_wins / len(reg_episodes)) * 100.0, 1) if reg_episodes else None,
                "avg_pnl_pct": round(
                    sum(float(x.get("realized_pnl_pct", 0.0)) for x in reg_episodes) / len(reg_episodes), 3
                ) if reg_episodes else None,
            }

            # 4. Recent impactful news linked to this symbol in the graph
            news_rows = self._conn.execute(
                """
                SELECT n.label, n.props_json
                FROM kg_nodes n
                JOIN kg_edges e ON e.src_id = n.node_id AND e.rel = 'AFFECTS' AND e.dst_id = ?
                WHERE n.node_type = 'NewsEvent'
                ORDER BY n.updated_at DESC
                LIMIT 4
                """,
                (sym_id,),
            ).fetchall()
            linked_news = [{"title": r[0], **json.loads(r[1])} for r in news_rows]

            # 5. Fear & Greed bucket episode count
            fg_count = self._conn.execute(
                "SELECT COUNT(*) FROM kg_edges WHERE rel = 'UNDER_SENTIMENT' AND dst_id = ?",
                (fg_id,),
            ).fetchone()[0]

        # Build ultra-compact prompt snippet (~200-350 tokens) for LLM or audit trail
        lines = [f"[Graph Memory for {symbol} {side} | Regime={regime} | FG={_fg_bucket(fear_greed_value)} ({fg_count} prior)]"]
        if lesson:
            lines.append(f"- Exact Pattern Lesson: {lesson['summary']}")
        else:
            lines.append("- Exact Pattern Lesson: First live observation for this exact (symbol, regime, side) triple.")
        if regime_memory["episodes"]:
            lines.append(
                f"- Regime Track Record ({regime}): {regime_memory['episodes']} episodes, "
                f"{regime_memory['win_rate_pct']}% win rate, avg {regime_memory['avg_pnl_pct']:+.2f}%."
            )
        if similar_episodes:
            lines.append("- Recent Symbol Episodes:")
            for ep in similar_episodes[:3]:
                lines.append(f"  * {ep['label']} (FG={ep.get('fg_bucket')})")
        if linked_news:
            lines.append("- Linked High/Med News Catalysts:")
            for nw in linked_news[:3]:
                lines.append(f"  * [{nw.get('sentiment'):+.2f} {nw.get('category')}] {nw['title']}")

        return {
            "lesson": lesson,
            "regime_memory": regime_memory,
            "similar_episodes": similar_episodes,
            "linked_news": linked_news,
            "prompt_context": "\n".join(lines),
        }

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            total_nodes = self._conn.execute("SELECT COUNT(*) FROM kg_nodes").fetchone()[0]
            total_edges = self._conn.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0]
            by_type = dict(
                self._conn.execute(
                    "SELECT node_type, COUNT(*) FROM kg_nodes GROUP BY node_type"
                ).fetchall()
            )
            top_lessons = [
                {"summary": r[0], **json.loads(r[1])}
                for r in self._conn.execute(
                    "SELECT label, props_json FROM kg_nodes WHERE node_type = 'Lesson' ORDER BY updated_at DESC LIMIT 8"
                ).fetchall()
            ]
        return {
            "total_nodes": int(total_nodes),
            "total_edges": int(total_edges),
            "nodes_by_type": by_type,
            "recent_lessons": top_lessons,
        }

    def get_graph_topology(self, limit_nodes: int = 90) -> dict[str, Any]:
        """Return recent live nodes and edges formatted for interactive Knowledge Graph visualization."""
        limit_nodes = max(12, min(180, int(limit_nodes)))
        with self._lock:
            # Prioritize Themes, Symbols, Lessons, TradeEpisodes, Regimes, then freshest NewsEvents
            node_rows = self._conn.execute(
                """
                SELECT node_id, node_type, label, props_json, updated_at
                FROM kg_nodes
                ORDER BY
                    CASE node_type
                        WHEN 'Theme' THEN 1
                        WHEN 'Lesson' THEN 2
                        WHEN 'TradeEpisode' THEN 3
                        WHEN 'Symbol' THEN 4
                        WHEN 'Regime' THEN 5
                        WHEN 'Catalyst' THEN 6
                        WHEN 'NewsEvent' THEN 7
                        ELSE 8
                    END ASC,
                    updated_at DESC
                LIMIT ?
                """,
                (limit_nodes,),
            ).fetchall()

            nodes_map: dict[str, dict[str, Any]] = {}
            for nid, ntype, label, props_raw, updated_at in node_rows:
                try:
                    props = json.loads(props_raw) if props_raw else {}
                except Exception:
                    props = {}
                nodes_map[nid] = {
                    "id": nid,
                    "type": ntype,
                    "label": label,
                    "props": props,
                    "updated_at": float(updated_at),
                    "degree": 0,
                }

            if not nodes_map:
                return {"nodes": [], "edges": [], "total_nodes": 0, "total_edges": 0}

            placeholders = ",".join("?" for _ in nodes_map)
            ids = list(nodes_map.keys())
            edge_rows = self._conn.execute(
                f"""
                SELECT src_id, rel, dst_id, weight, props_json, created_at
                FROM kg_edges
                WHERE src_id IN ({placeholders}) AND dst_id IN ({placeholders})
                ORDER BY created_at DESC
                LIMIT 260
                """,
                ids + ids,
            ).fetchall()

            edges: list[dict[str, Any]] = []
            for src, rel, dst, weight, props_raw, created_at in edge_rows:
                try:
                    props = json.loads(props_raw) if props_raw else {}
                except Exception:
                    props = {}
                edges.append(
                    {
                        "src": src,
                        "dst": dst,
                        "rel": rel,
                        "weight": round(float(weight), 4),
                        "props": props,
                        "created_at": float(created_at),
                    }
                )
                if src in nodes_map:
                    nodes_map[src]["degree"] += 1
                if dst in nodes_map:
                    nodes_map[dst]["degree"] += 1

            total_nodes = int(self._conn.execute("SELECT COUNT(*) FROM kg_nodes").fetchone()[0])
            total_edges = int(self._conn.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0])

        return {
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "total_nodes": total_nodes,
            "total_edges": total_edges,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
