"""FastAPI REST & WebSocket streaming server for Meridian Quantitative Trading Desk."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import FRONTEND_DIR, SYMBOL_MAP, UNIVERSE
from backend.execution.engine import TradingEngine
from backend.models import (
    AIBrainStatus,
    BacktestRequest,
    BacktestResult,
    ExperimentStatus,
    ManualOrderRequest,
    OrderBook,
    Timeframe,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("meridian.api")

_engine: TradingEngine | None = None
_TICKER_RE = re.compile(r"^[A-Za-z0-9.\-]{1,12}$")


def get_engine() -> TradingEngine:
    global _engine
    if _engine is None:
        _engine = TradingEngine()
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = get_engine()
    app.state.engine = engine
    await engine.start()
    try:
        yield
    finally:
        await engine.stop()


app = FastAPI(
    title="Meridian Quantitative Trading Desk",
    version="2.0.0",
    description="Autonomous 7-agent AI paper trading engine (€5,000 14-day scientific trial edition), live market/news/macro analytics, SHA-256 audit ledger, and zero-lookahead backtester.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ------------------------------------------------------------------
# Request Schemas for Control Endpoints
# ------------------------------------------------------------------


class ToggleRequest(BaseModel):
    autonomous_enabled: bool


class KillSwitchRequest(BaseModel):
    activate: bool


class ResetAccountRequest(BaseModel):
    initial_capital: float = Field(default=5000.0, ge=100.0)


class StartExperimentRequest(BaseModel):
    name: str | None = None
    initial_capital: float = Field(default=5000.0, ge=100.0)
    target_days: int = Field(default=14, ge=1, le=365)


# ------------------------------------------------------------------
# Frontend Entrypoint
# ------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse(
        {
            "service": "Meridian Quantitative Trading Desk",
            "status": "online",
            "docs": "/docs",
        }
    )


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon():
    favicon_path = FRONTEND_DIR / "assets/meridian-emblem.jpg"
    if favicon_path.exists():
        return FileResponse(str(favicon_path))
    return Response(status_code=204)


# ------------------------------------------------------------------
# REST API Endpoints (API_CONTRACT.md)
# ------------------------------------------------------------------


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    engine = get_engine()
    return {
        "status": "ok",
        "uptime_s": round(max(0.0, time.time() - engine.start_time), 2),
        "symbols": len(UNIVERSE),
    }


@app.get("/api/state")
async def get_state() -> dict[str, Any]:
    engine = get_engine()
    return await engine.get_snapshot()


@app.get("/api/candles/{symbol}")
async def get_candles(
    symbol: str,
    timeframe: Timeframe = Query(default="5m"),
    limit: int = Query(default=200, ge=10, le=500),
) -> dict[str, Any]:
    engine = get_engine()
    if engine.market_feed.get_spec(symbol) is None:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")
    try:
        return await engine.get_candles_with_indicators(
            symbol=symbol, timeframe=timeframe, limit=limit
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed fetching candles for %s: %s", symbol, exc)
        raise HTTPException(status_code=502, detail=f"Candle feed error: {exc}") from exc


@app.get("/api/orderbook/{symbol}", response_model=OrderBook)
async def get_orderbook(symbol: str) -> OrderBook:
    engine = get_engine()
    if engine.market_feed.get_spec(symbol) is None:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")
    ob = engine.get_orderbook(symbol)
    if ob is not None:
        return ob
    tick = engine.market_feed.get_tick(symbol)
    mid = tick.price if tick else 0.0
    return OrderBook(
        symbol=symbol,
        venue=tick.venue if tick else "N/A",
        timestamp=time.time(),
        bids=[],
        asks=[],
        best_bid=tick.bid if tick else 0.0,
        best_ask=tick.ask if tick else 0.0,
        mid_price=mid,
        spread_bps=tick.spread_bps if tick else 0.0,
        imbalance=0.0,
    )


@app.get("/api/news")
async def get_news(
    symbol: str | None = Query(default=None),
    limit: int = Query(default=80, ge=1, le=250),
) -> dict[str, Any]:
    engine = get_engine()
    if symbol is not None and symbol != "" and engine.market_feed.get_spec(symbol) is None:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")
    return engine.get_news(symbol=symbol or None, limit=limit)


@app.get("/api/trades")
async def get_trades(limit: int = Query(default=250, ge=1, le=1000)) -> dict[str, Any]:
    engine = get_engine()
    trades = await engine.get_trades(limit=limit)
    return {"trades": [t.model_dump() for t in trades]}


@app.post("/api/order")
async def place_order(req: ManualOrderRequest) -> dict[str, Any]:
    engine = get_engine()
    try:
        return await engine.place_manual_order(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Manual order execution failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Order execution failed: {exc}") from exc


@app.post("/api/positions/{symbol}/close")
async def close_position(symbol: str) -> dict[str, Any]:
    engine = get_engine()
    try:
        return await engine.close_position_manual(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed closing position %s: %s", symbol, exc)
        raise HTTPException(status_code=500, detail=f"Close failed: {exc}") from exc


@app.post("/api/bot/toggle")
async def toggle_bot(req: ToggleRequest) -> dict[str, Any]:
    engine = get_engine()
    return await engine.toggle_autonomous(req.autonomous_enabled)


@app.post("/api/bot/kill")
async def kill_switch(req: KillSwitchRequest) -> dict[str, Any]:
    engine = get_engine()
    return await engine.set_kill_switch(req.activate)


@app.post("/api/bot/config")
async def update_bot_config(patch: dict[str, Any]) -> dict[str, Any]:
    engine = get_engine()
    try:
        return await engine.update_config(patch)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid config update: {exc}") from exc


@app.post("/api/bot/reset")
async def reset_account(req: ResetAccountRequest) -> dict[str, Any]:
    engine = get_engine()
    try:
        return await engine.reset_account(req.initial_capital)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/backtest", response_model=BacktestResult)
async def run_backtest(req: BacktestRequest) -> BacktestResult:
    engine = get_engine()
    if engine.market_feed.get_spec(req.symbol) is None:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {req.symbol}")
    try:
        return await engine.run_backtest(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Backtest execution failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Backtest error: {exc}") from exc


@app.post("/api/backtest/walk-forward")
async def run_walk_forward_backtest(req: BacktestRequest) -> dict[str, Any]:
    engine = get_engine()
    if engine.market_feed.get_spec(req.symbol) is None:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {req.symbol}")
    try:
        return await engine.run_walk_forward(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Walk-forward validation failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Walk-forward error: {exc}") from exc


@app.get("/api/execution/limit-orders")
async def get_limit_orders_status() -> dict[str, Any]:
    engine = get_engine()
    return engine.limit_router.get_status()


# ------------------------------------------------------------------
# v2.0 Scientific Experiment & AI Brain Endpoints
# ------------------------------------------------------------------


@app.get("/api/experiment/status", response_model=ExperimentStatus)
async def get_experiment_status() -> ExperimentStatus:
    engine = get_engine()
    return await engine.get_experiment_status()


@app.get("/api/experiment/verify")
async def verify_experiment_chain() -> dict[str, Any]:
    engine = get_engine()
    return await engine.verify_experiment_chain()


@app.get("/api/experiment/audit-log")
async def get_experiment_audit_log(
    limit: int = Query(default=200, ge=1, le=2000),
) -> dict[str, Any]:
    engine = get_engine()
    return await engine.get_experiment_audit_log(limit=limit)


@app.get("/api/experiment/report")
async def get_experiment_report(
    format: Literal["markdown", "json"] = Query(default="markdown"),
) -> Response:
    engine = get_engine()
    exp_id, payload = await engine.get_experiment_report(fmt=format)
    if format == "json":
        return JSONResponse(
            content=payload,
            headers={
                "Content-Disposition": f'attachment; filename="{exp_id}_audit_report.json"'
            },
        )
    return Response(
        content=payload,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{exp_id}_audit_report.md"'
        },
    )


@app.post("/api/experiment/start")
async def start_experiment(req: StartExperimentRequest) -> dict[str, Any]:
    engine = get_engine()
    try:
        return await engine.start_new_experiment(
            name=req.name,
            initial_capital=req.initial_capital,
            target_days=req.target_days,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/ai/status", response_model=AIBrainStatus)
async def get_ai_status() -> AIBrainStatus:
    engine = get_engine()
    return await engine.get_ai_status()


@app.get("/api/graph/stats")
async def get_graph_stats() -> dict[str, Any]:
    engine = get_engine()
    return engine.memory_graph.get_stats()


@app.get("/api/graph/topology")
async def get_graph_topology(limit: int = Query(default=90, ge=12, le=180)) -> dict[str, Any]:
    engine = get_engine()
    return engine.memory_graph.get_graph_topology(limit_nodes=limit)


@app.get("/api/graph/context/{symbol}")
async def get_graph_context(
    symbol: str,
    side: Literal["LONG", "SHORT"] = Query(default="LONG"),
) -> dict[str, Any]:
    sym = symbol.strip().upper()
    if not _TICKER_RE.fullmatch(sym):
        raise HTTPException(status_code=400, detail=f"Invalid symbol: {symbol}")
    engine = get_engine()
    sig = engine.signals.get(sym)
    macro = engine.market_feed.get_macro_context()
    return engine.memory_graph.retrieve_context(
        symbol=sym,
        regime=sig.regime if sig else "MEAN_REVERTING",
        side=side,
        fear_greed_value=macro.fear_greed_value,
    )


@app.get("/api/experiment/verify-script")
async def download_verify_script() -> Response:
    from backend.config import BASE_DIR

    script_path = BASE_DIR / "scripts" / "verify_audit.py"
    if not script_path.exists():
        raise HTTPException(status_code=404, detail="Verifier script not found")
    return Response(
        content=script_path.read_text(encoding="utf-8"),
        media_type="text/x-python; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="verify_audit.py"'},
    )


@app.get("/api/experiment/audit-jsonl")
async def download_audit_jsonl() -> Response:
    engine = get_engine()
    chain_path = engine.experiment.audit_chain_path
    content = chain_path.read_text(encoding="utf-8") if chain_path.exists() else ""
    return Response(
        content=content,
        media_type="application/x-ndjson; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{engine.experiment.experiment_id}_audit_chain.jsonl"'
        },
    )


@app.get("/api/experiment/diagnostics")
async def get_experiment_diagnostics() -> dict[str, Any]:
    engine = get_engine()
    return await engine.get_experiment_diagnostics()


@app.get("/api/options-flow")
async def get_options_flow() -> dict[str, Any]:
    engine = get_engine()
    return {
        "enabled": bool(engine.config.options_flow_enabled),
        "items": engine.options_flow.get_all_cached(),
    }


@app.post("/api/notifications/test")
async def test_notification() -> dict[str, Any]:
    engine = get_engine()
    return await engine.send_test_notification()


# ------------------------------------------------------------------
# All-Seeing Eye — 10,338-Stock Omniscience Radar & Promotion Endpoints
# ------------------------------------------------------------------


@app.get("/api/radar/search")
async def search_sec_stocks(
    q: str = Query(default="", min_length=1, max_length=40),
    limit: int = Query(default=12, ge=1, le=30),
) -> dict[str, Any]:
    engine = get_engine()
    matches = await engine.radar.search_sec_universe(q, limit=limit)
    return {"query": q, "total_sec_universe": len(engine.radar.ticker_to_company), "matches": matches}


@app.get("/api/radar/discoveries")
async def get_radar_discoveries() -> dict[str, Any]:
    engine = get_engine()
    if not engine.latest_radar:
        return await engine.run_radar_scan()
    return engine.latest_radar


@app.post("/api/radar/scan")
async def trigger_radar_scan() -> dict[str, Any]:
    engine = get_engine()
    return await engine.run_radar_scan()


@app.post("/api/radar/promote/{symbol}")
async def promote_radar_symbol(symbol: str) -> dict[str, Any]:
    sym = symbol.strip().upper()
    if not _TICKER_RE.fullmatch(sym):
        raise HTTPException(status_code=400, detail=f"Invalid ticker symbol: {symbol}")
    engine = get_engine()
    try:
        return await engine.promote_symbol(sym)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed promoting symbol %s: %s", sym, exc)
        raise HTTPException(status_code=500, detail=f"Promote error: {exc}") from exc


@app.delete("/api/radar/promote/{symbol}")
async def unpromote_radar_symbol(symbol: str) -> dict[str, Any]:
    sym = symbol.strip().upper()
    engine = get_engine()
    try:
        return await engine.unpromote_symbol(sym)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ------------------------------------------------------------------
# Institutional Equity Deep Research & Screener Endpoints
# ------------------------------------------------------------------


@app.get("/api/research/screener")
async def get_equity_screener() -> dict[str, Any]:
    engine = get_engine()
    return {"items": engine.get_equity_screener()}


@app.get("/api/research/{symbol}/report")
async def get_deep_research_report(
    symbol: str,
    refresh: bool = Query(default=False),
) -> Response:
    sym = symbol.strip().upper()
    if not _TICKER_RE.fullmatch(sym):
        raise HTTPException(status_code=400, detail=f"Invalid ticker symbol: {symbol}")
    engine = get_engine()
    try:
        resolved_sym, markdown = await engine.get_deep_research_report(
            sym, force_refresh=refresh
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Deep research report failed for %s: %s", sym, exc)
        raise HTTPException(status_code=502, detail=f"Deep research error: {exc}") from exc

    return Response(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{resolved_sym}_deep_research.md"'
        },
    )


@app.get("/api/research/{symbol}")
async def get_deep_research(
    symbol: str,
    refresh: bool = Query(default=False),
) -> dict[str, Any]:
    sym = symbol.strip().upper()
    if not _TICKER_RE.fullmatch(sym):
        raise HTTPException(status_code=400, detail=f"Invalid ticker symbol: {symbol}")
    engine = get_engine()
    try:
        return await engine.run_deep_research(sym, force_refresh=refresh)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Deep research analysis failed for %s: %s", sym, exc)
        raise HTTPException(status_code=502, detail=f"Deep research error: {exc}") from exc


# ------------------------------------------------------------------
# WebSocket Real-Time State Stream
# ------------------------------------------------------------------


@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket) -> None:
    await ws.accept()
    engine = get_engine()
    await engine.register_ws(ws)
    try:
        # Push an immediate initial snapshot upon connect
        snapshot = await engine.get_snapshot()
        await ws.send_json(snapshot)

        # Keep connection alive and handle client pings/commands cleanly
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive_text(), timeout=30.0)
                if msg.strip().lower() == "ping":
                    await ws.send_json({"type": "pong", "timestamp": time.time()})
            except asyncio.TimeoutError:
                # Periodic heartbeat / snapshot sync if quiet
                snapshot = await engine.get_snapshot()
                await ws.send_json(snapshot)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("WebSocket client disconnected with error: %s", exc)
    finally:
        await engine.unregister_ws(ws)
