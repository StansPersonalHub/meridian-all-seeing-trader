"""Comprehensive unit & integration test suite for Meridian v4.0 Final Institutional Suite:
1. Opening-Bell (09:30-09:45 ET) & Closing-Auction (15:50-16:00 ET) US-equity guard (with DST & Crypto bypass).
2. Live Telegram & Discord NotificationManager (payload formatting, dedupe, graceful unconfigured fallback).
3. Institutional Transaction-Cost Analysis (TCA) & Self-Diagnostic Attribution Engine.
4. US-Equity Options Flow, Put/Call Skew & Implied Volatility Analyzer.
5. FastAPI v4.0 endpoints (/api/experiment/diagnostics, /api/options-flow, /api/notifications/test).
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.api.server import app
from backend.data.event_calendar import EventCalendarGuard
from backend.data.options_flow import analyze_options_chain_payload
from backend.experiment.diagnostics import compute_tca_and_diagnostics
from backend.models import TradeRecord
from backend.notifications.alerts import NotificationManager

NY_TZ = ZoneInfo("America/New_York")


def _ny_ts(year: int, month: int, day: int, hour: int, minute: int) -> float:
    return datetime(year, month, day, hour, minute, tzinfo=NY_TZ).timestamp()


# ------------------------------------------------------------------
# 1. Opening-Bell & Closing-Auction US Equity Guard
# ------------------------------------------------------------------


def test_opening_bell_and_closing_auction_guard_blocks_equities_only() -> None:
    guard = EventCalendarGuard()
    try:
        # Monday Dec 14, 2026 09:35 ET -> Opening-bell chaos window (blocked for equity)
        ts_open = _ny_ts(2026, 12, 14, 9, 35)
        blocked_eq, reason_eq = guard.check_entry_blackout(
            "NVDA", asset_class="equity", now=ts_open, fomc_blackout_enabled=False
        )
        assert blocked_eq is True
        assert "Opening-bell" in reason_eq

        # Crypto MUST NOT be blocked by US equity opening bell
        blocked_cr, _ = guard.check_entry_blackout(
            "BTC-USD", asset_class="crypto", now=ts_open, fomc_blackout_enabled=False
        )
        assert blocked_cr is False

        # Monday Dec 14, 2026 10:15 ET -> Normal regular session (allowed!)
        ts_mid = _ny_ts(2026, 12, 14, 10, 15)
        blocked_mid, _ = guard.check_entry_blackout(
            "NVDA", asset_class="equity", now=ts_mid, fomc_blackout_enabled=False
        )
        assert blocked_mid is False

        # Monday Dec 14, 2026 15:55 ET -> Closing-auction imbalance window (blocked for equity)
        ts_close = _ny_ts(2026, 12, 14, 15, 55)
        blocked_close, reason_close = guard.check_entry_blackout(
            "AAPL", asset_class="equity", now=ts_close, fomc_blackout_enabled=False
        )
        assert blocked_close is True
        assert "Closing-auction" in reason_close

        # Saturday Dec 12, 2026 09:35 ET -> Weekend (not triggered by bell guard)
        ts_sat = _ny_ts(2026, 12, 12, 9, 35)
        blocked_sat, _ = guard.is_opening_or_closing_bell_guard(now=ts_sat)
        assert blocked_sat is False
    finally:
        asyncio.run(guard.close())


# ------------------------------------------------------------------
# 2. Telegram & Discord Notification Manager
# ------------------------------------------------------------------


def test_notification_manager_unconfigured_is_graceful() -> None:
    mgr = NotificationManager(discord_webhook_url="", telegram_bot_token="", telegram_chat_id="")
    assert mgr.is_configured is False
    ok = asyncio.run(mgr.send_alert("Test", "Body"))
    assert ok is False
    status = mgr.get_status()
    assert status["configured"] is False
    assert status["sent_count"] == 0


def test_notification_manager_discord_and_telegram_dispatch_and_dedupe() -> None:
    captured: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        mgr = NotificationManager(
            discord_webhook_url="https://discord.com/api/webhooks/123/abc",
            telegram_bot_token="999:FAKE_TOKEN",
            telegram_chat_id="424242",
        )
        mgr._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            ok1 = await mgr.notify_sec_insider_cluster("NVDA", "NVIDIA Corp", 4, 140.50)
            assert ok1 is True
            assert len(captured) == 2
            assert "discord.com" in captured[0][0]
            assert "PAPER TRADING ONLY" in captured[0][1]["embeds"][0]["footer"]["text"]
            assert "api.telegram.org" in captured[1][0]
            assert captured[1][1]["chat_id"] == "424242"

            # Dedupe prevents duplicate Form 4 cluster alert within 6h
            ok2 = await mgr.notify_sec_insider_cluster("NVDA", "NVIDIA Corp", 4, 140.50)
            assert ok2 is False
            assert len(captured) == 2

            # Daily summary dispatches cleanly
            ok3 = await mgr.notify_daily_summary(
                experiment_id="EXP-20261214-ABCD",
                nav=5142.50,
                total_pnl=142.50,
                total_return_pct=2.85,
                win_rate_pct=62.5,
                closed_trades=16,
                open_positions=2,
                latest_hash="a" * 64,
                currency="EUR",
            )
            assert ok3 is True
            assert mgr.sent_count == 2
        finally:
            await mgr.close()

    asyncio.run(_run())


# ------------------------------------------------------------------
# 3. Institutional Transaction-Cost Analysis (TCA) & Self-Diagnostics
# ------------------------------------------------------------------


def test_tca_and_diagnostics_calculations_and_buckets() -> None:
    ts_morning = _ny_ts(2026, 12, 14, 10, 15)
    ts_afternoon = _ny_ts(2026, 12, 14, 14, 45)

    trades = [
        TradeRecord(
            id="t1",
            symbol="NVDA",
            side="LONG",
            action="OPEN",
            quantity=10.0,
            entry_price=108.0,
            fill_price=108.0,
            slippage_bps=4.0,
            fee_usd=0.60,
            realized_pnl=0.0,
            timestamp=ts_morning,
            fx_rate_used=1.08,
        ),
        TradeRecord(
            id="t2",
            symbol="NVDA",
            side="LONG",
            action="TAKE_PROFIT",
            quantity=10.0,
            entry_price=108.0,
            exit_price=113.4,
            fill_price=113.4,
            slippage_bps=6.0,
            fee_usd=0.63,
            realized_pnl=48.77,
            realized_pnl_pct=4.88,
            hold_seconds=3600,
            timestamp=ts_afternoon,
            agent_contributions={"trend": 15.0, "mtf_macro": 10.0, "news_sentiment": 5.0},
            fx_rate_used=1.08,
        ),
        TradeRecord(
            id="t3",
            symbol="BTC-USD",
            side="SHORT",
            action="STOP_LOSS",
            quantity=0.01,
            entry_price=90000.0,
            exit_price=91800.0,
            fill_price=91800.0,
            slippage_bps=8.0,
            fee_usd=0.51,
            realized_pnl=-17.18,
            realized_pnl_pct=-2.05,
            hold_seconds=1800,
            timestamp=ts_afternoon,
            agent_contributions={"mean_reversion": -12.0, "microstructure": -8.0},
            fx_rate_used=1.08,
        ),
    ]

    diag = compute_tca_and_diagnostics(trades, initial_capital=5000.0, currency="EUR")
    assert diag["total_fills"] == 3
    assert diag["closed_trades"] == 2
    tca = diag["tca"]
    assert tca["total_fees"] == pytest.approx(1.74, abs=1e-4)
    assert tca["avg_slippage_bps"] > 4.0 and tca["avg_slippage_bps"] < 8.0
    assert tca["total_execution_drag"] > tca["total_fees"]
    assert tca["net_realized_pnl"] == pytest.approx(48.77 - 17.18, abs=0.02)
    assert tca["gross_realized_pnl"] == pytest.approx((48.77 - 17.18) + 1.74, abs=0.02)

    # Agent attribution ranks positive trend/mtf_macro above negative mean_reversion
    agents = {a["agent"]: a for a in diag["agent_attribution"]}
    assert agents["trend"]["attributed_pnl"] > 0.0
    assert agents["mean_reversion"]["attributed_pnl"] < 0.0

    # Session buckets distinguish US Afternoon vs Crypto 24/7
    sessions = {s["session"]: s for s in diag["session_breakdown"]}
    assert "US Afternoon (14:00-16:00 ET)" in sessions
    assert "Crypto 24/7" in sessions
    assert len(diag["recommendations"]) >= 1


# ------------------------------------------------------------------
# 4. US-Equity Options Flow & IV Skew Analyzer
# ------------------------------------------------------------------


def test_options_flow_bullish_and_bearish_detection() -> None:
    bullish_payload = {
        "optionChain": {
            "result": [
                {
                    "quote": {"regularMarketPrice": 150.0},
                    "options": [
                        {
                            "calls": [
                                {"strike": 150.0, "volume": 4500, "openInterest": 1200, "impliedVolatility": 0.42},
                                {"strike": 155.0, "volume": 2800, "openInterest": 700, "impliedVolatility": 0.44},
                            ],
                            "puts": [
                                {"strike": 150.0, "volume": 900, "openInterest": 1500, "impliedVolatility": 0.40},
                                {"strike": 145.0, "volume": 600, "openInterest": 1400, "impliedVolatility": 0.41},
                            ],
                        }
                    ],
                }
            ]
        }
    }
    res_bull = analyze_options_chain_payload("NVDA", bullish_payload, now=1_700_000_000.0)
    assert res_bull is not None
    assert res_bull["regime"] == "BULLISH_CALL_FLOW"
    assert res_bull["options_bias"] > 0.35
    assert res_bull["unusual_call_sweeps"] == 2
    assert res_bull["put_call_vol_ratio"] < 0.3

    bearish_payload = {
        "optionChain": {
            "result": [
                {
                    "quote": {"regularMarketPrice": 200.0},
                    "options": [
                        {
                            "calls": [
                                {"strike": 200.0, "volume": 500, "openInterest": 2000, "impliedVolatility": 0.30},
                            ],
                            "puts": [
                                {"strike": 200.0, "volume": 5000, "openInterest": 900, "impliedVolatility": 0.52},
                                {"strike": 195.0, "volume": 3200, "openInterest": 800, "impliedVolatility": 0.55},
                            ],
                        }
                    ],
                }
            ]
        }
    }
    res_bear = analyze_options_chain_payload("TSLA", bearish_payload, now=1_700_000_000.0)
    assert res_bear is not None
    assert res_bear["regime"] == "BEARISH_PUT_FLOW"
    assert res_bear["options_bias"] < -0.35
    assert res_bear["unusual_put_sweeps"] == 2
    assert res_bear["iv_skew_pct"] > 15.0


# ------------------------------------------------------------------
# 5. FastAPI v4.0 Endpoints Smoke Test
# ------------------------------------------------------------------


def test_v4_fastapi_endpoints() -> None:
    client = TestClient(app)
    r_diag = client.get("/api/experiment/diagnostics")
    assert r_diag.status_code == 200
    body = r_diag.json()
    assert "tca" in body
    assert "agent_attribution" in body
    assert "recommendations" in body

    r_opt = client.get("/api/options-flow")
    assert r_opt.status_code == 200
    assert "items" in r_opt.json()

    r_test = client.post("/api/notifications/test")
    assert r_test.status_code == 200
    assert "status" in r_test.json()
