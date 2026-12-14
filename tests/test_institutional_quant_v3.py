"""Comprehensive tests for all 5 Institutional Quant v3.0 upgrades:
1. Live Official SEC EDGAR Form 4 Insider Clusters & Form 8-K Material Events
2. Earnings & Federal Reserve FOMC Blackout Guard
3. Sector-Concentration & Empirical Pairwise Correlation Risk Caps
4. Cross-Sectional Relative Strength Leader/Laggard Ranking
5. Dynamic VIX Portfolio Volatility-Targeting ('Cash is a Position')
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone

import pytest

from backend.ai.omniscience_radar import OmniscienceRadar
from backend.data.event_calendar import EventCalendarGuard
from backend.data.sec_filings import SECFilingsScanner, parse_sec_atom_entries
from backend.execution.risk import RiskManager
from backend.models import BotConfig, Candle, MarketTick, Position
from backend.strategies.cross_sectional import (
    compute_cross_sectional_ranks,
    compute_return_correlation,
    get_sector_cluster,
)


SAMPLE_8K_ATOM = """<?xml version="1.0" encoding="ISO-8859-1" ?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Latest Filings</title>
  <entry>
    <title>8-K - Vertiv Holdings Co (0001674101) (Filer)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/1674101/8k.htm"/>
    <summary type="html">&lt;b&gt;Filed:&lt;/b&gt; 2026-12-14 Item 1.01 Material Definitive Agreement</summary>
    <updated>2026-12-14T14:30:00Z</updated>
  </entry>
  <entry>
    <title>8-K - Troubled Corp (0009999999) (Filer)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/9999999/8k.htm"/>
    <summary type="html">Item 4.02 Non-Reliance on Previously Issued Financial Statements</summary>
    <updated>2026-12-14T14:35:00Z</updated>
  </entry>
</feed>
"""

SAMPLE_FORM4_ATOM = """<?xml version="1.0" encoding="ISO-8859-1" ?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Latest Form 4</title>
  <entry>
    <title>4 - Celestica Inc (0001030894) (Issuer)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/1030894/f4_1.htm"/>
    <summary type="html">Statement of changes in beneficial ownership</summary>
    <updated>2026-12-14T14:00:00Z</updated>
  </entry>
  <entry>
    <title>4 - Celestica Inc (0001030894) (Issuer)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/1030894/f4_2.htm"/>
    <summary type="html">Statement of changes in beneficial ownership</summary>
    <updated>2026-12-14T14:10:00Z</updated>
  </entry>
  <entry>
    <title>4 - John Doe (0001030894) (Reporting)</title>
    <link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/1030894/f4_r.htm"/>
    <summary type="html">Reporting person duplicate</summary>
    <updated>2026-12-14T14:10:00Z</updated>
  </entry>
</feed>
"""


def test_sec_filings_scanner_parses_form4_cluster_and_8k_items() -> None:
    entries_8k = parse_sec_atom_entries(SAMPLE_8K_ATOM, "8-K")
    entries_4 = parse_sec_atom_entries(SAMPLE_FORM4_ATOM, "4")
    assert len(entries_8k) == 2
    assert "1.01" in entries_8k[0]["items"]
    assert "4.02" in entries_8k[1]["items"]
    assert sum(1 for e in entries_4 if e["is_issuer_entry"]) == 2

    scanner = SECFilingsScanner()

    async def fake_fetch(url: str, form_type: str):
        return entries_8k if form_type == "8-K" else entries_4

    scanner._fetch_feed = fake_fetch  # type: ignore[method-assign]
    cik_map = {
        "0001674101": {"symbol": "VRT", "company_name": "Vertiv Holdings Co", "cik": "0001674101"},
        "0009999999": {"symbol": "TRBL", "company_name": "Troubled Corp", "cik": "0009999999"},
        "0001030894": {"symbol": "CLS", "company_name": "Celestica Inc", "cik": "0001030894"},
    }
    events = asyncio.run(scanner.scan_filings(cik_map, min_interval_s=0.0))
    by_sym = {e["symbol"]: e for e in events}

    assert by_sym["CLS"]["signal_kind"] == "SEC_FORM4_CLUSTER"
    assert by_sym["CLS"]["cluster_count"] == 2
    assert by_sym["CLS"]["direction"] == "LONG"
    assert by_sym["VRT"]["signal_kind"] == "SEC_8K_EVENT"
    assert by_sym["VRT"]["direction"] == "LONG"
    assert by_sym["TRBL"]["signal_kind"] == "SEC_8K_EVENT"
    assert by_sym["TRBL"]["direction"] == "SHORT"

    # Also verify OmniscienceRadar ingests primary SEC Form 4 cluster cleanly
    radar = OmniscienceRadar()
    radar.ticker_to_company = {v["symbol"]: v for v in cik_map.values()}
    radar.cik_to_company = cik_map
    radar._sec_loaded_at = time.time()

    async def fake_quant(symbol: str):
        return {
            "price": 75.0,
            "change_1d_pct": 2.1,
            "change_5d_pct": 4.2,
            "change_1m_pct": 8.0,
            "volume_surge": 1.6,
            "dollar_volume_usd": 90_000_000.0,
            "is_liquid": True,
            "market_state": "REGULAR",
        }

    radar._fetch_yahoo_quick_quant = fake_quant  # type: ignore[method-assign]
    snap = asyncio.run(radar.scan(news_items=[], sec_filings=events, max_discoveries=10))
    disc_by_sym = {d["symbol"]: d for d in snap["discoveries"]}
    assert "CLS" in disc_by_sym
    assert disc_by_sym["CLS"]["discovery_type"] == "SEC_FORM4_CLUSTER"
    assert disc_by_sym["CLS"]["trigger_articles"][0]["source"] == "SEC EDGAR Form 4"
    assert disc_by_sym["TRBL"]["direction"] == "SHORT"


def test_event_calendar_blocks_imminent_earnings_and_fomc_window() -> None:
    guard = EventCalendarGuard()
    now = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc).timestamp()

    # Earnings 10 hours away -> blocked
    guard.set_earnings_timestamp("NVDA", now + 10 * 3600.0, now=now)
    blocked, reason = guard.check_entry_blackout("NVDA", "equity", now=now, earnings_blackout_hours=24.0)
    assert blocked is True
    assert "Earnings blackout" in reason

    # Earnings 72 hours away -> allowed
    guard.set_earnings_timestamp("AAPL", now + 72 * 3600.0, now=now)
    blocked2, _ = guard.check_entry_blackout("AAPL", "equity", now=now, earnings_blackout_hours=24.0)
    assert blocked2 is False

    # FOMC decision day (2026-12-16 18:00 UTC -> inside 19:00 UTC +/- window) -> blocked
    fomc_ts = datetime(2026, 12, 16, 18, 0, tzinfo=timezone.utc).timestamp()
    blocked_fomc, fomc_reason = guard.check_entry_blackout("MSFT", "equity", now=fomc_ts, fomc_blackout_enabled=True)
    assert blocked_fomc is True
    assert "FOMC" in fomc_reason


def test_sector_concentration_and_pairwise_correlation_risk_caps() -> None:
    rm = RiskManager()
    cfg = BotConfig(initial_capital=5000.0, max_sector_exposure_pct=30.0, max_pair_correlation=0.80)

    assert get_sector_cluster("NVDA") == "Semiconductors"
    assert get_sector_cluster("AMD") == "Semiconductors"
    assert get_sector_cluster("ASML") == "Semiconductors"
    assert get_sector_cluster("MU") == "Semiconductors"

    # Existing €1,100 NVDA position (22% of €5,000 NAV)
    nvda_pos = Position(
        symbol="NVDA",
        side="LONG",
        quantity=8.0,
        entry_price=137.5,
        current_price=137.5,
        stop_loss=130.0,
        take_profit=155.0,
        trailing_stop=130.0,
        notional_value=1100.0,
        opened_at=time.time(),
    )
    rs = rm.evaluate_risk_state(
        nav=5000.0,
        day_start_nav=5000.0,
        peak_nav=5000.0,
        positions={"NVDA": nvda_pos},
        kill_switch_active=False,
        config=cfg,
        vix=17.0,
    )

    # Trying to add €600 of AMD pushes Semiconductors to 34% (> 30% cap) -> BLOCKED
    ok_sec, reason_sec = rm.can_open_position(
        symbol="AMD",
        notional=600.0,
        risk_state=rs,
        positions={"NVDA": nvda_pos},
        config=cfg,
        nav=5000.0,
        sector_cluster="Semiconductors",
        current_sector_exposure=1100.0,
    )
    assert ok_sec is False
    assert "Sector cap exceeded" in reason_sec

    # Empirical return correlation test on strongly co-moving candles
    base_ts = 1_700_000_000
    c_a = [Candle(timestamp=base_ts + i * 3600, open=100 + i, high=101 + i, low=99 + i, close=100 + (i * 1.5 if i % 2 == 0 else i * 0.5), volume=1000) for i in range(25)]
    c_b = [Candle(timestamp=base_ts + i * 3600, open=50 + i, high=51 + i, low=49 + i, close=50 + (i * 0.75 if i % 2 == 0 else i * 0.25), volume=1000) for i in range(25)]
    corr = compute_return_correlation(c_a, c_b)
    assert corr > 0.90

    ok_corr, reason_corr = rm.can_open_position(
        symbol="MSFT",
        notional=500.0,
        risk_state=rs,
        positions={"NVDA": nvda_pos},
        config=cfg,
        nav=5000.0,
        sector_cluster="Mega-Cap Tech",
        current_sector_exposure=0.0,
        max_same_side_correlation=corr,
        correlated_with_symbol="NVDA",
    )
    assert ok_corr is False
    assert "Correlation cap" in reason_corr


def test_cross_sectional_relative_strength_identifies_leaders_and_laggards() -> None:
    now = time.time()

    def _mk_tick(sym: str, chg: float) -> MarketTick:
        return MarketTick(
            symbol=sym,
            name=sym,
            asset_class="equity",
            venue="Yahoo Finance",
            price=100.0,
            bid=99.98,
            ask=100.02,
            spread_bps=4.0,
            change_24h_pct=chg,
            volume_24h=10_000_000.0,
            high_24h=102.0,
            low_24h=98.0,
            timestamp=now,
        )

    ticks = {
        "SPY": _mk_tick("SPY", 0.3),
        "NVDA": _mk_tick("NVDA", 4.8),
        "MU": _mk_tick("MU", 3.5),
        "MSFT": _mk_tick("MSFT", 0.4),
        "AAPL": _mk_tick("AAPL", -0.1),
        "INTC": _mk_tick("INTC", -3.9),
    }
    ranks = compute_cross_sectional_ranks(ticks)
    assert ranks["NVDA"]["tier"] == "LEADER"
    assert ranks["NVDA"]["rs_score"] > 0.5
    assert ranks["INTC"]["tier"] == "LAGGARD"
    assert ranks["INTC"]["rs_score"] < -0.5
    assert ranks["NVDA"]["rs_percentile"] > ranks["INTC"]["rs_percentile"]


def test_vix_volatility_targeting_scales_down_position_sizes_in_high_vix() -> None:
    rm = RiskManager()
    cfg = BotConfig(initial_capital=5000.0, currency="EUR", vix_vol_targeting_enabled=True)

    m_calm, p_calm = rm.compute_vix_vol_multiplier(15.0)
    m_caut, p_caut = rm.compute_vix_vol_multiplier(23.3)
    m_def, p_def = rm.compute_vix_vol_multiplier(28.5)
    m_crisis, p_crisis = rm.compute_vix_vol_multiplier(35.0)

    assert m_calm == 1.0 and p_calm == "Normal"
    assert 0.70 < m_caut < 0.90 and p_caut == "Cautious"
    assert 0.45 < m_def < 0.70 and p_def == "Defensive"
    assert m_crisis == 0.30 and p_crisis == "Crisis Cash-First"

    qty_calm = rm.compute_position_size(5000.0, 5000.0, 100.0, 95.0, 0.8, 0.0, cfg, fx_rate=1.08, vix=15.0)
    qty_crisis = rm.compute_position_size(5000.0, 5000.0, 100.0, 95.0, 0.8, 0.0, cfg, fx_rate=1.08, vix=35.0)
    assert qty_calm > 0.0
    assert qty_crisis == pytest.approx(qty_calm * 0.30, rel=1e-2)
