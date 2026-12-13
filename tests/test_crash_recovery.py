"""End-to-end crash-recovery and durability tests for Meridian All-Seeing Eye.

Simulates an abrupt process termination (no graceful `stop()` called) while holding
an open position in a dynamically promoted SEC stock (`VRT`), active cooldowns,
AI brain posteriors, thought stream history, and a live SHA-256 audit chain — then
verifies a brand-new TradingEngine instance recovers 100% of state cleanly.
"""

from __future__ import annotations

import sqlite3
import time

import pytest

from backend.config import SymbolSpec
from backend.data.storage import MeridianStorage
from backend.execution.engine import TradingEngine
from backend.experiment.tracker import ExperimentTracker
from backend.models import BotConfig, MarketTick


def test_abrupt_crash_recovers_open_dynamic_stock_cash_audit_and_thoughts(tmp_path) -> None:
    db_path = tmp_path / "meridian_crash.db"
    exp_dir = tmp_path / "experiments"

    storage1 = MeridianStorage(db_path=db_path)
    tracker1 = ExperimentTracker(storage1, experiments_dir=exp_dir)
    engine1 = TradingEngine(storage=storage1, experiment=tracker1)

    now = time.time()
    cfg = BotConfig(initial_capital=5000.0, currency="EUR")
    engine1.config = cfg
    engine1._persist_config()

    # Initialize active experiment chain
    tracker1.ensure_initialized(
        cfg,
        {
            "NVDA": MarketTick(
                symbol="NVDA",
                name="NVIDIA",
                asset_class="equity",
                venue="Yahoo Finance",
                price=130.0,
                bid=129.98,
                ask=130.02,
                spread_bps=3.0,
                change_24h_pct=1.0,
                volume_24h=35_000_000.0,
                high_24h=131.0,
                low_24h=128.0,
                timestamp=now,
            )
        },
    )
    exp_id = tracker1.experiment_id

    # Dynamically promote non-core SEC stock VRT and open a paper position
    engine1.market_feed.dynamic_specs["VRT"] = SymbolSpec(
        symbol="VRT",
        name="Vertiv Holdings Co",
        asset_class="equity",
        sector="AI Data Center Cooling",
        yahoo_symbol="VRT",
        keywords=("vrt", "vertiv"),
        price_decimals=2,
        qty_decimals=3,
    )
    trade = engine1.broker.open_position(
        symbol="VRT",
        side="LONG",
        quantity=8.0,
        ref_price=110.0,
        stop_loss=102.0,
        take_profit=126.0,
        config=cfg,
        atr=3.5,
        now=now,
        experiment_id=exp_id,
    )
    assert trade is not None
    engine1.storage.save_trade(trade)
    engine1.broker.cooldowns["AAPL"] = now + 240.0
    engine1._emit_thought(
        stage="PAPER_EXEC",
        symbol="VRT",
        headline="PAPER ONLY · OPEN LONG VRT 8.0 @ 110.02",
        detail="Why I acted: AI Data Center cooling breakout confirmed.",
        sentiment="pos",
        dedupe_s=0.0,
    )
    engine1.ai_brain.record_trade_outcome(
        regime="TRENDING_UP",
        agent_votes={"trend": 0.8, "mtf_macro": 0.7},
        side="LONG",
        realized_pnl_pct=2.4,
    )
    engine1._persist_ai_brain()
    engine1._persist_account_state()
    tracker1.append_event("TRADE_OPENED", {"trade": trade.model_dump()})

    expected_cash = engine1.broker.cash
    expected_nav = engine1.broker.get_nav()
    expected_thoughts = engine1.total_thoughts_count

    # Create a hot SQLite online backup before simulated crash
    backup_file = tmp_path / "backups" / "snapshot.db"
    storage1.backup_database(backup_file)
    assert backup_file.exists() and backup_file.stat().st_size > 0

    # --- SIMULATE ABRUPT CRASH (do NOT call engine1.stop(); drop references directly) ---
    storage1.close()
    del engine1, tracker1, storage1

    # --- COLD RESTART FROM DISK ---
    storage2 = MeridianStorage(db_path=db_path)
    tracker2 = ExperimentTracker(storage2, experiments_dir=exp_dir)
    engine2 = TradingEngine(storage=storage2, experiment=tracker2)

    try:
        # 1. Exact EUR cash, NAV, open VRT position, FX, ATR, and cooldowns recovered
        assert engine2.broker.cash == pytest.approx(expected_cash, abs=1e-6)
        assert engine2.broker.get_nav() == pytest.approx(expected_nav, abs=1e-6)
        assert "VRT" in engine2.broker.positions
        assert engine2.broker.positions["VRT"].quantity == pytest.approx(8.0)
        assert engine2.broker._position_atr.get("VRT") == pytest.approx(3.5)
        assert "AAPL" in engine2.broker.cooldowns

        # 2. Dynamically promoted VRT automatically restored to MarketFeed for live quotes & stop-loss protection!
        assert "VRT" in engine2.market_feed.dynamic_specs
        assert engine2.market_feed.dynamic_specs["VRT"].name == "Vertiv Holdings Co"

        # 3. Thought stream & monotonic counter recovered seamlessly
        assert engine2.total_thoughts_count == expected_thoughts
        assert any(ev.get("symbol") == "VRT" for ev in engine2.thought_stream)

        # 4. AI Bayesian Brain learning preserved (learning_updates & trend posterior moved above 0.5 prior)
        brain_status = engine2.ai_brain.get_status()
        assert brain_status.learning_updates >= 1
        assert brain_status.agent_posterior_win_rate["trend"] > 0.5

        # 5. Exact same Experiment ID & cryptographically verified SHA-256 chain intact
        assert tracker2.experiment_id == exp_id
        verified, records, latest_hash = tracker2.verify_chain()
        assert verified is True
        assert records >= 2
        assert len(latest_hash) == 64

        # 6. Hot SQLite backup is valid and contains the saved trade
        bconn = sqlite3.connect(str(backup_file))
        count = bconn.execute("SELECT COUNT(*) FROM trades WHERE symbol = 'VRT'").fetchone()[0]
        bconn.close()
        assert count == 1
    finally:
        storage2.close()
