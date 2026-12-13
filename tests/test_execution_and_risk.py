"""Comprehensive unit tests for RiskManager and PaperBroker accounting,
L2 orderbook fill simulation, stop/target/trailing/signal exits,
drawdown circuit breaker, and kill-switch flattening.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.execution.broker import PaperBroker
from backend.execution.risk import RiskManager
from backend.models import (
    AgentVote,
    BotConfig,
    CompositeSignal,
    MarketTick,
    OrderBook,
    OrderBookLevel,
    Position,
)


def _make_tick(symbol: str, price: float, spread_bps: float = 2.0) -> MarketTick:
    half_spread = price * (spread_bps / 20000.0)
    return MarketTick(
        symbol=symbol,
        name=symbol,
        asset_class="crypto",
        venue="coinbase",
        price=price,
        bid=price - half_spread,
        ask=price + half_spread,
        spread_bps=spread_bps,
        change_24h_pct=1.2,
        volume_24h=1_000_000.0,
        high_24h=price * 1.03,
        low_24h=price * 0.97,
        timestamp=1_700_000_000.0,
    )


def _make_signal(
    symbol: str,
    price: float,
    score: float = 30.0,
    atr: float = 2.0,
    action: str = "BUY",
) -> CompositeSignal:
    return CompositeSignal(
        symbol=symbol,
        timestamp=1_700_000_000.0,
        regime="TRENDING_UP",
        composite_score=score,
        confidence=0.8,
        action=action,  # type: ignore[arg-type]
        target_entry=price,
        stop_loss=price - 1.8 * atr,
        take_profit=price + 3.0 * atr,
        atr=atr,
        rsi_14=55.0,
        ema_9=price,
        ema_21=price * 0.99,
        ema_55=price * 0.98,
        vwap=price,
        adx_14=28.0,
        bb_upper=price * 1.02,
        bb_lower=price * 0.98,
        agents=[
            AgentVote(
                agent_name="trend",
                display_name="Trend & Momentum",
                score=0.7,
                confidence=0.85,
                weight=0.3,
                weighted_contribution=21.0,
                rationale="Bullish EMA alignment",
            ),
            AgentVote(
                agent_name="microstructure",
                display_name="Orderbook Microstructure",
                score=0.4,
                confidence=0.75,
                weight=0.2,
                weighted_contribution=9.0,
                rationale="Bid-heavy depth",
            ),
        ],
        rationale="Composite bullish setup",
    )


# ----------------------------------------------------------------------
# RiskManager Tests
# ----------------------------------------------------------------------


class TestRiskManager:
    def test_atr_kelly_position_sizing_and_caps(self) -> None:
        rm = RiskManager()
        cfg = BotConfig(
            risk_per_trade_pct=1.0,
            max_position_pct=18.0,
            max_gross_exposure_pct=85.0,
        )
        # Wide stop: entry=100, stop=90 -> stop_distance=10
        # risk_budget = 100000 * 0.01 * (0.65 + 0.55 * 1.0) = 1200
        # raw_qty = 1200 / 10 = 120 (notional = $12,000 <= $18,000 max_pos)
        qty = rm.compute_position_size(
            nav=100_000.0,
            cash=100_000.0,
            entry_price=100.0,
            stop_loss=90.0,
            signal_confidence=1.0,
            current_gross_exposure=0.0,
            config=cfg,
        )
        assert qty == pytest.approx(120.0, rel=1e-6)

        # Lower confidence scales down via fractional Kelly
        qty_low_conf = rm.compute_position_size(
            nav=100_000.0,
            cash=100_000.0,
            entry_price=100.0,
            stop_loss=90.0,
            signal_confidence=0.0,
            current_gross_exposure=0.0,
            config=cfg,
        )
        assert qty_low_conf == pytest.approx(65.0, rel=1e-6)

        # Very tight stop gets clamped by min stop distance (0.35%) and max_position_pct (18%)
        qty_tight = rm.compute_position_size(
            nav=100_000.0,
            cash=100_000.0,
            entry_price=100.0,
            stop_loss=99.99,
            signal_confidence=1.0,
            current_gross_exposure=0.0,
            config=cfg,
        )
        assert qty_tight * 100.0 == pytest.approx(18_000.0, rel=1e-6)

        # Gross exposure headroom cap: max gross = 85k, current = 80k -> headroom = 5k
        qty_headroom = rm.compute_position_size(
            nav=100_000.0,
            cash=50_000.0,
            entry_price=100.0,
            stop_loss=90.0,
            signal_confidence=1.0,
            current_gross_exposure=80_000.0,
            config=cfg,
        )
        assert qty_headroom * 100.0 == pytest.approx(5_000.0, rel=1e-6)

        # Cash collateral buffer cap (92% of cash)
        qty_cash = rm.compute_position_size(
            nav=100_000.0,
            cash=2_000.0,
            entry_price=100.0,
            stop_loss=90.0,
            signal_confidence=1.0,
            current_gross_exposure=0.0,
            config=cfg,
        )
        assert qty_cash * 100.0 == pytest.approx(1_840.0, rel=1e-6)

        # Below $100 minimum returns 0.0
        qty_tiny = rm.compute_position_size(
            nav=100_000.0,
            cash=105.0,  # 92% = 96.6 < 100
            entry_price=100.0,
            stop_loss=90.0,
            signal_confidence=1.0,
            current_gross_exposure=0.0,
            config=cfg,
        )
        assert qty_tiny == 0.0

    def test_drawdown_circuit_breaker_and_status_transitions(self) -> None:
        rm = RiskManager()
        cfg = BotConfig(daily_drawdown_limit_pct=3.5, max_gross_exposure_pct=85.0)

        # NOMINAL state
        st_nominal = rm.evaluate_risk_state(
            nav=100_500.0,
            day_start_nav=100_000.0,
            peak_nav=100_500.0,
            positions={},
            kill_switch_active=False,
            config=cfg,
        )
        assert st_nominal.status == "NOMINAL"
        assert not st_nominal.circuit_breaker_tripped

        # CAUTION state (>= 50% of daily limit: -2.0% vs -3.5% limit)
        st_caution = rm.evaluate_risk_state(
            nav=98_000.0,
            day_start_nav=100_000.0,
            peak_nav=100_500.0,
            positions={},
            kill_switch_active=False,
            config=cfg,
        )
        assert st_caution.status == "CAUTION"
        assert not st_caution.circuit_breaker_tripped

        # HALTED state (circuit breaker tripped at -3.5%)
        st_halted = rm.evaluate_risk_state(
            nav=96_500.0,
            day_start_nav=100_000.0,
            peak_nav=100_500.0,
            positions={},
            kill_switch_active=False,
            config=cfg,
        )
        assert st_halted.circuit_breaker_tripped is True
        assert st_halted.status == "HALTED"
        assert st_halted.daily_pnl == pytest.approx(-3500.0)
        assert st_halted.daily_pnl_pct == pytest.approx(-3.5)

        # Gate rejects new position when circuit breaker tripped
        ok, reason = rm.can_open_position("BTC-USD", 5000.0, st_halted, {}, cfg, nav=96_500.0)
        assert ok is False
        assert "circuit breaker" in reason.lower()

    def test_can_open_position_validations(self) -> None:
        rm = RiskManager()
        cfg = BotConfig(max_gross_exposure_pct=85.0)
        pos = Position(
            symbol="ETH-USD",
            side="LONG",
            quantity=10.0,
            entry_price=3000.0,
            current_price=3000.0,
            stop_loss=2900.0,
            take_profit=3200.0,
            trailing_stop=2900.0,
            notional_value=30_000.0,
            opened_at=1_700_000_000.0,
        )
        positions = {"ETH-USD": pos}
        rs = rm.evaluate_risk_state(100_000.0, 100_000.0, 100_000.0, positions, False, cfg)

        # Duplicate symbol rejected
        ok, msg = rm.can_open_position("ETH-USD", 5000.0, rs, positions, cfg, nav=100_000.0)
        assert not ok and "already open" in msg.lower()

        # Notional < $100 rejected
        ok, msg = rm.can_open_position("BTC-USD", 50.0, rs, positions, cfg, nav=100_000.0)
        assert not ok and "minimum" in msg.lower()

        # Exceeding gross exposure cap (30k + 60k = 90k > 85k) rejected
        ok, msg = rm.can_open_position("BTC-USD", 60_000.0, rs, positions, cfg, nav=100_000.0)
        assert not ok and "exposure" in msg.lower()

        # Valid order approved
        ok, msg = rm.can_open_position("BTC-USD", 15_000.0, rs, positions, cfg, nav=100_000.0)
        assert ok and msg == "Approved"

        # Kill switch blocks everything
        rs_kill = rm.evaluate_risk_state(100_000.0, 100_000.0, 100_000.0, positions, True, cfg)
        assert rs_kill.status == "HALTED"
        ok, msg = rm.can_open_position("BTC-USD", 5_000.0, rs_kill, positions, cfg, nav=100_000.0)
        assert not ok and "kill switch" in msg.lower()


# ----------------------------------------------------------------------
# PaperBroker Tests
# ----------------------------------------------------------------------


class TestPaperBroker:
    def test_l2_orderbook_slippage_walking(self) -> None:
        broker = PaperBroker(initial_capital=100_000.0)
        ob = OrderBook(
            symbol="BTC-USD",
            venue="coinbase",
            timestamp=1_700_000_000.0,
            bids=[
                OrderBookLevel(price=99.95, size=2.0),
                OrderBookLevel(price=99.90, size=3.0),
                OrderBookLevel(price=99.80, size=5.0),
            ],
            asks=[
                OrderBookLevel(price=100.05, size=2.0),
                OrderBookLevel(price=100.10, size=3.0),
                OrderBookLevel(price=100.20, size=5.0),
            ],
            best_bid=99.95,
            best_ask=100.05,
            mid_price=100.00,
            spread_bps=10.0,
        )

        # BUY 4.0 walks 2.0 @ 100.05 + 2.0 @ 100.10 => VWAP = 100.075, slip = 7.5 bps
        buy_fill, buy_slip = broker._simulate_fill("BUY", 4.0, 100.00, ob)
        assert buy_fill == pytest.approx(100.075, rel=1e-9)
        assert buy_slip == pytest.approx(7.5, rel=1e-6)

        # SELL 5.0 walks 2.0 @ 99.95 + 3.0 @ 99.90 => VWAP = (199.9 + 299.7)/5 = 99.92, slip = 8.0 bps
        sell_fill, sell_slip = broker._simulate_fill("SELL", 5.0, 100.00, ob)
        assert sell_fill == pytest.approx(99.92, rel=1e-9)
        assert sell_slip == pytest.approx(8.0, rel=1e-6)

        # Fallback parametric slippage when orderbook is absent
        # notional = 500 * 100 = 50,000 => slip = 2.0 + 0.5 * 1.0 = 2.5 bps
        fb_fill, fb_slip = broker._simulate_fill("BUY", 500.0, 100.0, None)
        assert fb_slip == pytest.approx(2.5, rel=1e-9)
        assert fb_fill == pytest.approx(100.0 * (1.0 + 2.5 / 10000.0), rel=1e-9)

    def test_exact_long_and_short_pnl_accounting_identity(self) -> None:
        """Verify ZERO accounting drift across simultaneous LONG & SHORT positions
        through open -> mark-to-market -> close (USD account mode)."""
        broker = PaperBroker(initial_capital=100_000.0, currency="USD")
        cfg = BotConfig(taker_fee_bps=6.0, currency="USD")

        # Open LONG 100 @ ~100
        t_open_long = broker.open_position(
            symbol="SOL-USD",
            side="LONG",
            quantity=100.0,
            ref_price=100.0,
            stop_loss=95.0,
            take_profit=115.0,
            config=cfg,
            now=1000.0,
        )
        assert t_open_long is not None

        # Open SHORT 50 @ ~200
        t_open_short = broker.open_position(
            symbol="ETH-USD",
            side="SHORT",
            quantity=50.0,
            ref_price=200.0,
            stop_loss=215.0,
            take_profit=180.0,
            config=cfg,
            now=1001.0,
        )
        assert t_open_short is not None

        # Mark both positions: SOL rises to 108 (+profit for LONG), ETH drops to 190 (+profit for SHORT)
        broker.update_marks_and_check_exits(
            ticks={"SOL-USD": _make_tick("SOL-USD", 108.0), "ETH-USD": _make_tick("ETH-USD", 190.0)},
            orderbooks={},
            signals={},
            config=cfg,
            now=1050.0,
        )

        # Verify fundamental identity while positions are open:
        # NAV == initial_capital + realized_pnl + unrealized_pnl - open_fees
        open_fees = sum(p.fees_paid for p in broker.positions.values())
        expected_nav_open = (
            broker.initial_capital
            + broker.get_realized_pnl()
            + broker.get_unrealized_pnl()
            - open_fees
        )
        assert broker.get_nav() == pytest.approx(expected_nav_open, abs=1e-6)

        # Close LONG @ 108
        t_close_long = broker.close_position(
            symbol="SOL-USD", ref_price=108.0, action="MANUAL", config=cfg, now=1100.0
        )
        assert t_close_long is not None
        expected_long_pnl = (
            (t_close_long.fill_price - t_open_long.fill_price) * 100.0
            - t_open_long.fee_usd
            - t_close_long.fee_usd
        )
        assert t_close_long.realized_pnl == pytest.approx(expected_long_pnl, abs=1e-4)

        # Close SHORT @ 205 (loss on short)
        t_close_short = broker.close_position(
            symbol="ETH-USD", ref_price=205.0, action="MANUAL", config=cfg, now=1110.0
        )
        assert t_close_short is not None
        expected_short_pnl = (
            (t_open_short.fill_price - t_close_short.fill_price) * 50.0
            - t_open_short.fee_usd
            - t_close_short.fee_usd
        )
        assert t_close_short.realized_pnl == pytest.approx(expected_short_pnl, abs=1e-4)
        assert t_close_short.realized_pnl < 0.0

        # With all positions flat: cash == NAV == initial_capital + total_realized_pnl!
        assert len(broker.positions) == 0
        assert broker.cash == pytest.approx(broker.get_nav(), abs=1e-6)
        assert broker.get_nav() == pytest.approx(
            broker.initial_capital + broker.get_realized_pnl(), abs=1e-4
        )

        metrics = broker.get_metrics()
        assert metrics.closed_trades == 2
        assert metrics.winning_trades == 1
        assert metrics.losing_trades == 1
        assert metrics.win_rate_pct == pytest.approx(50.0)
        assert metrics.total_pnl == pytest.approx(metrics.realized_pnl, abs=1e-3)

    def test_stop_loss_take_profit_trailing_stop_and_signal_exit(self) -> None:
        cfg = BotConfig(taker_fee_bps=6.0, entry_threshold=24.0, atr_stop_multiplier=1.8)

        # 1. STOP_LOSS on LONG
        b1 = PaperBroker(100_000.0)
        b1.open_position("BTC-USD", "LONG", 0.1, 50_000.0, 49_000.0, 53_000.0, cfg, atr=500.0, now=100.0)
        exits = b1.update_marks_and_check_exits(
            {"BTC-USD": _make_tick("BTC-USD", 48_900.0)}, {}, {}, cfg, now=110.0
        )
        assert len(exits) == 1 and exits[0].action == "STOP_LOSS"

        # 2. TAKE_PROFIT on SHORT
        b2 = PaperBroker(100_000.0)
        b2.open_position("ETH-USD", "SHORT", 2.0, 3_000.0, 3_150.0, 2_800.0, cfg, atr=50.0, now=100.0)
        exits = b2.update_marks_and_check_exits(
            {"ETH-USD": _make_tick("ETH-USD", 2_790.0)}, {}, {}, cfg, now=110.0
        )
        assert len(exits) == 1 and exits[0].action == "TAKE_PROFIT"
        assert exits[0].realized_pnl > 0.0

        # 3. TRAILING_STOP ratcheting on LONG
        b3 = PaperBroker(100_000.0)
        b3.open_position("SOL-USD", "LONG", 10.0, 100.0, 96.4, 120.0, cfg, atr=2.0, now=100.0)
        initial_trail = b3.positions["SOL-USD"].trailing_stop
        assert initial_trail == pytest.approx(96.4)

        # Price rallies to 108.0 (> entry + 0.6*ATR) -> trailing stop ratchets above entry!
        exits = b3.update_marks_and_check_exits(
            {"SOL-USD": _make_tick("SOL-USD", 108.0)}, {}, {}, cfg, now=120.0
        )
        assert len(exits) == 0
        ratcheted_trail = b3.positions["SOL-USD"].trailing_stop
        assert ratcheted_trail > 104.0  # Profit locked in well above 100 entry

        # Price pulls back to ratcheted trailing stop (still well above original SL 96.4)
        exits = b3.update_marks_and_check_exits(
            {"SOL-USD": _make_tick("SOL-USD", ratcheted_trail - 0.1)}, {}, {}, cfg, now=130.0
        )
        assert len(exits) == 1 and exits[0].action == "TRAILING_STOP"
        assert exits[0].realized_pnl > 0.0

        # 4. SIGNAL_EXIT on opposite strong signal (> 1.15 * 24 = 27.6)
        b4 = PaperBroker(100_000.0)
        b4.open_position("LINK-USD", "LONG", 100.0, 20.0, 18.0, 25.0, cfg, atr=0.5, now=100.0)
        opp_sig = _make_signal("LINK-USD", 20.2, score=-32.0, atr=0.5, action="STRONG_SELL")
        exits = b4.update_marks_and_check_exits(
            {"LINK-USD": _make_tick("LINK-USD", 20.2)}, {}, {"LINK-USD": opp_sig}, cfg, now=140.0
        )
        assert len(exits) == 1 and exits[0].action == "SIGNAL_EXIT"

    def test_kill_switch_flatten_all_and_agent_attribution(self) -> None:
        broker = PaperBroker(initial_capital=100_000.0)
        cfg = BotConfig(taker_fee_bps=6.0)

        broker.open_position(
            symbol="BTC-USD",
            side="LONG",
            quantity=0.2,
            ref_price=50_000.0,
            stop_loss=48_000.0,
            take_profit=55_000.0,
            config=cfg,
            agent_contributions={"trend": 18.0, "microstructure": 6.0},
            now=1000.0,
        )
        broker.open_position(
            symbol="SOL-USD",
            side="SHORT",
            quantity=50.0,
            ref_price=150.0,
            stop_loss=160.0,
            take_profit=130.0,
            config=cfg,
            agent_contributions={"news_sentiment": -20.0, "trend": -5.0},
            now=1001.0,
        )
        assert len(broker.positions) == 2

        ticks = {
            "BTC-USD": _make_tick("BTC-USD", 51_000.0),
            "SOL-USD": _make_tick("SOL-USD", 145.0),
        }
        closed = broker.flatten_all(ticks=ticks, orderbooks={}, action="KILL_SWITCH", config=cfg, now=1050.0)
        assert len(closed) == 2
        assert all(t.action == "KILL_SWITCH" for t in closed)
        assert len(broker.positions) == 0
        assert broker.cash == pytest.approx(broker.get_nav(), abs=1e-6)
        assert broker.get_nav() == pytest.approx(
            broker.initial_capital + broker.get_realized_pnl(), abs=1e-4
        )

        # Agent attribution tracks leading agents on closed trades
        sig = _make_signal("BTC-USD", 51_000.0)
        stats = broker.get_agent_stats({"BTC-USD": sig})
        assert stats["trend"]["trades_led"] == 1
        assert stats["trend"]["win_rate_pct"] == 100.0
        assert stats["news_sentiment"]["trades_led"] == 1
        assert stats["news_sentiment"]["win_rate_pct"] == 100.0
        assert math.isfinite(broker.get_metrics().sharpe_ratio)

    def test_eur_accounting_identity_with_fx_rate_and_entry_metadata(self) -> None:
        """Verify €5,000 EUR native accounting identity (< 1e-4 drift) even across live FX changes."""
        rm = RiskManager()
        cfg = BotConfig(
            currency="EUR",
            initial_capital=5000.0,
            risk_per_trade_pct=1.0,
            max_position_pct=24.0,
            max_gross_exposure_pct=80.0,
            taker_fee_bps=6.0,
            partial_tp_enabled=False,
        )
        broker = PaperBroker(initial_capital=5000.0, currency="EUR", eur_usd_rate=1.08)
        assert broker.currency == "EUR"
        assert broker.eur_usd_rate == pytest.approx(1.08)
        assert broker._usd_to_acct(108.0) == pytest.approx(100.0, rel=1e-9)

        # Size a USD-quoted BTC trade from a €5,000 EUR account using fx_rate=1.08
        # max_pos_notional_usd = 5000 * 0.24 * 1.08 = $1,296 -> qty = 1296 / 90000 = 0.0144 BTC
        qty_btc = rm.compute_position_size(
            nav=broker.get_nav(),
            cash=broker.cash,
            entry_price=90_000.0,
            stop_loss=88_200.0,
            signal_confidence=1.0,
            current_gross_exposure=0.0,
            config=cfg,
            fx_rate=1.08,
        )
        assert qty_btc == pytest.approx(0.0144, rel=1e-6)

        t_open_long = broker.open_position(
            symbol="BTC-USD",
            side="LONG",
            quantity=qty_btc,
            ref_price=90_000.0,
            stop_loss=88_200.0,
            take_profit=96_000.0,
            config=cfg,
            now=1000.0,
            entry_regime="TRENDING_UP",
            entry_agent_votes={"mtf_macro": 0.8, "trend": 0.65},
            experiment_id="EXP-TEST-001",
        )
        assert t_open_long is not None
        assert t_open_long.experiment_id == "EXP-TEST-001"
        assert t_open_long.fx_rate_used == pytest.approx(1.08)

        pos = broker.positions["BTC-USD"]
        # Prices remain native USD quote prices; balances are EUR
        assert pos.entry_price > 89_000.0
        assert pos.notional_value == pytest.approx((pos.current_price * pos.quantity) / 1.08, abs=1e-4)
        assert pos.entry_regime == "TRENDING_UP"
        assert pos.entry_agent_votes == {"mtf_macro": 0.8, "trend": 0.65}

        # Open a second SHORT position after FX rate moves to 1.12
        broker.set_fx_rate(1.12)
        t_open_short = broker.open_position(
            symbol="ETH-USD",
            side="SHORT",
            quantity=0.4,
            ref_price=3_000.0,
            stop_loss=3_150.0,
            take_profit=2_700.0,
            config=cfg,
            now=1010.0,
            entry_regime="TRENDING_DOWN",
            entry_agent_votes={"trend": -0.75},
            experiment_id="EXP-TEST-001",
        )
        assert t_open_short is not None

        # Mark both positions after another FX move to 1.05
        broker.set_fx_rate(1.05)
        broker.update_marks_and_check_exits(
            ticks={
                "BTC-USD": _make_tick("BTC-USD", 93_000.0),
                "ETH-USD": _make_tick("ETH-USD", 2_900.0),
            },
            orderbooks={},
            signals={},
            config=cfg,
            now=1060.0,
        )

        # Verify exact drift-free EUR NAV identity while open across differing entry FX rates
        open_fees = sum(p.fees_paid for p in broker.positions.values())
        expected_nav_open = (
            broker.initial_capital
            + broker.get_realized_pnl()
            + broker.get_unrealized_pnl()
            - open_fees
        )
        assert broker.get_nav() == pytest.approx(expected_nav_open, abs=1e-4)

        # Close both positions and verify exact EUR roundtrip settlement
        t_close_long = broker.close_position("BTC-USD", 93_000.0, action="MANUAL", config=cfg, now=1100.0)
        t_close_short = broker.close_position("ETH-USD", 2_900.0, action="MANUAL", config=cfg, now=1110.0)
        assert t_close_long is not None and t_close_long.realized_pnl > 0.0
        assert t_close_short is not None and t_close_short.realized_pnl > 0.0

        assert len(broker.positions) == 0
        assert broker.cash == pytest.approx(broker.get_nav(), abs=1e-6)
        assert broker.get_nav() == pytest.approx(
            broker.initial_capital + broker.get_realized_pnl(), abs=1e-4
        )
        metrics = broker.get_metrics()
        assert metrics.currency == "EUR"
        assert metrics.eur_usd_rate == pytest.approx(1.05)

    def test_asymmetric_partial_tp_and_breakeven_stop_lock(self) -> None:
        """Verify 45% PARTIAL_TP scale-out, breakeven+fee stop lock, and exact NAV identity on LONG & SHORT."""
        cfg = BotConfig(
            currency="EUR",
            initial_capital=5000.0,
            taker_fee_bps=6.0,
            partial_tp_enabled=True,
        )

        # --- LONG PARTIAL_TP ---
        b_long = PaperBroker(initial_capital=5000.0, currency="EUR", eur_usd_rate=1.08)
        t_open = b_long.open_position(
            symbol="SOL-USD",
            side="LONG",
            quantity=10.0,
            ref_price=100.0,
            stop_loss=96.0,
            take_profit=110.0,
            config=cfg,
            atr=2.0,
            now=1000.0,
        )
        assert t_open is not None
        entry_px = b_long.positions["SOL-USD"].entry_price
        # trigger_dist = max(1.6 * 2.0, 10.0 * 0.48) = max(3.2, 4.8) = 4.8 -> mark 105.5 triggers PARTIAL_TP
        exits = b_long.update_marks_and_check_exits(
            ticks={"SOL-USD": _make_tick("SOL-USD", 105.5)},
            orderbooks={},
            signals={},
            config=cfg,
            now=1050.0,
        )
        assert len(exits) == 1
        ptp = exits[0]
        assert ptp.action == "PARTIAL_TP"
        assert ptp.quantity == pytest.approx(4.5, rel=1e-6)
        assert ptp.realized_pnl > 0.0

        pos = b_long.positions["SOL-USD"]
        assert pos.partial_tp_taken is True
        assert pos.quantity == pytest.approx(5.5, rel=1e-6)
        assert pos.stop_loss >= entry_px * 1.0015 - 1e-9
        assert pos.trailing_stop >= entry_px * 1.0015 - 1e-9

        # Verify exact NAV identity immediately after PARTIAL_TP
        open_fees = sum(p.fees_paid for p in b_long.positions.values())
        assert b_long.get_nav() == pytest.approx(
            b_long.initial_capital + b_long.get_realized_pnl() + b_long.get_unrealized_pnl() - open_fees,
            abs=1e-4,
        )

        # Pullback to breakeven stop closes remaining 55% cleanly with zero drift
        exits2 = b_long.update_marks_and_check_exits(
            ticks={"SOL-USD": _make_tick("SOL-USD", entry_px * 1.001)},
            orderbooks={},
            signals={},
            config=cfg,
            now=1100.0,
        )
        assert len(exits2) == 1
        assert exits2[0].action == "STOP_LOSS"
        assert exits2[0].quantity == pytest.approx(5.5, rel=1e-6)
        assert len(b_long.positions) == 0
        assert b_long.cash == pytest.approx(b_long.get_nav(), abs=1e-6)
        assert b_long.get_nav() == pytest.approx(
            b_long.initial_capital + b_long.get_realized_pnl(), abs=1e-4
        )

        # --- SHORT PARTIAL_TP ---
        b_short = PaperBroker(initial_capital=5000.0, currency="EUR", eur_usd_rate=1.08)
        b_short.open_position(
            symbol="AVAX-USD",
            side="SHORT",
            quantity=20.0,
            ref_price=50.0,
            stop_loss=53.0,
            take_profit=44.0,
            config=cfg,
            atr=1.0,
            now=2000.0,
        )
        short_entry = b_short.positions["AVAX-USD"].entry_price
        # trigger_dist = max(1.6 * 1.0, 6.0 * 0.48) = 2.88 -> mark 46.8 triggers PARTIAL_TP
        exits_s = b_short.update_marks_and_check_exits(
            ticks={"AVAX-USD": _make_tick("AVAX-USD", 46.8)},
            orderbooks={},
            signals={},
            config=cfg,
            now=2050.0,
        )
        assert len(exits_s) == 1 and exits_s[0].action == "PARTIAL_TP"
        assert exits_s[0].quantity == pytest.approx(9.0, rel=1e-6)
        pos_s = b_short.positions["AVAX-USD"]
        assert pos_s.partial_tp_taken is True
        assert pos_s.quantity == pytest.approx(11.0, rel=1e-6)
        assert pos_s.stop_loss <= short_entry * 0.9985 + 1e-9
        assert pos_s.trailing_stop <= short_entry * 0.9985 + 1e-9


# ----------------------------------------------------------------------
# v2.0 Experiment & AI REST Endpoints + .env Loader Tests
# ----------------------------------------------------------------------


class TestExperimentAndAIEndpoints:
    def test_dotenv_loader_respects_existing_env(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import os
        from run import load_dotenv

        env_file = tmp_path / ".env"
        env_file.write_text(
            "# Meridian test env\n"
            "MERIDIAN_TEST_A=alpha\n"
            "export MERIDIAN_TEST_B=\"beta_quoted\"\n"
            "MERIDIAN_TEST_EXISTING=from_file\n",
            encoding="utf-8",
        )
        monkeypatch.delenv("MERIDIAN_TEST_A", raising=False)
        monkeypatch.delenv("MERIDIAN_TEST_B", raising=False)
        monkeypatch.setenv("MERIDIAN_TEST_EXISTING", "already_set")

        loaded = load_dotenv(env_file)
        assert loaded["MERIDIAN_TEST_A"] == "alpha"
        assert loaded["MERIDIAN_TEST_B"] == "beta_quoted"
        assert "MERIDIAN_TEST_EXISTING" not in loaded
        assert os.environ["MERIDIAN_TEST_A"] == "alpha"
        assert os.environ["MERIDIAN_TEST_B"] == "beta_quoted"
        assert os.environ["MERIDIAN_TEST_EXISTING"] == "already_set"

    def test_experiment_and_ai_rest_endpoints(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from fastapi.testclient import TestClient

        import backend.api.server as server_mod
        from backend.data.storage import MeridianStorage
        from backend.execution.engine import TradingEngine
        from backend.experiment.tracker import ExperimentTracker

        storage = MeridianStorage(tmp_path / "test_meridian.db")
        tracker = ExperimentTracker(storage=storage, experiments_dir=tmp_path / "experiments")
        engine = TradingEngine(storage=storage, experiment=tracker)
        engine.market_feed.ticks["BTC-USD"] = _make_tick("BTC-USD", 90_000.0)
        engine.market_feed.ticks["ETH-USD"] = _make_tick("ETH-USD", 3_000.0)
        engine.experiment.ensure_initialized(engine.config, engine.market_feed.get_all_ticks())
        engine.broker.active_experiment_id = engine.experiment.experiment_id

        # Patch module engine and prevent lifespan from hitting live external feeds
        async def _noop_start() -> None:
            return None

        async def _noop_stop() -> None:
            return None

        monkeypatch.setattr(engine, "start", _noop_start)
        monkeypatch.setattr(engine, "stop", _noop_stop)
        monkeypatch.setattr(server_mod, "_engine", engine)

        with TestClient(server_mod.app) as client:
            # 1. GET /api/ai/status
            r_ai = client.get("/api/ai/status")
            assert r_ai.status_code == 200
            ai_data = r_ai.json()
            assert "mode" in ai_data
            assert "learned_multipliers" in ai_data
            assert "mtf_macro" in ai_data["learned_multipliers"]

            # 2. GET /api/experiment/status
            r_st = client.get("/api/experiment/status")
            assert r_st.status_code == 200
            st_data = r_st.json()
            assert st_data["currency"] == "EUR"
            assert st_data["initial_capital"] == pytest.approx(5000.0)
            assert st_data["audit_chain_verified"] is True
            assert st_data["audit_chain_length"] >= 1
            old_exp_id = st_data["experiment_id"]

            # 3. GET /api/experiment/verify
            r_ver = client.get("/api/experiment/verify")
            assert r_ver.status_code == 200
            ver_data = r_ver.json()
            assert ver_data["verified"] is True
            assert ver_data["records"] >= 1
            assert len(ver_data["latest_hash"]) == 64

            # 4. GET /api/experiment/audit-log
            r_log = client.get("/api/experiment/audit-log?limit=50")
            assert r_log.status_code == 200
            log_data = r_log.json()
            assert log_data["experiment_id"] == old_exp_id
            assert len(log_data["records"]) >= 1
            assert log_data["records"][0]["event_type"] == "EXPERIMENT_STARTED"

            # 5. GET /api/experiment/report?format=markdown & format=json
            r_md = client.get("/api/experiment/report?format=markdown")
            assert r_md.status_code == 200
            assert "text/markdown" in r_md.headers["content-type"]
            assert "attachment;" in r_md.headers["content-disposition"]
            assert old_exp_id in r_md.text

            r_js = client.get("/api/experiment/report?format=json")
            assert r_js.status_code == 200
            rep_json = r_js.json()
            assert rep_json["experiment"]["experiment_id"] == old_exp_id
            assert rep_json["audit_integrity"]["verified"] is True

            # 6. POST /api/experiment/start starts a fresh €5,000 SHA-256 chain
            r_new = client.post(
                "/api/experiment/start",
                json={"name": "Fresh 14-Day Trial", "initial_capital": 5000.0, "target_days": 14},
            )
            assert r_new.status_code == 200
            new_data = r_new.json()
            assert new_data["ok"] is True
            new_exp = new_data["experiment"]
            assert new_exp["experiment_id"] != old_exp_id
            assert new_exp["name"] == "Fresh 14-Day Trial"
            assert new_exp["initial_capital"] == pytest.approx(5000.0)
            assert new_exp["currency"] == "EUR"
            assert new_exp["audit_chain_verified"] is True

            # 7. GET /api/state includes macro, ai_brain, and experiment
            r_state = client.get("/api/state")
            assert r_state.status_code == 200
            snap = r_state.json()
            assert "macro" in snap
            assert "ai_brain" in snap
            assert "experiment" in snap
            assert snap["experiment"]["experiment_id"] == new_exp["experiment_id"]
            assert snap["metrics"]["currency"] == "EUR"

        storage.close()

    def test_engine_autonomous_ai_gate_learning_and_audit_chain(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio
        from backend.data.storage import MeridianStorage
        from backend.execution.engine import TradingEngine
        from backend.experiment.tracker import ExperimentTracker
        from backend.models import Candle

        storage = MeridianStorage(tmp_path / "engine_cycle.db")
        tracker = ExperimentTracker(storage=storage, experiments_dir=tmp_path / "experiments")
        engine = TradingEngine(storage=storage, experiment=tracker)
        engine.config.autonomous_enabled = True
        engine.config.entry_threshold = 25.0
        engine.config.partial_tp_enabled = True

        # Populate minimal 5m candles + live tick for BTC-USD
        btc_tick = _make_tick("BTC-USD", 90_000.0)
        engine.market_feed.ticks["BTC-USD"] = btc_tick
        engine.market_feed.candles[("BTC-USD", "5m")] = [
            Candle(
                timestamp=1_700_000_000 + i * 300,
                open=90_000.0,
                high=90_200.0,
                low=89_800.0,
                close=90_000.0,
                volume=10.0,
            )
            for i in range(30)
        ]
        engine.experiment.ensure_initialized(engine.config, engine.market_feed.get_all_ticks())
        engine.broker.active_experiment_id = engine.experiment.experiment_id

        # 1. Vetoed signal (VETO_LOW_EV) must NOT open a position
        veto_sig = _make_signal("BTC-USD", 90_000.0, score=45.0, atr=1000.0, action="STRONG_BUY")
        veto_sig.ai_verdict = "VETO_LOW_EV"
        veto_sig.ai_thesis = "VETO low EV"
        monkeypatch.setattr(engine.ensemble, "evaluate", lambda *a, **kw: veto_sig)
        asyncio.run(engine._evaluate_cycle(refresh_remote=False))
        assert "BTC-USD" not in engine.broker.positions

        # 2. Approved signal + active LLM veto must increment vetoed_llm and block entry
        approve_sig = _make_signal("BTC-USD", 90_000.0, score=45.0, atr=1000.0, action="STRONG_BUY")
        approve_sig.stop_loss = 88_000.0
        approve_sig.take_profit = 94_000.0
        approve_sig.ai_verdict = "APPROVE"
        approve_sig.expected_edge_bps = 45.0
        approve_sig.ai_thesis = "APPROVE STRONG_BUY"
        monkeypatch.setattr(engine.ensemble, "evaluate", lambda *a, **kw: approve_sig.model_copy(deep=True))

        monkeypatch.setattr(type(engine.llm_strategist), "is_active", property(lambda self: True))

        async def _llm_veto(*args, **kwargs):
            return (False, "[TestLLM] Vetoed due to macro headline")

        monkeypatch.setattr(engine.llm_strategist, "review_candidate", _llm_veto)
        asyncio.run(engine._evaluate_cycle(refresh_remote=False))
        assert "BTC-USD" not in engine.broker.positions
        assert engine.ai_brain.vetoed_llm == 1

        # 3. Disable LLM overlay -> autonomous entry executes in EUR and logs TRADE_OPENED
        monkeypatch.setattr(type(engine.llm_strategist), "is_active", property(lambda self: False))
        asyncio.run(engine._evaluate_cycle(refresh_remote=False))
        assert "BTC-USD" in engine.broker.positions
        assert engine.broker.positions["BTC-USD"].entry_regime == "TRENDING_UP"

        # 4. Rally price to trigger PARTIAL_TP -> AI Brain learns & persists + logs TRADE_CLOSED
        engine.market_feed.ticks["BTC-USD"] = _make_tick("BTC-USD", 92_500.0)
        asyncio.run(engine._evaluate_cycle(refresh_remote=False))
        assert engine.broker.positions["BTC-USD"].partial_tp_taken is True
        assert engine.ai_brain.learning_updates >= 1
        assert storage.load_kv("ai_brain_state") is not None

        # 5. Verify SHA-256 audit chain integrity and events
        verified, count, latest_hash = engine.experiment.verify_chain()
        assert verified is True
        assert count >= 3
        assert len(latest_hash) == 64
        event_types = {rec["event_type"] for rec in engine.experiment.get_audit_log(limit=50)}
        assert {"EXPERIMENT_STARTED", "TRADE_OPENED", "TRADE_CLOSED"}.issubset(event_types)

        storage.close()
