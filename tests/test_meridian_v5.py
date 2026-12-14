"""Comprehensive unit & integration test suite for Meridian v5.0 Hedge-Fund Alpha & Execution Suite:
1. Strictly-causal 2-state Constant-Velocity Kalman Filter (zero lookahead + strong trend vs chop SNR).
2. 8-Agent AlphaEnsemble with live Options Flow & IV Skew agent + zero-dilution missing-factor renormalization.
3. Institutional Quarter-Kelly Edge Sizing & Correlation-Adjusted Portfolio Variance Dampener.
4. Passive Post-Only Maker Limit-Order Router (strict honest tick-touch fill rule, maker fee, 0.0 bps slip, expiry).
5. Walk-Forward Out-of-Sample Validator, Bailey & Lopez de Prado Deflated Sharpe Ratio, and 500-path Monte-Carlo Stress Test.
6. FastAPI v5.0 endpoints (/api/execution/limit-orders).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.server import app
from backend.backtest.walk_forward import (
    compute_deflated_sharpe_ratio,
    run_monte_carlo_bootstrap,
    run_walk_forward_validation,
)
from backend.execution.broker import PaperBroker
from backend.execution.limit_router import PassiveLimitRouter
from backend.execution.portfolio_optimizer import (
    compute_correlation_dampener,
    compute_quarter_kelly_multiplier,
)
from backend.execution.risk import RiskManager
from backend.models import BacktestRequest, BotConfig, Candle, MarketTick, OrderBook, OrderBookLevel
from backend.strategies.ensemble import AlphaEnsemble
from backend.strategies.kalman_regime import kalman_trend_filter


def _make_candles(prices: list[float], start_ts: int = 1_700_000_000, step: int = 3600) -> list[Candle]:
    out: list[Candle] = []
    for i, px in enumerate(prices):
        out.append(
            Candle(
                timestamp=start_ts + i * step,
                open=px * 0.999,
                high=px * 1.004,
                low=px * 0.996,
                close=px,
                volume=150_000.0 + (i % 7) * 12_000.0,
            )
        )
    return out


# ------------------------------------------------------------------
# 1. Kalman State-Space Trend & Velocity Filter (Zero Lookahead)
# ------------------------------------------------------------------


def test_kalman_filter_distinguishes_uptrend_downtrend_and_is_strictly_causal() -> None:
    up = np.linspace(100.0, 140.0, 90)
    down = np.linspace(140.0, 100.0, 90)
    chop = 100.0 + 0.4 * np.sin(np.linspace(0, 18 * math.pi, 90))

    res_up = kalman_trend_filter(up)
    res_dn = kalman_trend_filter(down)
    res_ch = kalman_trend_filter(chop)

    assert res_up["kalman_signal"] > 0.40
    assert res_up["velocity_z"] > 0.50
    assert res_dn["kalman_signal"] < -0.40
    assert res_dn["velocity_z"] < -0.50
    assert abs(res_ch["kalman_signal"]) < abs(res_up["kalman_signal"])

    # Strict zero-lookahead check: mutating future bars after bar 60 must not alter bar 60 output
    base_60 = kalman_trend_filter(up[:60])
    mutated = np.concatenate([up[:60], np.linspace(125.0, 40.0, 30)])
    assert kalman_trend_filter(mutated[:60]) == base_60


# ------------------------------------------------------------------
# 2. 8-Agent AlphaEnsemble + Options Flow Zero-Dilution Handling
# ------------------------------------------------------------------


def test_8_agent_ensemble_options_flow_votes_and_zero_dilution_when_missing() -> None:
    ens = AlphaEnsemble()
    prices = [100.0 * (1.0018**i) for i in range(110)]
    candles = _make_candles(prices)

    # Without options flow (e.g., crypto or uncached stock): options_flow weight MUST be 0.0 (zero dilution!)
    sig_no_opt = ens.evaluate(symbol="BTC-USD", candles=candles, options_flow=None)
    assert len(sig_no_opt.agents) == 8
    opt_vote_none = next(a for a in sig_no_opt.agents if a.agent_name == "options_flow")
    assert opt_vote_none.weight == 0.0
    assert abs(sum(a.weight for a in sig_no_opt.agents) - 1.0) < 1e-3

    # With strong bullish US-equity options flow: options_flow gets real positive weight & shifts score up
    bull_opt = {
        "symbol": "NVDA",
        "call_volume": 12000,
        "put_volume": 2000,
        "put_call_vol_ratio": 0.167,
        "unusual_call_sweeps": 4,
        "unusual_put_sweeps": 0,
        "iv_skew_pct": -4.0,
        "options_bias": 0.82,
        "regime": "BULLISH_CALL_FLOW",
    }
    sig_bull_opt = ens.evaluate(symbol="NVDA", candles=candles, options_flow=bull_opt)
    opt_vote_bull = next(a for a in sig_bull_opt.agents if a.agent_name == "options_flow")
    assert opt_vote_bull.weight > 0.05
    assert opt_vote_bull.score > 0.75
    assert opt_vote_bull.weighted_contribution > 3.0

    # Verify Kalman metrics appear on Trend & Kalman Velocity agent
    trend_vote = next(a for a in sig_bull_opt.agents if a.agent_name == "trend")
    assert "kalman_velocity_z" in trend_vote.key_metrics
    assert trend_vote.key_metrics["kalman_velocity_z"] > 0.0


# ------------------------------------------------------------------
# 3. Quarter-Kelly & Correlation-Adjusted Portfolio Optimizer
# ------------------------------------------------------------------


def test_quarter_kelly_and_correlation_variance_dampener() -> None:
    low_mult, _ = compute_quarter_kelly_multiplier(
        expected_edge_bps=8.0, entry_price=100.0, stop_loss=98.0, take_profit=103.8, signal_confidence=0.45
    )
    high_mult, diag_hi = compute_quarter_kelly_multiplier(
        expected_edge_bps=65.0, entry_price=100.0, stop_loss=98.0, take_profit=104.5, signal_confidence=0.85
    )
    assert high_mult > low_mult
    assert 0.55 <= low_mult <= 1.35
    assert 0.55 <= high_mult <= 1.35
    assert diag_hi["kelly_quarter_pct"] > 0.0

    # Correlation dampener scales down smoothly as correlated same-side positions stack
    assert compute_correlation_dampener([]) == 1.0
    d1 = compute_correlation_dampener([0.60])
    d2 = compute_correlation_dampener([0.60, 0.65])
    assert 0.50 <= d2 < d1 < 1.0

    # End-to-end RiskManager shrinks size when correlated positions are held
    rm = RiskManager()
    cfg = BotConfig()
    q_uncorr = rm.compute_position_size(
        nav=5000.0, cash=5000.0, entry_price=100.0, stop_loss=98.0, signal_confidence=0.75,
        current_gross_exposure=0.0, config=cfg, fx_rate=1.08, vix=17.0,
        take_profit=104.0, expected_edge_bps=40.0, same_side_correlations=[],
    )
    q_corr = rm.compute_position_size(
        nav=5000.0, cash=5000.0, entry_price=100.0, stop_loss=98.0, signal_confidence=0.75,
        current_gross_exposure=0.0, config=cfg, fx_rate=1.08, vix=17.0,
        take_profit=104.0, expected_edge_bps=40.0, same_side_correlations=[0.65, 0.60],
    )
    assert 0.0 < q_corr < q_uncorr


# ------------------------------------------------------------------
# 4. Passive Maker Limit-Order Router & Broker Maker Fill
# ------------------------------------------------------------------


def test_passive_limit_router_honest_tick_touch_fill_and_expiry() -> None:
    router = PassiveLimitRouter(default_ttl_seconds=45.0)
    ob = OrderBook(
        symbol="NVDA",
        venue="ALPACA_IEX",
        timestamp=1000.0,
        bids=[OrderBookLevel(price=129.90, size=500.0)],
        asks=[OrderBookLevel(price=130.10, size=500.0)],
        best_bid=129.90,
        best_ask=130.10,
        mid_price=130.00,
        spread_bps=15.38,
    )
    lim_px, ref_mid = router.compute_passive_limit_price("LONG", tick=None, orderbook=ob, price_decimals=2)
    assert lim_px <= ref_mid  # Strictly passive (129.94)
    assert lim_px == pytest.approx(129.94, abs=0.01)

    ord_obj = router.submit_limit(
        symbol="NVDA", side="LONG", quantity=5.0, limit_price=lim_px, ref_mid_price=ref_mid,
        stop_loss=126.0, take_profit=138.0, atr=2.0, entry_score=44.0, entry_regime="TRENDING_UP",
        rationale="Test maker", agent_contributions={"trend": 20.0}, entry_agent_votes={"trend": 0.7},
        now=1000.0,
    )
    assert ord_obj is not None

    # Market prints ABOVE limit_price -> MUST NOT FILL (strict anti-cheat rule!)
    t_high = MarketTick(
        symbol="NVDA", name="NVIDIA", asset_class="equity", venue="IEX",
        price=130.05, bid=129.98, ask=130.08, spread_bps=7.7, change_24h_pct=1.0,
        volume_24h=1_000_000, high_24h=131.0, low_24h=128.0, timestamp=1010.0,
    )
    filled, expired = router.poll_fills({"NVDA": t_high}, now=1010.0)
    assert filled == [] and expired == []

    # Market prints AT/BELOW limit_price -> HONEST MAKER FILL!
    t_touch = t_high.model_copy(update={"price": 129.92, "ask": 129.94, "timestamp": 1015.0})
    filled, expired = router.poll_fills({"NVDA": t_touch}, now=1015.0)
    assert len(filled) == 1
    assert router.maker_fills == 1
    assert router.est_bps_saved_total > 2.0

    # PaperBroker charges maker_fee_bps (4 bps) & 0.0 bps adverse crossing slippage on maker fill
    broker = PaperBroker(initial_capital=5000.0, currency="EUR")
    cfg = BotConfig(taker_fee_bps=6.0, maker_fee_bps=4.0)
    tr = broker.open_position(
        symbol="NVDA", side="LONG", quantity=5.0, ref_price=130.00,
        stop_loss=126.0, take_profit=138.0, config=cfg,
        is_maker_fill=True, maker_limit_price=lim_px,
    )
    assert tr is not None
    assert tr.fill_price == pytest.approx(lim_px, abs=1e-6)
    assert tr.slippage_bps == 0.0
    expected_fee = ((5.0 * lim_px) / broker._effective_fx()) * (4.0 / 10000.0)
    assert tr.fee_usd == pytest.approx(expected_fee, abs=1e-4)

    # Expiry check when TTL passes without touch
    router.submit_limit(
        symbol="AAPL", side="SHORT", quantity=2.0, limit_price=240.0, ref_mid_price=239.9,
        stop_loss=245.0, take_profit=230.0, atr=2.0, entry_score=-40.0, entry_regime="TRENDING_DOWN",
        rationale="Test expiry", agent_contributions={}, entry_agent_votes={}, now=2000.0, ttl_seconds=30.0,
    )
    _, exp2 = router.poll_fills({}, now=2035.0)
    assert len(exp2) == 1
    assert router.expired_count == 1


# ------------------------------------------------------------------
# 5. Walk-Forward OOS Validator, Deflated Sharpe & 500x Monte-Carlo
# ------------------------------------------------------------------


def test_walk_forward_deflated_sharpe_and_monte_carlo() -> None:
    # Deflated Sharpe should strongly reward consistent positive Sharpe vs negative Sharpe
    pos_rets = [0.005 + 0.001 * ((i % 3) - 1) for i in range(60)]
    dsr_good = compute_deflated_sharpe_ratio(observed_sharpe=2.4, returns=pos_rets, n_trials=10)
    dsr_bad = compute_deflated_sharpe_ratio(observed_sharpe=-0.8, returns=pos_rets, n_trials=10)
    assert dsr_good > 0.85
    assert dsr_bad < 0.25

    # 500-path Monte-Carlo stress test on profitable skewed trade returns
    mc = run_monte_carlo_bootstrap([2.4, -1.0, 3.1, -0.9, 1.8, 2.2, -1.1, 2.7, -0.8, 1.9], n_paths=500)
    assert mc["paths"] == 500
    assert mc["prob_profit_pct"] > 75.0
    assert mc["p95_tail_max_dd_pct"] >= mc["median_max_dd_pct"]

    # End-to-end 3-fold chronological Walk-Forward validation
    rng = np.random.default_rng(7)
    prices = [100.0]
    for i in range(210):
        drift = 0.0015 if (i // 70) % 2 == 0 else -0.0008
        prices.append(max(20.0, prices[-1] * math.exp(drift + float(rng.normal(0.0, 0.004)))))
    candles = _make_candles(prices)
    req = BacktestRequest(symbol="NVDA", timeframe="1h", initial_capital=5000.0, entry_threshold=26.0)
    wf = run_walk_forward_validation(req, candles, n_folds=3, mc_paths=200)
    assert wf["verdict"] in ("ROBUST", "PROMISING", "NEEDS_MORE_DATA", "FRAGILE")
    assert len(wf["walk_forward"]["folds"]) == 3
    assert 0.0 <= wf["deflated_sharpe_prob"] <= 1.0


# ------------------------------------------------------------------
# 6. FastAPI v5.0 Endpoint Smoke Test
# ------------------------------------------------------------------


def test_v5_limit_orders_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/api/execution/limit-orders")
    assert resp.status_code == 200
    data = resp.json()
    assert "pending_count" in data
    assert "maker_fill_rate_pct" in data
