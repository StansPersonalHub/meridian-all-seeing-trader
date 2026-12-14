"""Comprehensive unit tests for indicators, regime detection, 7-agent AlphaEnsemble,
MeridianAIBrain Bayesian meta-learner & EV/MTF trade gate, LLMStrategist,
zero-lookahead invariance, and walk-forward BacktestEngine with Partial-TP.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import pytest

from backend.ai.adaptive_brain import MeridianAIBrain
from backend.ai.llm_strategist import LLMStrategist
from backend.backtest.engine import BacktestEngine
from backend.models import (
    AgentVote,
    BacktestRequest,
    BotConfig,
    Candle,
    CompositeSignal,
    MacroContext,
    MarketTick,
    NewsItem,
    OrderBook,
    OrderBookLevel,
    SymbolSentiment,
)
from backend.strategies.ensemble import AlphaEnsemble
from backend.strategies.indicators import (
    adx,
    atr,
    bollinger_bands,
    compute_chart_overlays,
    donchian,
    ema,
    hurst_exponent,
    keltner_channels,
    macd,
    realized_volatility,
    rsi,
    sma,
    vwap,
    zscore,
)
from backend.strategies.regime import detect_regime, get_regime_multipliers


# ---------------------------------------------------------------------------
# Deterministic synthetic market generators
# ---------------------------------------------------------------------------
def _make_candles(
    closes: np.ndarray,
    spread_frac: float = 0.0025,
    base_volume: float = 100.0,
    volumes: np.ndarray | None = None,
    start_ts: int = 1_700_000_000,
    step_s: int = 300,
) -> list[Candle]:
    candles: list[Candle] = []
    for i, c in enumerate(closes):
        close = float(c)
        prev = float(closes[i - 1]) if i > 0 else close
        op = prev
        hi = max(op, close) * (1.0 + spread_frac)
        lo = min(op, close) * (1.0 - spread_frac)
        vol = float(volumes[i]) if volumes is not None else base_volume
        candles.append(
            Candle(
                timestamp=start_ts + i * step_s,
                open=op,
                high=hi,
                low=lo,
                close=close,
                volume=vol,
            )
        )
    return candles


def _make_trending_candles(n: int = 150, direction: int = 1, seed: int = 42) -> list[Candle]:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    # Smooth exponential trend with modest realistic noise
    drift = 0.0028 * direction
    noise = rng.normal(0.0, 0.0012, size=n)
    log_prices = np.log(100.0) + drift * t + np.cumsum(noise) * 0.25
    closes = np.exp(log_prices)
    return _make_candles(closes, spread_frac=0.0018)


def _make_mean_reverting_candles(n: int = 150, seed: int = 7) -> list[Candle]:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    # Fast oscillating range-bound price action
    closes = 100.0 + 1.8 * np.sin(0.55 * t) + rng.normal(0.0, 0.20, size=n)
    return _make_candles(closes, spread_frac=0.0020)


def _make_vol_shock_candles(n: int = 140, seed: int = 13) -> list[Candle]:
    rng = np.random.default_rng(seed)
    # 125 calm bars followed by 15 high-volatility shock bars
    calm_rets = rng.normal(0.0, 0.0010, size=n - 15)
    shock_pattern = np.array(
        [0.018, -0.022, 0.025, -0.024, 0.021, -0.019, 0.026, -0.028, 0.020, -0.021, 0.023, -0.025, 0.019, -0.022, 0.024]
    )
    rets = np.concatenate([calm_rets, shock_pattern])
    closes = 100.0 * np.exp(np.cumsum(rets))
    return _make_candles(closes, spread_frac=0.003)


def _make_multi_regime_series(n: int = 250, seed: int = 101) -> list[Candle]:
    rng = np.random.default_rng(seed)
    total = max(n, 250)
    rets = np.zeros(total, dtype=np.float64)
    # Warmup + uptrend + mean-reverting chop + downtrend + recovery
    rets[:70] = rng.normal(0.0002, 0.0025, size=70)
    rets[70:125] = rng.normal(0.0025, 0.0022, size=55)
    rets[125:175] = 0.006 * np.sin(np.arange(50) * 0.7) + rng.normal(0.0, 0.0015, size=50)
    rets[175:220] = rng.normal(-0.0024, 0.0024, size=45)
    rets[220:] = rng.normal(0.0022, 0.0022, size=total - 220)
    rets = rets[:n]
    closes = 50_000.0 * np.exp(np.cumsum(rets))
    vols = 100.0 * (1.0 + np.abs(rets) * 120.0)
    return _make_candles(closes, spread_frac=0.0022, volumes=vols)


# ---------------------------------------------------------------------------
# 1. Technical Indicators Tests
# ---------------------------------------------------------------------------
class TestIndicators:
    def test_sma_and_ema_accuracy_and_responsiveness(self) -> None:
        prices = np.concatenate([np.full(30, 100.0), np.full(20, 120.0)])
        sma20 = sma(prices, 20)
        ema9 = ema(prices, 9)
        ema21 = ema(prices, 21)

        assert np.all(np.isnan(sma20[:19]))
        assert sma20[29] == pytest.approx(100.0)
        assert sma20[-1] == pytest.approx(120.0)

        # Immediately after step jump at index 30, EMA(9) responds faster than EMA(21) and SMA(20)
        assert ema9[32] > ema21[32] > sma20[32] > 100.0

    def test_rsi_bounds_and_extremes(self) -> None:
        up = np.linspace(100.0, 200.0, 50)
        down = np.linspace(200.0, 100.0, 50)
        flat = np.full(50, 100.0)

        r_up = rsi(up, 14)
        r_down = rsi(down, 14)
        r_flat = rsi(flat, 14)

        valid_up = r_up[np.isfinite(r_up)]
        valid_down = r_down[np.isfinite(r_down)]
        valid_flat = r_flat[np.isfinite(r_flat)]

        assert np.all((valid_up >= 0.0) & (valid_up <= 100.0))
        assert np.all((valid_down >= 0.0) & (valid_down <= 100.0))
        assert valid_up[-1] == pytest.approx(100.0)
        assert valid_down[-1] == pytest.approx(0.0)
        assert valid_flat[-1] == pytest.approx(50.0)

    def test_macd_atr_bands_channels_vwap_adx_donchian_zscore(self) -> None:
        candles = _make_trending_candles(120, direction=1)
        closes = np.array([c.close for c in candles])
        highs = np.array([c.high for c in candles])
        lows = np.array([c.low for c in candles])
        vols = np.array([c.volume for c in candles])

        m_line, s_line, hist = macd(closes)
        valid = np.isfinite(hist)
        assert np.any(valid)
        assert np.allclose(hist[valid], m_line[valid] - s_line[valid])

        atr_vals = atr(highs, lows, closes, 14)
        assert np.all(atr_vals[np.isfinite(atr_vals)] >= 0.0)

        bb_u, bb_m, bb_l = bollinger_bands(closes, 20, 2.0)
        v_bb = np.isfinite(bb_m)
        assert np.all(bb_u[v_bb] >= bb_m[v_bb])
        assert np.all(bb_m[v_bb] >= bb_l[v_bb])

        kc_u, kc_m, kc_l = keltner_channels(highs, lows, closes, 20, 1.5)
        v_kc = np.isfinite(kc_m)
        assert np.all(kc_u[v_kc] >= kc_m[v_kc])
        assert np.all(kc_m[v_kc] >= kc_l[v_kc])

        vw = vwap(highs, lows, closes, vols, window=60)
        assert vw.size == len(candles)
        assert np.all(np.isfinite(vw))
        # Zero volume fallback must remain finite
        vw_zero = vwap(highs, lows, closes, np.zeros_like(vols), window=60)
        assert np.all(np.isfinite(vw_zero))

        adx_trend = adx(highs, lows, closes, 14)
        v_adx = adx_trend[np.isfinite(adx_trend)]
        assert np.all((v_adx >= 0.0) & (v_adx <= 100.0))
        assert v_adx[-1] > 25.0

        d_u, d_m, d_l = donchian(highs, lows, 20)
        v_d = np.isfinite(d_m)
        assert np.all(d_u[v_d] >= d_m[v_d])
        assert np.all(d_m[v_d] >= d_l[v_d])

        z_vals = zscore(closes, 20)
        assert np.all(np.isfinite(z_vals[19:]))
        assert zscore(np.full(30, 50.0), 20)[-1] == pytest.approx(0.0)

        rvol = realized_volatility(closes, 20)
        assert np.all(rvol[np.isfinite(rvol)] >= 0.0)

    def test_hurst_exponent_distinguishes_regimes(self) -> None:
        up = _make_trending_candles(140, direction=1)
        mr = _make_mean_reverting_candles(140)
        h_trend = hurst_exponent(up)
        h_mr = hurst_exponent(mr)

        assert 0.1 <= h_trend <= 0.9
        assert 0.1 <= h_mr <= 0.9
        assert h_trend > 0.60
        assert h_mr < 0.45
        assert h_trend > h_mr + 0.25

    def test_compute_chart_overlays_alignment_and_zero_nan_json(self) -> None:
        candles = _make_trending_candles(80, direction=1)
        overlays = compute_chart_overlays(candles)

        expected_keys = {"ema_9", "ema_21", "ema_55", "vwap", "bb_upper", "bb_lower"}
        assert set(overlays.keys()) == expected_keys

        for key, series in overlays.items():
            assert len(series) == len(candles), f"{key} length mismatch"
            for val in series:
                assert val is None or (isinstance(val, float) and math.isfinite(val))

        # Warmup None checks
        assert overlays["ema_55"][0] is None
        assert overlays["ema_55"][-1] is not None
        assert overlays["bb_upper"][0] is None
        assert overlays["bb_upper"][-1] is not None

        # Strict JSON serialization with allow_nan=False must succeed without error
        serialized = json.dumps(overlays, allow_nan=False)
        assert "NaN" not in serialized
        assert "Infinity" not in serialized

    def test_short_and_empty_inputs_safe(self) -> None:
        assert compute_chart_overlays([])["ema_9"] == []
        assert ema([], 9).size == 0
        assert rsi([100.0, 101.0], 14).size == 2
        assert hurst_exponent([100.0, 101.0, 102.0]) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 2. Market Regime Classification Tests
# ---------------------------------------------------------------------------
class TestRegimeDetection:
    def test_detect_trending_up_down_mean_reverting_and_high_vol(self) -> None:
        reg_up, diag_up = detect_regime(_make_trending_candles(140, direction=1))
        reg_dn, diag_dn = detect_regime(_make_trending_candles(140, direction=-1))
        reg_mr, diag_mr = detect_regime(_make_mean_reverting_candles(140))
        reg_hv, diag_hv = detect_regime(_make_vol_shock_candles(140))

        assert reg_up == "TRENDING_UP", f"Unexpected up regime: {reg_up}, diag={diag_up}"
        assert reg_dn == "TRENDING_DOWN", f"Unexpected down regime: {reg_dn}, diag={diag_dn}"
        assert reg_mr == "MEAN_REVERTING", f"Unexpected MR regime: {reg_mr}, diag={diag_mr}"
        assert reg_hv == "HIGH_VOLATILITY", f"Unexpected HV regime: {reg_hv}, diag={diag_hv}"

    def test_regime_multipliers_contract(self) -> None:
        trend_m = get_regime_multipliers("TRENDING_UP")
        assert trend_m["mtf_macro"] == pytest.approx(1.35)
        assert trend_m["trend"] == pytest.approx(1.45)
        assert trend_m["vol_breakout"] == pytest.approx(1.25)
        assert trend_m["cross_asset"] == pytest.approx(1.15)
        assert trend_m["mean_reversion"] == pytest.approx(0.55)

        trend_dn = get_regime_multipliers("TRENDING_DOWN")
        assert trend_dn["mtf_macro"] == pytest.approx(1.35)

        mr_m = get_regime_multipliers("MEAN_REVERTING")
        assert mr_m["mtf_macro"] == pytest.approx(0.95)
        assert mr_m["mean_reversion"] == pytest.approx(1.55)
        assert mr_m["microstructure"] == pytest.approx(1.20)
        assert mr_m["trend"] == pytest.approx(0.65)
        assert mr_m["vol_breakout"] == pytest.approx(0.60)

        hv_m = get_regime_multipliers("HIGH_VOLATILITY")
        assert hv_m["mtf_macro"] == pytest.approx(1.25)
        assert hv_m["news_sentiment"] == pytest.approx(1.45)
        assert hv_m["microstructure"] == pytest.approx(1.30)
        assert hv_m["vol_breakout"] == pytest.approx(1.15)
        assert hv_m["mean_reversion"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# 3. 7-Agent AlphaEnsemble & Attribution Tests
# ---------------------------------------------------------------------------
class TestAlphaEnsemble:
    def test_seven_agents_attribution_and_trend_signal(self) -> None:
        ensemble = AlphaEnsemble()
        candles = _make_trending_candles(140, direction=1)
        cfg = BotConfig()

        sig = ensemble.evaluate(
            symbol="BTC-USD",
            candles=candles,
            tick=None,
            orderbook=None,
            sentiment=None,
            btc_candles=None,
            config=cfg,
        )

        assert len(sig.agents) == 8
        names = {a.agent_name for a in sig.agents}
        assert names == {
            "mtf_macro",
            "trend",
            "mean_reversion",
            "microstructure",
            "news_sentiment",
            "vol_breakout",
            "cross_asset",
            "options_flow",
        }

        # Exact attribution: normalized weights sum to 1 and contributions sum to composite_score
        assert sum(a.weight for a in sig.agents) == pytest.approx(1.0, abs=0.01)
        assert sum(a.weighted_contribution for a in sig.agents) == pytest.approx(sig.composite_score, abs=0.05)

        agent_map = {a.agent_name: a for a in sig.agents}
        assert agent_map["trend"].score > 0.35
        assert agent_map["mtf_macro"].display_name == "MTF & Macro Oculus"
        assert -1.0 <= sig.htf_bias <= 1.0
        # News sentiment must be strictly neutral when no news exists
        assert agent_map["news_sentiment"].score == pytest.approx(0.0)
        assert agent_map["news_sentiment"].confidence == pytest.approx(0.15)
        # Microstructure falls back to OHLCV proxy
        assert agent_map["microstructure"].key_metrics["source"] == "ohlcv_clv_proxy"

        # Stop-loss and take-profit properly oriented for bullish signal
        assert sig.composite_score > 0.0
        assert sig.stop_loss < sig.target_entry < sig.take_profit
        assert sig.rationale
        assert sig.ai_thesis

    def test_mean_reversion_and_l2_microstructure_and_news_and_breakout_and_lead_lag(self) -> None:
        ensemble = AlphaEnsemble()
        cfg = BotConfig()

        # Oversold snap-down in normal oscillating range (outside Keltner squeeze)
        base = np.full(90, 100.0) + np.sin(np.arange(90) * 0.4) * 2.4
        base[-3:] = [96.5, 94.8, 92.8]
        mr_candles = _make_candles(base, spread_frac=0.002)

        # Bullish L2 orderbook + positive cross-venue basis
        ob = OrderBook(
            symbol="ETH-USD",
            venue="coinbase",
            timestamp=float(mr_candles[-1].timestamp),
            bids=[OrderBookLevel(price=92.79, size=50.0)],
            asks=[OrderBookLevel(price=92.81, size=8.0)],
            best_bid=92.79,
            best_ask=92.81,
            mid_price=92.80,
            spread_bps=2.1,
            imbalance=0.72,
        )
        tick = MarketTick(
            symbol="ETH-USD",
            name="Ethereum",
            asset_class="crypto",
            venue="coinbase",
            price=92.80,
            bid=92.79,
            ask=92.81,
            spread_bps=2.1,
            change_24h_pct=-2.0,
            volume_24h=1_000_000.0,
            high_24h=103.0,
            low_24h=92.5,
            timestamp=float(mr_candles[-1].timestamp),
            cross_venue_price=92.90,
            cross_venue_spread_bps=10.8,
        )
        sent = SymbolSentiment(
            symbol="ETH-USD",
            score=0.80,
            momentum=0.40,
            article_count=6,
            high_impact_count=2,
            latest_headline="Spot ETH ETF records record institutional inflows",
            updated_at=float(mr_candles[-1].timestamp) - 60.0,
        )

        # BTC rallies strongly over last 15 bars while ETH dipped -> bullish catch-up lag!
        btc_prices = np.full(90, 60_000.0)
        btc_prices[-16:] = np.linspace(60_000.0, 63_000.0, 16)
        btc_candles = _make_candles(btc_prices, spread_frac=0.0015)

        sig = ensemble.evaluate(
            symbol="ETH-USD",
            candles=mr_candles,
            tick=tick,
            orderbook=ob,
            sentiment=sent,
            btc_candles=btc_candles,
            config=cfg,
        )
        amap = {a.agent_name: a for a in sig.agents}

        assert amap["mean_reversion"].score > 0.55
        assert amap["microstructure"].key_metrics["source"] == "l2_orderbook"
        assert amap["microstructure"].score > 0.55
        assert amap["news_sentiment"].score > 0.60
        assert amap["cross_asset"].key_metrics["mode"] == "btc_lead_lag"
        assert amap["cross_asset"].score > 0.50

        # Tight Keltner squeeze release dampens mean-reversion fading
        sq_base = np.full(90, 100.0) + np.sin(np.arange(90) * 0.4) * 0.45
        sq_base[-3:] = [97.5, 95.8, 94.2]
        sq_sig = ensemble.evaluate("BTC-USD", _make_candles(sq_base, spread_frac=0.002), None, None, None, None, cfg)
        sq_mr = {a.agent_name: a for a in sq_sig.agents}["mean_reversion"]
        assert sq_mr.key_metrics["keltner_squeeze_release"] is True
        assert sq_mr.score < amap["mean_reversion"].score

        # Donchian upward breakout with 3x volume surge
        brk_prices = np.full(90, 100.0) + np.sin(np.arange(90) * 0.5) * 0.4
        brk_prices[-1] = 104.0
        brk_vols = np.full(90, 100.0)
        brk_vols[-1] = 350.0
        brk_candles = _make_candles(brk_prices, spread_frac=0.0015, volumes=brk_vols)
        sig_brk = ensemble.evaluate("BTC-USD", brk_candles, None, None, None, None, cfg)
        vb = {a.agent_name: a for a in sig_brk.agents}["vol_breakout"]
        assert vb.key_metrics["breakout_active"] is True
        assert vb.score > 0.60

    def test_strict_zero_lookahead_invariance(self) -> None:
        """Mutating future candles ``candles[i+1:]`` MUST produce identical indicators and signal at bar ``i``."""
        ensemble = AlphaEnsemble()
        cfg = BotConfig()
        candles = _make_multi_regime_series(220)
        cutoff = 120

        # Evaluate on unmutated prefix
        sig_clean = ensemble.evaluate("BTC-USD", candles[: cutoff + 1], None, None, None, None, cfg)

        # Wildly mutate future candles after cutoff
        mutated = [c.model_copy() for c in candles]
        for j in range(cutoff + 1, len(mutated)):
            factor = 5.0 if j % 2 == 0 else 0.1
            mutated[j] = Candle(
                timestamp=mutated[j].timestamp,
                open=mutated[j].open * factor,
                high=mutated[j].high * factor * 1.5,
                low=mutated[j].low * factor * 0.5,
                close=mutated[j].close * factor,
                volume=mutated[j].volume * 50.0,
            )

        # 1. All vectorized indicators at index <= cutoff must be bit-for-bit identical
        c_clean = np.array([c.close for c in candles])
        h_clean = np.array([c.high for c in candles])
        l_clean = np.array([c.low for c in candles])
        v_clean = np.array([c.volume for c in candles])

        c_mut = np.array([c.close for c in mutated])
        h_mut = np.array([c.high for c in mutated])
        l_mut = np.array([c.low for c in mutated])
        v_mut = np.array([c.volume for c in mutated])

        assert np.array_equal(ema(c_clean, 21)[: cutoff + 1], ema(c_mut, 21)[: cutoff + 1], equal_nan=True)
        assert np.array_equal(rsi(c_clean, 14)[: cutoff + 1], rsi(c_mut, 14)[: cutoff + 1], equal_nan=True)
        assert np.array_equal(atr(h_clean, l_clean, c_clean, 14)[: cutoff + 1], atr(h_mut, l_mut, c_mut, 14)[: cutoff + 1], equal_nan=True)
        assert np.array_equal(adx(h_clean, l_clean, c_clean, 14)[: cutoff + 1], adx(h_mut, l_mut, c_mut, 14)[: cutoff + 1], equal_nan=True)
        assert np.array_equal(vwap(h_clean, l_clean, c_clean, v_clean, 60)[: cutoff + 1], vwap(h_mut, l_mut, c_mut, v_mut, 60)[: cutoff + 1], equal_nan=True)
        assert np.array_equal(zscore(c_clean, 20)[: cutoff + 1], zscore(c_mut, 20)[: cutoff + 1], equal_nan=True)
        assert np.array_equal(realized_volatility(c_clean, 20)[: cutoff + 1], realized_volatility(c_mut, 20)[: cutoff + 1], equal_nan=True)

        # 2. CompositeSignal evaluated on mutated[:cutoff+1] must be identical
        sig_after = ensemble.evaluate("BTC-USD", mutated[: cutoff + 1], None, None, None, None, cfg)
        assert sig_clean.model_dump() == sig_after.model_dump()


# ---------------------------------------------------------------------------
# 4. Walk-Forward BacktestEngine Tests
# ---------------------------------------------------------------------------
class TestBacktestEngine:
    def test_backtest_full_run_metrics_reconciliation_and_speed(self) -> None:
        candles = _make_multi_regime_series(250, seed=101)
        req = BacktestRequest(
            symbol="BTC-USD",
            timeframe="5m",
            initial_capital=100_000.0,
            entry_threshold=22.0,
            risk_per_trade_pct=1.0,
            fee_bps=6.0,
            allow_shorting=True,
        )
        engine = BacktestEngine()

        t0 = time.perf_counter()
        result = engine.run(req, candles)
        elapsed = time.perf_counter() - t0

        # Performance budget: strictly < 0.8s for 250 bars
        assert elapsed < 0.8, f"Backtest too slow: {elapsed:.3f}s (budget < 0.8s)"

        assert result.bars_tested == 250 - 60
        assert result.total_trades >= 1
        assert result.total_fees_usd > 0.0
        assert result.max_drawdown_pct >= 0.0
        assert 0.0 <= result.win_rate_pct <= 100.0
        assert len(result.equity_curve) > 0
        assert set(result.regime_breakdown.keys()) == {
            "TRENDING_UP",
            "TRENDING_DOWN",
            "MEAN_REVERTING",
            "HIGH_VOLATILITY",
        }

        # Equity curve schema check
        first_pt = result.equity_curve[0]
        assert {"timestamp", "nav", "benchmark_nav", "drawdown_pct"}.issubset(first_pt.keys())

        # Exact PnL reconciliation: initial_capital + sum(trade realized_pnl) == final_nav
        sum_pnl = sum(float(t["realized_pnl"]) for t in result.trades)
        assert result.initial_capital + sum_pnl == pytest.approx(result.final_nav, abs=0.5)

        # JSON serializability with zero NaN/Inf
        payload = json.dumps(result.model_dump(), allow_nan=False)
        assert "NaN" not in payload

    def test_backtest_zero_lookahead_invariance(self) -> None:
        """Backtest trades and NAV up to bar ``k`` must not change when future bars ``k+1..`` are mutated."""
        candles = _make_multi_regime_series(200, seed=55)
        cutoff = 150
        req = BacktestRequest(
            symbol="BTC-USD",
            timeframe="5m",
            initial_capital=100_000.0,
            entry_threshold=20.0,
            risk_per_trade_pct=1.0,
            fee_bps=6.0,
            allow_shorting=True,
        )
        engine = BacktestEngine()

        res_orig = engine.run(req, candles)

        mutated = [c.model_copy() for c in candles]
        for j in range(cutoff + 1, len(mutated)):
            mutated[j] = Candle(
                timestamp=mutated[j].timestamp,
                open=mutated[j].open * 2.5,
                high=mutated[j].high * 3.0,
                low=mutated[j].low * 0.4,
                close=mutated[j].close * 2.5,
                volume=mutated[j].volume * 20.0,
            )

        res_mut = engine.run(req, mutated)

        cutoff_ts = candles[cutoff].timestamp
        orig_early_trades = [t for t in res_orig.trades if t["exit_time"] <= cutoff_ts]
        mut_early_trades = [t for t in res_mut.trades if t["exit_time"] <= cutoff_ts]
        assert orig_early_trades == mut_early_trades

    def test_backtest_short_series_and_altcoin_btc_alignment(self) -> None:
        engine = BacktestEngine()
        # Short series <= warmup returns clean zero-trade result
        short_req = BacktestRequest(symbol="BTC-USD", timeframe="5m")
        short_res = engine.run(short_req, _make_trending_candles(40))
        assert short_res.bars_tested == 0
        assert short_res.total_trades == 0
        assert short_res.final_nav == pytest.approx(short_req.initial_capital)

        # Altcoin backtest with BTC benchmark candles
        eth_candles = _make_multi_regime_series(160, seed=12)
        btc_candles = _make_multi_regime_series(160, seed=34)
        alt_req = BacktestRequest(symbol="ETH-USD", timeframe="5m", entry_threshold=22.0)
        alt_res = engine.run(alt_req, eth_candles, btc_candles=btc_candles)
        assert alt_res.bars_tested == 100
        assert math.isfinite(alt_res.sharpe_ratio)
        assert math.isfinite(alt_res.sortino_ratio)
        assert math.isfinite(alt_res.calmar_ratio)

    def test_backtest_long_only_and_equity_symbol(self) -> None:
        engine = BacktestEngine()
        candles = _make_multi_regime_series(180, seed=77)
        req = BacktestRequest(
            symbol="NVDA",
            timeframe="15m",
            initial_capital=50_000.0,
            entry_threshold=20.0,
            allow_shorting=False,
        )
        res = engine.run(req, candles)
        assert res.bars_tested == 120
        assert all(t["side"] == "LONG" for t in res.trades)
        assert res.equity_curve[0]["benchmark_nav"] == pytest.approx(50_000.0)

    def test_backtest_conservative_stop_before_tp_same_bar(self) -> None:
        """If a bar's [low, high] spans both SL and TP, BacktestEngine MUST conservatively trigger SL first."""
        candles = _make_trending_candles(90, direction=1, seed=42)
        engine = BacktestEngine()
        req = BacktestRequest(
            symbol="BTC-USD",
            timeframe="5m",
            entry_threshold=18.0,
            allow_shorting=False,
        )
        baseline = engine.run(req, candles)
        assert baseline.total_trades >= 1
        first_entry_ts = baseline.trades[0]["entry_time"]

        # Mutate the very next bar after first entry so its high & low both breach TP and SL
        entry_idx = next(i for i, c in enumerate(candles) if c.timestamp == first_entry_ts)
        if entry_idx + 1 < len(candles):
            next_bar = candles[entry_idx + 1]
            candles[entry_idx + 1] = Candle(
                timestamp=next_bar.timestamp,
                open=next_bar.open,
                high=next_bar.open * 1.30,
                low=next_bar.open * 0.70,
                close=next_bar.open * 1.15,
                volume=next_bar.volume,
            )
            res = engine.run(req, candles)
            assert res.trades[0]["exit_time"] == next_bar.timestamp
            assert res.trades[0]["exit_reason"] in ("STOP_LOSS", "TRAILING_STOP")

    def test_backtest_partial_tp_and_breakeven_lock(self) -> None:
        """Asymmetric Partial-TP must bank 45% on favorable move and lock runner SL at breakeven + 0.15%."""
        # Build a series that establishes a strong uptrend, triggers a LONG entry,
        # rises past partial_dist (1.6*ATR or 0.48*tp_dist) without touching full TP,
        # and then crashes well below entry price.
        base = _make_trending_candles(105, direction=1, seed=42)
        engine = BacktestEngine()
        req = BacktestRequest(
            symbol="BTC-USD",
            timeframe="15m",
            initial_capital=10_000.0,
            entry_threshold=22.0,
            risk_per_trade_pct=1.0,
            fee_bps=6.0,
            allow_shorting=False,
        )
        # Find exact first entry bar
        probe = engine.run(req, base)
        assert probe.total_trades >= 1
        first_entry_ts = probe.trades[0]["entry_time"]
        entry_px = probe.trades[0]["entry_price"]
        entry_idx = next(i for i, c in enumerate(base) if c.timestamp == first_entry_ts)

        # Evaluate signal at entry_idx to get exact ATR and tp_dist
        sig = AlphaEnsemble().evaluate("BTC-USD", base[: entry_idx + 1], config=BotConfig(entry_threshold=22.0))
        tp_dist = max(abs(sig.take_profit - sig.target_entry), entry_px * 0.0070)
        partial_dist = max(1.6 * max(sig.atr, entry_px * 0.002), 0.48 * tp_dist)

        # Construct controlled post-entry bars:
        # Bar entry_idx+1: rallies to partial_target + small margin (strictly below full TP)
        # Bar entry_idx+2: collapses sharply below entry_px -> must stop out runner at >= entry*(1+0.0015)!
        controlled = [c.model_copy() for c in base[: entry_idx + 1]]
        step_s = 300
        ts1 = base[entry_idx].timestamp + step_s
        partial_hit_px = entry_px + partial_dist * 1.08
        full_tp_px = entry_px + tp_dist
        assert partial_hit_px < full_tp_px

        controlled.append(
            Candle(
                timestamp=ts1,
                open=entry_px * 1.001,
                high=partial_hit_px,
                low=entry_px * 0.999,
                close=partial_hit_px * 0.999,
                volume=200.0,
            )
        )
        controlled.append(
            Candle(
                timestamp=ts1 + step_s,
                open=partial_hit_px * 0.998,
                high=partial_hit_px * 0.999,
                low=entry_px * 0.92,
                close=entry_px * 0.94,
                volume=300.0,
            )
        )
        controlled.append(
            Candle(
                timestamp=ts1 + 2 * step_s,
                open=entry_px * 0.94,
                high=entry_px * 0.95,
                low=entry_px * 0.93,
                close=entry_px * 0.94,
                volume=150.0,
            )
        )

        res = engine.run(req, controlled)
        assert len(res.trades) >= 2
        t_partial = res.trades[0]
        t_runner = res.trades[1]

        assert t_partial["exit_reason"] == "PARTIAL_TP"
        assert t_partial["realized_pnl"] > 0.0
        assert t_runner["exit_reason"] in ("STOP_LOSS", "TRAILING_STOP")
        # Runner exit fill must reflect breakeven + 0.15% stop (minus 3bps slippage) -> still > entry_px
        assert t_runner["exit_price"] > entry_px
        assert t_partial["quantity"] == pytest.approx(
            (t_partial["quantity"] + t_runner["quantity"]) * 0.45, rel=1e-3
        )
        # Exact PnL reconciliation with partial TP
        sum_pnl = sum(float(t["realized_pnl"]) for t in res.trades)
        assert res.initial_capital + sum_pnl == pytest.approx(res.final_nav, abs=0.5)


# ---------------------------------------------------------------------------
# 5. MeridianAIBrain, MTF & Macro Oculus, and LLMStrategist Tests
# ---------------------------------------------------------------------------
class TestMeridianAIBrainAndOculus:
    @staticmethod
    def _dummy_signal(
        action: str = "BUY",
        composite_score: float = 42.0,
        confidence: float = 0.65,
        htf_bias: float = 0.45,
        rsi_14: float = 52.0,
        entry: float = 100.0,
        stop_loss: float = 98.0,
        take_profit: float = 104.5,
        news_score: float = 0.0,
    ) -> CompositeSignal:
        return CompositeSignal(
            symbol="BTC-USD",
            timestamp=1_700_000_000.0,
            regime="TRENDING_UP",
            composite_score=composite_score,
            confidence=confidence,
            action=action,  # type: ignore[arg-type]
            target_entry=entry,
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr=1.0,
            rsi_14=rsi_14,
            ema_9=entry,
            ema_21=entry * 0.995,
            ema_55=entry * 0.99,
            vwap=entry * 0.998,
            adx_14=28.0,
            bb_upper=entry * 1.02,
            bb_lower=entry * 0.98,
            htf_bias=htf_bias,
            agents=[
                AgentVote(
                    agent_name="news_sentiment",
                    display_name="News & Catalyst NLP",
                    score=news_score,
                    confidence=0.7 if news_score != 0.0 else 0.15,
                    weight=0.14,
                    weighted_contribution=news_score * 14.0,
                    rationale="test",
                )
            ],
            rationale="test signal",
        )

    def test_bayesian_learning_bounds_alignment_and_persistence(self) -> None:
        brain = MeridianAIBrain()

        # Initially all multipliers are strictly 1.0
        for agent in ("mtf_macro", "trend", "mean_reversion", "microstructure", "news_sentiment", "vol_breakout", "cross_asset"):
            assert brain.get_multiplier(agent, "TRENDING_UP") == pytest.approx(1.0)

        # Record repeated wins where trend & mtf_macro aligned LONG, mean_reversion opposed SHORT
        votes = {"trend": 0.85, "mtf_macro": 0.60, "mean_reversion": -0.50, "news_sentiment": 0.05}
        for _ in range(8):
            brain.record_trade_outcome("TRENDING_UP", votes, "LONG", realized_pnl_pct=1.4)

        assert brain.learning_updates == 8
        m_trend_up = brain.get_multiplier("trend", "TRENDING_UP")
        m_mtf_up = brain.get_multiplier("mtf_macro", "TRENDING_UP")
        m_mr_up = brain.get_multiplier("mean_reversion", "TRENDING_UP")
        m_news_up = brain.get_multiplier("news_sentiment", "TRENDING_UP")

        # Aligned winners increase smoothly within [0.55, 1.75]; unaligned/weak agents stay 1.0
        assert 1.15 < m_trend_up <= 1.75
        assert 1.15 < m_mtf_up <= 1.75
        assert m_mr_up == pytest.approx(1.0)
        assert m_news_up == pytest.approx(1.0)

        # Record repeated losses for mean_reversion in MEAN_REVERTING -> drops toward 0.55 floor
        for _ in range(10):
            brain.record_trade_outcome("MEAN_REVERTING", {"mean_reversion": 0.90}, "LONG", realized_pnl_pct=-1.2)

        m_mr_mr = brain.get_multiplier("mean_reversion", "MEAN_REVERTING")
        assert 0.55 <= m_mr_mr < 0.75

        # Export & reload persistence roundtrip
        exported = brain.export_state()
        serialized = json.dumps(exported, allow_nan=False)
        reloaded = MeridianAIBrain()
        reloaded.load_state(json.loads(serialized))

        assert reloaded.learning_updates == brain.learning_updates
        assert reloaded.get_multiplier("trend", "TRENDING_UP") == pytest.approx(m_trend_up)
        assert reloaded.get_multiplier("mean_reversion", "MEAN_REVERTING") == pytest.approx(m_mr_mr)

        status = reloaded.get_status(llm_provider="Gemini", llm_active=True)
        assert status.llm_provider == "Gemini"
        assert status.llm_active is True
        assert status.learning_updates == 18
        assert status.agent_posterior_win_rate["trend"] > 0.65
        assert status.agent_posterior_win_rate["mean_reversion"] < 0.40

    def test_ev_edge_veto_and_mtf_conflict_veto_and_overrides(self) -> None:
        brain = MeridianAIBrain()
        cfg = BotConfig(min_ev_edge_bps=10.0, taker_fee_bps=6.0, mtf_filter_enabled=True)

        # 1. HOLD signal
        verdict, ev, _ = brain.evaluate_trade_gate(self._dummy_signal(action="HOLD", composite_score=10.0), None, cfg)
        assert verdict == "HOLD"
        assert ev == pytest.approx(0.0)

        # 2. High-EV aligned BUY -> APPROVE
        sig_good = self._dummy_signal(action="BUY", htf_bias=0.60, stop_loss=98.5, take_profit=103.5)
        verdict, ev, thesis = brain.evaluate_trade_gate(sig_good, None, cfg)
        assert verdict == "APPROVE"
        assert ev >= cfg.min_ev_edge_bps
        assert "APPROVE" in thesis

        # 3. Low-EV tight TP/SL eaten by fees & wide spread -> VETO_LOW_EV
        sig_low_ev = self._dummy_signal(action="BUY", htf_bias=0.10, stop_loss=99.65, take_profit=100.40)
        wide_ob = OrderBook(symbol="BTC-USD", venue="coinbase", timestamp=1.0, spread_bps=12.0)
        verdict, ev, _ = brain.evaluate_trade_gate(sig_low_ev, wide_ob, cfg)
        assert verdict == "VETO_LOW_EV"
        assert ev < cfg.min_ev_edge_bps

        # 4. MTF conflict (BUY fighting bearish HTF bias -0.50, normal RSI, no news) -> VETO_MTF_CONFLICT
        sig_conflict = self._dummy_signal(action="BUY", htf_bias=-0.50, rsi_14=48.0, news_score=0.0)
        verdict, _, _ = brain.evaluate_trade_gate(sig_conflict, None, cfg)
        assert verdict == "VETO_MTF_CONFLICT"

        # 5. MTF conflict OVERRIDDEN by extreme oversold RSI (< 26) -> APPROVE
        sig_oversold = self._dummy_signal(action="BUY", htf_bias=-0.50, rsi_14=22.0, news_score=0.0)
        verdict, _, _ = brain.evaluate_trade_gate(sig_oversold, None, cfg)
        assert verdict == "APPROVE"

        # 6. MTF conflict OVERRIDDEN by strong aligned news catalyst (> 0.45) -> APPROVE
        sig_news = self._dummy_signal(action="BUY", htf_bias=-0.50, rsi_14=48.0, news_score=0.72)
        verdict, _, _ = brain.evaluate_trade_gate(sig_news, None, cfg)
        assert verdict == "APPROVE"

        status = brain.get_status()
        assert status.total_evaluations == 6
        assert status.approved_count == 3
        assert status.vetoed_low_ev == 1
        assert status.vetoed_mtf_conflict == 1
        assert len(status.recent_theses) == 5  # non-HOLD only

    def test_mtf_macro_oculus_extreme_fear_greed_and_ai_multiplier_effect(self) -> None:
        ensemble = AlphaEnsemble()
        c5 = _make_trending_candles(100, direction=-1, seed=21)
        c15 = _make_trending_candles(60, direction=-1, seed=22)
        c1h = _make_trending_candles(60, direction=-1, seed=23)

        macro_neutral = MacroContext(crypto_breadth_pct=20.0, fear_greed_value=50, fear_greed_label="Neutral")
        macro_fear = MacroContext(crypto_breadth_pct=20.0, fear_greed_value=12, fear_greed_label="Extreme Fear")

        sig_neutral = ensemble.evaluate(
            "BTC-USD", c5, candles_15m=c15, candles_1h=c1h, macro_context=macro_neutral
        )
        sig_fear = ensemble.evaluate(
            "BTC-USD", c5, candles_15m=c15, candles_1h=c1h, macro_context=macro_fear
        )

        mtf_neutral = {a.agent_name: a for a in sig_neutral.agents}["mtf_macro"]
        mtf_fear = {a.agent_name: a for a in sig_fear.agents}["mtf_macro"]
        assert sig_neutral.htf_bias < -0.35
        # Extreme Fear dampens chasing panic shorts (less negative score than neutral F&G)
        assert mtf_fear.score > mtf_neutral.score

        # Extreme Greed dampens chasing vertical longs
        up5 = _make_trending_candles(100, direction=1, seed=31)
        up15 = _make_trending_candles(60, direction=1, seed=32)
        up1h = _make_trending_candles(60, direction=1, seed=33)
        macro_norm_bull = MacroContext(crypto_breadth_pct=85.0, fear_greed_value=55, fear_greed_label="Neutral")
        macro_greed = MacroContext(crypto_breadth_pct=85.0, fear_greed_value=90, fear_greed_label="Extreme Greed")

        sig_norm_bull = ensemble.evaluate("BTC-USD", up5, candles_15m=up15, candles_1h=up1h, macro_context=macro_norm_bull)
        sig_greed = ensemble.evaluate("BTC-USD", up5, candles_15m=up15, candles_1h=up1h, macro_context=macro_greed)
        assert {a.agent_name: a for a in sig_greed.agents}["mtf_macro"].score < {
            a.agent_name: a for a in sig_norm_bull.agents
        }["mtf_macro"].score

        # Verify AI Brain multiplier increases learned winner's effective weight in ensemble
        brain = MeridianAIBrain()
        sig_before = ensemble.evaluate("BTC-USD", up5, candles_15m=up15, candles_1h=up1h, ai_brain=brain)
        w_before = {a.agent_name: a for a in sig_before.agents}["trend"].weight
        for _ in range(8):
            brain.record_trade_outcome(sig_before.regime, {"trend": 0.9}, "LONG", realized_pnl_pct=1.8)
        sig_after = ensemble.evaluate("BTC-USD", up5, candles_15m=up15, candles_1h=up1h, ai_brain=brain)
        w_after = {a.agent_name: a for a in sig_after.agents}["trend"].weight
        assert w_after > w_before

    def test_llm_strategist_inactive_and_detection(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("OLLAMA_URL", raising=False)

        llm = LLMStrategist()
        assert llm.is_active is False
        assert llm.provider_name is None

        sig = self._dummy_signal()
        approve, msg = asyncio.run(llm.review_candidate(sig, [], MacroContext()))
        assert approve is True
        assert "Built-in Bayesian Quant AI active" in msg

        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        assert llm.is_active is True
        assert llm.provider_name == "Gemini"

        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
        assert llm.provider_name == "OpenAI"

        # Invalid unreachable Ollama URL must fail open cleanly
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:1")
        assert llm.provider_name == "Ollama"
        llm_fast = LLMStrategist(timeout_s=0.3)
        approve_err, msg_err = asyncio.run(
            llm_fast.review_candidate(
                sig,
                [
                    NewsItem(
                        id="n1",
                        title="BTC ETF inflows surge",
                        source="Wire",
                        url="https://example.com",
                        published_at=1_700_000_000.0,
                        sentiment_score=0.7,
                        impact="HIGH",
                        category="ETF_FLOW",
                    )
                ],
                MacroContext(),
            )
        )
        assert approve_err is True
        assert "failed open" in msg_err.lower()


